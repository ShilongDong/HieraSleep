"""局部/全局时序的邻域、门控、填充隔离与师生训练链路。"""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

import evaluate
import predict
import train
from models.factory import build_model
from models.local_global import LocalGlobalTemporal
from training.conditions import input_metadata
from training.distillation import initialize_student_from_teacher
from training.engine import run_epoch
from training.experiment import train_fold
from utils.config import ROOT, read_config, save_json
from tests import test_cv_refresh, test_distillation


class LocalGlobalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def arguments(self, dataset='edf20', student=False):
        return dict(architecture='resnet_perceiver_student' if student else 'resnet_perceiver_teacher',
                    dataset=dataset, mode='both', feature_dim=8, num_heads=1, feedforward_dim=16,
                    dropout=0., temporal_module='local_global', local_kernel_size=3,
                    auxiliary_classification=not student, apply_modality_mask=student)

    def test_local_path_changes_only_neighboring_epochs(self):
        module = LocalGlobalTemporal(8, 1, 16, 0.).eval()
        with torch.no_grad():
            module.depthwise.weight.fill_(1.)
            module.pointwise.weight.copy_(torch.eye(8).unsqueeze(-1))
        original = torch.zeros(1, 7, 8)
        changed = original.clone(); changed[0, 3] = torch.arange(8.)
        valid = torch.ones(1, 7, dtype=torch.bool)
        a, b = module.local_features(original, valid), module.local_features(changed, valid)
        for position in range(7):
            if position in (2, 3, 4):
                self.assertGreater(float((a[:, position] - b[:, position]).detach().abs().sum()), 0.)
            else:
                torch.testing.assert_close(a[:, position], b[:, position], rtol=0, atol=0)

    def test_gate_combines_residual_paths_once_and_both_receive_gradients(self):
        torch.manual_seed(7)
        module = LocalGlobalTemporal(8, 1, 16, 0.)
        x = torch.randn(2, 5, 8, requires_grad=True)
        valid = torch.tensor([[True] * 5, [True, True, False, False, False]])
        captured = {}
        hook = module.gate.register_forward_pre_hook(lambda m, args: captured.update(inputs=args[0]))
        try:
            output = module(x, valid)
        finally:
            hook.remove()
        local, global_features = captured['inputs'].chunk(2, dim=-1)
        expected = module.output_norm(.5 * local + .5 * global_features).masked_fill(~valid[..., None], 0.)
        torch.testing.assert_close(output, expected)
        (output * torch.randn_like(output)).sum().backward()
        for parameter in (module.depthwise.weight, module.pointwise.weight,
                          module.global_attention.attention.in_proj_weight, module.gate.weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()), 0.)
        self.assertEqual(float(x.grad[~valid].abs().sum()), 0.)

    def test_padding_values_length_and_layernorm_bias_cannot_pollute_valid_epochs(self):
        module = LocalGlobalTemporal(8, 1, 16, 0.).eval()
        with torch.no_grad():
            module.local_norm.bias.fill_(2.)
            module.output_norm.bias.fill_(3.)
        for length in (1, 2, 5):
            with self.subTest(length=length), torch.no_grad():
                short = torch.randn(1, length, 8)
                expected = module(short, torch.ones(1, length, dtype=torch.bool))
                padded = torch.full((1, 8, 8), float('nan'))
                padded[:, :length] = short
                valid = torch.arange(8)[None, :] < length
                actual = module(padded, valid)
                torch.testing.assert_close(actual[:, :length], expected, rtol=1e-5, atol=1e-6)
                self.assertTrue(torch.isfinite(actual).all())
                self.assertEqual(float(actual[~valid].abs().sum()), 0.)

    def test_five_tasks_teacher_student_backward_and_missing_masks(self):
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            with self.subTest(dataset=dataset):
                teacher = build_model(self.arguments(dataset)).eval().requires_grad_(False)
                student = build_model(self.arguments(dataset, student=True))
                initialize_student_from_teacher(student, teacher)
                signals = {k: torch.randn(2, 3, *s) for k, s in student.input_shapes.items()}
                for value in signals.values(): value[1, 2] = float('nan')
                mask = torch.ones(2, 3, len(student.input_shapes)); mask[0, :, 0] = 0
                batch = {**signals, 'length': torch.tensor([3, 2]),
                         'labels': torch.tensor([[0, 1, 2], [1, 0, -100]]), 'modality_mask': mask}
                settings = test_distillation.DistillationTests().settings()
                metrics, _, _ = run_epoch(student, [batch], nn.CrossEntropyLoss(), 'cpu',
                    optimizer=torch.optim.Adam(student.parameters(), lr=1e-4), teacher_model=teacher,
                    distillation_config=settings)
                self.assertEqual(metrics['epochs'], 5)
                self.assertGreater(float(student.temporal.depthwise.weight.grad.abs().sum()), 0.)
                self.assertTrue(all(p.grad is None for p in teacher.parameters()))
                student.eval()
                with torch.no_grad():
                    details = student(signals, lengths=batch['length'], modality_mask=mask, return_details=True)
                    changed = {k: v.clone() for k, v in signals.items()}
                    changed[next(iter(changed))][0] *= -100
                    actual = student(changed, lengths=batch['length'], modality_mask=mask)
                torch.testing.assert_close(actual, details['logits'], rtol=0, atol=0)
                self.assertEqual(tuple(details['features'].shape), (2, 3, 8))
                self.assertEqual(float(actual[1, 2].abs().sum()), 0.)

    def test_default_configs_and_names_record_local_global_for_both_roles(self):
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            for role in ('teacher', 'student'):
                cfg = read_config(ROOT / f'configs/{dataset}_{role}.json')
                self.assertEqual(cfg['model']['temporal_module'], 'local_global')
                self.assertEqual(cfg['model']['local_kernel_size'], 3)
                self.assertEqual(cfg['model']['perceiver_num_latents'], 5)
                info = input_metadata(cfg, cfg['model'])
                self.assertEqual(info['temporal_module'], 'local_global')
                self.assertEqual(info['local_kernel_size'], 3)
                self.assertIn('-LocalGlobal_', train.new_run_name(cfg, 'both'))
        with self.assertRaisesRegex(ValueError, 'temporal_module'):
            build_model({**self.arguments(), 'temporal_module': 'unknown'})
        for size in (0, 2, -3, True):
            with self.assertRaisesRegex(ValueError, '正奇数'):
                build_model({**self.arguments(), 'local_kernel_size': size})

    def test_legacy_model_state_remains_strict_and_new_backbone_cannot_silently_mix(self):
        args = self.arguments(); args.pop('temporal_module'); args.pop('local_kernel_size')
        legacy = build_model(args).eval()
        restored = build_model(args).eval()
        restored.load_state_dict(legacy.state_dict(), strict=True)
        self.assertEqual(restored.temporal_module, 'transformer')
        x = torch.randn(1, 4, 8); valid = torch.ones(1, 4, dtype=torch.bool)
        with torch.no_grad():
            expected = legacy.classifier(legacy.temporal(legacy.sequence_position(x), padding_mask=~valid))
            torch.testing.assert_close(restored.classify_features(x, valid), expected, rtol=0, atol=0)
        new_student = build_model(self.arguments(student=True))
        with self.assertRaises(RuntimeError):
            initialize_student_from_teacher(new_student, legacy)

    def test_cross_validation_does_not_merge_different_temporal_modules(self):
        fixture = test_cv_refresh.CVRefreshTests()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for fold in (0, 1): fixture.write_fold(root, fold, [0, 1])
            self.assertTrue(train.refresh_cv_metrics(root))
            before = (root / 'cv_metrics.json').read_bytes()
            path = root / 'fold_01/test_metrics.json'
            info = json.loads(path.read_text()); info.update(temporal_module='local_global', local_kernel_size=3)
            save_json(path, info)
            with self.assertRaisesRegex(ValueError, '各折输入条件'):
                train.refresh_cv_metrics(root)
            self.assertEqual(before, (root / 'cv_metrics.json').read_bytes())

    def test_new_teacher_and_student_resume_exactly_and_support_independent_inference(self):
        fixture = test_distillation.DistillationTests()
        original_arguments = fixture.arguments
        def arguments(*args, **kwargs):
            return {**original_arguments(*args, **kwargs), 'dropout': .15}
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()), \
             patch.object(fixture, 'arguments', side_effect=arguments):
            root = Path(temp)
            student_cfg, teacher_run, names = fixture.setup_records(root, auxiliary=True, temporal='local_global')
            teacher_last = teacher_run / 'fold_00/last.pt'
            ck = torch.load(teacher_last, weights_only=True)
            teacher_cfg = copy.deepcopy(ck['config']); teacher_cfg['epochs'] = 2
            continuous_teacher = root / 'continuous_teacher'
            train_fold(teacher_cfg, 0, 'both', continuous_teacher, max_train_batches=1, max_eval_batches=1)
            train_fold(teacher_cfg, 0, 'both', teacher_run, max_train_batches=1, max_eval_batches=1, resume=teacher_last)
            continuous_student = root / 'continuous_student'
            student_cfg['epochs'] = 2
            train_fold(student_cfg, 0, 'both', continuous_student, max_train_batches=1, max_eval_batches=1)
            resumed_student = root / 'resumed_student'
            student_cfg['epochs'] = 1
            train_fold(student_cfg, 0, 'both', resumed_student, max_train_batches=1, max_eval_batches=1)
            student_last = resumed_student / 'fold_00/last.pt'
            student_cfg['epochs'] = 2
            train_fold(student_cfg, 0, 'both', resumed_student, max_train_batches=1, max_eval_batches=1, resume=student_last)
            for continuous, resumed in ((continuous_teacher, teacher_run), (continuous_student, resumed_student)):
                a = torch.load(continuous / 'fold_00/last.pt', weights_only=True)
                b = torch.load(resumed / 'fold_00/last.pt', weights_only=True)
                self.assertEqual(a['history'], b['history'])
                self.assertEqual(b['temporal_module'], 'local_global')
                for key in a['model_state']:
                    torch.testing.assert_close(a['model_state'][key], b['model_state'][key], rtol=0, atol=0)
                best = resumed / 'fold_00/best.pt'
                with patch('sys.argv', ['evaluate.py', '--checkpoint', str(best), '--batch-size', '2']), \
                     patch('torch.cuda.is_available', return_value=False):
                    evaluate.main()
                output = root / (resumed.name + '_prediction.npz')
                with patch('sys.argv', ['predict.py', '--checkpoint', str(best), '--record', str(root/'data'/names[0]),
                                        '--output', str(output)]), patch('torch.cuda.is_available', return_value=False):
                    predict.main()
                self.assertTrue(output.is_file())


if __name__ == '__main__':
    unittest.main()
