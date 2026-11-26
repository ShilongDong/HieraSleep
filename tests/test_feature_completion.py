"""缺失真值隔离、梯度分工、配对训练、三模态和完整保存恢复。"""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

import train
import evaluate
import predict
from models.feature_completion import FeatureCompletion, COMPLETION_VARIANT
from models.factory import build_model
from training.conditions import input_metadata
from training.distillation import distillation_losses, initialize_student_from_teacher
from training.engine import run_epoch
from training.experiment import train_fold
from training.feature_completion import (reconstruction_loss, accumulate_completion_metrics,
                                         completion_epoch_metrics)
from tests import test_paired_distillation as paired_tests
from tests import test_distillation as integration_tests
from utils.config import ROOT, validate_training_config
from tests.legacy_config import read_legacy_student_config as read_config


class FeatureCompletionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def arguments(self, dataset='edf20'):
        args = integration_tests.DistillationTests().arguments(dataset)
        args.update(temporal_module='local_global', local_kernel_size=3, compensation=True,
                    completion=dict(variant=COMPLETION_VARIANT, hidden_dim=16,
                                    dropout=0., detach_condition=True))
        return args

    def settings(self):
        settings = copy.deepcopy(read_config(ROOT/'configs/edf20_student.json')['distillation'])
        settings.pop('modal_prototype_distillation', None)
        settings.pop('temporal_prototype_distillation', None)
        settings['feature_completion'] = dict(loss='smooth_l1', weight=.1)  # 显式回归历史MLP重建
        return settings

    def test_feature_input_isolation_window_independence_and_padding(self):
        torch.manual_seed(15)
        module = FeatureCompletion(('eeg', 'eog', 'ecg'), 8, hidden_dim=16, dropout=0.).eval()
        features = torch.randn(2, 4, 3, 8, requires_grad=True)
        valid = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
        available = torch.ones(2, 4, 3, dtype=torch.bool)
        available[0, :, 0] = False  # 整个窗口缺EEG
        available[1, :, 1:] = False
        original = module(features, valid, available)
        changed = features.detach().clone()
        changed[~(valid[..., None] & available)] = float('nan')
        torch.testing.assert_close(original, module(changed, valid, available), rtol=0, atol=0)
        changed[1][valid[1, :, None] & available[1]] += 200
        torch.testing.assert_close(original[0], module(changed, valid, available)[0], rtol=0, atol=0)
        self.assertTrue(torch.isfinite(original).all())
        self.assertEqual(float(original[~(valid[..., None] & ~available)].detach().abs().sum()), 0.)
        self.assertGreater(float((original[0, 0, 0]-original[0, 1, 0]).detach().abs().sum()), 0.)
        original.square().sum().backward()
        self.assertIsNone(features.grad)
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None), 0.)

    def test_reconstruction_has_only_missing_gradients_and_frozen_target(self):
        pred = torch.randn(1, 3, 3, 8, requires_grad=True)
        target = torch.randn_like(pred, requires_grad=True)
        valid = torch.tensor([[True, True, False]])
        available = torch.tensor([[[1, 0, 1], [0, 0, 1], [0, 0, 0]]], dtype=torch.bool)
        loss, terms = reconstruction_loss(dict(completion_predictions=pred, available=available),
                                           dict(modal_features=target), valid)
        expected = (nn.functional.smooth_l1_loss(pred[0, 1, 0], target.detach()[0, 1, 0])
                    + nn.functional.smooth_l1_loss(pred[0, :2, 1], target.detach()[0, :2, 1]))/2
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertIsNone(target.grad)
        self.assertEqual(float(pred.grad[~(valid[..., None] & ~available)].abs().sum()), 0.)
        self.assertEqual(float(terms['completion_m1_count']), 2.)

    def test_each_epoch_is_independent_and_time_permutation_equivariant(self):
        torch.manual_seed(18)
        module = FeatureCompletion(('eeg', 'eog', 'emg'), 8, hidden_dim=16, dropout=0.).eval()
        features = torch.randn(2, 4, 3, 8)
        valid = torch.ones(2, 4, dtype=torch.bool)
        available = torch.tensor([[[0, 1, 1]]*4, [[1, 0, 0]]*4], dtype=torch.bool)
        original = module(features, valid, available)
        changed = features.clone()
        changed[0, 1, 1:] += 5
        after = module(changed, valid, available)
        torch.testing.assert_close(after[0, [0, 2, 3]], original[0, [0, 2, 3]], rtol=0, atol=0)
        torch.testing.assert_close(after[1], original[1], rtol=0, atol=0)
        self.assertGreater(float((after[0, 1, 0]-original[0, 1, 0]).detach().abs().sum()), 0.)
        order = torch.tensor([2, 0, 3, 1])
        permuted = module(features[:, order], valid[:, order], available[:, order])
        torch.testing.assert_close(permuted, original[:, order])

    def test_shared_hidden_and_independent_heads_use_only_requested_targets(self):
        torch.manual_seed(22)
        module = FeatureCompletion(('eeg', 'eog'), 8, hidden_dim=16, dropout=0.)
        features = torch.randn(1, 3, 2, 8, requires_grad=True)
        valid = torch.ones(1, 3, dtype=torch.bool)
        available = torch.tensor([[[0, 1]]*3], dtype=torch.bool)
        captured = []
        handle = module.trunk[0].register_forward_pre_hook(lambda _m, args: captured.append(args[0].detach().clone()))
        try:
            prediction = module(features, valid, available)
        finally:
            handle.remove()
        torch.testing.assert_close(captured[0][:, :8], torch.zeros(3, 8))
        torch.testing.assert_close(captured[0][:, 8:16], features.detach()[0, :, 1])
        torch.testing.assert_close(captured[0][:, -2:], available[0].float())
        prediction.square().sum().backward()
        self.assertIsNone(features.grad)
        self.assertGreater(float(module.trunk[0].weight.grad.abs().sum()), 0.)
        self.assertGreater(float(module.output_heads['eeg'].weight.grad.abs().sum()), 0.)
        self.assertEqual(float(module.output_heads['eog'].weight.grad.abs().sum()), 0.)
        module.zero_grad(set_to_none=True)
        module(features, valid, available.roll(1, -1)).square().sum().backward()
        self.assertGreater(float(module.output_heads['eog'].weight.grad.abs().sum()), 0.)
        self.assertEqual(float(module.output_heads['eeg'].weight.grad.abs().sum()), 0.)

    def test_simple_architecture_parameter_count_and_no_extra_layers(self):
        for keys, dimensions, count in ((('eeg', 'eog'), (258, 128, 256), 66176),
                                        (('eeg', 'eog', 'emg'), (387, 128, 384), 99200)):
            module = FeatureCompletion(keys, 128)
            self.assertEqual(module.trunk[0].in_features, dimensions[0])
            self.assertEqual(module.trunk[0].out_features, dimensions[1])
            self.assertEqual(sum(head.out_features for head in module.output_heads.values()), dimensions[2])
            self.assertEqual(sum(p.numel() for p in module.parameters()), count)
            self.assertFalse(any(isinstance(layer, (nn.MultiheadAttention, nn.LayerNorm))
                                 for layer in module.modules()))

    def test_missing_count_epoch_aggregation(self):
        states = [{}, {}]
        for state in states:
            for counts, values in (([1, 3], [2., 4.]), ([3, 1], [6., 8.])):
                terms = {f'completion_m{m}_{key}': torch.tensor(float(value))
                         for m in range(2) for key, value in
                         dict(count=counts[m], loss=values[m], mse=values[m]*2, cosine=.5).items()}
                accumulate_completion_metrics(state, terms, 2)
        result = completion_epoch_metrics(states, .1)
        self.assertEqual(result['completion_count'], 16.)
        self.assertEqual(result['completion_loss'], 5.)  # 各模态按自己缺失数汇总
        self.assertEqual(result['weighted_completion_loss'], .5)

    def test_generator_fills_slots_and_all_five_tasks_have_joint_gradients(self):
        helper = paired_tests.PairedDistillationTests()
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            with self.subTest(dataset=dataset):
                torch.manual_seed(31)
                student = build_model(self.arguments(dataset))
                teacher_args = self.arguments(dataset)
                teacher_args.update(architecture='resnet_perceiver_teacher', apply_modality_mask=False, compensation=False)
                teacher_args.pop('completion')
                teacher = build_model(teacher_args).eval().requires_grad_(False)
                initialize_student_from_teacher(student, teacher)
                before = {k: v.clone() for k, v in teacher.state_dict().items()}
                batch, settings = helper.batch(student), self.settings()
                with patch.object(teacher, 'forward', wraps=teacher.forward) as fixed:
                    metrics, _, _ = run_epoch(student, [batch], nn.CrossEntropyLoss(), torch.device('cpu'),
                        torch.optim.SGD(student.parameters(), lr=0.), teacher_model=teacher,
                        distillation_config=settings)
                fixed.assert_called_once()
                self.assertTrue(all(p.grad is None for p in teacher.parameters()))
                for key, value in before.items():
                    torch.testing.assert_close(teacher.state_dict()[key], value, rtol=0, atol=0)
                for module in (student.encoders, student.completion, student.cross, student.temporal, student.classifier):
                    self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None), 0.)
                self.assertAlmostEqual(metrics['loss'], metrics['classification_loss'] +
                    metrics['weighted_prediction_distillation_loss'] + metrics['weighted_cafd_loss'] +
                    metrics['weighted_completion_loss'], places=6)
                self.assertNotIn('modal_loss', metrics)
                student.eval()
                with torch.no_grad():
                    full, valid, available = student.encode_modalities(
                        {k: batch[k] for k in student.input_shapes}, lengths=batch['length'],
                        modality_mask=batch['modality_mask'])
                    details = student.predict_encoded(full, valid, available)
                    altered = full.masked_fill(~available[..., None], float('nan'))
                    other = student.predict_encoded(altered, valid, available)
                    torch.testing.assert_close(details['logits'], other['logits'], rtol=0, atol=0)
                    with patch.object(student, 'fuse_modalities', wraps=student.fuse_modalities) as fuse:
                        student.predict_encoded(full, valid, available)
                    fuse.assert_called_once()
                    filled, v, fusion_available = fuse.call_args.args
                    torch.testing.assert_close(filled[available], full[available])
                    torch.testing.assert_close(fusion_available, valid[..., None].expand_as(available))
                    self.assertEqual(float(details['logits'][~valid].abs().sum()), 0.)

    def test_classification_trains_completion_without_reconstruction(self):
        student = build_model(self.arguments()).train()
        helper = paired_tests.PairedDistillationTests()
        batch = helper.batch(student)
        out = helper.forward(student, batch, return_details=True)
        nn.functional.cross_entropy(out['logits'][out['valid']], batch['labels'][out['valid']]).backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in student.completion.parameters() if p.grad is not None), 0.)
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in student.encoders.parameters() if p.grad is not None), 0.)

    def test_reconstruction_does_not_update_any_student_backbone(self):
        student = build_model(self.arguments()).train()
        helper = paired_tests.PairedDistillationTests()
        batch = helper.batch(student)
        out = helper.forward(student, batch, return_details=True)
        target = {'modal_features': torch.randn_like(out['completion_predictions'], requires_grad=True)}
        loss, _ = reconstruction_loss(out, target, out['valid'])
        loss.backward()
        self.assertTrue(all(p.grad is None for p in student.encoders.parameters()))
        self.assertTrue(all(p.grad is None for p in student.cross.parameters()))
        self.assertTrue(all(p.grad is None for p in student.temporal.parameters()))
        self.assertIsNone(target['modal_features'].grad)
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in student.completion.parameters() if p.grad is not None), 0.)

    def test_paired_losses_and_gradients_match_independent_A_B(self):
        helper = paired_tests.PairedDistillationTests()
        student = build_model(self.arguments())
        reference = copy.deepcopy(student)
        teacher = build_model(integration_tests.DistillationTests().arguments(teacher=True)).eval().requires_grad_(False)
        batch, settings = helper.batch(student), self.settings()
        valid = batch['labels'] != -100
        criterion = nn.CrossEntropyLoss(weight=torch.arange(1, 6).float())
        out = helper.forward(reference, batch, paired_views=True)
        with torch.no_grad():
            target = teacher({k: batch[k] for k in teacher.input_shapes}, lengths=batch['length'],
                             return_details=True, return_modal_features=True)
        loss = sum(criterion(v['logits'][valid], batch['labels'][valid]) +
                   distillation_losses(v, target, valid, settings, labels=batch['labels'])[0]
                   for v in (out, out['paired']))/2
        loss.backward()
        nn.utils.clip_grad_norm_(reference.parameters(), 5.)
        metrics, _, _ = run_epoch(student, [batch], criterion, torch.device('cpu'),
            torch.optim.SGD(student.parameters(), lr=0.), teacher_model=teacher, distillation_config=settings)
        self.assertAlmostEqual(metrics['loss'], float(loss.detach()), places=5)
        for name, value in student.named_parameters():
            torch.testing.assert_close(value.grad, dict(reference.named_parameters())[name].grad, rtol=1e-4, atol=2e-6)
        student.eval()
        with torch.no_grad():
            paired = helper.forward(student, batch, paired_views=True)
            permuted = dict(batch, modality_mask=batch['modality_mask'].roll(1, -1))
            torch.testing.assert_close(paired['paired']['logits'], helper.forward(student, permuted), rtol=0, atol=0)

    def test_complete_input_matches_original_network_and_reuses_A(self):
        torch.manual_seed(2)
        helper = paired_tests.PairedDistillationTests()
        student = build_model(self.arguments()).eval()
        teacher_args = self.arguments()
        teacher_args.update(architecture='resnet_perceiver_teacher', apply_modality_mask=False, compensation=False)
        teacher_args.pop('completion')
        teacher = build_model(teacher_args).eval()
        initialize_student_from_teacher(student, teacher)
        batch = helper.batch(student, complete=True)
        with torch.no_grad():
            with patch.object(student.completion.trunk, 'forward', side_effect=AssertionError('完整输入不补全')):
                out = helper.forward(student, batch, paired_views=True)
            expected = teacher({k: batch[k] for k in student.input_shapes}, lengths=batch['length'])
        torch.testing.assert_close(out['logits'], expected, rtol=0, atol=0)
        self.assertIsNone(out['paired'])
        loss, _ = reconstruction_loss(out, dict(modal_features=torch.full_like(out['completion_predictions'], float('nan'))), out['valid'])
        self.assertEqual(float(loss), 0.)

    def test_configs_names_metadata(self):
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            cfg = read_config(ROOT/f'configs/{dataset}_student.json')
            # 此测试明确回归历史任务引导MLP的配置与加载身份。
            cfg['distillation'].pop('teacher_reliability', None)
            cfg['distillation'].pop('module_names', None)
            cfg['model'].pop('local_readout', None)
            cfg['distillation'].pop('modal_prototype_distillation', None)
            cfg['distillation'].pop('temporal_prototype_distillation', None)
            cfg['model'].update(compensation=True, completion=dict(variant=COMPLETION_VARIANT,
                hidden_dim=128, dropout=.1, detach_condition=True))
            cfg['distillation']['feature_completion'] = dict(loss='teacher_task_ce_v1', weight=.1)
            self.assertTrue(cfg['model']['compensation'])
            self.assertNotIn('modal_distillation', cfg['distillation'])
            self.assertNotIn('lr_schedule', cfg)
            self.assertEqual(cfg['lr_milestones'], [60, 80])
            self.assertIn('student_PairedMask_TaskMLPCompletion_DKD_CAFD', train.new_run_directory(cfg, 'both').parts)
            metadata = input_metadata(cfg, cfg['model'])
            self.assertTrue(metadata['compensation_enabled'])
            self.assertFalse(metadata['completion_gating'])
            self.assertTrue(metadata['completion_condition_detached'])
            self.assertFalse(metadata['completion_temporal_context'])
            self.assertTrue(metadata['completion_shared_trunk'])
            self.assertTrue(metadata['completion_independent_modal_heads'])
            self.assertEqual(metadata['completion_condition'], 'observed_valid_features_in_same_epoch')
            self.assertEqual(cfg['model']['completion']['hidden_dim'], 128)
        cross_attention = copy.deepcopy(cfg)
        cross_attention['model']['completion'] = dict(variant='observed_query_cross_attention_v1',
            depth=2, num_heads=4, feedforward_dim=256, dropout=.1, detach_condition=True)
        with self.assertRaisesRegex(ValueError, 'observed_epoch_shared_mlp_v1'):
            validate_training_config(cross_attention)
        cfg['model']['completion']['detach_condition'] = False
        with self.assertRaises(ValueError):
            validate_training_config(cfg)

    def test_exact_resume_and_standalone_inference(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            cfg, teacher_run, names = integration_tests.DistillationTests().setup_records(root, temporal='local_global', completion=True)
            cfg['epochs'] = 2
            train_fold(cfg, 0, 'both', root/'continuous', max_train_batches=1, max_eval_batches=1)
            train_fold(cfg, 0, 'both', root/'resumed', epochs=1, max_train_batches=1, max_eval_batches=1)
            last = root/'resumed/fold_00/last.pt'
            teacher_run.rename(root/'offline_teacher')
            train_fold(cfg, 0, 'both', root/'resumed', resume=last, max_train_batches=1, max_eval_batches=1)
            a = torch.load(root/'continuous/fold_00/last.pt', weights_only=True)
            b = torch.load(last, weights_only=True)
            self.assertEqual(a['history'], b['history'])
            self.assertIn('completion_loss', b['history'][0]['train'])
            self.assertNotIn('completion_loss', b['history'][0]['val'])
            self.assertTrue(b['compensation_enabled'])
            for key, value in a['model_state'].items():
                torch.testing.assert_close(value, b['model_state'][key], rtol=0, atol=0)
            model = build_model(b['model_args']).eval()
            model.load_state_dict(b['model_state'], strict=True)
            batch = paired_tests.PairedDistillationTests().batch(model)
            with torch.no_grad():
                self.assertTrue(torch.isfinite(paired_tests.PairedDistillationTests().forward(model, batch)).all())
            best = root/'resumed/fold_00/best.pt'
            with patch('sys.argv', ['evaluate.py', '--checkpoint', str(best), '--max-batches', '1']), \
                 patch('torch.cuda.is_available', return_value=False):
                evaluate.main()
            output = root/'standalone_prediction.npz'
            with patch('sys.argv', ['predict.py', '--checkpoint', str(best), '--record', str(root/'data'/names[0]),
                                    '--output', str(output)]), patch('torch.cuda.is_available', return_value=False):
                predict.main()
            self.assertTrue(output.is_file())


if __name__ == '__main__':
    unittest.main()
