"""预热余弦端点、辅助监督、固定教师到学生的骨干迁移和续训验证。"""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

import evaluate
import predict
from models.factory import build_model
from training.distillation import initialize_student_from_teacher
from training.engine import run_epoch
from training.experiment import train_fold
from training.schedulers import make_scheduler
from utils.config import ROOT, read_config, validate_training_config
from tests import test_distillation


class TeacherAuxiliaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def model_args(self, dataset='edf20', auxiliary=True, student=False):
        return dict(architecture='resnet_perceiver_student' if student else 'resnet_perceiver_teacher',
                    dataset=dataset, mode='both', feature_dim=8, num_heads=1, feedforward_dim=16,
                    dropout=0., auxiliary_classification=auxiliary,
                    apply_modality_mask=student, fusion_depth=2)

    def test_schedule_endpoints_and_monotonic_decay(self):
        cfg = read_config(ROOT / 'configs/edf20_teacher.json')
        optimizer = torch.optim.Adam([nn.Parameter(torch.ones(1))], lr=cfg['learning_rate'])
        scheduler = make_scheduler(optimizer, cfg)
        values = []
        for _ in range(105):
            values.append(optimizer.param_groups[0]['lr'])
            optimizer.step()
            scheduler.step()
        self.assertAlmostEqual(values[0], 1e-5, places=14)
        self.assertAlmostEqual(values[4], 1e-4, places=14)
        self.assertAlmostEqual(values[5], 1e-4, places=14)
        self.assertAlmostEqual(values[99], 1e-6, places=14)
        self.assertTrue(all(a < b for a, b in zip(values[:4], values[1:5])))
        self.assertTrue(all(a >= b for a, b in zip(values[5:], values[6:])))
        self.assertTrue(all(abs(v - 1e-6) < 1e-14 for v in values[99:]))

    def test_schedule_resume_replays_and_legacy_multistep_is_unchanged(self):
        cfg = read_config(ROOT / 'configs/edf20_teacher.json')
        optimizer = torch.optim.Adam([nn.Parameter(torch.ones(1))], lr=cfg['learning_rate'])
        scheduler = make_scheduler(optimizer, cfg)
        for _ in range(37):
            optimizer.step(); scheduler.step()
        optimizer_state, scheduler_state = copy.deepcopy(optimizer.state_dict()), copy.deepcopy(scheduler.state_dict())
        expected = []
        for _ in range(63):
            expected.append(optimizer.param_groups[0]['lr'])
            optimizer.step(); scheduler.step()
        other = torch.optim.Adam([nn.Parameter(torch.ones(1))], lr=cfg['learning_rate'])
        resumed = make_scheduler(other, {**cfg, 'epochs': 150})
        other.load_state_dict(optimizer_state); resumed.load_state_dict(scheduler_state)
        actual = []
        for _ in range(63):
            actual.append(other.param_groups[0]['lr'])
            other.step(); resumed.step()
        self.assertEqual(actual, expected)
        legacy = torch.optim.Adam([nn.Parameter(torch.ones(1))], lr=.001)
        legacy_schedule = make_scheduler(legacy, dict(lr_milestones=[10]))
        for _ in range(10):
            self.assertEqual(legacy.param_groups[0]['lr'], .001)
            legacy.step(); legacy_schedule.step()
        self.assertAlmostEqual(legacy.param_groups[0]['lr'], .0001)

    def test_five_teacher_configs_and_invalid_mixed_schedules(self):
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            cfg = read_config(ROOT / f'configs/{dataset}_teacher.json')
            self.assertEqual(cfg['lr_schedule']['total_epochs'], 100)
            self.assertEqual(cfg['teacher_loss']['auxiliary_weight'], .2)
            self.assertTrue(cfg['model']['auxiliary_classification'])
            self.assertNotIn('lr_milestones', cfg)
            with self.assertRaisesRegex(ValueError, '不能与阶梯调度'):
                validate_training_config({**cfg, 'lr_milestones': [10]})
            invalid = copy.deepcopy(cfg)
            invalid['teacher_loss']['auxiliary_weight'] = -1
            with self.assertRaisesRegex(ValueError, 'auxiliary_weight'):
                validate_training_config(invalid)
        student=build_model(self.model_args(student=True))
        self.assertTrue(student.auxiliary_classification)

    def test_auxiliary_weighted_ce_gradients_and_padding_for_five_tasks(self):
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            with self.subTest(dataset=dataset):
                model = build_model(self.model_args(dataset))
                signals = {key: torch.randn(2, 3, *shape) for key, shape in model.input_shapes.items()}
                for value in signals.values():
                    value[1, 2] = float('nan')
                labels = torch.tensor([[0, 1, 2], [1, 0, -100]])
                valid = labels != -100
                batch = {**signals, 'labels': labels, 'length': torch.tensor([3, 2])}
                criterion = nn.CrossEntropyLoss(weight=torch.arange(1, model.num_classes + 1).float())
                captured = {}
                hook = model.register_forward_hook(lambda module, args, output: captured.update(output))
                try:
                    metrics, _, _ = run_epoch(model, [batch], criterion, 'cpu',
                        optimizer=torch.optim.Adam(model.parameters(), lr=0.),
                        teacher_loss_config={'auxiliary_weight': .2})
                finally:
                    hook.remove()
                expected = criterion(captured['logits'][valid], labels[valid])
                for key, prediction in captured['auxiliary_logits'].items():
                    auxiliary = criterion(prediction[valid], labels[valid])
                    expected = expected + .2 * auxiliary
                    self.assertAlmostEqual(metrics[f'{key}_classification_loss'], float(auxiliary.detach()), places=6)
                    self.assertEqual(float(prediction[~valid].detach().abs().sum()), 0.)
                    for parameter in model.auxiliary_heads[key].parameters():
                        self.assertTrue(torch.isfinite(parameter.grad).all())
                    self.assertGreater(float(model.auxiliary_heads[key][-1].weight.grad.abs().sum()), 0.)
                    if key != 'heart_rate':
                        self.assertGreater(float(model.encoders[key].frontend.stem[0].weight.grad.abs().sum()), 0.)
                self.assertAlmostEqual(metrics['loss'], float(expected.detach()), places=6)
                self.assertEqual(metrics['epochs'], 5)

    def test_auxiliary_heads_skipped_during_evaluation_and_teacher_distillation(self):
        model = build_model(self.model_args()).eval()
        signals = {key: torch.randn(1, 2, *shape) for key, shape in model.input_shapes.items()}
        hooks = [head.register_forward_pre_hook(lambda module, args: self.fail('评估或蒸馏调用了教师辅助头'))
                 for head in model.auxiliary_heads.values()]
        try:
            with torch.no_grad():
                details = model(signals, return_details=True)
            self.assertNotIn('auxiliary_logits', details)
            batch = {**signals, 'labels': torch.tensor([[0, 1]]), 'length': torch.tensor([2])}
            criterion = nn.CrossEntropyLoss()
            metrics, _, _ = run_epoch(model, [batch], criterion, 'cpu', teacher_loss_config={'auxiliary_weight': .2})
            self.assertAlmostEqual(metrics['loss'], float(criterion(details['logits'][0], batch['labels'][0])), places=6)
            self.assertNotIn('weighted_auxiliary_loss', metrics)
        finally:
            for hook in hooks: hook.remove()

    def test_backbone_initialization_is_strict_and_skips_only_teacher_heads(self):
        teacher = build_model(self.model_args())
        student = build_model(self.model_args(auxiliary=False, student=True))
        initialize_student_from_teacher(student, teacher)
        for key, value in student.state_dict().items():
            torch.testing.assert_close(value, teacher.state_dict()[key], rtol=0, atol=0)
        self.assertFalse(student.auxiliary_heads)
        incomplete = dict(teacher.state_dict()); incomplete.pop('classifier.1.weight')
        with patch.object(teacher, 'state_dict', return_value=incomplete), self.assertRaisesRegex(RuntimeError, 'Missing key'):
            initialize_student_from_teacher(student, teacher)

    def test_new_teacher_exact_resume_student_training_and_independent_inference(self):
        fixture = test_distillation.DistillationTests()
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            student_cfg, teacher_run, names = fixture.setup_records(root, auxiliary=True)
            last = teacher_run / 'fold_00/last.pt'
            first = torch.load(last, weights_only=True)
            self.assertTrue(first['teacher_auxiliary_enabled'])
            self.assertEqual(first['lr_schedule']['name'], 'warmup_cosine')
            self.assertAlmostEqual(first['history'][0]['lr'], 1e-5)
            self.assertIn('eeg_classification_loss', first['history'][0]['train'])
            self.assertNotIn('eeg_classification_loss', first['history'][0]['val'])
            cfg = first['config']; cfg['epochs'] = 2
            continuous = root / 'continuous_teacher'
            train_fold(cfg, 0, 'both', continuous, max_train_batches=1, max_eval_batches=1)
            train_fold(cfg, 0, 'both', teacher_run, max_train_batches=1, max_eval_batches=1, resume=last)
            expected = torch.load(continuous / 'fold_00/last.pt', weights_only=True)
            actual = torch.load(last, weights_only=True)
            self.assertEqual([h['lr'] for h in actual['history']], [h['lr'] for h in expected['history']])
            for key in actual['model_state']:
                torch.testing.assert_close(actual['model_state'][key], expected['model_state'][key], rtol=0, atol=0)
            student_run = root / 'student'
            train_fold(student_cfg, 0, 'both', student_run, max_train_batches=1, max_eval_batches=1)
            student_last = torch.load(student_run / 'fold_00/last.pt', weights_only=True)
            self.assertTrue(student_last['teacher_snapshot']['model_args']['auxiliary_classification'])
            self.assertFalse(any(k.startswith('auxiliary_heads.') for k in student_last['model_state']))
            best = teacher_run / 'fold_00/best.pt'
            with patch('sys.argv', ['evaluate.py', '--checkpoint', str(best), '--batch-size', '2']), \
                 patch('torch.cuda.is_available', return_value=False):
                evaluate.main()
            with patch('sys.argv', ['predict.py', '--checkpoint', str(best), '--record', str(root / 'data' / names[0]),
                                   '--output', str(root / 'teacher_predictions.npz')]), \
                 patch('torch.cuda.is_available', return_value=False):
                predict.main()
            self.assertTrue((root / 'teacher_predictions.npz').is_file())


if __name__ == '__main__':
    unittest.main()
