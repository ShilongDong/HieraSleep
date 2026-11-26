"""DKD概率定义、数值稳定性、配对训练与旧KL兼容。"""
import copy
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import train
from tests.legacy_config import read_legacy_student_config
from tests import test_paired_distillation as paired_tests
from training.conditions import input_metadata
from training.distillation import distillation_losses, prediction_distillation_dkd
from training.engine import run_epoch
from utils.config import BASELINE_ARCHITECTURE, ROOT, read_config, validate_training_config


class DKDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def settings(self):
        return {**paired_tests.PairedDistillationTests().settings(), 'prediction_variant': 'dkd_v1',
                'dkd_alpha': 1., 'dkd_beta': 1.}

    def reference(self, student, teacher, labels, temperature):
        """在概率空间直接按定义计算，使用double作为普通输入的参考。"""
        student = (student.double() / temperature).softmax(-1)
        teacher = (teacher.detach().double() / temperature).softmax(-1)
        mask = F.one_hot(labels, student.shape[-1]).bool()
        s_target, t_target = student[mask], teacher[mask]
        s_binary = torch.stack((s_target, 1 - s_target), -1)
        t_binary = torch.stack((t_target, 1 - t_target), -1)
        tckd = (t_binary * (t_binary.log() - s_binary.log())).sum(-1).mean() * temperature ** 2
        s_other, t_other = student[~mask].reshape(len(labels), -1), teacher[~mask].reshape(len(labels), -1)
        s_other = s_other / s_other.sum(-1, keepdim=True)
        t_other = t_other / t_other.sum(-1, keepdim=True)
        nckd = (t_other * (t_other.log() - s_other.log())).sum(-1).mean() * temperature ** 2
        return tckd, nckd

    def test_dkd_matches_probability_definition_and_uses_true_labels(self):
        torch.manual_seed(41)
        student = torch.randn(8, 5, requires_grad=True)
        teacher = torch.randn(8, 5, requires_grad=True)
        labels = (teacher.detach().argmax(-1) + 1) % 5
        expected_t, expected_n = self.reference(student.detach(), teacher, labels, 2.)
        loss, terms = prediction_distillation_dkd(student, teacher, labels, 2., alpha=.7, beta=1.3)
        torch.testing.assert_close(terms['tckd_loss'].double(), expected_t, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(terms['nckd_loss'].double(), expected_n, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(loss.double(), .7 * expected_t + 1.3 * expected_n, rtol=1e-5, atol=1e-7)
        loss.backward()
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertGreater(float(student.grad.abs().sum()), 0.)
        self.assertIsNone(teacher.grad)

    def test_extreme_and_identical_logits_are_finite_and_batch_repetition_is_invariant(self):
        labels = torch.tensor([0, 3, 4])
        teacher = torch.tensor([[10000., -10000., 0., 100., -100.],
                                [-1000., 4000., 1000., -3000., 0.],
                                [0., 1., -9999., 9999., -1.]], requires_grad=True)
        student = (-teacher.detach()).requires_grad_()
        loss, _ = prediction_distillation_dkd(student, teacher, labels, 2.)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertIsNone(teacher.grad)
        same = teacher.detach().clone().requires_grad_()
        zero, _ = prediction_distillation_dkd(same, teacher, labels, 2.)
        self.assertLess(abs(float(zero.detach())), 1e-6)
        zero.backward()
        self.assertTrue(torch.isfinite(same.grad).all())
        repeated, _ = prediction_distillation_dkd(student.detach().repeat(3, 1), teacher.repeat(3, 1), labels.repeat(3), 2.)
        torch.testing.assert_close(repeated, loss)

    def test_dkd_masks_padding_and_preserves_cafd_and_legacy_kl(self):
        valid = torch.tensor([[True, True], [True, False]])
        labels = torch.tensor([[0, 2], [4, -100]])
        student = dict(logits=torch.randn(2, 2, 5, requires_grad=True),
                       features=torch.randn(2, 2, 8, requires_grad=True))
        teacher = {key: torch.randn_like(value, requires_grad=True) for key, value in student.items()}
        settings = self.settings()
        expected, expected_terms = distillation_losses(student, teacher, valid, settings, labels=labels)
        legacy = {key: value for key, value in settings.items() if key not in ('prediction_variant', 'dkd_alpha', 'dkd_beta')}
        _, old_terms = distillation_losses(student, teacher, valid, legacy)
        for key in ('cafd_loss', 'feature_mse', 'relation_kl'):
            torch.testing.assert_close(expected_terms[key], old_terms[key], rtol=0, atol=0)
        changed_s, changed_t = {}, {}
        for key in student:
            changed_s[key], changed_t[key] = student[key].detach().clone(), teacher[key].detach().clone()
            changed_s[key][~valid] = float('nan')
            changed_t[key][~valid] = float('nan')
        actual, terms = distillation_losses(changed_s, changed_t, valid, settings, labels=labels)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(terms['prediction_distillation_loss'], terms['tckd_loss'] + terms['nckd_loss'])
        expected.backward()
        self.assertTrue(all(value.grad is None for value in teacher.values()))
        self.assertTrue(all(value.grad[~valid].abs().sum() == 0 for value in student.values()))
        empty, empty_terms = distillation_losses(changed_s, changed_t, torch.zeros_like(valid), settings, labels=labels)
        self.assertEqual(float(empty), 0.)
        self.assertTrue(all(float(value) == 0. for value in empty_terms.values()))
        with self.assertRaisesRegex(ValueError, '真实类别标签'):
            distillation_losses(student, teacher, valid, settings)

    def test_both_student_views_receive_true_labels_and_joint_dkd_gradients(self):
        case = paired_tests.PairedDistillationTests()
        torch.manual_seed(91)
        student, teacher = case.model(), case.model(teacher=True).eval().requires_grad_(False)
        reference_student = copy.deepcopy(student)
        batch, settings = case.batch(student), self.settings()
        valid = batch['labels'] != -100
        criterion = nn.CrossEntropyLoss(weight=torch.tensor([1., 2., 3., 4., 5.]))
        expected = case.forward(reference_student, batch, paired_views=True)
        with torch.no_grad():
            target = teacher({key: batch[key] for key in teacher.input_shapes}, lengths=batch['length'], return_details=True)
        losses = []
        for view in (expected, expected['paired']):
            auxiliary, _ = distillation_losses(view, target, valid, settings, labels=batch['labels'])
            losses.append(criterion(view['logits'][valid], batch['labels'][valid]) + auxiliary)
        expected_loss = sum(losses) / 2
        expected_loss.backward()
        torch.nn.utils.clip_grad_norm_(reference_student.parameters(), 5.)
        with patch('training.distillation.dpd_loss', wraps=prediction_distillation_dkd) as dkd:
            metrics, _, _ = run_epoch(student, [batch], criterion, torch.device('cpu'),
                                     torch.optim.SGD(student.parameters(), lr=0.), teacher_model=teacher,
                                     distillation_config=settings)
        self.assertEqual(dkd.call_count, 2)
        for call in dkd.call_args_list:
            torch.testing.assert_close(call.args[2], batch['labels'][valid])
        self.assertAlmostEqual(metrics['loss'], float(expected_loss.detach()), places=6)
        self.assertAlmostEqual(metrics['prediction_distillation_loss'], metrics['tckd_loss'] + metrics['nckd_loss'], places=6)
        for prefix in ('factual', 'paired'):
            self.assertAlmostEqual(metrics[f'{prefix}_prediction_distillation_loss'],
                                   metrics[f'{prefix}_tckd_loss'] + metrics[f'{prefix}_nckd_loss'], places=6)
        for key, parameter in student.named_parameters():
            torch.testing.assert_close(parameter.grad, dict(reference_student.named_parameters())[key].grad,
                                       rtol=1e-5, atol=1e-6)
        self.assertTrue(all(parameter.grad is None for parameter in teacher.parameters()))

    def test_configs_metadata_and_paths_distinguish_dkd_from_legacy_kl(self):
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            cfg = read_legacy_student_config(ROOT / f'configs/{dataset}_student.json')
            settings = cfg['distillation']
            settings.pop('modal_distillation', None)  # 显式测试历史两级DKD/预测KL协议。
            # 默认学生使用标准DKD，不需要额外覆盖配置。
            self.assertEqual(settings['prediction_variant'], 'dkd_v1')
            self.assertEqual(settings['feature_weight'], .1)
            self.assertEqual((settings['dkd_alpha'], settings['dkd_beta']), (1., 1.))
            self.assertEqual(input_metadata(cfg, cfg['model'])['prediction_distillation'], 'dkd_v1')
            dkd_run = train.new_run_directory(cfg, 'both', 'fixed')
            self.assertIn('student_PairedMask_DKD_CAFD', dkd_run.parts)
            for key in ('prediction_variant', 'dkd_alpha', 'dkd_beta'):
                del settings[key]
            validate_training_config(cfg)
            kl_run = train.new_run_directory(cfg, 'both', 'fixed')
            self.assertIn('student_PairedMask_CAFD', kl_run.parts)
            self.assertEqual(input_metadata(cfg, cfg['model'])['prediction_distillation'], 'temperature_kl')
            self.assertNotEqual(dkd_run, kl_run)
            settings.update(prediction_variant='dkd_v1', dkd_alpha=1., dkd_beta=-1.)
            with self.assertRaisesRegex(ValueError, 'dkd_beta'):
                validate_training_config(cfg)

    def test_ablation_config_preserves_student_protocol_and_names_selected_modules(self):
        cfg = read_config(ROOT / 'configs/edf20_student.json')
        for modules in (('frd',), ('ccd',), ('dpd',), ('frd', 'ccd'),
                        ('frd', 'dpd'), ('ccd', 'dpd'), ('frd', 'ccd', 'dpd')):
            with self.subTest(modules=modules):
                ablation = copy.deepcopy(cfg)
                train.select_distillation_modules(ablation, modules)
                validate_training_config(ablation)
                settings = ablation['distillation']
                self.assertEqual(settings['feature_weight'], .1 if 'frd' in modules else 0.)
                self.assertEqual(settings['temporal_prototype_distillation']['weight'], .1 if 'ccd' in modules else 0.)
                self.assertEqual(settings['prediction_weight'], 1. if 'dpd' in modules else 0.)
                self.assertEqual(settings['training_views'], cfg['distillation']['training_views'])
                self.assertTrue(settings['initialize_from_teacher'])
                group = '_'.join(modules).upper()
                self.assertIn(f'student_PairedMask_{group}', train.new_run_directory(ablation, 'both').parts)

    def test_ce_only_uses_independent_baseline_config(self):
        cfg = read_config(ROOT / 'configs/edf20_student.json')
        train.select_distillation_modules(cfg, ('none',))
        validate_training_config(cfg)
        self.assertEqual(cfg['model']['architecture'], BASELINE_ARCHITECTURE)
        self.assertNotIn('distillation', cfg)
        self.assertFalse(cfg['model']['auxiliary_classification'])
        self.assertEqual(cfg['missing']['rate'], .5)
        self.assertEqual(cfg['lr_milestones'], [60, 80])
        metadata = input_metadata(cfg, cfg['model'])
        self.assertEqual(metadata['initialization'], 'random')
        self.assertEqual(metadata['training_views'], 'single_mask_v1')
        self.assertIn('baseline', train.new_run_directory(cfg, 'both').parts)

    def test_disabled_frd_and_dpd_do_not_read_teacher_targets(self):
        settings = self.settings()
        settings.update(feature_weight=0., prediction_weight=0.)
        student = dict(logits=torch.randn(1, 2, 5, requires_grad=True))
        labels = torch.tensor([[0, 1]])
        loss, terms = distillation_losses(student, {}, labels != -100, settings, labels=labels)
        self.assertEqual(float(loss.detach()), 0.)
        self.assertEqual(float(terms['cafd_loss'].detach()), 0.)
        self.assertEqual(float(terms['prediction_distillation_loss'].detach()), 0.)
        loss.backward()
        torch.testing.assert_close(student['logits'].grad, torch.zeros_like(student['logits']))


if __name__ == '__main__':
    unittest.main()
