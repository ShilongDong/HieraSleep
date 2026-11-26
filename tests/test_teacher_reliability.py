"""历史TeacherSoft检查点兼容，以及当前固定权重默认配置的回归检查。"""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from tests import test_paired_distillation as paired
from tests import test_distillation as integration
from train import new_run_directory
from training.conditions import input_metadata, method_name
from training.distillation import cafd_loss, distillation_losses, prediction_distillation_dkd, frd_loss, dpd_loss
from training.engine import run_epoch
from training.experiment import train_fold
from training.modal_distillation import modal_prototype_costs
from training.prototypes import prototype_relation_loss, ccd_loss
from training.reliability import teacher_reliability_weights
from utils.config import ROOT, read_config, validate_training_config


class TeacherReliabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def bank(self, dimension=8):
        centers = torch.randn(10, dimension)
        return dict(prototypes=centers, class_ids=torch.arange(5).repeat_interleave(2),
                    prototype_costs=modal_prototype_costs(centers.reshape(1, 5, 2, dimension), .5)[0])

    def historical_settings(self):
        settings = read_config(ROOT/'configs/edf20_student.json')['distillation']
        settings['teacher_reliability'] = dict(variant='teacher_correctness_soft_weight_v1', wrong_weight=.5)
        return settings

    def test_dkd_matches_weighted_single_epoch_losses_and_keeps_teacher_detached(self):
        torch.manual_seed(81)
        student = torch.randn(4, 5, requires_grad=True)
        teacher = torch.eye(5)[:4].requires_grad_()
        labels = torch.tensor([0, 3, 2, 1])
        weights = teacher_reliability_weights(teacher, labels, .5)
        torch.testing.assert_close(weights, torch.tensor([1., .5, 1., .5]))
        self.assertFalse(weights.requires_grad)
        total, terms = prediction_distillation_dkd(student, teacher, labels, 2., sample_weights=weights)
        rows = [prediction_distillation_dkd(student[i:i+1], teacher[i:i+1], labels[i:i+1], 2.)
                for i in range(4)]
        torch.testing.assert_close(total, (torch.stack([row[0] for row in rows]) * weights).mean())
        for key in ('tckd_loss', 'nckd_loss'):
            expected = (torch.stack([row[1][key] for row in rows]) * weights).mean()
            torch.testing.assert_close(terms[key], expected)
        total.backward()
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertIsNone(teacher.grad)

    def test_cafd_uses_same_reference_prior_and_valid_count_denominator(self):
        torch.manual_seed(82)
        student, teacher = torch.randn(3, 8, requires_grad=True), torch.randn(3, 8)
        weights = torch.tensor([1., .5, .5])
        value, terms = cafd_loss(student, teacher, .2, sample_weights=weights)
        student_scores = F.normalize(student, dim=-1) @ F.normalize(teacher, dim=-1).T / .2
        teacher_scores = F.normalize(teacher, dim=-1) @ F.normalize(teacher, dim=-1).T / .2
        log_student = F.log_softmax(student_scores + weights.log()[None, :], dim=-1)
        log_teacher = F.log_softmax(teacher_scores + weights.log()[None, :], dim=-1)
        rows = .5 * ((log_student.exp()-log_teacher.exp()) * (log_student-log_teacher)).sum(-1)
        mse = (student-teacher).square().mean(-1)
        torch.testing.assert_close(value, (weights * (mse+rows)).mean())
        torch.testing.assert_close(terms['feature_mse'], (weights*mse).mean())
        base, _ = cafd_loss(student, teacher, .2)
        uniform, _ = cafd_loss(student, teacher, .2, sample_weights=torch.full((3,), .5))
        torch.testing.assert_close(uniform, base * .5)
        single, _ = cafd_loss(student[:1], teacher[:1], .2, sample_weights=weights[1:2])
        torch.testing.assert_close(single, mse[0] * .5)

    def test_three_levels_share_weights_and_exclude_padding(self):
        torch.manual_seed(83)
        settings = self.historical_settings()
        student = {key: torch.randn(1, 4, dimension, requires_grad=True)
                   for key, dimension in (('logits', 5), ('features', 8), ('temporal_features', 8))}
        teacher = {key: torch.randn_like(value, requires_grad=True) for key, value in student.items()}
        teacher['logits'] = torch.eye(5)[:4].unsqueeze(0).requires_grad_()
        labels = torch.tensor([[0, 3, 2, -100]])
        valid = labels != -100
        bank = self.bank()
        weights = teacher_reliability_weights(teacher['logits'][valid], labels[valid], .5)
        total, terms = distillation_losses(student, teacher, valid, settings, labels, geometry_bank=bank)
        expected_dkd, _ = prediction_distillation_dkd(student['logits'][valid], teacher['logits'][valid],
                                                     labels[valid], 2., sample_weights=weights)
        expected_cafd, _ = cafd_loss(student['features'][valid], teacher['features'][valid], .2,
                                     sample_weights=weights)
        _, prototype = prototype_relation_loss(student['temporal_features'][valid],
            teacher['temporal_features'][valid], labels[valid], bank, .2,
            cost=bank['prototype_costs'], sinkhorn_epsilon=.2, return_per_epoch=True)
        expected_sk = (weights * prototype['_per_epoch_loss']).mean()
        torch.testing.assert_close(terms['temporal_proto_loss'], expected_sk)
        torch.testing.assert_close(total, expected_dkd + .1*expected_cafd + .1*expected_sk)
        total.backward()
        for key, value in student.items():
            self.assertEqual(value.grad[~valid].count_nonzero().item(), 0, key)
            self.assertTrue(torch.isfinite(value.grad).all(), key)
        for value in teacher.values():
            self.assertIsNone(value.grad)
        empty, _ = distillation_losses(student, teacher, torch.zeros_like(valid), settings, labels,
                                       geometry_bank=bank)
        self.assertEqual(float(empty.detach()), 0.)

    def test_paired_update_shares_one_weight_vector_and_logs_per_class_counts(self):
        torch.manual_seed(84)
        helper = paired.PairedDistillationTests()
        student = helper.model()
        reference = copy.deepcopy(student)
        teacher = helper.model(teacher=True).eval().requires_grad_(False)
        batch = helper.batch(student)
        settings = self.historical_settings()
        bank = self.bank()
        labels, valid = batch['labels'], batch['labels'] != -100
        criterion = nn.CrossEntropyLoss(weight=torch.arange(1., 6.))
        with torch.no_grad():
            target = teacher({key: batch[key] for key in teacher.input_shapes}, lengths=batch['length'],
                             return_details=True, return_temporal_features=True)
        views = helper.forward(reference, batch, paired_views=True, return_temporal_features=True)
        expected = []
        for view in (views, views['paired']):
            auxiliary, _ = distillation_losses(view, target, valid, settings, labels, geometry_bank=bank)
            expected.append(criterion(view['logits'][valid], labels[valid]) + auxiliary)
        expected_loss = sum(expected)/2
        expected_loss.backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 5.)
        with patch('training.engine.teacher_reliability_weights', wraps=teacher_reliability_weights) as prepare:
            metrics, _, _ = run_epoch(student, [batch], criterion, torch.device('cpu'),
                torch.optim.SGD(student.parameters(), lr=0.), teacher_model=teacher,
                distillation_config=settings, geometry_bank=bank)
        prepare.assert_called_once()
        self.assertAlmostEqual(metrics['loss'], float(expected_loss.detach()), places=5)
        self.assertEqual(metrics['reliability_count'], int(valid.sum()))
        wrong = target['logits'][valid].argmax(-1) != labels[valid]
        self.assertEqual(metrics['reliability_wrong_count'], int(wrong.sum()))
        for current, historical in (('frd_loss', 'cafd_loss'), ('ccd_loss', 'temporal_proto_loss'),
                                    ('dpd_loss', 'prediction_distillation_loss')):
            for prefix in ('', 'weighted_', 'factual_', 'paired_'):
                self.assertEqual(metrics[prefix+current], metrics[prefix+historical])
        self.assertAlmostEqual(metrics['reliability_mean_weight'], 1.-.5*float(wrong.float().mean()))
        for category in range(5):
            self.assertEqual(metrics[f'reliability_class_{category}_count'], 1)
        for name, parameter in student.named_parameters():
            torch.testing.assert_close(parameter.grad, dict(reference.named_parameters())[name].grad,
                                       rtol=1e-5, atol=1e-6)
        evaluation, _, _ = run_epoch(student, [batch], criterion, torch.device('cpu'))
        self.assertNotIn('reliability_count', evaluation)

    def test_new_identity_and_checkpoint_resume(self):
        self.assertIs(frd_loss, cafd_loss)
        self.assertIs(dpd_loss, prediction_distillation_dkd)
        self.assertIs(ccd_loss, prototype_relation_loss)
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            cfg = read_config(ROOT/f'configs/{dataset}_student.json')
            self.assertNotIn('teacher_reliability', cfg['distillation'])
            self.assertNotIn('TeacherSoft', str(new_run_directory(cfg, 'both')))
            self.assertIn('student_PairedMask_FRD_CCD_DPD', new_run_directory(cfg, 'both').parts)
            self.assertEqual(input_metadata(cfg, cfg['model'])['distillation_module_names'],
                             dict(fusion='FRD', semantic='CCD', decision='DPD'))
            old = copy.deepcopy(cfg)
            old['distillation'].pop('module_names')
            self.assertIn('TemporalProtoSK-DKD-CAFD', method_name(old['model'], old))
            self.assertNotIn('teacher_reliability_reduction', input_metadata(cfg, cfg['model']))
            cfg['distillation']['teacher_reliability'] = dict(variant='teacher_correctness_soft_weight_v1',
                                                            wrong_weight=0.)
            with self.assertRaisesRegex(ValueError, 'wrong_weight'):
                validate_training_config(cfg)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder)
            cfg, _, _ = integration.DistillationTests().setup_records(root, temporal='local_global')
            cfg['distillation'] = {**cfg['distillation'], **{
                key: value for key, value in self.historical_settings().items()
                if key in ('teacher_reliability', 'temporal_prototype_distillation', 'module_names')}}
            cfg['epochs'] = 2
            train_fold(cfg, 0, 'both', root/'continuous', max_train_batches=1, max_eval_batches=1)
            train_fold(cfg, 0, 'both', root/'resumed', epochs=1, max_train_batches=1, max_eval_batches=1)
            last = root/'resumed/fold_00/last.pt'
            train_fold(cfg, 0, 'both', root/'resumed', max_train_batches=1, max_eval_batches=1, resume=last)
            continuous = torch.load(root/'continuous/fold_00/last.pt', weights_only=True)
            resumed = torch.load(last, weights_only=True)
            self.assertEqual(continuous['history'], resumed['history'])
            self.assertEqual(resumed['teacher_reliability']['wrong_weight'], .5)
            self.assertEqual(resumed['distillation_module_names'], dict(fusion='FRD', semantic='CCD', decision='DPD'))
            self.assertIn('FRD-CCD-DPD', resumed['method'])
            for name, value in continuous['model_state'].items():
                torch.testing.assert_close(value, resumed['model_state'][name], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
