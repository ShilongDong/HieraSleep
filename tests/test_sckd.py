"""验证SCKD开关比较的梯度、最终更新及日志口径。"""
import copy
import unittest
from unittest.mock import patch

import torch
from torch import nn

from tests import test_paired_distillation as paired
from training.distillation import distillation_losses
from training.engine import run_epoch
from training.modal_distillation import modal_prototype_costs
from training.sckd import local_global_gradient_cosine
from utils.config import ROOT, SCKD_DKD_GATE, read_config


class SCKDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_gradient_cosine_preserves_grad_and_handles_zero(self):
        p = nn.Parameter(torch.tensor([1., 2.]))
        ce = p[0] + p[1]
        self.assertAlmostEqual(local_global_gradient_cosine(ce, ce * 2., (p,)), 1., places=6)
        self.assertAlmostEqual(local_global_gradient_cosine(ce, -ce, (p,)), -1., places=6)
        self.assertEqual(local_global_gradient_cosine(ce, p.sum() * 0., (p,)), 0.)
        self.assertIsNone(p.grad)
        ce.backward()
        torch.testing.assert_close(p.grad, torch.ones_like(p))

    def test_gate_controls_only_paired_dkd_and_logs_effective_loss(self):
        torch.manual_seed(173)
        helper = paired.PairedDistillationTests()
        initial = helper.model()
        teacher = helper.model(teacher=True).eval().requires_grad_(False)
        batch = helper.batch(initial)
        settings = read_config(ROOT/'configs/edf20_student.json')['distillation']
        settings.pop('teacher_reliability', None)
        settings['prediction_gate'] = SCKD_DKD_GATE
        centers = torch.randn(10, 8)
        bank = dict(prototypes=centers, class_ids=torch.arange(5).repeat_interleave(2),
                    prototype_costs=modal_prototype_costs(centers.reshape(1, 5, 2, 8), .5)[0])
        criterion = nn.CrossEntropyLoss(weight=torch.arange(1., 6.))
        labels = batch['labels']
        valid = labels != -100
        with torch.no_grad():
            target = teacher({k: batch[k] for k in teacher.input_shapes}, lengths=batch['length'],
                             return_details=True, return_temporal_features=True)
        teacher_errors = int((target['logits'][valid].argmax(-1) != labels[valid]).sum())
        for cosine, state in ((.4, 'open'), (-.4, 'closed')):
            with self.subTest(state=state):
                student, reference = copy.deepcopy(initial), copy.deepcopy(initial)
                views = helper.forward(reference, batch, paired_views=True, return_temporal_features=True)
                ce_terms, dkd_terms, feature_terms = [], [], []
                for view in (views, views['paired']):
                    ce_terms.append(criterion(view['logits'][valid], labels[valid]))
                    _, terms = distillation_losses(view, target, valid, settings, labels=labels, geometry_bank=bank)
                    dkd_terms.append(terms['prediction_distillation_loss'])
                    feature_terms.append(.1 * terms['cafd_loss'] + .1 * terms['temporal_proto_loss'])
                ce, dkd, feature = [sum(terms) / 2 for terms in (ce_terms, dkd_terms, feature_terms)]
                expected = ce + feature + (dkd if state == 'open' else 0.)
                expected.backward()
                torch.nn.utils.clip_grad_norm_(reference.parameters(), 5.)
                with patch('training.engine.local_global_gradient_cosine', return_value=cosine) as probe:
                    metrics, _, _ = run_epoch(student, [batch], criterion, torch.device('cpu'),
                        torch.optim.SGD(student.parameters(), lr=0.), teacher_model=teacher,
                        distillation_config=settings, geometry_bank=bank)
                probe.assert_called_once()
                actual_ce, actual_dkd, measured_parameters = probe.call_args.args
                torch.testing.assert_close(actual_ce, ce)
                torch.testing.assert_close(actual_dkd, dkd)
                self.assertEqual(tuple(map(id, measured_parameters)), tuple(map(id, student.temporal.parameters())))
                self.assertAlmostEqual(metrics['loss'], float(expected.detach()), places=5)
                self.assertAlmostEqual(metrics['prediction_distillation_loss'], float(dkd.detach()), places=6)
                effective_dkd = float(dkd.detach()) if state == 'open' else 0.
                self.assertAlmostEqual(metrics['weighted_prediction_distillation_loss'], effective_dkd, places=6)
                self.assertEqual(metrics[f'sckd_dkd_{state}_batches'], 1)
                self.assertEqual(metrics[f'sckd_dkd_{state}_valid_epochs'], int(valid.sum()))
                self.assertEqual(metrics[f'sckd_dkd_{state}_teacher_errors'], teacher_errors)
                for name, parameter in student.named_parameters():
                    torch.testing.assert_close(parameter.grad, dict(reference.named_parameters())[name].grad,
                                               rtol=1e-5, atol=1e-6)
                self.assertTrue(all(p.grad is None for p in teacher.parameters()))
                with patch('training.engine.local_global_gradient_cosine', side_effect=AssertionError('推理不启用开关')):
                    evaluation, _, _ = run_epoch(student, [batch], criterion, torch.device('cpu'),
                                                 distillation_config=settings)
                self.assertNotIn('sckd_dkd_mean_cosine', evaluation)
