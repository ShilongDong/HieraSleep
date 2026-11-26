"""逐模态固定原型的掩码、梯度与续训检查。"""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from models.factory import build_model
from tests import test_distillation as integration
from tests import test_paired_distillation as paired_tests
from train import new_run_directory
from training.experiment import train_fold
from training.geometry_transport import sinkhorn_divergence
from training.modal_distillation import (MODAL_PROTOTYPE_VARIANT, accumulate_modal_prototype_metrics,
                                         modal_prototype_costs, modal_prototype_distillation,
                                         modal_prototype_epoch_metrics)
from utils.config import ROOT, read_config


class ModalPrototypeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_sinkhorn_uses_normalized_class_cost_and_only_observed_features(self):
        torch.manual_seed(37)
        centers = torch.randn(3, 5, 2, 8, requires_grad=True)
        cost = modal_prototype_costs(centers, .5)
        class_ids = torch.arange(5).repeat_interleave(2)
        cross = class_ids[:, None] != class_ids[None, :]
        diagonal = torch.eye(10, dtype=torch.bool)
        geometric = cost - .5 * cross
        torch.testing.assert_close(cost.diagonal(dim1=-1, dim2=-2), torch.zeros(3, 10))
        torch.testing.assert_close(cost, cost.transpose(-1, -2))
        torch.testing.assert_close(geometric[:, ~diagonal].mean(-1), torch.ones(3))
        self.assertFalse(cost.requires_grad)
        student = torch.randn(1, 4, 3, 8, requires_grad=True)
        teacher = torch.randn_like(student, requires_grad=True)
        valid = torch.tensor([[True, True, True, False]])
        available = torch.tensor([[[1, 0, 0], [1, 1, 0], [0, 1, 0], [1, 1, 1]]], dtype=torch.bool)
        observed = valid[..., None] & available
        labels = torch.tensor([[0, 1, 2, -100]])
        bank = {'prototypes': centers, 'prototype_costs': cost}
        loss, terms = modal_prototype_distillation(
            student, teacher, available, valid, labels, bank, .2, sinkhorn_epsilon=.2)
        expected = []
        for column in range(2):
            selected = observed[..., column]
            anchors = F.normalize(centers[column].detach().flatten(0, 1), dim=-1)
            p = (F.normalize(teacher[..., column, :][selected].detach(), dim=-1) @ anchors.T / .2).softmax(-1)
            q = (F.normalize(student[..., column, :][selected], dim=-1) @ anchors.T / .2).softmax(-1)
            value, _ = sinkhorn_divergence(p, q, cost[column].expand(len(q), -1, -1))
            expected.append(value.mean())
        torch.testing.assert_close(loss, torch.stack(expected).mean())
        self.assertEqual(terms['modal_proto_m2_count'].item(), 0)
        loss.backward()
        torch.testing.assert_close(student.grad[~observed], torch.zeros_like(student.grad[~observed]))
        self.assertGreater(float(student.grad[observed].norm()), 0.)
        self.assertIsNone(teacher.grad)
        self.assertIsNone(centers.grad)

    def test_kl_uses_only_observed_queries_and_same_modality_bank(self):
        torch.manual_seed(21)
        student = torch.randn(1, 4, 2, 8, requires_grad=True)
        teacher = torch.randn_like(student, requires_grad=True)
        centers = torch.randn(2, 3, 2, 8, requires_grad=True)
        available = torch.tensor([[[1, 0], [0, 1], [1, 1], [1, 1]]], dtype=torch.bool)
        valid = torch.tensor([[1, 1, 1, 0]], dtype=torch.bool)
        labels = torch.tensor([[1, 2, 0, -100]])
        loss, terms = modal_prototype_distillation(
            student, teacher, available, valid, labels, {'prototypes': centers}, .2)
        expected = []
        for column in range(2):
            select = valid & available[..., column]
            anchors = F.normalize(centers[column].detach().flatten(0, 1), dim=-1)
            scores_s = F.normalize(student[..., column, :][select], dim=-1) @ anchors.T / .2
            scores_t = F.normalize(teacher[..., column, :][select].detach(), dim=-1) @ anchors.T / .2
            expected.append(F.kl_div(scores_s.log_softmax(-1), scores_t.softmax(-1), reduction='batchmean'))
            self.assertEqual(int(terms[f'modal_proto_m{column}_count']), 2)
        torch.testing.assert_close(loss, torch.stack(expected).mean())
        loss.backward()
        self.assertTrue(torch.equal(student.grad[~(valid[..., None] & available)],
                                    torch.zeros_like(student.grad[~(valid[..., None] & available)])))
        self.assertIsNone(teacher.grad)
        self.assertIsNone(centers.grad)

    def test_class_weighted_kl_and_epoch_reduction_match_weighted_samples(self):
        rng = torch.Generator().manual_seed(32)
        student = torch.randn(2, 3, 2, 8, generator=rng, requires_grad=True)
        teacher = torch.randn(student.shape, generator=rng, requires_grad=True)
        centers = torch.randn(2, 3, 2, 8, generator=rng, requires_grad=True)
        available = torch.tensor([[[1, 0], [1, 0], [1, 1]], [[1, 0], [0, 1], [0, 1]]], dtype=torch.bool)
        valid = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)
        labels = torch.tensor([[0, 0, -100], [1, 1, 2]])
        weights = torch.tensor([1., 4., 2.], requires_grad=True)
        bank = {'prototypes': centers}
        loss, terms = modal_prototype_distillation(student, teacher, available, valid, labels, bank, .2, weights)
        expected = []
        for column in range(2):
            selected = valid & available[..., column]
            anchors = F.normalize(centers[column].detach().flatten(0, 1), dim=-1)
            log_s = (F.normalize(student[..., column, :][selected], dim=-1) @ anchors.T / .2).log_softmax(-1)
            prob_t = (F.normalize(teacher[..., column, :][selected].detach(), dim=-1) @ anchors.T / .2).softmax(-1)
            per_query = F.kl_div(log_s, prob_t, reduction='none').sum(-1)
            query_weights = weights.detach()[labels[selected]]
            expected.append((per_query * query_weights).sum() / query_weights.sum())
            torch.testing.assert_close(terms[f'modal_proto_m{column}_weight_sum'], query_weights.sum())
        torch.testing.assert_close(loss, torch.stack(expected).mean())
        state = {}
        for i in range(2):
            _, batch_terms = modal_prototype_distillation(student[i:i+1], teacher[i:i+1], available[i:i+1],
                                                        valid[i:i+1], labels[i:i+1], bank, .2, weights)
            accumulate_modal_prototype_metrics(state, batch_terms, 2)
        metrics = modal_prototype_epoch_metrics([state], .1)
        self.assertAlmostEqual(metrics['modal_proto_loss'], loss.item(), places=6)
        self.assertAlmostEqual(metrics['weighted_modal_proto_loss'], .1 * loss.item(), places=6)
        loss.backward()
        self.assertIsNone(weights.grad)
        self.assertIsNone(teacher.grad)
        self.assertIsNone(centers.grad)
        self.assertEqual(student.grad[~(valid[..., None] & available)].count_nonzero().item(), 0)

    def test_training_cache_resume_and_teacher_free_inference(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            cfg, teacher_run, _ = integration.DistillationTests().setup_records(root, temporal='local_global')
            defaults = read_config(ROOT/'configs/edf20_student.json')
            defaults['distillation'].pop('temporal_prototype_distillation', None)
            section = dict(variant=MODAL_PROTOTYPE_VARIANT, weight=.1, temperature=.2,
                           prototypes_per_class=2, class_weighted=False)
            defaults['distillation']['modal_prototype_distillation'] = section
            self.assertIn('-ModalProto-', new_run_directory(defaults, 'both').name)
            cfg['distillation']['modal_prototype_distillation'] = section.copy()
            section['weight'] = .05
            self.assertIn('-ModalProtoW0p05-', new_run_directory(defaults, 'both').name)
            section.update(weight=.1, class_weighted=True)
            self.assertIn('-CWModalProto-', new_run_directory(defaults, 'both').name)
            del section['class_weighted']
            self.assertIn('-ModalProto-', new_run_directory(defaults, 'both').name)
            cfg['epochs'] = 2
            train_fold(cfg, 0, 'both', root/'continuous', max_train_batches=1, max_eval_batches=1)
            with patch('training.modal_prototypes.build_geometry_bank', side_effect=AssertionError('use cached bank')):
                train_fold(cfg, 0, 'both', root/'resumed', epochs=1, max_train_batches=1, max_eval_batches=1)
            teacher_run.rename(root/'teacher_offline')
            last = root/'resumed/fold_00/last.pt'
            with patch('training.modal_prototypes.build_geometry_bank', side_effect=AssertionError('use checkpoint bank')):
                train_fold(cfg, 0, 'both', root/'resumed', resume=last, max_train_batches=1, max_eval_batches=1)
            a = torch.load(root/'continuous/fold_00/last.pt', weights_only=True)
            b = torch.load(last, weights_only=True)
            self.assertEqual(a['history'], b['history'])
            self.assertEqual(b['geometry_bank']['prototypes'].shape[:3], (2, 5, 2))
            self.assertEqual(b['geometry_bank']['identity']['train_files'], b['split']['train'])
            self.assertEqual(b['modal_prototype_reduction'], 'per_view_per_modality_query_mean')
            train_metrics = b['history'][0]['train']
            self.assertEqual(train_metrics['loss_aggregation'], 'modal_prototype_per_view_per_modality_valid_counts_v1')
            self.assertAlmostEqual(train_metrics['weighted_modal_proto_loss'], .1 * train_metrics['modal_proto_loss'])
            self.assertGreater(b['history'][0]['train']['factual_modal_proto_m0_count'], 0)
            self.assertNotIn('modal_proto_loss', b['history'][0]['val'])
            for name, value in a['model_state'].items():
                torch.testing.assert_close(value, b['model_state'][name], rtol=0, atol=0)
            best = torch.load(last.with_name('best.pt'), weights_only=True)
            self.assertNotIn('geometry_bank', best)
            model = build_model(best['model_args']).eval()
            model.load_state_dict(best['model_state'], strict=True)
            helper = paired_tests.PairedDistillationTests()
            with torch.inference_mode():
                self.assertTrue(torch.isfinite(helper.forward(model, helper.batch(model))).all())


if __name__ == '__main__':
    unittest.main()
