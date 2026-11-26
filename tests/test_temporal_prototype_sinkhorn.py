"""时序后原型Sinkhorn：同层参照、有效片段梯度及A/B续训。"""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from models.factory import build_model
from tests import test_distillation as integration
from tests import test_paired_distillation as paired
from train import new_run_directory
from training.conditions import input_metadata
from training.distillation import distillation_losses
from training.experiment import train_fold
from training.modal_distillation import modal_prototype_costs
from training.prototypes import prototype_relation_loss
from utils.config import ROOT, TEMPORAL_PROTOTYPE_SINKHORN, read_config, validate_training_config


class TemporalPrototypeSinkhornTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_loss_matches_pointwise_sinkhorn_and_only_students_receive_gradient(self):
        torch.manual_seed(47)
        settings = read_config(ROOT/'configs/edf20_student.json')['distillation']
        settings.pop('teacher_reliability', None)  # 独立回归历史等权SK公式。
        base = copy.deepcopy(settings)
        section = base.pop('temporal_prototype_distillation')
        student = dict(features=torch.randn(1, 4, 8, requires_grad=True),
                       temporal_features=torch.randn(1, 4, 8, requires_grad=True),
                       logits=torch.randn(1, 4, 5, requires_grad=True),
                       missing=torch.tensor([[True, False, True, True]]))
        teacher = {key: torch.randn_like(student[key], requires_grad=True)
                   for key in ('features', 'temporal_features', 'logits')}
        labels = torch.tensor([[1, 2, 3, -100]])
        valid = labels != -100
        centers = torch.randn(10, 8, requires_grad=True)
        bank = dict(prototypes=centers, class_ids=torch.arange(5).repeat_interleave(2),
                    prototype_costs=modal_prototype_costs(centers.reshape(1, 5, 2, 8), .5)[0])
        base_loss, base_terms = distillation_losses(student, teacher, valid, base, labels)
        total, terms = distillation_losses(student, teacher, valid, settings, labels, geometry_bank=bank)
        expected, _ = prototype_relation_loss(
            student['temporal_features'][valid], teacher['temporal_features'][valid],
            labels[valid], bank, section['temperature'], cost=bank['prototype_costs'],
            sinkhorn_epsilon=section['sinkhorn_epsilon'])
        torch.testing.assert_close(total, base_loss + section['weight'] * expected)
        torch.testing.assert_close(terms['temporal_proto_loss'], expected)
        for key in ('cafd_loss', 'prediction_distillation_loss'):
            torch.testing.assert_close(terms[key], base_terms[key])
        self.assertEqual(terms['temporal_proto_epochs'].item(), 3)
        total.backward()
        grad = student['temporal_features'].grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad[valid & ~student['missing']].norm().item(), 0.)
        self.assertGreater(grad[valid & student['missing']].norm().item(), 0.)
        self.assertEqual(grad[~valid].count_nonzero().item(), 0)
        for value in teacher.values():
            self.assertIsNone(value.grad)
        self.assertIsNone(centers.grad)
        matching = {**student, 'temporal_features': teacher['temporal_features'].detach().clone()}
        _, terms = distillation_losses(matching, teacher, valid, settings, labels, geometry_bank=bank)
        self.assertLess(float(terms['temporal_proto_loss']), 1e-6)
        _, empty = distillation_losses(student, teacher, torch.zeros_like(valid), settings,
                                       labels, geometry_bank=bank)
        self.assertEqual(float(empty['temporal_proto_loss'].detach()), 0.)

    def test_checkpoint_resume_reuses_same_layer_bank_and_inference_needs_no_bank(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder)
            cfg, teacher_run, _ = integration.DistillationTests().setup_records(root, temporal='local_global')
            cfg['distillation']['temporal_prototype_distillation'] = read_config(
                ROOT/'configs/edf20_student.json')['distillation']['temporal_prototype_distillation']
            cfg['epochs'] = 2
            train_fold(cfg, 0, 'both', root/'continuous', max_train_batches=1, max_eval_batches=1)
            with patch('training.temporal_geometry.build_temporal_geometry_bank', side_effect=AssertionError('cache')):
                train_fold(cfg, 0, 'both', root/'resume', epochs=1, max_train_batches=1, max_eval_batches=1)
            teacher_run.rename(root/'teacher_offline')
            last = root/'resume/fold_00/last.pt'
            with patch('training.temporal_geometry.build_temporal_geometry_bank', side_effect=AssertionError('snapshot')):
                train_fold(cfg, 0, 'both', root/'resume', resume=last, max_train_batches=1, max_eval_batches=1)
            a = torch.load(root/'continuous/fold_00/last.pt', weights_only=True)
            b = torch.load(last, weights_only=True)
            self.assertEqual(a['history'], b['history'])
            for key, value in a['model_state'].items():
                torch.testing.assert_close(value, b['model_state'][key], rtol=0, atol=0)
            self.assertEqual(b['temporal_prototype_stage'], 'after_temporal_before_classifier')
            self.assertEqual(b['temporal_prototype_scope'], 'all_valid_epochs')
            self.assertEqual(b['geometry_bank']['identity']['train_files'], b['split']['train'])
            self.assertEqual(b['geometry_bank']['identity']['feature_stage'], 'after_temporal_before_classifier')
            self.assertEqual(tuple(b['geometry_bank']['prototypes'].shape), (10, cfg['model']['feature_dim']))
            for epoch in b['history']:
                metrics = epoch['train']
                self.assertEqual(metrics['loss_aggregation'], 'temporal_prototype_valid_counts_v1')
                self.assertEqual(metrics['temporal_proto_epochs'], metrics['distillation_epochs'])
                self.assertAlmostEqual(metrics['weighted_temporal_proto_loss'], .1 * metrics['temporal_proto_loss'])
                expected = (metrics['classification_loss'] + metrics['weighted_prediction_distillation_loss']
                            + metrics['weighted_cafd_loss'] + metrics['weighted_temporal_proto_loss'])
                self.assertAlmostEqual(metrics['loss'], expected)
                self.assertNotIn('temporal_proto_loss', epoch['val'])
            best = torch.load(last.with_name('best.pt'), weights_only=True)
            self.assertNotIn('geometry_bank', best)
            model = build_model(best['model_args']).eval()
            model.load_state_dict(best['model_state'], strict=True)
            helper = paired.PairedDistillationTests()
            with torch.inference_mode():
                self.assertTrue(torch.isfinite(helper.forward(model, helper.batch(model))).all())

    def test_defaults_and_metadata_identify_post_temporal_sinkhorn(self):
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            cfg = read_config(ROOT/f'configs/{dataset}_student.json')
            settings = cfg['distillation']
            self.assertNotIn('modal_prototype_distillation', settings)
            self.assertEqual(settings['temporal_prototype_distillation']['variant'], TEMPORAL_PROTOTYPE_SINKHORN)
            self.assertEqual(settings['temporal_prototype_distillation']['weight'], .1)
            self.assertEqual(settings['prediction_variant'], 'dkd_v1')
            metadata = input_metadata(cfg, cfg['model'])
            self.assertEqual(metadata['distillation_feature_stage'], 'after_fusion_before_temporal')
            self.assertEqual(metadata['temporal_prototype_stage'], 'after_temporal_before_classifier')
            self.assertIn('student_PairedMask_FRD_CCD_DPD', new_run_directory(cfg, 'both').parts)
            self.assertNotIn('teacher_reliability', settings)
            invalid = copy.deepcopy(cfg)
            invalid['distillation']['temporal_prototype_distillation']['sinkhorn_epsilon'] = 0.
            with self.assertRaisesRegex(ValueError, 'sinkhorn_epsilon'):
                validate_training_config(invalid)


if __name__ == '__main__':
    unittest.main()
