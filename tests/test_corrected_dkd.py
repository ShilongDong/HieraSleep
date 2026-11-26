"""概率纠错、共享A/B目标、分组统计、原特征监督及精确续训。"""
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

from models.factory import build_model
from tests import test_distillation as integration
from tests import test_paired_distillation as paired
from training.corrected_dkd import (prepare_corrected_target, accumulate_correction_metrics,
                                    correction_epoch_metrics)
from training.distillation import distillation_losses, prediction_distillation_dkd, cafd_loss
from training.engine import run_epoch
from training.experiment import train_fold
from utils.config import ROOT, CORRECTED_DKD_VARIANT, read_config


class CorrectedDKDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def settings(self):
        return dict(paired.PairedDistillationTests().settings(), prediction_variant=CORRECTED_DKD_VARIANT,
                    dkd_alpha=1., dkd_beta=1.)

    def test_probability_mass_correct_rows_and_remaining_errors(self):
        p = torch.tensor([[.05, .10, .20, .60, .05],
                          [.10, .39, .01, .40, .10],
                          [.05, .10, .60, .20, .05]], dtype=torch.float32)
        logits = (2*p.log()).requires_grad_()
        labels = torch.tensor([2, 2, 2])
        target = prepare_corrected_target(logits, labels, 2.)
        q = (target['logits']/2).softmax(-1)
        expected = p.clone()
        for row in (0, 1):
            a, b = p[row, 2], p[row, 3]
            expected[row, 2] = (a+b)*(a+1)/(1+a+b)
            expected[row, 3] = (a+b)*b/(1+a+b)
        torch.testing.assert_close(q, expected)
        torch.testing.assert_close(q.sum(-1), torch.ones(3))
        torch.testing.assert_close(q[:2, (0, 1, 4)], p[:2, (0, 1, 4)])
        torch.testing.assert_close(target['logits'][2], logits.detach()[2], rtol=0, atol=0)
        self.assertEqual(int(target['metrics']['correction_wrong_count']), 2)
        self.assertEqual(int(target['metrics']['correction_still_wrong_count']), 1)
        self.assertGreater(float(target['metrics']['correction_wrong_gt_prob_gain']), 0.)
        self.assertFalse(target['logits'].requires_grad)
        shifted = prepare_corrected_target(logits.detach()+100, labels, 2.)
        torch.testing.assert_close((shifted['logits']/2).softmax(-1), q, rtol=1e-5, atol=1e-6)

    def test_correct_teacher_preserves_old_dkd_loss_and_gradients(self):
        torch.manual_seed(43)
        for classes in (3, 5):
            student = dict(logits=torch.randn(2, 3, classes, requires_grad=True),
                           features=torch.randn(2, 3, 8, requires_grad=True))
            teacher = {key: torch.randn_like(value, requires_grad=True) for key, value in student.items()}
            labels = teacher['logits'].detach().argmax(-1)
            valid = torch.ones_like(labels, dtype=torch.bool)
            settings = self.settings()
            loss, terms = distillation_losses(student, teacher, valid, settings, labels)
            old, _ = distillation_losses(student, teacher, valid, dict(settings, prediction_variant='dkd_v1'), labels)
            torch.testing.assert_close(loss, old, rtol=0, atol=0)
            new_grad = torch.autograd.grad(loss, student['logits'], retain_graph=True)[0]
            old_grad = torch.autograd.grad(old, student['logits'], retain_graph=True)[0]
            torch.testing.assert_close(new_grad, old_grad, rtol=0, atol=0)
            self.assertEqual(int(terms['correction_wrong_count']), 0)
            self.assertTrue(all(value.ndim == 0 for value in terms.values()))
            loss.backward()
            self.assertTrue(all(value.grad is None for value in teacher.values()))

    def test_both_decoupled_terms_use_corrected_target_and_padding_is_excluded(self):
        torch.manual_seed(18)
        s = dict(logits=torch.randn(2, 3, 5, requires_grad=True),
                 features=torch.randn(2, 3, 8, requires_grad=True))
        t = {key: torch.randn_like(value, requires_grad=True) for key, value in s.items()}
        labels = (t['logits'].detach().argmax(-1)+1)%5
        labels[1, 2] = -100
        valid = labels != -100
        target = prepare_corrected_target(t['logits'][valid], labels[valid], 2.)
        total, terms = distillation_losses(s, t, valid, self.settings(), labels)
        expected, expected_terms = prediction_distillation_dkd(s['logits'][valid], target['logits'], labels[valid], 2.)
        raw, raw_terms = prediction_distillation_dkd(s['logits'][valid], t['logits'][valid], labels[valid], 2.)
        feature, _ = cafd_loss(s['features'][valid], t['features'][valid], .2)
        torch.testing.assert_close(total, expected+.1*feature)
        for key in ('tckd_loss', 'nckd_loss'):
            torch.testing.assert_close(terms[key], expected_terms[key])
            self.assertGreater(float((terms[key]-raw_terms[key]).abs().detach()), 1e-6)
        self.assertGreater(float((expected-raw).abs().detach()), 1e-6)
        self.assertEqual(int(terms['correction_wrong_count']), 5)
        changed_s, changed_t = {}, {}
        for key in s:
            changed_s[key], changed_t[key] = s[key].detach().clone(), t[key].detach().clone()
            changed_s[key][~valid] = float('nan')
            changed_t[key][~valid] = float('nan')
        altered, _ = distillation_losses(changed_s, changed_t, valid, self.settings(), labels)
        torch.testing.assert_close(altered, total)
        total.backward()
        self.assertTrue(all(value.grad is None for value in t.values()))
        self.assertTrue(all(value.grad[~valid].count_nonzero() == 0 for value in s.values()))

    def test_extreme_empty_and_repeated_batches_are_finite(self):
        teacher_logits = torch.tensor([[10000., -10000., 0.], [-9999., 9999., -1.]], requires_grad=True)
        student_logits = (-teacher_logits.detach()).requires_grad_()
        labels = torch.tensor([1, 2])
        s = dict(logits=student_logits, features=torch.zeros(2, 4))
        t = dict(logits=teacher_logits, features=torch.zeros(2, 4))
        valid = torch.ones(2, dtype=torch.bool)
        loss, terms = distillation_losses(s, t, valid, self.settings(), labels)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(student_logits.grad).all())
        self.assertIsNone(teacher_logits.grad)
        sr = {k:v.detach().repeat(3, 1) for k,v in s.items()}
        tr = {k:v.detach().repeat(3, 1) for k,v in t.items()}
        repeated, _ = distillation_losses(sr, tr, valid.repeat(3), self.settings(), labels.repeat(3))
        torch.testing.assert_close(repeated, loss)
        empty, empty_terms = distillation_losses(s, t, ~valid, self.settings(), labels)
        self.assertEqual(float(empty.detach()), 0.)
        self.assertTrue(all(torch.isfinite(v) and float(v.detach()) == 0 for v in empty_terms.values()))

    def test_paired_training_shares_one_teacher_target_and_matches_manual_gradients(self):
        helper = paired.PairedDistillationTests()
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            with self.subTest(dataset=dataset):
                torch.manual_seed(11)
                model, teacher = helper.model(dataset), helper.model(dataset, teacher=True).eval().requires_grad_(False)
                reference = copy.deepcopy(model)
                batch, settings = helper.batch(model), self.settings()
                valid = batch['labels'] != -100
                weights = torch.arange(1., model.num_classes+1)
                criterion = nn.CrossEntropyLoss(weight=weights)
                expected = helper.forward(reference, batch, paired_views=True)
                with torch.no_grad():
                    target = teacher({k:batch[k] for k in teacher.input_shapes}, lengths=batch['length'], return_details=True)
                q = prepare_corrected_target(target['logits'][valid], batch['labels'][valid], 2.)
                values = []
                for view in (expected, expected['paired']):
                    dkd, _ = prediction_distillation_dkd(view['logits'][valid], q['logits'], batch['labels'][valid], 2.)
                    feature, _ = cafd_loss(view['features'][valid], target['features'][valid], .2)
                    values.append(criterion(view['logits'][valid], batch['labels'][valid])+dkd+.1*feature)
                manual = sum(values)/2
                manual.backward()
                torch.nn.utils.clip_grad_norm_(reference.parameters(), 5.)
                with patch('training.engine.prepare_corrected_target', wraps=prepare_corrected_target) as prepare, \
                     patch('training.distillation.prepare_corrected_target', side_effect=AssertionError('A/B repeated correction')):
                    metrics, _, _ = run_epoch(model, [batch], criterion, torch.device('cpu'),
                        torch.optim.SGD(model.parameters(), lr=0.), teacher_model=teacher, distillation_config=settings)
                self.assertEqual(prepare.call_count, 1)
                self.assertAlmostEqual(metrics['loss'], float(manual.detach()), places=5)
                self.assertEqual(metrics['correction_count'], int(valid.sum()))
                self.assertEqual(metrics['correction_wrong_count'], int(q['wrong'].sum()))
                for key, parameter in model.named_parameters():
                    torch.testing.assert_close(parameter.grad, dict(reference.named_parameters())[key].grad,
                                               rtol=1e-5, atol=2e-6)
                self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_group_logging_uses_group_counts(self):
        state = {}
        for n, wrong, ce in ((10, 1, 1.), (3, 3, 4.)):
            terms = dict(correction_count=torch.tensor(n), correction_wrong_count=torch.tensor(wrong),
                         correction_correct_count=torch.tensor(n-wrong), correction_still_wrong_count=torch.tensor(0),
                         correction_wrong_student_ce=torch.tensor(ce))
            accumulate_correction_metrics(state, terms)
        metrics = correction_epoch_metrics([state, state.copy()])
        self.assertEqual(metrics['correction_count'], 13)
        self.assertEqual(metrics['correction_wrong_count'], 4)
        self.assertAlmostEqual(metrics['correction_wrong_student_ce'], 3.25)
        self.assertAlmostEqual(metrics['correction_teacher_error_rate'], 4/13)

    def test_new_objective_exact_resume_reuses_bank_and_inference_needs_no_teacher(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder)
            cfg, teacher_run, _ = integration.DistillationTests().setup_records(root, temporal='local_global')
            cfg['distillation']['prediction_variant'] = CORRECTED_DKD_VARIANT
            cfg['distillation']['temporal_prototype_distillation'] = read_config(
                ROOT/'configs/edf20_student.json')['distillation']['temporal_prototype_distillation']
            cfg['epochs'] = 2
            train_fold(cfg, 0, 'both', root/'continuous', max_train_batches=1, max_eval_batches=1)
            with patch('training.temporal_geometry.build_temporal_geometry_bank', side_effect=AssertionError('cached')):
                train_fold(cfg, 0, 'both', root/'resume', epochs=1, max_train_batches=1, max_eval_batches=1)
            teacher_run.rename(root/'teacher_offline')
            last = root/'resume/fold_00/last.pt'
            train_fold(cfg, 0, 'both', root/'resume', resume=last, max_train_batches=1, max_eval_batches=1)
            a = torch.load(root/'continuous/fold_00/last.pt', weights_only=True)
            b = torch.load(last, weights_only=True)
            self.assertEqual(a['history'], b['history'])
            for key, value in a['model_state'].items():
                torch.testing.assert_close(value, b['model_state'][key], rtol=0, atol=0)
            self.assertIn('CorrectedDKD', b['method'])
            self.assertEqual(b['prediction_correction_scope'], 'teacher_wrong_valid_training_epochs')
            for row in b['history']:
                m = row['train']
                self.assertEqual(m['correction_count'], m['distillation_epochs'])
                self.assertEqual(m['correction_correct_count']+m['correction_wrong_count'], m['correction_count'])
                reconstructed = (m['classification_loss']+m['weighted_prediction_distillation_loss']
                                 +m['weighted_cafd_loss']+m['weighted_temporal_proto_loss'])
                self.assertAlmostEqual(m['loss'], reconstructed)
                self.assertAlmostEqual(m['prediction_distillation_loss'], m['tckd_loss']+m['nckd_loss'])
                for term, field in (('dkd', 'prediction_distillation_loss'), ('cafd', 'cafd_loss'),
                                    ('sk', 'temporal_proto_loss')):
                    suffix = '_sk_count' if term == 'sk' else '_count'
                    correct = m['correction_correct'+suffix]
                    wrong = m['correction_wrong'+suffix]
                    grouped = (m['correction_correct_'+term]*correct
                               +m['correction_wrong_'+term]*wrong)/(correct+wrong)
                    self.assertAlmostEqual(grouped, m[field], places=5)
                self.assertNotIn('correction_count', row['val'])
            best = torch.load(last.with_name('best.pt'), weights_only=True)
            model = build_model(best['model_args']).eval()
            model.load_state_dict(best['model_state'])
            helper = paired.PairedDistillationTests()
            metrics, _, _ = run_epoch(model, [helper.batch(model)], nn.CrossEntropyLoss(), torch.device('cpu'))
            self.assertNotIn('correction_count', metrics)
            self.assertNotIn('teacher_snapshot', best)


if __name__ == '__main__':
    unittest.main()
