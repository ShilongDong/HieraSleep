"""MPCD配对定义、掩码隔离、模态均衡、三级联合梯度和精确续训。"""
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

import train
from tests.legacy_config import read_historical_mpcd_config
from tests import test_paired_distillation as paired_tests
from tests import test_distillation as integration_tests
from training.conditions import input_metadata
from training.distillation import distillation_losses
from training.engine import run_epoch
from training.experiment import train_fold
from training.modal_distillation import (MODAL_VARIANT, modal_pair_contrast, accumulate_modal_metrics,
                                         modal_epoch_metrics)
from utils.config import ROOT, read_config, validate_training_config


def reference_loss(student, teacher, available, valid, labels, margin):
    """逐查询循环定义，用于核对实现及梯度，不复用分块距离实现。"""
    values = []
    for m in range(student.shape[-2]):
        refs = F.normalize(teacher.detach()[:, :, m][valid], dim=-1)
        ref_labels = labels[valid]
        queries = valid & available[:, :, m]
        rows = []
        for a, b in queries.nonzero().tolist():
            s = F.normalize(student[a, b, m], dim=-1)
            t = F.normalize(teacher.detach()[a, b, m], dim=-1)
            negative_refs = refs[ref_labels != labels[a, b]]
            negative = (margin-(s-negative_refs).norm(dim=-1)).clamp_min(0).square().mean() if len(negative_refs) else s.sum()*0
            rows.append((s-t).square().sum()+negative)
        if rows:
            values.append(torch.stack(rows).mean())
    return torch.stack(values).mean() if values else student[valid[..., None] & available].sum()*0


class ModalDistillationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_pair_definition_gradients_padding_and_teacher_stop(self):
        torch.manual_seed(12)
        student = torch.randn(2, 3, 3, 5, dtype=torch.double, requires_grad=True)
        teacher = torch.randn_like(student, requires_grad=True)
        labels = torch.tensor([[0, 1, 0], [2, 1, -100]])
        valid = labels != -100
        available = torch.tensor([[[1, 0, 1], [1, 0, 1], [1, 0, 1]],
                                  [[0, 1, 0], [0, 1, 0], [0, 0, 0]]], dtype=torch.bool)
        expected_s = student.detach().float().requires_grad_()
        expected = reference_loss(expected_s, teacher.float(), available, valid, labels, 1.8)
        expected.backward()
        with torch.no_grad():
            student[~(valid[..., None] & available)] = float('nan')
            teacher[~valid] = float('nan')
        actual, terms = modal_pair_contrast(student, teacher, available, valid, labels, 1.8, chunk_size=2)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        torch.testing.assert_close(student.grad.float(), expected_s.grad, atol=1e-6, rtol=1e-5)
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertEqual(float(student.grad[~(valid[..., None] & available)].abs().sum()), 0.)
        self.assertIsNone(teacher.grad)
        self.assertAlmostEqual(float(actual), float(terms['modal_positive_loss']+terms['modal_negative_loss']), places=6)

    def test_same_class_other_epochs_are_ignored_and_missing_student_values_are_unused(self):
        student = torch.tensor([[[[1., 0.]], [[7., 3.]], [[5., 5.]]]], requires_grad=True)
        teacher = torch.tensor([[[[1., 0.]], [[0., 1.]], [[.9, .1]]]], requires_grad=True)
        labels, valid = torch.tensor([[0, 0, 1]]), torch.ones(1, 3, dtype=torch.bool)
        available = torch.tensor([[[1], [0], [0]]], dtype=torch.bool)
        loss, terms = modal_pair_contrast(student, teacher, available, valid, labels, 1.)
        changed = teacher.detach().clone()
        changed[0, 1] = torch.tensor([[-100., 30.]])
        changed_student = student.detach().clone()
        changed_student[0, 1:] = float('nan')
        other, _ = modal_pair_contrast(changed_student, changed, available, valid, labels, 1.)
        torch.testing.assert_close(loss, other)
        self.assertEqual(float(terms['modal_m0_negative_pairs']), 1.)
        self.assertGreater(float(terms['modal_negative_loss']), 0.)
        loss.backward()
        self.assertEqual(float(student.grad[0, 1:].abs().sum()), 0.)
        self.assertIsNone(teacher.grad)

    def test_single_class_empty_equal_and_repeated_batches_are_finite(self):
        torch.manual_seed(8)
        student = torch.randn(1, 3, 2, 4, requires_grad=True)
        teacher = student.detach().clone()
        valid = torch.ones(1, 3, dtype=torch.bool)
        available = torch.ones(1, 3, 2, dtype=torch.bool)
        labels = torch.zeros(1, 3, dtype=torch.long)
        zero, terms = modal_pair_contrast(student, teacher, available, valid, labels, 1.)
        self.assertEqual(float(zero), 0.)
        self.assertEqual(float(terms['modal_negative_loss']), 0.)
        zero.backward()
        self.assertTrue(torch.isfinite(student.grad).all())
        labels[0, 1] = 1
        value, _ = modal_pair_contrast(student, teacher, available, valid, labels, 1.8, chunk_size=1)
        repeat, _ = modal_pair_contrast(student.repeat(2,1,1,1), teacher.repeat(2,1,1,1),
            available.repeat(2,1,1), valid.repeat(2,1), labels.repeat(2,1), 1.8)
        torch.testing.assert_close(value, repeat)
        empty, _ = modal_pair_contrast(student, teacher, available, ~valid, labels, 1.)
        self.assertEqual(float(empty), 0.)
        empty.backward()

    def test_epoch_metrics_use_per_view_modality_queries_and_actual_negative_pair_counts(self):
        states = [{}, {}]
        for index, (counts, positives, negatives, pairs, active) in enumerate((
            ([1, 3], [2., 4.], [1., 2.], [1, 6], [1., .5]),
            ([3, 1], [6., 8.], [3., 4.], [9, 2], [0., 1.]))):
            terms = {}
            for m in range(2):
                terms.update({f'modal_m{m}_{key}': torch.tensor(float(value)) for key,value in
                    dict(query_count=counts[m], positive_loss=positives[m], negative_loss=negatives[m],
                         negative_pairs=pairs[m], negative_active_fraction=active[m]).items()})
            accumulate_modal_metrics(states[0], terms, 2)
            accumulate_modal_metrics(states[1], terms, 2)
        metrics = modal_epoch_metrics(states, .1)
        # 模态0: 正5/负2.5；模态1: 正5/负2.5；不能按全部片段统一分母。
        self.assertAlmostEqual(metrics['modal_loss'], 7.5)
        self.assertAlmostEqual(metrics['weighted_modal_loss'], .75)
        self.assertAlmostEqual(metrics['modal_negative_active_fraction'], 6/18)
        self.assertEqual(metrics['modal_query_count'], 16.)

    def test_three_level_paired_engine_matches_manual_update_on_five_tasks(self):
        helper = paired_tests.PairedDistillationTests()
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            with self.subTest(dataset=dataset):
                torch.manual_seed(19)
                student = helper.model(dataset)
                manual = copy.deepcopy(student)
                teacher = helper.model(dataset, teacher=True).eval().requires_grad_(False)
                before = {k:v.clone() for k,v in teacher.state_dict().items()}
                batch = helper.batch(student)
                valid = batch['labels'] != -100
                cfg = read_historical_mpcd_config(ROOT/f'configs/{dataset}_student.json')
                settings = cfg['distillation']
                criterion = nn.CrossEntropyLoss(weight=torch.arange(1, student.num_classes+1).float())
                outputs = helper.forward(manual, batch, paired_views=True, return_modal_features=True)
                with torch.no_grad():
                    target = teacher({k:batch[k] for k in teacher.input_shapes}, lengths=batch['length'],
                                     return_details=True, return_modal_features=True)
                legacy = {k:v for k,v in settings.items() if k != 'modal_distillation'}
                losses = []
                for out in (outputs, outputs['paired']):
                    base, _ = distillation_losses(out, target, valid, legacy, labels=batch['labels'])
                    modal = reference_loss(out['modal_features'], target['modal_features'], out['available'],
                                           valid, batch['labels'], settings['modal_distillation']['margin'])
                    losses.append(criterion(out['logits'][valid], batch['labels'][valid])+base+.1*modal)
                expected = sum(losses)/2
                expected.backward()
                nn.utils.clip_grad_norm_(manual.parameters(), 5.)
                with patch.object(teacher, 'forward', wraps=teacher.forward) as forward:
                    metrics, _, _ = run_epoch(student, [batch], criterion, torch.device('cpu'),
                        torch.optim.SGD(student.parameters(), lr=0.), teacher_model=teacher, distillation_config=settings)
                forward.assert_called_once()
                self.assertAlmostEqual(metrics['loss'], float(expected), places=5)
                self.assertAlmostEqual(metrics['loss'], metrics['classification_loss']+
                    metrics['weighted_prediction_distillation_loss']+metrics['weighted_cafd_loss']+
                    metrics['weighted_modal_loss'], places=6)
                for key,p in student.named_parameters():
                    torch.testing.assert_close(p.grad, dict(manual.named_parameters())[key].grad, rtol=1e-4, atol=2e-6)
                self.assertTrue(all(p.grad is None for p in teacher.parameters()))
                for key, value in teacher.state_dict().items():
                    torch.testing.assert_close(value, before[key], rtol=0, atol=0)

    def test_complete_view_reuse_eval_omission_and_old_zero_weight_compatibility(self):
        helper = paired_tests.PairedDistillationTests()
        cfg = read_historical_mpcd_config(ROOT/'configs/edf20_student.json')
        student, teacher = helper.model(), helper.model(teacher=True).eval().requires_grad_(False)
        batch = helper.batch(student, complete=True)
        with patch.object(student.cross, 'forward', wraps=student.cross.forward) as fusion:
            metrics, _, _ = run_epoch(student, [batch], nn.CrossEntropyLoss(), torch.device('cpu'),
                torch.optim.SGD(student.parameters(), lr=0.), teacher_model=teacher, distillation_config=cfg['distillation'])
        fusion.assert_called_once()
        self.assertEqual(metrics['paired_branch_active'], 0.)
        self.assertEqual(metrics['factual_modal_loss'], metrics['paired_modal_loss'])
        with patch('training.distillation.modal_pair_contrast', side_effect=AssertionError('评估不蒸馏')):
            eval_metrics, _, _ = run_epoch(student, [batch], nn.CrossEntropyLoss(), torch.device('cpu'))
        self.assertNotIn('modal_loss', eval_metrics)
        legacy = copy.deepcopy(cfg['distillation'])
        legacy.pop('modal_distillation')
        disabled = copy.deepcopy(cfg['distillation'])
        disabled['modal_distillation']['weight'] = 0.
        models = (copy.deepcopy(student), copy.deepcopy(student))
        outputs = []
        for model, setting in zip(models, (legacy, disabled)):
            outputs.append(run_epoch(model, [batch], nn.CrossEntropyLoss(), torch.device('cpu'),
                torch.optim.SGD(model.parameters(), lr=.001), teacher_model=teacher, distillation_config=setting)[0])
        self.assertEqual(outputs[0]['loss'], outputs[1]['loss'])
        for key, value in models[0].state_dict().items():
            torch.testing.assert_close(value, models[1].state_dict()[key], rtol=0, atol=0)

    def test_five_configs_metadata_names_and_minimal_parameter_validation(self):
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            cfg = read_historical_mpcd_config(ROOT/f'configs/{dataset}_student.json')
            modal = cfg['distillation']['modal_distillation']
            self.assertEqual(modal, dict(variant=MODAL_VARIANT, weight=.1, margin=1.))
            self.assertEqual(cfg['lr_milestones'], [60,80])
            self.assertFalse(cfg['model'].get('auxiliary_classification', False))
            self.assertNotIn('lr_schedule', cfg)
            self.assertEqual(cfg['distillation']['prediction_variant'], 'dkd_v1')
            self.assertEqual(cfg['distillation']['feature_weight'], .1)
            self.assertIn('student_PairedMask_MPCD_DKD_CAFD', train.new_run_directory(cfg,'both').parts)
            self.assertEqual(input_metadata(cfg,cfg['model'])['modal_distillation_stage'], 'after_perceiver_before_fusion')
        for key,value in (('margin',0),('margin',2.1),('weight',float('nan')),('variant','unknown')):
            changed=copy.deepcopy(cfg)
            changed['distillation']['modal_distillation'][key]=value
            with self.assertRaises(ValueError):
                validate_training_config(changed)

    def test_new_objective_exact_resume_and_independent_inference(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp)
            cfg, teacher_run, _ = integration_tests.DistillationTests().setup_records(root, temporal='local_global', modal=True)
            cfg['epochs']=2
            train_fold(cfg,0,'both',root/'continuous',max_train_batches=1,max_eval_batches=1)
            train_fold(cfg,0,'both',root/'resumed',epochs=1,max_train_batches=1,max_eval_batches=1)
            checkpoint=root/'resumed/fold_00/last.pt'
            # 新检查点内包含完整教师快照；源教师移走后仍可精确恢复。
            teacher_run.rename(root/'teacher_offline')
            train_fold(cfg,0,'both',root/'resumed',resume=checkpoint,max_train_batches=1,max_eval_batches=1)
            a=torch.load(root/'continuous/fold_00/last.pt',weights_only=True)
            b=torch.load(checkpoint,weights_only=True)
            self.assertEqual(a['history'],b['history'])
            self.assertIn('modal_loss',b['history'][0]['train'])
            self.assertEqual(b['modal_distillation_stage'],'after_perceiver_before_fusion')
            self.assertEqual(b['distillation_settings']['modal_distillation']['weight'],.1)
            self.assertFalse(b['student_auxiliary_enabled'])
            for key,value in a['model_state'].items():
                torch.testing.assert_close(value,b['model_state'][key],rtol=0,atol=0)


if __name__ == '__main__':
    unittest.main()
