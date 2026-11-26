"""配对缺失视图的掩码、共享编码、联合梯度和独立推理检查。"""
import copy
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import train
from models.factory import build_model
from training.conditions import input_metadata
from training.distillation import distillation_losses
from training.engine import run_epoch
from utils.config import CAFD_VARIANT, PAIRED_TRAINING_VIEWS, ROOT, read_config, validate_training_config


class PairedDistillationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def model(self, dataset='edf20', teacher=False):
        return build_model(dict(
            architecture='resnet_perceiver_teacher' if teacher else 'resnet_perceiver_student',
            dataset=dataset, mode='both', feature_dim=8, num_heads=1, feedforward_dim=16,
            dropout=0., perceiver_num_latents=2, perceiver_depth=1, fusion_depth=2,
            apply_modality_mask=not teacher, mask_stage='after_encoder', compensation=False,
            temporal_module='local_global', local_kernel_size=3))

    def batch(self, model, complete=False):
        batch = {key: torch.randn(2, 3, *shape) for key, shape in model.input_shapes.items()}
        for key in model.input_shapes:
            batch[key][1, 2] = float('nan')
        mask = torch.ones(2, 3, len(model.input_shapes), dtype=torch.bool)
        if not complete:
            mask[0, :, 0] = False
            mask[1, :, 1] = False
        batch.update(length=torch.tensor([3, 2]), labels=torch.tensor([[0, 1, 2], [3, 4, -100]]),
                     modality_mask=mask)
        if model.num_classes == 3:
            batch['labels'] = torch.tensor([[0, 1, 2], [1, 2, -100]])
        return batch

    def settings(self, paired=True):
        settings = dict(prediction_weight=1., feature_weight=.1, temperature=2., relation_temperature=.2,
                        relation_weight=1., cafd_variant=CAFD_VARIANT)
        if paired:
            settings['training_views'] = PAIRED_TRAINING_VIEWS
        return settings

    def forward(self, model, batch, **kwargs):
        return model({key: batch[key] for key in model.input_shapes}, lengths=batch['length'],
                     modality_mask=batch['modality_mask'], **kwargs)

    def test_permutation_preserves_missing_counts_and_time_on_all_five_tasks(self):
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            with self.subTest(dataset=dataset), torch.no_grad():
                model = self.model(dataset).eval()
                batch = self.batch(model)
                original = batch['modality_mask'].clone()
                encoded_counts = {}
                handles = []
                for key, encoder in model.encoders.items():
                    def count(_module, _inputs, _output, name=key):
                        encoded_counts[name] = encoded_counts.get(name, 0) + 1
                    handles.append(encoder.register_forward_hook(count))
                try:
                    details = self.forward(model, batch, paired_views=True)
                finally:
                    for handle in handles:
                        handle.remove()
                self.assertEqual(encoded_counts, {key: 1 for key in model.encoders})
                b = details['paired']
                torch.testing.assert_close(b['available'], details['available'].roll(1, -1))
                torch.testing.assert_close(b['available'].sum(-1), details['available'].sum(-1))
                torch.testing.assert_close(batch['modality_mask'], original)
                # B必须等于使用置换后掩码的独立推理；填充不产生输出或NaN。
                permuted = {**batch, 'modality_mask': original.roll(1, -1)}
                torch.testing.assert_close(b['logits'], self.forward(model, permuted))
                torch.testing.assert_close(details['logits'], self.forward(model, batch))
                self.assertTrue(torch.isfinite(b['features']).all())
                self.assertEqual(float(b['logits'][1, 2].abs().sum()), 0.)

    def test_joint_loss_gradients_match_two_view_average_and_teacher_stays_fixed(self):
        torch.manual_seed(31)
        student = self.model()
        expected_student = copy.deepcopy(student)
        teacher = self.model(teacher=True).eval().requires_grad_(False)
        teacher_before = {key: value.clone() for key, value in teacher.state_dict().items()}
        batch, settings = self.batch(student), self.settings()
        criterion = nn.CrossEntropyLoss(weight=torch.tensor([1., 2., 3., 4., 5.]))
        valid = batch['labels'] != -100
        expected = self.forward(expected_student, batch, paired_views=True)
        with torch.no_grad():
            target = teacher({key: batch[key] for key in teacher.input_shapes},
                             lengths=batch['length'], return_details=True)
        expected_terms, losses = [], []
        for view in (expected, expected['paired']):
            ce = criterion(view['logits'][valid], batch['labels'][valid])
            kd, terms = distillation_losses(view, target, valid, settings)
            expected_terms.append((ce, terms))
            losses.append(ce + kd)
        expected_loss = sum(losses) / 2
        expected_loss.backward()
        bn_before = {key: value.clone() for key, value in student.named_buffers()
                     if key.endswith('num_batches_tracked')}
        with patch.object(teacher, 'forward', wraps=teacher.forward) as teacher_forward:
            metrics, labels, predictions = run_epoch(
                student, [batch], criterion, torch.device('cpu'),
                optimizer=torch.optim.SGD(student.parameters(), lr=0.),
                teacher_model=teacher, distillation_config=settings)
        teacher_forward.assert_called_once()
        self.assertAlmostEqual(metrics['loss'], float(expected_loss.detach()), places=6)
        self.assertAlmostEqual(metrics['loss'], metrics['classification_loss']
                               + metrics['weighted_prediction_distillation_loss'] + metrics['weighted_cafd_loss'], places=6)
        self.assertEqual(metrics['paired_branch_active'], 1.)
        self.assertEqual(metrics['distillation_epochs'], 5)
        np.testing.assert_array_equal(labels, batch['labels'][valid].numpy())
        np.testing.assert_array_equal(predictions, expected['logits'][valid].argmax(-1).detach().numpy())
        for prefix, (ce, terms) in zip(('factual', 'paired'), expected_terms):
            self.assertAlmostEqual(metrics[f'{prefix}_classification_loss'], float(ce.detach()), places=6)
            self.assertAlmostEqual(metrics[f'{prefix}_cafd_loss'], float(terms['cafd_loss'].detach()), places=6)
        # 梯度裁剪与实际训练一致；两条路径共同更新同一套参数。
        torch.nn.utils.clip_grad_norm_(expected_student.parameters(), 5.0)
        for key, parameter in student.named_parameters():
            target_gradient = dict(expected_student.named_parameters())[key].grad
            self.assertIsNotNone(parameter.grad, key)
            torch.testing.assert_close(parameter.grad, target_gradient, rtol=1e-5, atol=1e-6)
            self.assertTrue(torch.isfinite(parameter.grad).all(), key)
        for key, value in student.named_buffers():
            if key in bn_before:
                torch.testing.assert_close(value, bn_before[key] + 1)
        for key, value in teacher.state_dict().items():
            torch.testing.assert_close(value, teacher_before[key], rtol=0, atol=0)
        self.assertTrue(all(parameter.grad is None for parameter in teacher.parameters()))

    def test_complete_batch_reuses_a_and_preserves_single_view_update(self):
        paired_model = self.model()
        single_model = copy.deepcopy(paired_model)
        teacher = self.model(teacher=True).eval().requires_grad_(False)
        batch = self.batch(paired_model, complete=True)
        criterion = nn.CrossEntropyLoss()
        with patch.object(paired_model.cross, 'forward', wraps=paired_model.cross.forward) as fusion:
            paired_metrics, _, _ = run_epoch(
                paired_model, [batch], criterion, torch.device('cpu'),
                torch.optim.SGD(paired_model.parameters(), lr=.001),
                teacher_model=teacher, distillation_config=self.settings())
        fusion.assert_called_once()
        single_metrics, _, _ = run_epoch(
            single_model, [batch], criterion, torch.device('cpu'),
            torch.optim.SGD(single_model.parameters(), lr=.001),
            teacher_model=teacher, distillation_config=self.settings(paired=False))
        self.assertEqual(paired_metrics['paired_branch_active'], 0.)
        self.assertEqual(paired_metrics['loss'], single_metrics['loss'])
        self.assertEqual(paired_metrics['paired_cafd_loss'], paired_metrics['factual_cafd_loss'])
        self.assertNotIn('paired_branch_active', single_metrics)
        for key, value in paired_model.state_dict().items():
            torch.testing.assert_close(value, single_model.state_dict()[key], rtol=0, atol=0)

    def test_validation_and_test_use_only_a_without_teacher(self):
        student = self.model().eval()
        batch = self.batch(student)
        with torch.no_grad():
            expected = self.forward(student, batch)
        with patch.object(student, 'forward', wraps=student.forward) as forward, \
             patch.object(student.cross, 'forward', wraps=student.cross.forward) as fusion:
            metrics, labels, predictions = run_epoch(student, [batch], nn.CrossEntropyLoss(), torch.device('cpu'))
        fusion.assert_called_once()
        self.assertNotIn('paired_views', forward.call_args.kwargs)
        self.assertNotIn('paired_branch_active', metrics)
        self.assertNotIn('cafd_loss', metrics)
        np.testing.assert_array_equal(predictions, expected[batch['labels'] != -100].argmax(-1).numpy())
        self.assertEqual(len(labels), 5)

    def test_epoch_logging_uses_each_components_denominator_with_unequal_batches(self):
        for paired in (False, True):
            with self.subTest(paired=paired):
                torch.manual_seed(53)
                student, teacher = self.model(), self.model(teacher=True).eval().requires_grad_(False)
                batches = [self.batch(student), self.batch(student), self.batch(student, complete=True)]
                batches[0]['labels'][:] = 0
                batches[0]['labels'][1, 2] = -100
                batches[1]['length'] = torch.tensor([2, 1])
                batches[1]['labels'] = torch.tensor([[1, 1, -100], [1, -100, -100]])
                batches[2]['length'] = torch.tensor([1, 1])
                batches[2]['labels'] = torch.tensor([[2, -100, -100], [2, -100, -100]])
                criterion = nn.CrossEntropyLoss(weight=torch.tensor([1., 5., 2., 1., 1.]))
                settings = self.settings(paired=paired)
                captured_student, captured_teacher = [], []
                def capture_student(_module, _inputs, output):
                    captured_student.append(output)
                def capture_teacher(_module, _inputs, output):
                    captured_teacher.append(output)
                handles = [student.register_forward_hook(capture_student), teacher.register_forward_hook(capture_teacher)]
                try:
                    metrics, _, _ = run_epoch(
                        student, batches, criterion, torch.device('cpu'),
                        torch.optim.SGD(student.parameters(), lr=0.),
                        teacher_model=teacher, distillation_config=settings)
                finally:
                    for handle in handles:
                        handle.remove()
                labels, logits_a, logits_b = [], [], []
                expected_kl, expected_mse, expected_relation = [], [], []
                batch_kl = []
                for batch, out, target in zip(batches, captured_student, captured_teacher):
                    valid = batch['labels'] != -100
                    other = out.get('paired') or out
                    labels.append(batch['labels'][valid])
                    logits_a.append(out['logits'][valid].detach())
                    logits_b.append(other['logits'][valid].detach())
                    target_logits, target_features = target['logits'][valid].detach(), target['features'][valid].detach()
                    target_relation = (nn.functional.normalize(target_features, dim=-1)
                                       @ nn.functional.normalize(target_features, dim=-1).T / .2).log_softmax(-1)
                    terms = []
                    for view in (out, other):
                        features = view['features'][valid].detach()
                        lp = (view['logits'][valid].detach() / 2).log_softmax(-1)
                        lq = (target_logits / 2).log_softmax(-1)
                        kl = (lq.exp() * (lq - lp)).sum(-1) * 4
                        mse = (features - target_features).square().mean(-1)
                        relation = (nn.functional.normalize(features, dim=-1)
                                    @ nn.functional.normalize(target_features, dim=-1).T / .2).log_softmax(-1)
                        relation_kl = (.5 * (relation.exp() - target_relation.exp())
                                       * (relation - target_relation)).sum(-1)
                        terms.append((kl, mse, relation_kl))
                    for index, destination in enumerate((expected_kl, expected_mse, expected_relation)):
                        destination.append((terms[0][index] + terms[1][index]) / 2)
                    batch_kl.append(float(expected_kl[-1].mean()))
                ce_a = criterion(torch.cat(logits_a), torch.cat(labels))
                ce_b = criterion(torch.cat(logits_b), torch.cat(labels))
                expected_ce = float((ce_a + ce_b) / 2)
                expected_kl = float(torch.cat(expected_kl).mean())
                expected_mse = float(torch.cat(expected_mse).mean())
                expected_relation = float(torch.cat(expected_relation).mean())
                expected_cafd = expected_mse + expected_relation
                self.assertAlmostEqual(metrics['classification_loss'], expected_ce, places=6)
                self.assertAlmostEqual(metrics['prediction_distillation_loss'], expected_kl, places=6)
                self.assertAlmostEqual(metrics['feature_mse'], expected_mse, places=6)
                self.assertAlmostEqual(metrics['relation_kl'], expected_relation, places=6)
                self.assertAlmostEqual(metrics['cafd_loss'], expected_cafd, places=6)
                self.assertAlmostEqual(metrics['loss'], expected_ce + expected_kl + .1 * expected_cafd, places=6)
                # 两组标签的权重和为5/15/4，不能用它们代替5/3/2个有效片段。
                old_kl = sum(value * weight for value, weight in zip(batch_kl, (5, 15, 4))) / 24
                self.assertGreater(abs(metrics['prediction_distillation_loss'] - old_kl), 1e-5)
                self.assertEqual(metrics['distillation_epochs'], 10)
                self.assertEqual(metrics['loss_aggregation'], 'component_means_v2')
                if paired:
                    self.assertAlmostEqual(metrics['factual_classification_loss'], float(ce_a), places=6)
                    self.assertAlmostEqual(metrics['paired_classification_loss'], float(ce_b), places=6)
                    self.assertAlmostEqual(metrics['paired_branch_active'], .8, places=6)
                    for key in ('prediction_distillation_loss', 'cafd_loss', 'feature_mse', 'relation_kl'):
                        self.assertAlmostEqual(metrics[key], (metrics[f'factual_{key}'] + metrics[f'paired_{key}']) / 2,
                                               places=6)

    def test_new_configs_separate_paired_runs_and_old_configs_stay_single(self):
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            cfg = read_config(ROOT / f'configs/{dataset}_student.json')
            self.assertEqual(cfg['distillation']['training_views'], PAIRED_TRAINING_VIEWS)
            info = input_metadata(cfg, cfg['model'])
            self.assertEqual(info['training_view_reduction'], 'mean')
            self.assertEqual(info['inference_view'], 'factual_mask_A')
            paired_run = train.new_run_directory(cfg, 'both', 'same_timestamp')
            self.assertIn('student_PairedMask_FRD_CCD_DPD', paired_run.parts)
            del cfg['distillation']['training_views']
            validate_training_config(cfg)
            single_run = train.new_run_directory(cfg, 'both', 'same_timestamp')
            self.assertIn('student_FRD_CCD_DPD', single_run.parts)
            self.assertNotEqual(single_run, paired_run)
            self.assertEqual(input_metadata(cfg, cfg['model'])['distillation_training_views'], 'single_mask_v1')
            cfg['distillation']['training_views'] = 'unknown'
            with self.assertRaisesRegex(ValueError, 'training_views'):
                validate_training_config(cfg)
        teacher_cfg = read_config(ROOT / 'configs/edf20_teacher.json')
        self.assertNotIn('PairedMask', train.new_run_name(teacher_cfg, 'both'))
        teacher = self.model(teacher=True)
        with self.assertRaisesRegex(ValueError, '仅用于学生'):
            self.forward(teacher, self.batch(teacher), paired_views=True)


if __name__ == '__main__':
    unittest.main()
