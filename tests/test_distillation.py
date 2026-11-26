"""固定教师、CAFD稳定性、掩码隔离，以及学生训练/续训/独立推理。"""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import train
import evaluate
import predict
from data_loader.tasks import task_spec
from models.factory import build_model
from preprocessing.common import save_record
from training.distillation import cafd_loss, distillation_losses, load_frozen_teacher, prediction_distillation
from training.engine import run_epoch
from training.experiment import train_fold
from utils.config import ROOT, read_config, validate_training_config, CAFD_VARIANT, PAIRED_TRAINING_VIEWS, PROTOTYPE_VARIANT
from utils.project_paths import data_root


class DistillationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def settings(self):
        return dict(prediction_weight=1., feature_weight=.1, temperature=2., relation_temperature=.2,
                    relation_weight=1., cafd_variant=CAFD_VARIANT,
                    initialize_from_teacher=True, teacher_run=None)

    def arguments(self, dataset='edf20', teacher=False):
        return dict(architecture='resnet_perceiver_teacher' if teacher else 'resnet_perceiver_student',
                    dataset=dataset, mode='both', feature_dim=8, num_heads=1, feedforward_dim=16,
                    dropout=0., perceiver_num_latents=5, perceiver_depth=2, fusion_depth=2,
                    apply_modality_mask=not teacher, mask_stage='after_encoder', compensation=False)

    def test_cafd_matches_formula_and_stops_teacher_gradients(self):
        torch.manual_seed(11)
        student = torch.randn(7, 8, requires_grad=True)
        teacher = torch.randn(7, 8, requires_grad=True)
        loss, terms = cafd_loss(student, teacher, .2, relation_weight=.3)
        a, b = nn.functional.normalize(student, dim=-1), nn.functional.normalize(teacher.detach(), dim=-1)
        st, tt = a @ b.T, b @ b.T
        ls, lt = (st / .2).log_softmax(-1), (tt / .2).log_softmax(-1)
        divergence = .5 * ((lt.exp() * (lt - ls)).sum(-1) + (ls.exp() * (ls - lt)).sum(-1))
        expected = (student - teacher.detach()).square().mean() + .3 * divergence.mean()
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(loss, terms['feature_mse'] + terms['weighted_relation_kl'])
        self.assertNotIn('relation_ratio', terms)
        loss.backward()
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertGreater(float(student.grad.abs().sum()), 0.)
        self.assertIsNone(teacher.grad)
        self.assertTrue(all(torch.isfinite(v) for v in terms.values()))

    def test_near_identical_features_have_small_loss_and_gradients(self):
        generator = torch.Generator().manual_seed(2024)
        teacher = torch.randn(100, 128, generator=generator)
        noise = torch.randn(100, 128, generator=generator)
        for amplitude in (1e-2, 1e-4, 1e-6, 1e-7, 1e-8):
            with self.subTest(amplitude=amplitude):
                student = (teacher + amplitude * noise).requires_grad_()
                loss, terms = cafd_loss(student, teacher, .2)
                loss.backward()
                self.assertTrue(torch.isfinite(student.grad).all())
                self.assertLess(float(loss.detach()), 2 * amplitude ** 2 + 1e-12)
                self.assertLess(float(student.grad.norm()), amplitude * .1 + 1e-9)
                self.assertGreaterEqual(float(terms['relation_kl'].detach()), 0.)

    def test_repeated_batch_preserves_loss_and_aggregated_gradients(self):
        generator = torch.Generator().manual_seed(2024)
        teacher = torch.randn(25, 128, generator=generator)
        original = teacher + .2 * torch.randn(25, 128, generator=generator)
        base = original.clone().requires_grad_()
        expected, expected_terms = cafd_loss(base, teacher, .2)
        expected.backward()
        for repeats in (2, 4, 16):
            student = original.repeat(repeats, 1).requires_grad_()
            actual, terms = cafd_loss(student, teacher.repeat(repeats, 1), .2)
            actual.backward()
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-7)
            for key in terms:
                torch.testing.assert_close(terms[key], expected_terms[key], rtol=2e-5, atol=1e-7)
            torch.testing.assert_close(student.grad.reshape(repeats, 25, 128).sum(0), base.grad,
                                       rtol=2e-4, atol=1e-7)

    def test_mse_remains_active_when_relations_match_and_weight_is_configurable(self):
        teacher = torch.randn(8, 16)
        student = (teacher * 2).requires_grad_()
        loss, terms = cafd_loss(student, teacher, .2)
        torch.testing.assert_close(loss, (student - teacher).square().mean())
        self.assertLess(float(terms['relation_kl'].detach()), 1e-6)
        loss.backward()
        self.assertGreater(float(student.grad.norm()), .01)
        for weight in (0., .25, 2.):
            other = torch.randn_like(teacher)
            loss, terms = cafd_loss(other, teacher, .2, relation_weight=weight)
            torch.testing.assert_close(loss, terms['feature_mse'] + weight * terms['relation_kl'])

    def test_student_configs_record_new_objective_and_reject_old_training_config(self):
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            cfg = read_config(ROOT / f'configs/{dataset}_student.json')
            self.assertNotIn('feature_variant', cfg['distillation'])
            self.assertEqual(cfg['distillation']['cafd_variant'], CAFD_VARIANT)
            self.assertEqual(cfg['distillation']['feature_weight'], .1)
            self.assertEqual(cfg['distillation']['prediction_variant'], 'dkd_v1')
            self.assertEqual(cfg['distillation']['dkd_beta'], 1.)
            self.assertNotIn('prototypes_per_class', cfg['distillation'])
            self.assertEqual(train.new_run_name(cfg, 'both').split('_')[0], '0.5')
            from training.conditions import input_metadata
            self.assertEqual(input_metadata(cfg, cfg['model'])['cafd_variant'], CAFD_VARIANT)
            self.assertIsNone(input_metadata(cfg, cfg['model'])['feature_variant'])
            cfg['distillation']['feature_variant'] = 'unknown'
            with self.assertRaisesRegex(ValueError, 'feature_variant'):
                validate_training_config(cfg)
            cfg['distillation'].pop('feature_variant')
            cfg['distillation']['relation_temperature'] = -1
            with self.assertRaisesRegex(ValueError, 'relation_temperature'):
                validate_training_config(cfg)
            cfg['distillation']['relation_temperature'] = .2
            cfg['distillation']['dkd_beta'] = -1.
            with self.assertRaisesRegex(ValueError, 'dkd_beta'):
                validate_training_config(cfg)

    def test_cafd_handles_identical_zero_and_single_sample_features(self):
        for n, zero in ((5, False), (5, True), (1, False)):
            with self.subTest(n=n, zero=zero):
                teacher = torch.zeros(n, 8) if zero else torch.randn(n, 8)
                student = teacher.clone().requires_grad_()
                loss, _ = cafd_loss(student, teacher, .2)
                self.assertLess(abs(float(loss.detach())), 1e-6)
                loss.backward()
                self.assertTrue(torch.isfinite(student.grad).all())
        student = torch.ones(1, 8, requires_grad=True)
        loss, _ = cafd_loss(student, torch.zeros_like(student), .2)
        self.assertEqual(float(loss.detach()), 1.)
        loss.backward()
        self.assertGreater(float(student.grad.abs().sum()), 0.)

    def test_padding_does_not_enter_prediction_or_feature_distillation(self):
        valid = torch.tensor([[True, True], [True, False]])
        student = dict(logits=torch.randn(2, 2, 5, requires_grad=True),
                       features=torch.randn(2, 2, 8, requires_grad=True))
        teacher = {key: torch.randn_like(value, requires_grad=True) for key, value in student.items()}
        expected, _ = distillation_losses(student, teacher, valid, self.settings())
        changed_s, changed_t = {}, {}
        for key in student:
            changed_s[key], changed_t[key] = student[key].detach().clone(), teacher[key].detach().clone()
            changed_s[key][~valid] = float('nan')
            changed_t[key][~valid] = float('nan')
        actual, _ = distillation_losses(changed_s, changed_t, valid, self.settings())
        torch.testing.assert_close(expected, actual)
        expected.backward()
        self.assertTrue(all(value.grad is None for value in teacher.values()))
        self.assertTrue(all(value.grad[~valid].abs().sum() == 0 for value in student.values()))
        empty, _ = distillation_losses(changed_s, changed_t, torch.zeros_like(valid), self.settings())
        self.assertEqual(float(empty), 0.)
        logits = torch.randn(4, 5, requires_grad=True)
        self.assertLess(float(prediction_distillation(logits, logits.detach(), 2.).detach()), 1e-6)

    def test_student_uses_perceiver_and_fixed_masks_on_all_five_tasks(self):
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            with self.subTest(dataset=dataset):
                model = build_model(self.arguments(dataset)).eval()
                signals = {key: torch.randn(2, 3, *shape) for key, shape in model.input_shapes.items()}
                mask = torch.ones(2, 3, len(signals))
                mask[0, :, 0] = 0
                mask[1, :, 1] = 0
                lengths = torch.tensor([3, 2])
                out = model(signals, lengths=lengths, modality_mask=mask, return_details=True)
                self.assertEqual(tuple(out['logits'].shape), (2, 3, model.num_classes))
                self.assertEqual(len(model.cross.layers), 2)
                self.assertTrue(all(encoder.pooling == 'perceiver' for encoder in model.encoders.values()))
                self.assertFalse(model.compensation_enabled)
                with self.assertRaisesRegex(ValueError, 'modality_mask'):
                    model(signals, lengths=lengths)
                changed = {key: value.clone() for key, value in signals.items()}
                for column, key in enumerate(signals):
                    changed[key][mask[:, :, column] == 0] *= -9
                with torch.no_grad():
                    after = model(changed, lengths=lengths, modality_mask=mask)
                torch.testing.assert_close(out['logits'], after)
                self.assertEqual(float(after[1, 2].abs().sum()), 0.)

    def test_student_updates_encoders_while_teacher_and_bn_stay_fixed(self):
        teacher = build_model(self.arguments(teacher=True)).eval().requires_grad_(False)
        student = build_model(self.arguments())
        student.load_state_dict(teacher.state_dict())
        before = {key: value.clone() for key, value in teacher.state_dict().items()}
        encoder_before = student.encoders['eeg'].frontend.stem[0].weight.detach().clone()
        batch = {key: torch.randn(2, 3, *shape) for key, shape in student.input_shapes.items()}
        batch.update(length=torch.tensor([3, 2]), labels=torch.tensor([[0, 1, 2], [3, 4, -100]]),
                     modality_mask=torch.tensor([[[0, 1]] * 3, [[1, 0]] * 3]))
        weights = torch.tensor([1., 2., 3., 4., 5.])
        metrics, _, _ = run_epoch(student, [batch], nn.CrossEntropyLoss(weight=weights), torch.device('cpu'),
                                 optimizer=torch.optim.Adam(student.parameters(), lr=.001),
                                 teacher_model=teacher, distillation_config=self.settings())
        self.assertEqual(metrics['distillation_epochs'], 5)
        self.assertAlmostEqual(metrics['loss'], metrics['classification_loss']
                               + metrics['weighted_prediction_distillation_loss'] + metrics['weighted_cafd_loss'], places=5)
        self.assertFalse(torch.equal(encoder_before, student.encoders['eeg'].frontend.stem[0].weight))
        self.assertTrue(all(parameter.grad is None for parameter in teacher.parameters()))
        for key, value in teacher.state_dict().items():
            torch.testing.assert_close(before[key], value, rtol=0, atol=0)
        # 独立评估只需要学生，且不计算用于训练的蒸馏损失。
        metrics, _, _ = run_epoch(student, [batch], nn.CrossEntropyLoss(), torch.device('cpu'))
        self.assertNotIn('cafd_loss', metrics)

    def setup_records(self, root, auxiliary=False, temporal='transformer', modal=False, completion=False, task_guidance=False):
        shapes, classes = task_spec('edf20')
        names = json.loads((data_root() / 'splits/edf20_records.json').read_text(encoding='utf-8'))
        rng = np.random.default_rng(23)
        for name in names:
            save_record(root/'data'/name, {key: rng.normal(size=(5, *shape)).astype(np.float32) for key, shape in shapes.items()},
                        np.arange(5), np.arange(5), {key: 100 for key in shapes}, {key: 'uV' for key in shapes}, classes,
                        extra={'fs': 100, 'signal_unit': 'uV'})
        cfg = read_config(ROOT / 'configs/edf20_teacher.json')
        cfg.update(data_dir=str(root/'data'), output_dir=str(root/'outputs'), device='cpu',
                   sequence_length=5, batch_size=2, epochs=1, model=self.arguments(teacher=True))
        cfg['model']['auxiliary_classification'] = auxiliary
        cfg['model']['temporal_module'] = temporal
        teacher_run = root/'teacher'
        train_fold(cfg, 0, 'both', teacher_run, max_train_batches=1, max_eval_batches=1)
        student_cfg = read_config(ROOT / 'configs/edf20_student.json')
        student_cfg['distillation'].pop('teacher_reliability', None)
        student_cfg['distillation'].pop('module_names', None)
        student_cfg['distillation']['prediction_variant'] = 'dkd_v1'  # 历史损失的隔离夹具。
        student_cfg['distillation'].pop('feature_completion', None)
        student_cfg['distillation'].pop('local_response', None)
        student_cfg['distillation'].pop('modal_prototype_distillation', None)
        student_cfg['distillation'].pop('temporal_prototype_distillation', None)
        if modal:
            from training.modal_distillation import MODAL_VARIANT
            student_cfg['distillation']['modal_distillation'] = dict(variant=MODAL_VARIANT, weight=.1, margin=1.)
        student_cfg.update(data_dir=cfg['data_dir'], output_dir=cfg['output_dir'], device='cpu',
                           sequence_length=5, batch_size=2, epochs=1, model=self.arguments())
        student_cfg['distillation']['teacher_run'] = str(teacher_run)
        student_cfg['model']['temporal_module'] = temporal
        if completion:
            from models.feature_completion import COMPLETION_VARIANT
            student_cfg['model'].update(compensation=True, completion=dict(variant=COMPLETION_VARIANT,
                hidden_dim=16, dropout=.1, detach_condition=True))
            student_cfg['distillation']['feature_completion'] = dict(loss='teacher_task_ce_v1' if task_guidance else 'smooth_l1', weight=.1)
        return student_cfg, teacher_run, names

    def test_student_checkpoint_resume_is_exact_and_inference_needs_no_teacher(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()), \
             patch('training.prototypes.prepare_bank', side_effect=AssertionError('CAFD不应建立PGFD库')), \
             patch('training.prototypes.prototype_relation_loss', side_effect=AssertionError('CAFD不应计算PGFD')), \
             patch('training.temporal_geometry.prepare_temporal_geometry_bank',
                   side_effect=AssertionError('DKD不应建立时序几何库')):
            root = Path(temp)
            cfg, teacher_run, names = self.setup_records(root)
            cfg['epochs'] = 2
            continuous = root/'continuous'
            train_fold(cfg, 0, 'both', continuous, max_train_batches=1, max_eval_batches=1)
            cfg['epochs'] = 1
            resumed = root/'resumed'
            train_fold(cfg, 0, 'both', resumed, max_train_batches=1, max_eval_batches=1)
            last = resumed/'fold_00/last.pt'
            ck = torch.load(last, weights_only=True)
            self.assertIn('teacher_snapshot', ck)
            self.assertEqual(ck['network_role'], 'missing_modality_student')
            self.assertEqual(ck['distillation_feature_stage'], 'after_fusion_before_temporal')
            self.assertIsNone(ck['feature_variant'])
            self.assertFalse(ck['student_auxiliary_enabled'])
            self.assertFalse(any(key.startswith('auxiliary_heads.') for key in ck['model_state']))
            self.assertNotIn('student_loss', ck['config'])
            self.assertNotIn('lr_schedule', ck['config'])
            self.assertAlmostEqual(ck['history'][0]['lr'], 1e-4)
            self.assertEqual(ck['cafd_variant'], CAFD_VARIANT)
            self.assertNotIn('prototype_bank', ck)
            self.assertNotIn('prototype_bank_info', ck)
            self.assertEqual(ck['distillation_training_views'], PAIRED_TRAINING_VIEWS)
            self.assertEqual(ck['prediction_distillation'], 'dkd_v1')
            self.assertNotIn('geometry_bank', ck)
            self.assertNotIn('geometry_bank_info', ck)
            self.assertFalse((root/'outputs/prototype_cache').exists())
            self.assertFalse((root/'outputs/geometry_cache').exists())
            self.assertFalse((root/'outputs/temporal_geometry_cache').exists())
            self.assertNotIn('prediction_geometry_condition', ck)
            epoch_metrics = ck['history'][0]['train']
            self.assertIn('paired_cafd_loss', epoch_metrics)
            self.assertNotIn('weighted_auxiliary_loss', epoch_metrics)
            self.assertAlmostEqual(epoch_metrics['prediction_distillation_loss'],
                                   cfg['distillation']['dkd_alpha']*epoch_metrics['tckd_loss'] + cfg['distillation']['dkd_beta']*epoch_metrics['nckd_loss'], places=6)
            self.assertNotIn('transport_loss', epoch_metrics)
            self.assertAlmostEqual(epoch_metrics['weighted_cafd_loss'],
                                   cfg['distillation']['feature_weight'] * epoch_metrics['cafd_loss'], places=6)
            self.assertAlmostEqual(epoch_metrics['cafd_loss'], epoch_metrics['feature_mse']
                                   + cfg['distillation']['relation_weight']*epoch_metrics['relation_kl'], places=6)
            self.assertNotIn('prototype_loss', epoch_metrics)
            self.assertEqual(ck['normalization'], ck['teacher_snapshot']['normalization'])
            self.assertNotIn('teacher_snapshot', torch.load(resumed/'fold_00/best.pt', weights_only=True))
            # 删除临时生成的源权重，续训仍应使用已保存的教师快照。
            (teacher_run/'fold_00/best.pt').unlink()
            for cache_name in ('temporal_geometry_cache', 'prototype_cache'):
                for cached in (root/'outputs'/cache_name).glob('*.pt'): cached.unlink()
            cfg['epochs'] = 2
            train_fold(cfg, 0, 'both', resumed, max_train_batches=1, max_eval_batches=1, resume=last)
            a = torch.load(continuous/'fold_00/last.pt', weights_only=True)
            b = torch.load(last, weights_only=True)
            for key in a['model_state']:
                torch.testing.assert_close(a['model_state'][key], b['model_state'][key], rtol=0, atol=0)
            best = resumed/'fold_00/best.pt'
            with patch('sys.argv', ['evaluate.py', '--checkpoint', str(best), '--batch-size', '2']), \
                 patch('torch.cuda.is_available', return_value=False):
                evaluate.main()
            self.assertTrue((resumed/'fold_00/reevaluation_full.json').is_file())
            prediction = root/'prediction.npz'
            with patch('sys.argv', ['predict.py', '--checkpoint', str(best), '--record', str(root/'data'/names[0]),
                                    '--output', str(prediction)]), patch('torch.cuda.is_available', return_value=False):
                predict.main()
            with np.load(prediction, allow_pickle=False) as data:
                self.assertEqual(data['probabilities'].shape, (5, 5))
                np.testing.assert_allclose(data['probabilities'].sum(-1), 1., atol=1e-6)

    def test_teacher_split_mismatch_is_rejected_before_student_writes(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            cfg, teacher_run, _ = self.setup_records(root)
            path = teacher_run/'fold_00/best.pt'
            ck = torch.load(path, weights_only=True)
            ck['split']['subjects']['train'].reverse()
            torch.save(ck, path)
            run = root/'student'
            with self.assertRaisesRegex(ValueError, '相同训练/验证/测试划分'):
                train_fold(cfg, 0, 'both', run, max_train_batches=1, max_eval_batches=1)
            self.assertFalse(run.exists())

    def test_student_cli_requires_teacher_and_records_separate_results(self):
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            cfg = read_config(ROOT / f'configs/{dataset}_student.json')
            self.assertEqual(cfg['model']['fusion_depth'], 2)
            self.assertEqual(cfg['n_folds'], 5 if dataset == 'isruc1' else 10)
            self.assertEqual(cfg['missing']['rate'], .5)
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            cfg = read_config(ROOT / 'configs/edf20_student.json')
            # 此分支显式模拟“未配置教师”，不能使用当前真实ACC教师默认值。
            cfg['distillation']['teacher_run'] = None
            cfg['output_dir'] = str(root/'outputs')
            with patch.object(train, 'read_config', return_value=copy.deepcopy(cfg)), \
                 patch('sys.argv', ['train.py', '--config', 'unused.json']), \
                 self.assertRaisesRegex(ValueError, '--teacher-run'):
                train.main()
            self.assertFalse((root/'outputs').exists())
            path = root/'teacher/fold_00/best.pt'
            path.parent.mkdir(parents=True)
            path.touch()
            with patch.object(train, 'read_config', return_value=copy.deepcopy(cfg)), \
                 patch.object(train, 'train_fold') as training, \
                 patch('training.distillation.teacher_completion'), \
                 patch('sys.argv', ['train.py', '--config', 'unused.json', '--teacher-run', str(root/'teacher'),
                                    '--missing-rate', '0.1', '--gpu', '0']), \
                 patch.object(train, 'override_gpu', side_effect=lambda config, gpu: config):
                train.main()
            actual_cfg, _, _, run = training.call_args.args[:4]
            self.assertEqual(actual_cfg['distillation']['teacher_run'], str((root/'teacher').resolve()))
            self.assertFalse(actual_cfg['model'].get('local_readout', False))
            self.assertIn('student_PairedMask_FRD_CCD_DPD', run.parts)
            self.assertTrue(run.name.startswith('0.1_HieraSleep-PairedMask-FRD-CCD-DPD-DelayedPool-LocalGlobal_'))


if __name__ == '__main__':
    unittest.main()
