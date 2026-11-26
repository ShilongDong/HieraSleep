"""时序后特征来源、两套原型隔离、逐片段梯度及A/B训练接口。"""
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
from tests.legacy_config import read_legacy_student_config
from tests import test_paired_distillation as paired
from tests import test_prototypes as proto
from tests import test_distillation as integration
from training.checkpoints import capture_rng
from training.conditions import input_metadata, prediction_name
from training.distillation import distillation_losses, prediction_distillation_dkd
from training.engine import run_epoch
from training.experiment import train_fold
from training.prototypes import prepare_bank, prototype_relation_loss, validate_bank
from training.temporal_geometry import (
    TEMPORAL_GEOMETRY_STAGE, prepare_temporal_geometry_bank,
    temporal_geometry_identity, temporal_geometry_transport_dkd,
)
from utils.config import (ROOT, TEMPORAL_PROTOTYPE_VARIANT, TEMPORAL_TRANSPORT_VARIANT,
                          read_config, validate_training_config)


class TemporalGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def settings(self):
        # 显式旧TDPD配置，用于核对历史实验；默认学生已经切换为标准DKD。
        settings = read_legacy_student_config(ROOT / 'configs/edf20_student.json')['distillation']
        settings.pop('modal_distillation', None)
        settings.pop('dkd_beta', None)
        settings.update(prediction_variant=TEMPORAL_TRANSPORT_VARIANT, prediction_name='TDPD',
                        prototypes_per_class=3, transport_beta=1., geometry_temperature=.2,
                        sinkhorn_epsilon=.2, sinkhorn_iterations=1000, sinkhorn_tolerance=1e-6,
                        transport_probability_floor=1e-6)
        return settings

    def bank(self, classes=5, requires_grad=False):
        return proto.PrototypeTests().bank(classes=classes, requires_grad=requires_grad)

    def prototype_settings(self):
        return dict(variant=TEMPORAL_PROTOTYPE_VARIANT, weight=.1, temperature=.2, prototypes_per_class=2)

    def test_temporal_prototype_adds_kl_only_for_valid_missing_epochs(self):
        cfg = read_config(ROOT/'configs/edf20_student.json')
        base = cfg['distillation']
        base.pop('teacher_reliability', None)
        base.pop('modal_prototype_distillation', None)
        base.pop('temporal_prototype_distillation', None)
        settings = dict(base, temporal_prototype_distillation=self.prototype_settings())
        torch.manual_seed(31)
        student = dict(features=torch.randn(1, 4, 8, requires_grad=True),
                       temporal_features=torch.randn(1, 4, 8, requires_grad=True),
                       logits=torch.randn(1, 4, 5, requires_grad=True),
                       missing=torch.tensor([[True, False, True, True]]))
        teacher = {key: torch.randn_like(student[key], requires_grad=True)
                   for key in ('features', 'temporal_features', 'logits')}
        labels = torch.tensor([[1, 2, 3, -100]])
        valid = labels != -100
        selected = valid & student['missing']
        bank = dict(prototypes=torch.randn(10, 8, requires_grad=True), class_ids=torch.arange(5).repeat_interleave(2))
        base_loss, base_terms = distillation_losses(student, teacher, valid, base, labels)
        total, terms = distillation_losses(student, teacher, valid, settings, labels, geometry_bank=bank)
        expected, _ = prototype_relation_loss(student['temporal_features'][selected],
            teacher['temporal_features'][selected], labels[selected], bank, .2)
        torch.testing.assert_close(total, base_loss + .1 * expected)
        torch.testing.assert_close(terms['temporal_proto_loss'], expected)
        for key in ('cafd_loss', 'prediction_distillation_loss'):
            torch.testing.assert_close(terms[key], base_terms[key])
        self.assertEqual(terms['temporal_proto_epochs'].item(), 2)
        total.backward()
        self.assertEqual(student['temporal_features'].grad[~selected].count_nonzero().item(), 0)
        self.assertGreater(student['temporal_features'].grad[selected].norm().item(), 0.)
        self.assertIsNone(teacher['temporal_features'].grad)
        self.assertIsNone(bank['prototypes'].grad)
        complete = {**student, 'missing': torch.zeros_like(valid)}
        complete_loss, terms = distillation_losses(complete, teacher, valid, settings, labels, geometry_bank=bank)
        torch.testing.assert_close(complete_loss, base_loss)
        self.assertEqual(terms['temporal_proto_epochs'].item(), 0)
        self.assertEqual(terms['temporal_proto_loss'].item(), 0.)

    def test_temporal_prototype_training_and_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder)
            cfg, teacher_run, _ = integration.DistillationTests().setup_records(root, temporal='local_global')
            section = self.prototype_settings()
            cfg['distillation']['temporal_prototype_distillation'] = section
            cfg['epochs'] = 2
            train_fold(cfg, 0, 'both', root/'continuous', max_train_batches=1, max_eval_batches=1)
            train_fold(cfg, 0, 'both', root/'resume', epochs=1, max_train_batches=1, max_eval_batches=1)
            teacher_run.rename(root/'teacher_offline')
            last = root/'resume/fold_00/last.pt'
            with patch('training.temporal_geometry.build_temporal_geometry_bank', side_effect=AssertionError('rebuild')):
                train_fold(cfg, 0, 'both', root/'resume', resume=last, max_train_batches=1, max_eval_batches=1)
            a = torch.load(root/'continuous/fold_00/last.pt', weights_only=True)
            b = torch.load(last, weights_only=True)
            best = torch.load(last.with_name('best.pt'), weights_only=True)
            self.assertEqual(a['history'], b['history'])
            for key, value in a['model_state'].items():
                torch.testing.assert_close(value, b['model_state'][key], rtol=0, atol=0)
            self.assertEqual(b['temporal_prototype_stage'], TEMPORAL_GEOMETRY_STAGE)
            self.assertEqual(b['geometry_bank']['identity']['train_files'], b['split']['train'])
            self.assertEqual(tuple(b['geometry_bank']['prototypes'].shape), (10, cfg['model']['feature_dim']))
            logged = b['history'][0]
            self.assertGreater(logged['train']['temporal_proto_epochs'], 0)
            self.assertAlmostEqual(logged['train']['weighted_temporal_proto_loss'],
                                   section['weight'] * logged['train']['temporal_proto_loss'])
            self.assertNotIn('temporal_proto_loss', logged['val'])
            self.assertNotIn('geometry_bank', best)

    def test_returned_features_are_exactly_post_temporal_and_preserve_logits_and_weights(self):
        helper = paired.PairedDistillationTests()
        teacher = helper.model(teacher=True).eval()
        batch = helper.batch(teacher)
        state_keys = tuple(teacher.state_dict())
        captured = []
        handle = teacher.temporal.register_forward_hook(lambda _m, _i, output: captured.append(output))
        try:
            with torch.no_grad():
                details = teacher({k: batch[k] for k in teacher.input_shapes}, lengths=batch['length'],
                                  return_temporal_features=True)
        finally:
            handle.remove()
        self.assertEqual(len(captured), 1)
        torch.testing.assert_close(details['temporal_features'], captured[0], atol=0, rtol=0)
        self.assertGreater(float((details['features'] - details['temporal_features']).abs().sum()), .01)
        self.assertEqual(float(details['temporal_features'][~details['valid']].abs().sum()), 0.)
        with torch.no_grad():
            logits = teacher({k: batch[k] for k in teacher.input_shapes}, lengths=batch['length'])
        torch.testing.assert_close(logits, details['logits'], atol=0, rtol=0)
        torch.testing.assert_close(logits[details['valid']], teacher.classifier(captured[0])[details['valid']])
        self.assertEqual(tuple(teacher.state_dict()), state_keys)

    def test_original_tckd_gradient_and_teacher_stop_are_preserved(self):
        torch.manual_seed(35)
        for classes in (3, 5):
            student = torch.randn(10, classes, requires_grad=True)
            teacher = torch.randn_like(student, requires_grad=True)
            labels = (teacher.detach().argmax(-1) + 1) % classes
            temporal = torch.randn(10, 8, requires_grad=True)
            bank = self.bank(classes, True)
            loss, terms = temporal_geometry_transport_dkd(
                student, teacher, labels, temporal, bank, self.settings())
            _, original = prediction_distillation_dkd(student, teacher, labels, 2.)
            torch.testing.assert_close(terms['tckd_loss'], original['tckd_loss'], atol=0, rtol=0)
            new_grad = torch.autograd.grad(terms['tckd_loss'], student, retain_graph=True)[0]
            old_grad = torch.autograd.grad(original['tckd_loss'], student, retain_graph=True)[0]
            torch.testing.assert_close(new_grad, old_grad, atol=0, rtol=0)
            torch.testing.assert_close(loss, terms['tckd_loss'] + terms['transport_loss'])
            loss.backward()
            self.assertTrue(torch.isfinite(student.grad).all())
            self.assertIsNone(teacher.grad)
            self.assertIsNone(temporal.grad)
            self.assertIsNone(bank['prototypes'].grad)
            self.assertNotIn('conditional_distribution_loss', terms)
            self.assertNotIn('nckd_loss', terms)

    def test_matching_is_pointwise_not_invariant_to_swapping_student_epochs(self):
        # 两片段同标签、同目标概率，但非目标概率不同。交换学生两行必须受到惩罚。
        probability = torch.tensor([[.7, .2, .05, .03, .02], [.7, .02, .03, .05, .2]])
        teacher = probability.log() * 2.
        labels = torch.zeros(2, dtype=torch.long)
        temporal = torch.randn(2, 8)
        bank = self.bank()
        equal, a = temporal_geometry_transport_dkd(teacher.clone(), teacher, labels, temporal, bank, self.settings())
        swapped, b = temporal_geometry_transport_dkd(teacher.flip(0), teacher, labels, temporal, bank, self.settings())
        self.assertLess(float(equal), 1e-6)
        self.assertLess(float(b['tckd_loss']), 1e-6)
        self.assertGreater(float(b['transport_loss']), .01)
        self.assertGreater(float(swapped), float(equal))
        repeated, _ = temporal_geometry_transport_dkd(
            teacher.flip(0).repeat(2, 1), teacher.repeat(2, 1), labels.repeat(2),
            temporal.repeat(2, 1), bank, self.settings())
        torch.testing.assert_close(repeated, swapped)

    def test_bank_uses_complete_training_context_and_has_separate_cache_and_rng(self):
        teacher = paired.PairedDistillationTests().model(teacher=True).eval().requires_grad_(False)
        generator = torch.Generator().manual_seed(23)
        rows = []
        for _ in range(4):
            row = {key: torch.randn(5, *shape, generator=generator) for key, shape in teacher.input_shapes.items()}
            row.update(length=5, labels=torch.arange(5))
            rows.append(row)
        rows[-1]['length'] = 3
        rows[-1]['labels'][3:] = -100
        for key in teacher.input_shapes:
            rows[-1][key][3:] = float('nan')
        snapshot = dict(provenance={'sha256': 'fixed_teacher'},
                        normalization={key: dict(mean=0., std=1.) for key in teacher.input_shapes},
                        model_args={'feature_dim': 8, 'temporal_module': 'local_global', 'local_kernel_size': 3},
                        class_names=teacher.class_names)
        split = dict(fold=0, train=['train.npz'], val=['val.npz'], test=['test.npz'],
                     data_sha256={'train.npz': 'train', 'val.npz': 'val', 'test.npz': 'test'})
        original = {key: value.clone() for key, value in teacher.state_dict().items()}
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            cfg = dict(dataset='edf20', sequence_length=5, batch_size=2, num_workers=0,
                       output_dir=temp, seed=2024, distillation=self.settings())
            rng = capture_rng({})
            with patch('training.temporal_geometry.SleepDataset', return_value=rows) as factory, \
                 patch.object(teacher, 'encode_temporal', wraps=teacher.encode_temporal) as temporal:
                bank = prepare_temporal_geometry_bank(cfg, teacher, snapshot, split, torch.device('cpu'))
            self.assertEqual(factory.call_args.args[0], split['train'])
            self.assertIsNone(factory.call_args.kwargs['missing'])
            self.assertEqual(temporal.call_count, 2)
            self.assertEqual(bank['class_counts'], [4, 4, 4, 3, 3])
            self.assertEqual(tuple(bank['prototypes'].shape), (15, 8))
            self.assertEqual(bank['identity']['feature_stage'], TEMPORAL_GEOMETRY_STAGE)
            torch.testing.assert_close(capture_rng({})['torch'], rng['torch'], atol=0, rtol=0)
            with patch('training.prototypes.SleepDataset', return_value=rows):
                pgfd = prepare_bank(cfg, teacher, snapshot, split, torch.device('cpu'))
            self.assertNotEqual(bank['key'], pgfd['key'])
            self.assertTrue((Path(temp) / 'prototype_cache').is_dir())
            self.assertTrue((Path(temp) / 'temporal_geometry_cache').is_dir())
            self.assertGreater(float((bank['prototypes'] - pgfd['prototypes']).abs().sum()), .01)
            with self.assertRaises(ValueError):
                validate_bank(pgfd, temporal_geometry_identity(cfg, snapshot, split))
            cfg['missing'] = {'rate': .5}
            with patch('training.temporal_geometry.build_temporal_geometry_bank', side_effect=AssertionError('reuse cache')):
                cached = prepare_temporal_geometry_bank(cfg, teacher, snapshot, split, torch.device('cpu'))
            torch.testing.assert_close(cached['prototypes'], bank['prototypes'], atol=0, rtol=0)
            for path in (Path(temp) / 'temporal_geometry_cache').glob('*.pt'):
                path.unlink()
            with patch('training.temporal_geometry.build_temporal_geometry_bank', side_effect=AssertionError('reuse saved bank')):
                restored = prepare_temporal_geometry_bank(cfg, teacher, snapshot, split, torch.device('cpu'), bank)
            self.assertEqual(restored['key'], bank['key'])
            changed = copy.deepcopy(split)
            changed['data_sha256']['train.npz'] = 'changed'
            with self.assertRaises(ValueError):
                prepare_temporal_geometry_bank(cfg, teacher, snapshot, changed, torch.device('cpu'), bank)
        for key, value in teacher.state_dict().items():
            torch.testing.assert_close(value, original[key], atol=0, rtol=0)

    def test_paired_engine_matches_manual_gradient_and_teacher_runs_once_on_five_datasets(self):
        helper = paired.PairedDistillationTests()
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            torch.manual_seed(37)
            model = helper.model(dataset)
            manual = copy.deepcopy(model)
            teacher = helper.model(dataset, teacher=True).eval().requires_grad_(False)
            state = {key: value.clone() for key, value in teacher.state_dict().items()}
            batch = helper.batch(model)
            valid = batch['labels'] != -100
            settings = self.settings()
            pgfd = self.bank(model.num_classes, True)
            geometry = self.bank(model.num_classes, True)
            criterion = nn.CrossEntropyLoss(weight=torch.arange(1, model.num_classes + 1).float())
            out = helper.forward(manual, batch, paired_views=True)
            with torch.no_grad():
                target = teacher({key: batch[key] for key in teacher.input_shapes}, lengths=batch['length'],
                                 return_details=True, return_temporal_features=True)
            expected = sum(criterion(view['logits'][valid], batch['labels'][valid]) + distillation_losses(
                view, target, valid, settings, batch['labels'], pgfd, criterion.weight, geometry)[0]
                for view in (out, out['paired'])) / 2
            expected.backward()
            torch.nn.utils.clip_grad_norm_(manual.parameters(), 5., error_if_nonfinite=True)
            with patch.object(teacher, 'forward', wraps=teacher.forward) as forward, \
                 patch.object(teacher.temporal, 'forward', wraps=teacher.temporal.forward) as temporal:
                metrics, _, _ = run_epoch(model, [batch], criterion, torch.device('cpu'),
                                         torch.optim.SGD(model.parameters(), lr=0.), teacher_model=teacher,
                                         distillation_config=settings, prototype_bank=pgfd, geometry_bank=geometry)
            self.assertEqual(forward.call_count, 1)
            self.assertEqual(temporal.call_count, 1)
            self.assertTrue(forward.call_args.kwargs['return_temporal_features'])
            self.assertNotIn('return_modal_features', forward.call_args.kwargs)
            self.assertAlmostEqual(metrics['loss'], float(expected.detach()), places=5)
            for actual, wanted in zip(model.parameters(), manual.parameters()):
                if actual.grad is not None:
                    torch.testing.assert_close(actual.grad, wanted.grad, atol=3e-6, rtol=3e-4)
            self.assertNotIn('conditional_distribution_loss', metrics)
            self.assertEqual(metrics['distillation_epochs'], 5)
            self.assertIsNone(pgfd['prototypes'].grad)
            self.assertIsNone(geometry['prototypes'].grad)
            for key, value in teacher.state_dict().items():
                torch.testing.assert_close(value, state[key], atol=0, rtol=0)
            self.assertTrue(all(parameter.grad is None for parameter in teacher.parameters()))
            with patch.object(teacher, 'forward', side_effect=AssertionError('student-only evaluation')):
                evaluation, _, _ = run_epoch(model, [batch], criterion, torch.device('cpu'), teacher_model=teacher)
            self.assertNotIn('transport_loss', evaluation)

    def test_nan_padding_and_empty_valid_set_do_not_enter_either_loss(self):
        valid = torch.tensor([[True, True, False]])
        student_logits = torch.randn(1, 3, 5, requires_grad=True)
        student_feature = torch.randn(1, 3, 8, requires_grad=True)
        teacher_logits = torch.randn(1, 3, 5, requires_grad=True)
        teacher_feature = torch.randn(1, 3, 8, requires_grad=True)
        teacher_temporal = torch.randn(1, 3, 8, requires_grad=True)
        with torch.no_grad():
            for value in (student_logits, student_feature, teacher_logits, teacher_feature, teacher_temporal):
                value[:, 2] = float('nan')
        student = dict(logits=student_logits, features=student_feature)
        teacher = dict(logits=teacher_logits, features=teacher_feature, temporal_features=teacher_temporal)
        labels = torch.tensor([[0, 1, -100]])
        loss, _ = distillation_losses(student, teacher, valid, self.settings(), labels,
                                     self.bank(), geometry_bank=self.bank())
        loss.backward()
        self.assertTrue(torch.isfinite(student_logits.grad).all())
        self.assertEqual(float(student_logits.grad[:, 2].abs().sum()), 0.)
        self.assertIsNone(teacher_temporal.grad)
        empty, terms = distillation_losses(student, teacher, torch.zeros_like(valid), self.settings())
        self.assertEqual(float(empty.detach()), 0.)
        self.assertTrue(all(float(value.detach()) == 0. for value in terms.values()))

    def test_legacy_names_metadata_and_validation_identify_the_temporal_stage(self):
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            cfg = read_legacy_student_config(ROOT / f'configs/{dataset}_student.json')
            cfg['distillation'] = self.settings()
            self.assertEqual(cfg['distillation']['prediction_variant'], TEMPORAL_TRANSPORT_VARIANT)
            self.assertEqual(prediction_name(cfg), 'TDPD')
            self.assertEqual(cfg['distillation']['feature_weight'], .1)
            self.assertNotIn('distribution_weight', cfg['distillation'])
            self.assertIn('student_PairedMask_TDPD_CAFD',
                          train.new_run_directory(cfg, 'both', 'same').parts)
            metadata = input_metadata(cfg, cfg['model'])
            self.assertIn('-TDPD-CAFD-', metadata['method'])
            legacy = copy.deepcopy(cfg)
            legacy['distillation'].pop('prediction_name')
            self.assertEqual(prediction_name(legacy), 'CGTD-PostTemporal')
            self.assertIn('student_PairedMask_CGTD_PostTemporal_CAFD',
                          train.new_run_directory(legacy, 'both', 'same').parts)
            self.assertEqual(metadata['prediction_geometry_stage'], TEMPORAL_GEOMETRY_STAGE)
            self.assertEqual(metadata['distillation_feature_stage'], 'after_fusion_before_temporal')
            self.assertEqual(metadata['prediction_geometry_condition'], 'complete_modalities_shared_by_views')
            self.assertNotIn('prediction_grouping', metadata)
            self.assertEqual(metadata['prediction_target'], 'original_tckd')
            for key, value in (('geometry_temperature', 0), ('transport_beta', -1),
                               ('sinkhorn_iterations', 0), ('transport_probability_floor', 1)):
                invalid = copy.deepcopy(cfg)
                invalid['distillation'][key] = value
                with self.assertRaises(ValueError):
                    validate_training_config(invalid)
