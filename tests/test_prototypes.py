"""固定多原型：监督定义、训练集隔离、随机状态、A/B梯度与整轮日志。"""
import contextlib
from concurrent.futures import ThreadPoolExecutor
import copy
import io
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tests import test_paired_distillation as paired_tests
from training.checkpoints import capture_rng
from training.distillation import distillation_losses, split_identity
from training.engine import run_epoch
from training.prototypes import prepare_bank, identity_key, prototype_relation_loss
from utils.config import PROTOTYPE_VARIANT, PAIRED_TRAINING_VIEWS


class PrototypeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def settings(self):
        return dict(prediction_variant='dkd_v1', dkd_alpha=1., dkd_beta=1., temperature=2.,
                    prediction_weight=1., feature_weight=.1, feature_variant=PROTOTYPE_VARIANT,
                    prototype_temperature=.2, prototypes_per_class=3, training_views=PAIRED_TRAINING_VIEWS)

    def bank(self, width=8, classes=5, requires_grad=False):
        generator = torch.Generator().manual_seed(170)
        return dict(prototypes=torch.randn(classes * 3, width, generator=generator, requires_grad=requires_grad),
                    class_ids=torch.arange(classes).repeat_interleave(3))




    def test_forward_kl_class_weighting_and_no_teacher_or_bank_gradient(self):
        torch.manual_seed(13)
        student = torch.randn(7, 8, requires_grad=True)
        teacher = torch.randn(7, 8, requires_grad=True)
        bank = self.bank(requires_grad=True)
        labels = torch.tensor([0, 2, 2, 2, 1, 4, 0])
        weights = torch.tensor([1., 3., .5, 2., 1.5])
        loss, terms = prototype_relation_loss(student, teacher, labels, bank, .2, weights)
        centers = F.normalize(bank['prototypes'].detach(), dim=-1)
        log_s = (F.normalize(student, dim=-1) @ centers.T / .2).log_softmax(-1)
        log_t = (F.normalize(teacher.detach(), dim=-1) @ centers.T / .2).log_softmax(-1)
        per_sample = (log_t.exp() * (log_t - log_s)).sum(-1)
        expected = (weights[labels] * per_sample).sum() / weights[labels].sum()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertGreater(float(student.grad.norm()), 0.)
        self.assertIsNone(teacher.grad)
        self.assertIsNone(bank['prototypes'].grad)
        self.assertTrue(all(torch.isfinite(value) for value in terms.values()))
        self.assertTrue(0 <= float(terms['prototype_teacher_class_mass']) <= 1)

    def test_identical_single_zero_and_batch_repetition_are_finite(self):
        teacher = torch.randn(5, 8)
        bank = self.bank()
        labels = torch.arange(5)
        for target in (teacher, torch.zeros_like(teacher), teacher[:1]):
            student = target.clone().requires_grad_()
            loss, _ = prototype_relation_loss(student, target, labels[:len(target)], bank, .2)
            self.assertLess(abs(float(loss.detach())), 1e-6)
            loss.backward()
            self.assertTrue(torch.isfinite(student.grad).all())
        original = torch.randn(5, 8).requires_grad_()
        expected, _ = prototype_relation_loss(original, teacher, labels, bank, .2)
        expected.backward()
        repeated = original.detach().repeat(4, 1).requires_grad_()
        actual, _ = prototype_relation_loss(repeated, teacher.repeat(4, 1), labels.repeat(4), bank, .2)
        actual.backward()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(repeated.grad.reshape(4, 5, 8).sum(0), original.grad)

    def test_padding_never_enters_prototype_loss_and_old_mse_is_absent(self):
        valid = torch.tensor([[True, True], [True, False]])
        labels = torch.tensor([[0, 1], [4, -100]])
        student = dict(logits=torch.randn(2, 2, 5, requires_grad=True),
                       features=torch.randn(2, 2, 8, requires_grad=True))
        teacher = {key: torch.randn_like(value, requires_grad=True) for key, value in student.items()}
        bank, settings = self.bank(), self.settings()
        expected, terms = distillation_losses(student, teacher, valid, settings, labels, bank)
        self.assertNotIn('cafd_loss', terms)
        self.assertNotIn('feature_mse', terms)
        changed_s = {key: value.detach().clone() for key, value in student.items()}
        changed_t = {key: value.detach().clone() for key, value in teacher.items()}
        for values in (changed_s, changed_t):
            for value in values.values(): value[~valid] = float('nan')
        actual, _ = distillation_losses(changed_s, changed_t, valid, settings, labels, bank)
        torch.testing.assert_close(actual, expected)
        expected.backward()
        self.assertTrue(all(value.grad is None for value in teacher.values()))
        self.assertTrue(all(float(value.grad[~valid].abs().sum()) == 0 for value in student.values()))
        zero, empty = distillation_losses(changed_s, changed_t, torch.zeros_like(valid), settings, labels, bank)
        self.assertEqual(float(zero), 0.)
        self.assertTrue(all(float(value) == 0 for value in empty.values()))

    def test_paired_views_share_teacher_and_bank_and_receive_expected_gradients(self):
        fixture = paired_tests.PairedDistillationTests()
        torch.manual_seed(12)
        student, teacher = fixture.model(), fixture.model(teacher=True).eval().requires_grad_(False)
        reference = copy.deepcopy(student)
        bank, settings, batch = self.bank(), self.settings(), fixture.batch(student)
        valid = batch['labels'] != -100
        criterion = nn.CrossEntropyLoss(weight=torch.tensor([1., 3., .5, 2., 1.5]))
        output = fixture.forward(reference, batch, paired_views=True)
        with torch.no_grad():
            target = teacher({k: batch[k] for k in teacher.input_shapes}, lengths=batch['length'], return_details=True)
        losses = []
        for view in (output, output['paired']):
            auxiliary, _ = distillation_losses(view, target, valid, settings, batch['labels'], bank, criterion.weight)
            losses.append(criterion(view['logits'][valid], batch['labels'][valid]) + auxiliary)
        expected = sum(losses) / 2
        expected.backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 5.)
        before = {key: value.clone() for key, value in teacher.state_dict().items()}
        with patch.object(teacher, 'forward', wraps=teacher.forward) as teacher_forward:
            metrics, _, _ = run_epoch(student, [batch], criterion, torch.device('cpu'),
                                     torch.optim.SGD(student.parameters(), lr=0), teacher_model=teacher,
                                     distillation_config=settings, prototype_bank=bank)
        self.assertEqual(teacher_forward.call_count, 1)
        self.assertAlmostEqual(metrics['loss'], float(expected.detach()), places=6)
        self.assertAlmostEqual(metrics['prototype_loss'],
                               (metrics['factual_prototype_loss'] + metrics['paired_prototype_loss']) / 2, places=6)
        self.assertEqual(metrics['epochs'], int(valid.sum()))
        self.assertNotIn('cafd_loss', metrics)
        for name, value in student.named_parameters():
            torch.testing.assert_close(value.grad, dict(reference.named_parameters())[name].grad, atol=1e-6, rtol=1e-5)
        for name, value in teacher.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    def test_epoch_prototype_logs_use_class_weight_denominator_not_epoch_count(self):
        fixture = paired_tests.PairedDistillationTests()
        student, teacher = fixture.model(), fixture.model(teacher=True).eval().requires_grad_(False)
        bank, settings = self.bank(), self.settings()
        settings.pop('training_views')
        batches = [fixture.batch(student), fixture.batch(student)]
        batches[0]['labels'][:] = 0
        batches[0]['labels'][1, 2] = -100
        batches[1]['labels'][:] = 1
        batches[1]['labels'][1, 2] = -100
        weights = torch.tensor([1., 8., 2., 3., 4.])
        criterion = nn.CrossEntropyLoss(weight=weights)
        values, denominators = [], []
        student.train()
        with torch.no_grad():
            for batch in batches:
                valid = batch['labels'] != -100
                details = fixture.forward(student, batch, return_details=True)
                target = teacher({k: batch[k] for k in teacher.input_shapes}, lengths=batch['length'], return_details=True)
                _, terms = distillation_losses(details, target, valid, settings, batch['labels'], bank, weights)
                values.append(float(terms['prototype_loss']))
                denominators.append(float(weights[batch['labels'][valid]].sum()))
        metrics, _, _ = run_epoch(student, batches, criterion, torch.device('cpu'),
                                 torch.optim.SGD(student.parameters(), lr=0), teacher_model=teacher,
                                 distillation_config=settings, prototype_bank=bank)
        expected = sum(v * n for v, n in zip(values, denominators)) / sum(denominators)
        self.assertAlmostEqual(metrics['prototype_loss'], expected, places=6)
        self.assertGreater(abs(expected - sum(values) / 2), 1e-5)
        self.assertAlmostEqual(metrics['loss'], metrics['classification_loss']
                               + metrics['weighted_prediction_distillation_loss'] + metrics['weighted_prototype_loss'], places=6)

    def test_bank_uses_only_complete_training_data_and_cache_preserves_rng(self):
        teacher = paired_tests.PairedDistillationTests().model(teacher=True).eval().requires_grad_(False)
        dataset = []
        generator = torch.Generator().manual_seed(19)
        for _ in range(4):
            example = {k: torch.randn(5, *shape, generator=generator) for k, shape in teacher.input_shapes.items()}
            example.update(length=5, labels=torch.arange(5))
            dataset.append(example)
        # 填充的标签和波形即使无效，也必须被排除。
        dataset[-1]['length'] = 3
        dataset[-1]['labels'][3:] = -100
        for key in teacher.input_shapes: dataset[-1][key][3:] = float('nan')
        stats = {key: dict(mean=0., std=1.) for key in teacher.input_shapes}
        split = dict(fold=0, train=['train.npz'], val=['validation.npz'], test=['test.npz'],
                     data_sha256={'train.npz': 'trainhash', 'validation.npz': 'valhash', 'test.npz': 'testhash'})
        snapshot = dict(provenance={'sha256': 'teacherhash'}, normalization=stats,
                        model_args={'feature_dim': 8}, class_names=teacher.class_names)
        before_model = {key: value.clone() for key, value in teacher.state_dict().items()}
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            cfg = dict(dataset='edf20', output_dir=temp, sequence_length=5, batch_size=2,
                       seed=2024, num_workers=0, distillation=self.settings(), missing={'rate': .1})
            rng = capture_rng({})
            with patch('training.prototypes.SleepDataset', return_value=dataset) as dataset_factory, \
                 patch.object(teacher.temporal, 'forward', side_effect=AssertionError('原型必须在时序模块前提取')):
                first = prepare_bank(cfg, teacher, snapshot, split, torch.device('cpu'))
            self.assertEqual(dataset_factory.call_args.args[0], split['train'])
            self.assertIsNone(dataset_factory.call_args.kwargs['missing'])
            self.assertEqual(first['class_counts'], [4, 4, 4, 3, 3])
            self.assertEqual(tuple(first['prototypes'].shape), (15, 8))
            self.assertEqual(set(first['identity']['train_sha256']), {'train.npz'})
            after = capture_rng({})
            self.assertEqual(rng['python'], after['python'])
            self.assertEqual(rng['numpy'], after['numpy'])
            torch.testing.assert_close(rng['torch'], after['torch'], rtol=0, atol=0)
            for a, b in zip(rng['cuda'], after['cuda']): torch.testing.assert_close(a, b, rtol=0, atol=0)
            cfg['missing']['rate'] = .5
            with patch('training.prototypes.build_bank', side_effect=AssertionError('不同缺失率应复用同一库')):
                second = prepare_bank(cfg, teacher, snapshot, split, torch.device('cpu'))
            torch.testing.assert_close(first['prototypes'], second['prototypes'], rtol=0, atol=0)
            self.assertEqual(first['key'], second['key'])
            for path in (Path(temp) / 'prototype_cache').glob('*.pt'): path.unlink()
            with patch('training.prototypes.build_bank', side_effect=AssertionError('续训应使用检查点内原型')):
                restored = prepare_bank(cfg, teacher, snapshot, split, torch.device('cpu'), saved_bank=first)
            self.assertEqual(first['key'], restored['key'])
            changed = copy.deepcopy(snapshot); changed['provenance']['sha256'] = 'different_teacher'
            with self.assertRaisesRegex(ValueError, '原型库与当前教师'):
                prepare_bank(cfg, teacher, changed, split, torch.device('cpu'), saved_bank=first)
        for key, value in teacher.state_dict().items():
            torch.testing.assert_close(value, before_model[key], rtol=0, atol=0)

    def test_teacher_split_relocation_preserves_hash_and_subject_checks(self):
        original = dict(fold=0, train=[r'E:\old\SC4001E0.npz'], val=[r'E:\old\SC4011E0.npz'],
                        test=[r'E:\old\SC4021E0.npz'], permutation_path=r'E:\old\r_permute_20.npy',
                        data_sha256={r'E:\old\SC4001E0.npz': 'a', r'E:\old\SC4011E0.npz': 'b',
                                     r'E:\old\SC4021E0.npz': 'c'}, subjects={'train': ['400'], 'val': ['401'], 'test': ['402']})
        moved = copy.deepcopy(original)
        for key in ('train', 'val', 'test'):
            moved[key] = [p.replace('E:\\old\\', '/mnt/data/').replace('\\', '/') for p in moved[key]]
        moved['data_sha256'] = {p.replace('E:\\old\\', '/mnt/data/').replace('\\', '/'): v
                                for p, v in moved['data_sha256'].items()}
        moved['permutation_path'] = '/mnt/data/r_permute_20.npy'
        self.assertEqual(split_identity(original), split_identity(moved))
        moved['data_sha256']['/mnt/data/SC4001E0.npz'] = 'changed'
        self.assertNotEqual(split_identity(original), split_identity(moved))

    def test_parallel_missing_rates_build_each_bank_only_once(self):
        snapshot = dict(provenance={'sha256': 'same_teacher'}, normalization={},
                        model_args={'feature_dim': 8}, class_names=['W', 'N1', 'N2', 'N3', 'REM'])
        split = dict(fold=0, train=['train.npz'], data_sha256={'train.npz': 'same_data'})

        def slow_build(teacher, dataset, identity, device, workers):
            time.sleep(.15)
            return dict(identity=identity, key=identity_key(identity),
                        prototypes=F.normalize(torch.arange(120, dtype=torch.float32).reshape(15, 8), dim=-1),
                        class_ids=torch.arange(5).repeat_interleave(3), class_counts=[10] * 5)

        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            cfg = dict(dataset='edf20', output_dir=temp, sequence_length=25, batch_size=16,
                       seed=2024, num_workers=0, distillation=self.settings(), missing={'rate': .1})
            other = copy.deepcopy(cfg); other['missing']['rate'] = .5
            with patch('training.prototypes.SleepDataset', return_value=[]), \
                 patch('training.prototypes.build_bank', side_effect=slow_build) as builder:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    tasks = [pool.submit(prepare_bank, value, None, snapshot, split, torch.device('cpu'))
                             for value in (cfg, other)]
                    banks = [task.result(timeout=10) for task in tasks]
            self.assertEqual(builder.call_count, 1)
            torch.testing.assert_close(banks[0]['prototypes'], banks[1]['prototypes'], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
