"""条件点集蒸馏的独立公式、梯度、分组语义、配对路径和旧协议兼容检查。"""
import copy
import unittest
from unittest.mock import patch

import torch
from torch import nn

import train
from tests.legacy_config import read_legacy_student_config
from tests import test_paired_distillation as paired_tests
from tests import test_prototypes as prototype_tests
from training.cdpd import cdpd_distillation, conditional_sinkhorn_divergence
from training.conditions import input_metadata
from training.distillation import distillation_losses, prediction_distillation_dkd
from training.engine import run_epoch
from utils.config import CDPD_VARIANT, PROTOTYPE_VARIANT, ROOT, read_config, validate_training_config


def reference_ot(a, b, epsilon):
    """小点集的普通交替缩放，保留迭代图作独立自动微分参照。"""
    cost = (a[:, None] - b[None, :]).square().sum(-1)
    kernel = -cost / epsilon
    log_mass = -torch.tensor(float(len(a)), dtype=a.dtype).log()
    u, v = torch.zeros_like(a[:, 0]), torch.zeros_like(b[:, 0])
    for _ in range(200):
        u = log_mass - (kernel + v[None]).logsumexp(-1)
        v = log_mass - (kernel + u[:, None]).logsumexp(-2)
    log_plan = u[:, None] + v[None] + kernel
    plan = log_plan.exp()
    return (plan * cost).sum() + epsilon * (plan * (log_plan - 1.)).sum()


def reference_groups(teacher, student, groups, epsilon):
    value = student.sum() * 0.
    for group in groups.unique(dim=0):
        selected = (groups == group).all(-1)
        a, b = teacher.detach()[selected], student[selected]
        divergence = reference_ot(a, b, epsilon) - .5 * reference_ot(a, a, epsilon) - .5 * reference_ot(b, b, epsilon)
        value = value + selected.double().mean() * divergence
    return value


class CDPDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def settings(self):
        settings = read_legacy_student_config(ROOT / 'configs/edf20_student.json')['distillation']
        settings.pop('modal_distillation', None)
        # 显式保留旧CDPD+PGFD协议，不随默认CAFD配置切换被测目标。
        settings.update(prediction_variant=CDPD_VARIANT, target_weight=1., distribution_weight=1.,
                        feature_variant=PROTOTYPE_VARIANT, feature_weight=.5, prototype_temperature=.2,
                        prototypes_per_class=3, sinkhorn_epsilon=.2, sinkhorn_iterations=1000,
                        sinkhorn_tolerance=1e-6)
        for key in ('dkd_alpha', 'transport_beta', 'geometry_temperature', 'transport_probability_floor'):
            settings.pop(key, None)
        return settings

    def test_original_tckd_and_gradient_are_bit_identical_and_teacher_is_stopped(self):
        torch.manual_seed(7)
        for modalities, classes in ((2, 3), (2, 5), (3, 5)):
            student = torch.randn(15, classes, requires_grad=True)
            teacher = torch.randn_like(student, requires_grad=True)
            labels = (teacher.detach().argmax(-1) + 1) % classes
            available = torch.ones(15, modalities, dtype=torch.bool)
            available[::2, 0] = False
            loss, terms = cdpd_distillation(student, teacher, labels, available, self.settings())
            _, previous = prediction_distillation_dkd(student, teacher, labels, 2.)
            torch.testing.assert_close(terms['tckd_loss'], previous['tckd_loss'], atol=0, rtol=0)
            actual = torch.autograd.grad(terms['tckd_loss'], student, retain_graph=True)[0]
            expected = torch.autograd.grad(previous['tckd_loss'], student, retain_graph=True)[0]
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            torch.testing.assert_close(loss, terms['tckd_loss'] + terms['conditional_distribution_loss'])
            loss.backward()
            self.assertTrue(torch.isfinite(student.grad).all())
            self.assertIsNone(teacher.grad)
            self.assertNotIn('nckd_loss', terms)

    def test_block_matching_equals_independent_group_objective_and_unrolled_gradients(self):
        torch.manual_seed(11)
        teacher = torch.randn(6, 4, dtype=torch.double).softmax(-1).requires_grad_()
        student = torch.randn(6, 4, dtype=torch.double).softmax(-1).requires_grad_()
        groups = torch.tensor([[0, 1, 0], [0, 1, 0], [1, 1, 0], [1, 1, 0], [1, 1, 0], [1, 0, 1]])
        value, info = conditional_sinkhorn_divergence(teacher, student, groups, tolerance=1e-12)
        reference = reference_groups(teacher, student, groups, .2)
        torch.testing.assert_close(value, reference, atol=1e-10, rtol=1e-8)
        gradient = torch.autograd.grad(value, student, retain_graph=True)[0]
        expected = torch.autograd.grad(reference, student)[0]
        torch.testing.assert_close(gradient, expected, atol=1e-8, rtol=1e-6)
        value.backward()
        self.assertIsNone(teacher.grad)
        self.assertEqual(info['group_count'], 3)
        self.assertAlmostEqual(float(info['singleton_fraction']), 1. / 6)

    def test_cost_coordinate_gradient_matches_finite_differences(self):
        torch.manual_seed(13)
        teacher = torch.randn(4, 3, dtype=torch.double).softmax(-1)
        student = torch.randn(4, 3, dtype=torch.double).softmax(-1).requires_grad_()
        groups = torch.tensor([[0, 1], [0, 1], [0, 1], [1, 0]])
        settings = dict(tolerance=1e-12, max_iterations=2000)
        loss, _ = conditional_sinkhorn_divergence(teacher, student, groups, **settings)
        gradient = torch.autograd.grad(loss, student)[0]
        for row, col in ((0, 0), (2, 1), (3, 2)):
            plus, minus = student.detach().clone(), student.detach().clone()
            plus[row, col] += 1e-5
            minus[row, col] -= 1e-5
            up = conditional_sinkhorn_divergence(teacher, plus, groups, **settings)[0]
            down = conditional_sinkhorn_divergence(teacher, minus, groups, **settings)[0]
            self.assertAlmostEqual(float((up - down) / 2e-5), float(gradient[row, col]), places=7)

    def test_singleton_groups_are_not_discarded_or_given_equal_group_weight(self):
        teacher = torch.tensor([[.8, .2], [.2, .8], [.4, .6]], dtype=torch.double, requires_grad=True)
        student = torch.tensor([[.6, .4], [.3, .7], [.7, .3]], dtype=torch.double, requires_grad=True)
        groups = torch.tensor([[0, 1], [1, 0], [2, 1]])
        value, info = conditional_sinkhorn_divergence(teacher, student, groups)
        expected = (student - teacher.detach()).square().sum(-1).mean()
        torch.testing.assert_close(value, expected, atol=0, rtol=0)
        value.backward()
        torch.testing.assert_close(student.grad, 2 * (student.detach() - teacher.detach()) / 3)
        self.assertIsNone(teacher.grad)
        self.assertEqual(info['steps'], 0)
        self.assertEqual(float(info['singleton_fraction']), 1.)

    def test_permutations_cannot_cross_class_or_availability_and_inside_group_is_invariant(self):
        teacher = torch.tensor([[.9, .1], [.8, .2], [.2, .8], [.1, .9]], dtype=torch.double)
        groups = torch.tensor([[0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]])
        inside = teacher[[1, 0, 3, 2]]
        value, _ = conditional_sinkhorn_divergence(teacher, inside, groups, tolerance=1e-12)
        self.assertLess(abs(float(value)), 1e-10)
        outside = teacher[[2, 3, 0, 1]]
        bad, _ = conditional_sinkhorn_divergence(teacher, outside, groups)
        self.assertGreater(float(bad), .1)
        class_groups = torch.tensor([[0, 1], [0, 1], [1, 1], [1, 1]])
        class_bad, _ = conditional_sinkhorn_divergence(teacher, outside, class_groups)
        torch.testing.assert_close(bad, class_bad)

    def test_identical_extreme_and_repeated_points_have_finite_invariant_gradients(self):
        torch.manual_seed(17)
        teacher = torch.randn(5, 4, dtype=torch.double).softmax(-1)
        student = teacher.clone().requires_grad_()
        groups = torch.tensor([[0, 1], [0, 1], [0, 1], [1, 0], [1, 0]])
        equal, _ = conditional_sinkhorn_divergence(teacher, student, groups)
        equal.backward()
        self.assertEqual(float(equal.detach()), 0.)
        self.assertEqual(float(student.grad.abs().sum()), 0.)
        base = torch.randn(5, 4, dtype=torch.double).softmax(-1).requires_grad_()
        expected, _ = conditional_sinkhorn_divergence(teacher, base, groups, tolerance=1e-10)
        expected.backward()
        repeated = base.detach().repeat(3, 1).requires_grad_()
        actual, _ = conditional_sinkhorn_divergence(teacher.repeat(3, 1), repeated, groups.repeat(3, 1), tolerance=1e-10)
        actual.backward()
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-7)
        torch.testing.assert_close(repeated.grad.reshape(3, 5, 4).sum(0), base.grad, atol=1e-8, rtol=1e-6)
        for classes in (3, 5):
            logits = (torch.randn(18, classes) * 1e4).requires_grad_()
            labels = torch.arange(18) % classes
            value, _ = cdpd_distillation(logits, torch.randn_like(logits) * 1e4, labels,
                                          torch.ones(18, 2), self.settings())
            value.backward()
            self.assertTrue(torch.isfinite(value))
            self.assertTrue(torch.isfinite(logits.grad).all())

    def test_padding_and_empty_masks_never_enter_prediction_or_feature_losses(self):
        torch.manual_seed(19)
        valid = torch.tensor([[True, True, False]])
        student_logits = torch.randn(1, 3, 5, requires_grad=True)
        teacher_logits = torch.randn(1, 3, 5, requires_grad=True)
        student_features = torch.randn(1, 3, 8, requires_grad=True)
        teacher_features = torch.randn(1, 3, 8, requires_grad=True)
        for value in (student_logits, teacher_logits, student_features, teacher_features):
            with torch.no_grad(): value[~valid] = float('nan')
        student = dict(logits=student_logits, features=student_features,
                       available=torch.tensor([[[1, 0], [1, 0], [0, 0]]]))
        teacher = dict(logits=teacher_logits, features=teacher_features)
        bank = prototype_tests.PrototypeTests().bank(requires_grad=True)
        loss, _ = distillation_losses(student, teacher, valid, self.settings(),
                                     torch.tensor([[1, 1, -100]]), bank)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(student_logits.grad[~valid].abs().sum()), 0.)
        self.assertEqual(float(student_features.grad[~valid].abs().sum()), 0.)
        self.assertIsNone(teacher_logits.grad)
        self.assertIsNone(teacher_features.grad)
        self.assertIsNone(bank['prototypes'].grad)
        zero, terms = distillation_losses(student, teacher, torch.zeros_like(valid), self.settings())
        self.assertEqual(float(zero.detach()), 0.)
        self.assertTrue(all(float(v.detach()) == 0. for v in terms.values()))

    def test_paired_training_matches_manual_gradient_on_all_five_tasks_without_geometry(self):
        helper = paired_tests.PairedDistillationTests()
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            torch.manual_seed(23)
            model = helper.model(dataset)
            manual = copy.deepcopy(model)
            teacher = helper.model(dataset, teacher=True).eval().requires_grad_(False)
            before = {k: v.clone() for k, v in teacher.state_dict().items()}
            batch = helper.batch(model)
            batch['labels'] = torch.tensor([[0, 0, 1], [0, 0, -100]])
            valid = batch['labels'] != -100
            settings = self.settings()
            bank = prototype_tests.PrototypeTests().bank(classes=model.num_classes, requires_grad=True)
            criterion = nn.CrossEntropyLoss(weight=torch.arange(1, model.num_classes + 1).float())
            views = helper.forward(manual, batch, paired_views=True)
            with torch.no_grad():
                target = teacher({k: batch[k] for k in teacher.input_shapes}, lengths=batch['length'], return_details=True)
            expected = sum(criterion(v['logits'][valid], batch['labels'][valid]) +
                           distillation_losses(v, target, valid, settings, batch['labels'], bank, criterion.weight)[0]
                           for v in (views, views['paired'])) / 2
            expected.backward()
            torch.nn.utils.clip_grad_norm_(manual.parameters(), 5.)
            with patch.object(teacher, 'forward', wraps=teacher.forward) as forward:
                metrics, _, _ = run_epoch(model, [batch], criterion, torch.device('cpu'),
                    torch.optim.SGD(model.parameters(), lr=0.), teacher_model=teacher,
                    distillation_config=settings, prototype_bank=bank)
            forward.assert_called_once()
            self.assertNotIn('return_modal_features', forward.call_args.kwargs)
            self.assertAlmostEqual(metrics['loss'], float(expected.detach()), places=5)
            for p, q in zip(model.parameters(), manual.parameters()):
                if p.grad is not None: torch.testing.assert_close(p.grad, q.grad, atol=3e-6, rtol=3e-4)
            self.assertGreater(float(model.encoders[next(iter(model.encoders))].frontend.stem[0].weight.grad.norm()), 0.)
            for k, v in teacher.state_dict().items(): torch.testing.assert_close(v, before[k], atol=0, rtol=0)
            self.assertTrue(all(p.grad is None for p in teacher.parameters()))
            with patch.object(teacher, 'forward', side_effect=AssertionError('evaluation must use student only')):
                evaluation, _, _ = run_epoch(model, [batch], criterion, torch.device('cpu'), teacher_model=teacher)
            self.assertNotIn('conditional_distribution_loss', evaluation)

    def test_legacy_cdpd_protocol_and_output_names_remain_supported(self):
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            cfg = read_legacy_student_config(ROOT / f'configs/{dataset}_student.json')
            cfg['distillation'] = self.settings()
            self.assertEqual(cfg['distillation']['prediction_variant'], CDPD_VARIANT)
            self.assertEqual(cfg['distillation']['feature_weight'], .5)
            self.assertNotIn('geometry_temperature', cfg['distillation'])
            self.assertIn('student_PairedMask_CDPD_PGFD', train.new_run_directory(cfg, 'both', 'same').parts)
            metadata = input_metadata(cfg, cfg['model'])
            self.assertEqual(metadata['prediction_grouping'], 'true_class_and_available_modalities')
            self.assertEqual(metadata['prediction_target'], 'original_tckd')
            for key, value in (('target_weight', -1), ('distribution_weight', -1),
                               ('sinkhorn_epsilon', 0), ('sinkhorn_iterations', 0), ('sinkhorn_tolerance', float('nan'))):
                bad = copy.deepcopy(cfg)
                bad['distillation'][key] = value
                with self.assertRaises(ValueError): validate_training_config(bad)
