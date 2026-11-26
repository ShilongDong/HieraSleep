"""回读头的掩码隔离、片段隔离以及旧教师权重兼容性。"""
import unittest
from unittest.mock import patch

import torch

from models.local_readout import ClassLocalReadout
from models.sleepnet import SleepNet
from training.distillation import initialize_student_from_teacher


class LocalReadoutTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(2024)

    def test_readout_uses_observed_tokens_from_the_same_epoch(self):
        head = ClassLocalReadout(8, 5, dropout=0.)
        with torch.no_grad():
            head.correction.weight.normal_()
        temporal = torch.randn(2, 8)
        tokens = [torch.randn(2, length, 8, requires_grad=True) for length in (4, 6, 3)]
        available = torch.tensor([[True, False, True], [False, True, False]])
        embeddings = torch.randn(1, 3, 8)
        output = head(temporal, tokens, available, embeddings)
        changed = [local.detach().clone() for local in tokens]
        for column, local in enumerate(changed):
            local[~available[:, column]] = float('nan')
        torch.testing.assert_close(head(temporal, changed, available, embeddings), output)
        changed[1][1] = torch.randn_like(changed[1][1])
        updated = head(temporal, changed, available, embeddings)
        torch.testing.assert_close(updated[0], output[0])
        self.assertGreater(float((updated[1] - output[1]).detach().norm()), 0.)
        self.assertEqual(output.shape, (2, 5))
        output.square().sum().backward()
        self.assertGreater(float(head.class_queries.grad.norm()), 0.)
        for column, local in enumerate(tokens):
            torch.testing.assert_close(local.grad[~available[:, column]],
                                       torch.zeros_like(local.grad[~available[:, column]]))
            self.assertGreater(float(local.grad[available[:, column]].norm()), 0.)

    def test_student_starts_at_base_logits_and_shares_encoding_across_views(self):
        for dataset in ('edf20', 'ucd', 'mhr'):
            with self.subTest(dataset=dataset):
                args = dict(dataset=dataset, feature_dim=8, num_heads=1, feedforward_dim=16,
                            dropout=0., temporal_module='local_global')
                teacher = SleepNet(**args, auxiliary_classification=True).eval()
                student = SleepNet(**args, architecture='resnet_perceiver_student',
                                   apply_modality_mask=True, local_readout=True).eval()
                base = SleepNet(**args, architecture='resnet_perceiver_student', apply_modality_mask=True).eval()
                initialize_student_from_teacher(student, teacher)
                initialize_student_from_teacher(base, teacher)
                waves = {key: torch.randn(1, 3, *shape) for key, shape in student.input_shapes.items()}
                count = len(waves)
                mask = torch.ones(1, 3, count)
                mask[0, 0, 1:] = 0
                mask[0, 2] = 0
                with torch.no_grad(), patch.object(student, 'encode_modalities', wraps=student.encode_modalities) as encode:
                    actual = student(waves, lengths=[2], modality_mask=mask, paired_views=True, return_details=True)
                    expected = base(waves, lengths=[2], modality_mask=mask, paired_views=True, return_details=True)
                encode.assert_called_once()
                torch.testing.assert_close(actual['logits'], expected['logits'], rtol=0, atol=0)
                torch.testing.assert_close(actual['paired']['logits'], expected['paired']['logits'], rtol=0, atol=0)
                torch.testing.assert_close(actual['features'], expected['features'], rtol=0, atol=0)
                with torch.no_grad():
                    student.local_readout.correction.weight.normal_()
                    result = student(waves, lengths=[2], modality_mask=mask)
                self.assertEqual(result.shape, (1, 3, len(student.class_names)))
                self.assertGreater(float((result - actual['logits']).norm()), 0.)
                torch.testing.assert_close(result[0, 2], torch.zeros_like(result[0, 2]))
