"""验证多尺度、重叠、局部性以及不同输入采样数下的时间token。"""
import unittest

import torch

from models.factory import build_model
from models.resnet_frontend import MultiScaleResidualFrontend


class ResidualFrontendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_input_length_and_channels_keep_aligned_temporal_tokens(self):
        for channels, samples, expected in ((1, 3000, 94), (3, 1500, 47), (1, 2999, 94)):
            model = MultiScaleResidualFrontend(channels, 16).eval()
            x = torch.randn(2, channels, samples)
            with torch.no_grad():
                shared = model.stem(x)
                outputs = [branch(shared) for branch in model.branches]
                tokens = model(x)
            self.assertEqual([out.shape[-1] for out in outputs], [expected] * 3)
            self.assertEqual(tuple(tokens.shape), (2, expected, 16))
            self.assertEqual(model.output_length(samples), expected)

    def test_branches_cover_distinct_overlapping_waveform_ranges(self):
        torch.manual_seed(15)
        model = MultiScaleResidualFrontend(1, 16).eval()
        spans = []
        for branch, receptive_field in zip(model.branches, model.receptive_fields):
            x = torch.randn(1, 1, 3000, requires_grad=True)
            out = branch(model.stem(x))
            center = out.shape[-1] // 2
            gradient = torch.autograd.grad(out[0, :, center].sum(), x)[0][0, 0]
            support = gradient.ne(0).nonzero().flatten()
            left, right = int(support.min()), int(support.max())
            span = right - left + 1
            spans.append(span)
            # MaxPool只对被选中的位置反传，实际梯度支持可以小于名义感受野。
            self.assertLessEqual(span, receptive_field)
            self.assertGreater(span, 100)
            self.assertGreater(span, model.output_stride)
            self.assertGreaterEqual(left, center * model.output_stride - receptive_field // 2)
            self.assertLessEqual(right, center * model.output_stride + receptive_field // 2)
            # 池化选择可能随扰动变化；在名义感受野以外修改输入验证局部性。
            safe = x.detach().clone()
            lo = center * model.output_stride - receptive_field // 2
            hi = center * model.output_stride + receptive_field // 2 + 1
            safe[:, :, :lo] = 999
            safe[:, :, hi:] = -999
            with torch.no_grad():
                torch.testing.assert_close(branch(model.stem(safe))[0, :, center], out[0, :, center])
        self.assertLess(spans[0], spans[1])
        self.assertLess(spans[1], spans[2])

    def test_stem_and_every_residual_branch_receive_finite_gradients(self):
        model = MultiScaleResidualFrontend(1, 16, delayed_pool=True)
        out = model(torch.randn(2, 1, 3000))
        (out * torch.randn_like(out)).sum().backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        for branch in model.branches:
            self.assertGreater(float(branch[0].conv1.weight.grad.abs().sum()), 0.)

    def test_delayed_pool_keeps_first_block_at_higher_temporal_resolution(self):
        model = MultiScaleResidualFrontend(1, 16, delayed_pool=True).eval()
        with torch.no_grad():
            stem = model.stem(torch.randn(2, 1, 3000))
            self.assertEqual(stem.shape[-1], 1500)
            for branch in model.branches:
                first = branch[0]
                self.assertEqual(first.conv1(stem).shape[-1], 1500)
                self.assertIsInstance(first.post_pool, torch.nn.MaxPool1d)
                self.assertEqual(first(stem).shape[-1], 750)
                self.assertEqual(branch(stem).shape[-1], 94)
            self.assertEqual(tuple(model(torch.randn(2, 1, 3000)).shape), (2, 94, 16))

    def test_previous_teacher_architecture_is_not_silently_reused(self):
        with self.assertRaisesRegex(ValueError, '不支持'):
            build_model(dict(architecture='cnn_perceiver_teacher'))


if __name__ == '__main__':
    unittest.main()
