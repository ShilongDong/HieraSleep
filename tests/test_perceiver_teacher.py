"""完整教师的查询梯度、片段级输出、填充隔离和训练检查点验证。"""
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

import train
from data_loader.tasks import task_spec
from models.factory import build_model
from models.perceiver import PerceiverPooling
from training.experiment import train_fold
from utils.config import ROOT, read_config, validate_training_config
from utils.project_paths import data_root


class PerceiverTeacherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def arguments(self, dataset="edf20"):
        return dict(architecture="resnet_perceiver_teacher", mode="both", dataset=dataset,
                    feature_dim=16, num_heads=2, feedforward_dim=32, dropout=0.,
                    perceiver_num_latents=5, perceiver_depth=2, fusion_depth=2)

    def test_fusion_second_layer_reads_updated_modality_tokens_before_cls(self):
        model = build_model(self.arguments()).eval()
        self.assertEqual(model.fusion_depth, 2)
        first, second = model.cross.layers
        self.assertNotEqual(first.attention.in_proj_weight.data_ptr(),
                            second.attention.in_proj_weight.data_ptr())
        features = torch.randn(2, 3, 2, 16, requires_grad=True)
        valid = torch.tensor([[True, True, True], [True, True, False]])
        captured = {}
        handles = [
            first.register_forward_hook(lambda module, args, out: captured.update(first=out.detach().clone())),
            second.register_forward_pre_hook(lambda module, args: captured.update(second=args[0].detach().clone()))]
        try:
            fused = model.fuse_modalities(features, valid)
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(tuple(captured['second'].shape), (5, 3, 16))
        torch.testing.assert_close(captured['first'], captured['second'])
        self.assertEqual(float(fused[~valid].detach().abs().sum()), 0.)
        (fused * torch.randn_like(fused)).sum().backward()
        for layer in model.cross.layers:
            for parameter in layer.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(layer.attention.in_proj_weight.grad.abs().sum()), 0.)
        self.assertEqual(float(features.grad[~valid].abs().sum()), 0.)

        # 仅改变第一层输出的模态token；第二层CLS必须能读到这些变化。
        def change_modality_output(module, args, out):
            changed = out.clone()
            changed[:, 1, 0] += 5.
            return changed
        handle = first.register_forward_hook(change_modality_output)
        try:
            with torch.no_grad():
                changed = model.fuse_modalities(features.detach(), valid)
        finally:
            handle.remove()
        self.assertFalse(torch.allclose(fused.detach()[valid], changed[valid]))

    def test_perceiver_queries_read_context_and_all_layers_receive_gradients(self):
        pool = PerceiverPooling(16, 2, 32, 0., num_latents=5, depth=2)
        tokens = torch.randn(3, 60, 16, requires_grad=True)
        out = pool(tokens)
        self.assertEqual(tuple(out.shape), (3, 16))
        (out * torch.randn_like(out)).sum().backward()
        self.assertGreater(float(tokens.grad.abs().sum()), 0)
        self.assertTrue((pool.latents.grad.abs().sum(-1) > 0).all())
        for name, parameter in pool.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        with torch.no_grad():
            self.assertFalse(torch.allclose(pool(tokens), pool(tokens * -2)))

    def test_epoch_predictions_and_full_teacher_gradients_for_all_datasets(self):
        for dataset in ("edf20", "edf78", "isruc1", "ucd", "mhr"):
            with self.subTest(dataset=dataset):
                model = build_model(self.arguments(dataset))
                signals = {key: torch.randn(2, 3, *shape) for key, shape in model.input_shapes.items()}
                details = model(signals, lengths=torch.tensor([3, 2]), return_details=True)
                self.assertEqual(tuple(details['logits'].shape), (2, 3, model.num_classes))
                self.assertEqual(tuple(details['features'].shape), (2, 3, 16))
                self.assertEqual(float(details['logits'][1, 2].detach().abs().sum()), 0.)
                self.assertFalse(model.apply_modality_mask or model.compensation_enabled)
                self.assertFalse(any('generator' in name or 'compensator' in name for name, _ in model.named_parameters()))
                labels = torch.tensor([[0, 1, 2], [1, 0, -100]])
                torch.nn.functional.cross_entropy(details['logits'].flatten(0, 1), labels.flatten()).backward()
                for key, encoder in model.encoders.items():
                    self.assertFalse(hasattr(encoder, 'cls'))
                    grad = encoder.perceiver.latents.grad
                    self.assertTrue(torch.isfinite(grad).all(), key)
                    self.assertTrue((grad.abs().sum(-1) > 0).all(), key)
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_padding_cannot_influence_valid_features_predictions_or_bn(self):
        first = build_model(self.arguments()).train()
        second = copy.deepcopy(first)
        signals = {key: torch.randn(2, 4, *shape) for key, shape in first.input_shapes.items()}
        changed = {key: value.clone() for key, value in signals.items()}
        for value in changed.values():
            value[1, 2:] = float('nan')
        a = first(signals, lengths=torch.tensor([4, 2]), return_details=True)
        b = second(changed, lengths=torch.tensor([4, 2]), return_details=True)
        torch.testing.assert_close(a['features'], b['features'], rtol=0, atol=0)
        torch.testing.assert_close(a['logits'], b['logits'], rtol=0, atol=0)
        for key, value in first.named_buffers():
            if 'running_' in key:
                torch.testing.assert_close(value, dict(second.named_buffers())[key], rtol=0, atol=0)

    def test_modality_encoding_is_per_epoch_before_sequence_context(self):
        model = build_model(self.arguments()).eval()
        signals = {key: torch.randn(1, 3, *shape) for key, shape in model.input_shapes.items()}
        changed = {key: value.clone() for key, value in signals.items()}
        changed['eeg'][:, 1:] *= -3
        with torch.no_grad():
            a = model(signals, return_details=True)
            b = model(changed, return_details=True)
        torch.testing.assert_close(a['features'][:, 0], b['features'][:, 0])
        self.assertFalse(torch.allclose(a['features'][:, 1:], b['features'][:, 1:]))
        self.assertFalse(torch.allclose(a['logits'][:, 0], b['logits'][:, 0]))

    def test_teacher_rejects_missing_training_before_creating_run(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = read_config(ROOT / 'configs/edf20_teacher.json')
            cfg['output_dir'] = temp
            with patch.object(train, 'read_config', return_value=cfg), \
                 patch('sys.argv', ['train.py', '--missing-rate', '0.5']), \
                 self.assertRaisesRegex(ValueError, '教师的缺失率'):
                train.main()
            self.assertEqual(list(Path(temp).iterdir()), [])
        for kwargs in ({'apply_modality_mask': True}, {'compensation': True}, {'mode': 'eeg'}):
            with self.assertRaisesRegex(ValueError, '教师只训练完整多模态'):
                build_model({**self.arguments(), **kwargs})

    def test_teacher_checkpoint_resume_and_metrics_use_complete_ce_only(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            shapes, classes = task_spec('edf20')
            rng = np.random.default_rng(7)
            records = json.loads((data_root() / 'splits/edf20_records.json').read_text(encoding='utf-8'))
            (root/'data').mkdir()
            for name in records:
                np.savez(root/'data'/name,
                         **{key: rng.normal(size=(5, *shape)).astype(np.float32) for key, shape in shapes.items()},
                         y=np.arange(5), epoch_indices=np.arange(5), fs=100, signal_unit='uV')
            cfg = read_config(ROOT / 'configs/edf20_teacher.json')
            cfg.update(data_dir=str(root/'data'), output_dir=str(root/'outputs'),
                       device='cpu', sequence_length=5, batch_size=2,
                       epochs=1, model=self.arguments())
            validate_training_config(cfg)
            run = train.new_run_directory(cfg, 'both')
            train_fold(cfg, 0, 'both', run, max_train_batches=1, max_eval_batches=1)
            checkpoint = torch.load(run/'fold_00/last.pt', weights_only=True)
            self.assertNotIn('ema_target_state', checkpoint)
            self.assertNotIn('alignment_loss', checkpoint['history'][0]['train'])
            self.assertEqual(checkpoint['method'], 'HieraSleep-Teacher')
            self.assertEqual(checkpoint['network_role'], 'complete_modality_teacher')
            self.assertEqual(checkpoint['fusion_depth'], 2)
            self.assertEqual(checkpoint['model_args']['fusion_depth'], 2)
            restored = build_model(checkpoint['model_args'])
            restored.load_state_dict(checkpoint['model_state'], strict=True)
            restored.eval()
            x = {key: torch.randn(1, 25, *shape) for key, shape in shapes.items()}
            with torch.no_grad():
                self.assertEqual(tuple(restored(x).shape), (1, 25, 5))
            cfg['epochs'] = 2
            metrics = train_fold(cfg, 0, 'both', run, max_train_batches=1, max_eval_batches=1,
                                 resume=run/'fold_00/last.pt')
            self.assertEqual(metrics['epochs_trained'], 2)
            self.assertEqual(metrics['missing_rate'], 0)
            self.assertFalse(metrics['mask_applied'] or metrics['compensation_enabled'])
            self.assertEqual(metrics['perceiver_num_latents'], 5)
            self.assertEqual(metrics['fusion_depth'], 2)
            self.assertEqual(len(json.loads((run/'fold_00/history.json').read_text())), 2)


if __name__ == '__main__':
    unittest.main()
