"""新网络的有效片段保护、模态梯度和实验目录保护。"""
import copy
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
import train
from models.sleepnet import SleepNet
from utils.config import ROOT, read_config, save_json


class TransformerTests(unittest.TestCase):
    def model(self, mode="both"):
        return SleepNet(mode=mode, feature_dim=16, num_heads=2, feedforward_dim=32, dropout=0)

    def test_modes_variable_length_and_gradients(self):
        for mode in ("both",):
            model = self.model(mode)
            x = torch.randn(2, 4, 1, 3000)
            out = model(x, x * 2, torch.tensor([4, 2]))
            self.assertEqual(tuple(out.shape), (2, 4, 5))
            self.assertTrue(torch.equal(out[1, 2:], torch.zeros(2, 5)))
            labels = torch.tensor([[0, 1, 2, 3], [4, 0, -100, -100]])
            torch.nn.functional.cross_entropy(out.reshape(-1, 5), labels.flatten(), ignore_index=-100).backward()
            for encoder in model.encoders.values():
                gradient = encoder.frontend.stem[0].weight.grad
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(float(gradient.abs().sum()), 0)
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        model = self.model().eval()
        x = torch.randn(1, 25, 1, 3000)
        with torch.no_grad():
            self.assertEqual(tuple(model(x, x).shape), (1, 25, 5))
            self.assertEqual(tuple(model(x[:, :1], x[:, :1]).shape), (1, 1, 5))

    def test_padding_cannot_change_valid_predictions_or_batchnorm(self):
        first = self.model().train()
        second = copy.deepcopy(first)
        x, y = torch.randn(2, 4, 1, 3000), torch.randn(2, 4, 1, 3000)
        changed_x, changed_y = x.clone(), y.clone()
        changed_x[1, 2:] = 10000
        changed_y[1, 2:] = -10000
        a = first(x, y, torch.tensor([4, 2]))
        b = second(changed_x, changed_y, torch.tensor([4, 2]))
        torch.testing.assert_close(a, b)
        for key, value in first.named_buffers():
            if "running_" in key:
                torch.testing.assert_close(value, dict(second.named_buffers())[key])

    def test_new_runs_are_named_and_do_not_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old = root / "both_20261009_115732_990010"
            old.mkdir()
            marker = old / "history.json"
            marker.write_bytes(b"old training results")
            cfg = read_config(ROOT / "configs/edf20_teacher.json")
            cfg["output_dir"] = str(root)
            config_path = root / "config.json"
            save_json(config_path, cfg)
            argv = ["train.py", "--config", str(config_path), "--run-name", old.name]
            with patch("sys.argv", argv), patch.object(train, "train_fold") as training, contextlib.redirect_stdout(io.StringIO()):
                train.main()
                training.assert_called_once()
                run = Path(training.call_args.args[3])
                self.assertEqual(run.name, "HieraSleep-Teacher-Aux-DelayedPool-LocalGlobal_" + old.name + "_SelectF1")
                self.assertTrue(run.is_dir())
                with self.assertRaises(FileExistsError):
                    train.main()
            self.assertEqual(marker.read_bytes(), b"old training results")
            self.assertEqual(train.new_run_name(cfg, "both").split("_", 1)[0],
                             "HieraSleep-Teacher-Aux-DelayedPool-LocalGlobal")

    def test_invalid_parameters(self):
        for kwargs in ({"feature_dim": 17}, {"num_heads": 3}, {"feedforward_dim": 0}, {"architecture": "cnn_gru"}):
            with self.assertRaises(ValueError):
                SleepNet(**kwargs)
        x = torch.randn(1, 2, 1, 3000)
        with self.assertRaises(ValueError):
            self.model()(x, x, torch.tensor([0]))


if __name__ == "__main__":
    unittest.main()
