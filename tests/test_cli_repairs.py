"""评估数据版本校验及预测输出保护的回归测试。"""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
import evaluate
import predict
from data_loader.splits import data_fingerprints, verify_test_fingerprints


class PredictionModel(nn.Module):
    def load_state_dict(self, state):
        return None

    def forward(self, eeg, eog, lengths, modality_mask=None):
        return torch.zeros((*eeg.shape[:2], 5), device=eeg.device)


class CliRepairTests(unittest.TestCase):
    def test_evaluation_rejects_changed_data_before_model_or_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            record = root / "SC4001E0.npz"
            record.write_bytes(b"original record")
            split = {"test": [str(record)], "data_sha256": data_fingerprints([record])}
            self.assertTrue(verify_test_fingerprints(split))
            record.write_bytes(b"modified record")
            report = root / "reevaluation_full.json"
            report.write_bytes(b"original report")
            with patch("sys.argv", ["evaluate.py", "--checkpoint", str(root/"best.pt")]), \
                 patch.object(evaluate.torch, "load", return_value={"split": split}), \
                 patch.object(evaluate, "HieraSleep") as model:
                with self.assertRaisesRegex(ValueError, "测试数据内容已改变"):
                    evaluate.main()
                model.assert_not_called()
            self.assertEqual(report.read_bytes(), b"original report")
            record.unlink()
            with self.assertRaises(FileNotFoundError):
                verify_test_fingerprints(split)
            with self.assertRaisesRegex(ValueError, "没有原始数据哈希"):
                verify_test_fingerprints({"test": [str(record)]})

    def test_prediction_without_suffix_protects_existing_file(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "prediction.npz"
            output.write_bytes(b"existing prediction")
            for name in (output, output.with_suffix("")):
                with patch("sys.argv", ["predict.py", "--checkpoint", "unused.pt", "--record", "unused.npz", "--output", str(name)]):
                    with self.assertRaises(FileExistsError):
                        predict.main()
                self.assertEqual(output.read_bytes(), b"existing prediction")

    def test_prediction_without_suffix_saves_exact_normalized_path(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            record = root / "SC4001E0.npz"
            x = np.ones((2,1,3000), dtype=np.float32)
            np.savez(record, eeg=x, eog=x, fs=100, signal_unit="uV", epoch_indices=[0,1])
            checkpoint = {"model_args": {}, "model_state": {}, "config": {"sequence_length": 2},
                          "normalization": {k: {"mean": 0., "std": 1.} for k in ("eeg", "eog")}, "smoke_test": True}
            output = root / "prediction"
            with patch("sys.argv", ["predict.py", "--checkpoint", "unused.pt", "--record", str(record), "--output", str(output)]), \
                 patch.object(predict.torch, "load", return_value=checkpoint), \
                 patch.object(predict, "HieraSleep", return_value=PredictionModel()), \
                 contextlib.redirect_stdout(io.StringIO()) as log:
                predict.main()
            actual = root / "prediction.npz"
            self.assertTrue(actual.is_file())
            self.assertFalse(output.exists())
            self.assertIn(str(actual), log.getvalue())
            with np.load(actual, allow_pickle=False) as z:
                self.assertEqual(z["probabilities"].shape, (2,5))

if __name__ == "__main__":
    unittest.main()
