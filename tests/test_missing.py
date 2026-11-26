"""缺失预处理与完整模态模型的关键不变量。"""
import unittest
import tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from data_loader.missing import make_missing_mask, validate_missing
from data_loader.dataset import SleepDataset
from models.sleepnet import SleepNet
from data_loader.missing import stored_mask_fields

CONFIG = dict(strategy="cim_nested_v1", rate=0.5, chunk_epochs=25, seed=2024)

class MissingTests(unittest.TestCase):
    def test_fixed_blocks_and_rate(self):
        indices = np.arange(103)
        a = make_missing_mask(indices, "SC4001E0.npz", CONFIG)
        b = make_missing_mask(indices, Path("other/SC4001E0.npz"), CONFIG)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.all(a.sum(1) == 1))
        for start in range(0, 103, 25):
            self.assertTrue(np.all(a[start:start+25] == a[start]))
        for rate in (0, 0.1, 0.2, 0.5):
            mask = make_missing_mask(indices, "SC4001E0.npz", {**CONFIG, "rate": rate})
            self.assertEqual(int((mask == 0).sum()), round(2 * len(indices) * rate))
            self.assertTrue(np.all(mask.sum(1) >= 1))
        gap = np.r_[np.arange(8), np.arange(30, 39)]
        mask = make_missing_mask(gap, "SC4001E0.npz", CONFIG)
        self.assertTrue(np.all(mask[:8] == mask[0]))
        self.assertTrue(np.all(mask[8:] == mask[8]))
        with self.assertRaises(ValueError):
            validate_missing({**CONFIG, "rate": 0.6})

    def test_padding_and_no_waveform_replacement(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "SC4001E0.npz"
            x = np.arange(3*3000, dtype=np.float32).reshape(3,3000)
            np.savez(path, eeg=x, eog=x+10, y=np.arange(3), epoch_indices=np.arange(3), signal_unit="uV", fs=100)
            stats = {key: dict(mean=0, std=1) for key in ("eeg", "eog")}
            with self.assertRaises(ValueError):
                SleepDataset([path], stats, seq_len=2, missing=CONFIG)
            prepared = Path(folder) / "fixed" / path.name
            prepared.parent.mkdir()
            np.savez(prepared, eeg=x, eog=x+10, y=np.arange(3), epoch_indices=np.arange(3), fs=100, signal_unit="uV",
                     **stored_mask_fields(np.arange(3), prepared, CONFIG))
            ds = SleepDataset([prepared], stats, seq_len=2, missing=CONFIG)
            with np.load(prepared, allow_pickle=False) as z:
                np.testing.assert_array_equal(ds.missing_masks[0], z["mask_r05"])
            # 同一波形文件可以使用多个缺失率，无需修改或重新生成 NPZ。
            before = prepared.read_bytes()
            low = SleepDataset([prepared], stats, missing={**CONFIG, "rate": 0})
            self.assertTrue(np.all(low.missing_masks[0] == 1))
            with self.assertRaises(ValueError):
                SleepDataset([prepared], stats, missing={**CONFIG, "seed": 2025})
            self.assertEqual(before, prepared.read_bytes())
            first, last = ds[0], ds[1]
            np.testing.assert_array_equal(first["eeg"][:,0], x[:2])
            self.assertEqual(last["labels"].tolist(), [2,-100])
            self.assertEqual(last["modality_mask"][1].tolist(), [0,0])

    def test_loading_is_fixed_across_rates_and_order(self):
        with tempfile.TemporaryDirectory() as folder:
            files = [Path(folder) / name for name in ("SC4001E0.npz", "SC4011E0.npz")]
            idx = np.r_[np.arange(35), np.arange(60, 128)]
            x = np.zeros((len(idx), 1, 3000), dtype=np.float32)
            for path in files:
                np.savez(path, eeg=x, eog=x, y=np.zeros(len(idx), dtype=np.int64),
                         epoch_indices=idx, fs=100, signal_unit="uV",
                         **stored_mask_fields(idx, path, CONFIG))
            stats = {key: dict(mean=0, std=1) for key in ("eeg", "eog")}
            for rate in (0, 0.1, 0.2, 0.3, 0.5):
                config = {**CONFIG, "rate": rate}
                a = SleepDataset(files, stats, missing=config)
                b = SleepDataset(files[::-1], stats, missing=config)
                for i in range(2):
                    np.testing.assert_array_equal(a.missing_masks[i], b.missing_masks[1-i])
                    self.assertEqual(int((a.missing_masks[i] == 0).sum()), round(2*len(idx)*rate))
                np.testing.assert_array_equal(a[0]["modality_mask"], a[0]["modality_mask"])

    def test_bank_nesting_and_corruption(self):
        from data_loader.missing import read_missing_mask, MASK_RATES
        idx = np.r_[np.arange(35), np.arange(60, 128)]
        bank = stored_mask_fields(idx, "SC4001E0.npz", CONFIG)
        previous = np.ones((len(idx), 2), dtype=np.uint8)
        for rate in MASK_RATES:
            mask = read_missing_mask(bank, len(idx), {**CONFIG, "rate": rate})
            self.assertTrue(np.all(mask <= previous))
            self.assertTrue(np.all(mask.sum(1) >= 1))
            self.assertEqual(int((mask == 0).sum()), round(2 * len(idx) * rate))
            previous = mask
        bad = dict(bank)
        bad.pop("mask_r03")
        with self.assertRaises(ValueError):
            read_missing_mask(bad, len(idx), CONFIG)
        bad = dict(bank)
        bad["mask_r02"] = bank["mask_r02"].copy()
        zero, one = np.argwhere(bad["mask_r02"] == 0)[0]
        bad["mask_r02"][zero, one] = 1
        with self.assertRaises(ValueError):
            read_missing_mask(bad, len(idx), CONFIG)
        with self.assertRaises(ValueError):
            validate_missing({**CONFIG, "rate": 0.25})

    def test_training_missing_overrides(self):
        from train import override_missing
        cfg = {"seed": 2024}
        override_missing(cfg, rate=0.2)
        self.assertEqual(cfg["missing"], {**CONFIG, "rate": 0.2})
        override_missing(cfg, rate=0.3, chunk_epochs=10, seed=7)
        self.assertEqual(cfg["missing"], {**CONFIG, "rate": 0.3, "chunk_epochs": 10, "seed": 7})
        for bad in (-0.1, 0.7, float("nan")):
            with self.assertRaises(ValueError):
                override_missing(cfg, rate=bad)
        self.assertEqual(override_missing({"seed": 2024}), {"seed": 2024})

    def test_metadata_masks_do_not_affect_complete_model(self):
        from training.engine import run_epoch
        model = SleepNet(feature_dim=16, num_heads=2, feedforward_dim=32, dropout=0).eval()
        eeg = torch.randn(1,3,1,3000)
        eog = torch.randn(1,3,1,3000)
        batch = {"eeg": eeg, "eog": eog, "length": torch.tensor([2]),
                 "labels": torch.tensor([[0,1,-100]]),
                 "modality_mask": torch.tensor([[[1.,0.],[0.,1.],[0.,0.]]])}
        criterion = nn.CrossEntropyLoss()
        first, _, pred_a = run_epoch(model, [batch], criterion, "cpu")
        batch["modality_mask"] = 1 - batch["modality_mask"]
        second, _, pred_b = run_epoch(model, [batch], criterion, "cpu")
        self.assertEqual(first, second)
        np.testing.assert_array_equal(pred_a, pred_b)
        self.assertNotIn("reconstruction_loss", first)
        self.assertFalse(any("reconstructor" in key for key in model.state_dict()))

if __name__ == "__main__":
    unittest.main()
