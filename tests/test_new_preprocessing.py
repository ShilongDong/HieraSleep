"""UCD/MHR 的标签映射、时间对齐、原始空档和三模态掩码回归测试。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from preprocessing import mhr, svuh_ucd
from preprocessing.common import mask_fields
from data_loader.missing import DEFAULT_MISSING, MASK_RATES, stored_mask_fields


class NewPreprocessingTests(unittest.TestCase):
    def test_dataset_specific_labels(self):
        self.assertEqual(svuh_ucd.map_labels(range(9)).tolist(), [0, 4, 1, 2, 3, 3, -100, -100, -100])
        self.assertEqual(mhr.map_labels([-1, 0, 1, 2, 3, 4, 5]).tolist(), [-100, 0, 1, 1, 1, 1, 2])
        for mapper, invalid in ((svuh_ucd.map_labels, 9), (mhr.map_labels, 6)):
            with self.assertRaises(ValueError):
                mapper([invalid])
            with self.assertRaises(ValueError):
                mapper([1.5])

    def test_interpolation_no_extrapolation_or_long_gap(self):
        times = np.array([0., 10., 70., 90.])
        values = times[:, None] * 2
        x, valid = mhr.resample_epochs(times, values, [0, 30, 60, 90], 1, 20)
        self.assertEqual(float(x[0, 0, 5]), 10.)
        self.assertTrue(valid[0, 10])  # 实测点即使位于长空档边界也有效。
        self.assertFalse(valid[0, 11])
        self.assertFalse(valid[1].any())
        self.assertTrue(valid[3, 0])
        self.assertFalse(valid[3, 1])  # 不外推最后的心率点。

    def test_nested_three_modality_masks_and_edf_compatibility(self):
        idx = np.r_[np.arange(35), np.arange(60, 128)]
        bank = mask_fields(idx, "ucddb002.npz", ["eeg", "eog", "emg"])
        repeat = mask_fields(idx, "other/ucddb002.npz", ["eeg", "eog", "emg"])
        previous = np.ones((len(idx), 3), dtype=np.uint8)
        for rate in MASK_RATES:
            mask = bank[f"mask_r{round(rate*10):02d}"]
            np.testing.assert_array_equal(mask, repeat[f"mask_r{round(rate*10):02d}"])
            self.assertTrue(np.all(mask <= previous))
            self.assertTrue(np.all(mask.sum(1) >= 1))
            self.assertEqual(int((mask == 0).sum()), round(3 * len(idx) * rate))
            previous = mask
        self.assertEqual(json.loads(str(bank["missing_protocol"])),
                         {"strategy": "cim_nested_v1", "rates": list(MASK_RATES),
                          "chunk_epochs": 25, "seed": 2024, "n_modalities": 3,
                          "modalities": ["eeg", "eog", "emg"]})
        old = stored_mask_fields(idx, "SC4001E0.npz", DEFAULT_MISSING)
        new = mask_fields(idx, "SC4001E0.npz", ["eeg", "eog"])
        for key in old:
            np.testing.assert_array_equal(old[key], new[key])

    def test_duplicate_timestamps_averaged(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "hr.txt"
            p.write_text("10,80\n0,60\n10,100\n")
            times, values = mhr.load_signal(p, 2, delimiter=",")
            self.assertEqual(times.tolist(), [0, 10])
            self.assertEqual(values[:, 0].tolist(), [60, 90])

    def test_mhr_real_field_layout_and_gap_filter(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("motion", "heart_rate", "labels"):
                (root / name).mkdir()
            times = np.arange(90 * 50) / 50
            # 缺少中间整段运动，保留原始索引 0、2，不将它们当作连续时间。
            times = times[(times < 30) | (times >= 60)]
            np.savetxt(root / "motion/123_acceleration.txt",
                       np.column_stack([times, times*0, times*0, times*0-1]))
            ht = np.arange(90)
            np.savetxt(root / "heart_rate/123_heartrate.txt",
                       np.column_stack([ht, ht*0+60]), delimiter=",")
            np.savetxt(root / "labels/123_labeled_sleep.txt", [[0, 0], [30, 3], [60, 5]])
            pair, = mhr.find_records(root)
            dest = root / "output/123.npz"
            report = mhr.prepare_record(*pair, dest)
            self.assertEqual(report["excluded_uncovered_epochs"], 1)
            with np.load(dest, allow_pickle=False) as z:
                self.assertEqual(z["epoch_indices"].tolist(), [0, 2])
                self.assertEqual(z["y"].tolist(), [0, 2])
                self.assertEqual(z["motion"].shape, (2, 3, 1500))
                self.assertEqual(z["heart_rate"].shape, (2, 1, 30))
                self.assertEqual(z["mask_r05"].shape, (2, 2))
                self.assertEqual(float(z["motion_fs"]), 50)
                self.assertEqual(float(z["heart_rate_fs"]), 1)
                self.assertNotIn("eeg", z)
                self.assertNotIn("subject_id", z)
            from preprocessing.prepare import main
            cli_output = root / "cli_output"
            argv = ["prepare", "--dataset", "mhr", "--raw-dir", str(root),
                    "--output-dir", str(cli_output)]
            with patch("sys.argv", argv):
                main()
            manifest = json.loads((cli_output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["class_names"], ["W", "NREM", "REM"])
            self.assertEqual(manifest["records"][0]["epochs"], 2)
            before = (cli_output / "123.npz").read_bytes()
            with patch("sys.argv", argv), self.assertRaises(FileExistsError):
                main()
            self.assertEqual(before, (cli_output / "123.npz").read_bytes())
            # 首个阶段时间戳错开一秒时必须报错，不能默默取整。
            np.savetxt(pair[2], [[1, 0], [30, 3], [60, 5]])
            with self.assertRaises(ValueError):
                mhr.prepare_record(*pair, dest)


if __name__ == "__main__":
    unittest.main()
