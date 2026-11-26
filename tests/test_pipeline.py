"""关键不变量：划分无泄漏、连续序列、尾片段、训练统计和模型反传。"""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from data_loader.splits import make_split
from data_loader.dataset import sequence_ranges, fit_statistics, SleepDataset
from models.sleepnet import SleepNet
from preprocessing.sleep_edf import annotations_to_labels, selected_indices
from evaluation.metrics import classification_metrics
import mne

class PipelineTests(unittest.TestCase):
    def test_patient_split(self):
        with tempfile.TemporaryDirectory() as temp:
            for subject in range(400, 420):
                for night in (1, 2):
                    Path(temp, f"SC{subject}{night}E0.npz").touch()
            tested = []
            for fold in range(20):
                split = make_split(temp, fold)
                a, b, c = (set(split["subjects"][key]) for key in ("train", "val", "test"))
                self.assertFalse(a & b or a & c or b & c)
                self.assertEqual((len(a), len(b), len(c)), (15, 4, 1))
                self.assertEqual(len(split["val"]), 8)
                tested += list(c)
            self.assertEqual(len(set(tested)), 20)

    def test_edf78_twenty_folds(self):
        from preprocessing.sleep_edf import find_pairs
        from utils.config import ROOT, read_config
        cfg = read_config(ROOT / "configs/edf78_teacher.json")
        pairs = find_pairs(ROOT.parent / "sleep-edf-database-expanded-1.0.0/sleep-cassette", "edf78")
        with tempfile.TemporaryDirectory() as temp:
            for psg, _ in pairs:
                Path(temp, psg.name.replace("-PSG.edf", ".npz")).touch()
            tested = []
            for fold in range(20):
                split = make_split(temp, fold, val_subjects=7, n_folds=20,
                                   permutation_path=cfg["permutation_path"], dataset="edf78")
                a, b, c = (set(split["subjects"][key]) for key in ("train", "val", "test"))
                self.assertFalse(a & b or a & c or b & c)
                self.assertEqual(len(b), 7)
                self.assertIn(len(c), (3, 4))
                tested.extend(c)
            self.assertEqual(len(tested), 78)
            self.assertEqual(len(set(tested)), 78)
            with self.assertRaises(ValueError):
                make_split(temp, permutation_path=cfg["permutation_path"], dataset="edf20")

    def test_continuity_and_padding(self):
        self.assertEqual(sequence_ranges(np.array([0, 1, 2, 4, 5, 6, 7]), 3), [(0, 3), (3, 6), (6, 7)])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "SC4001E0.npz")
            x = np.arange(4 * 3000, dtype=np.float32).reshape(4, 1, 3000)
            np.savez(path, eeg=x, eog=x * 2, y=[0, 1, 2, 3], epoch_indices=[0, 1, 3, 4], fs=100, signal_unit="uV")
            stats, counts = fit_statistics([path])
            self.assertAlmostEqual(stats["eeg"]["mean"], float(x.mean()), places=4)
            self.assertEqual(counts.tolist(), [1, 1, 1, 1, 0])
            ds = SleepDataset([path], stats, seq_len=3)
            self.assertEqual(len(ds), 2)
            self.assertEqual(ds[1]["labels"].tolist(), [2, 3, -100])
            self.assertEqual(ds[1]["length"], 2)
            self.assertTrue(torch.equal(ds[1]["eeg"][-1], torch.zeros(1, 3000)))

    def test_annotation_mapping(self):
        ann = mne.Annotations([0, 60, 90, 120], [60, 30, 30, 30],
                              ["Sleep stage W", "Sleep stage 4", "Movement time", "Sleep stage R"])
        y = annotations_to_labels(ann, 5)
        self.assertEqual(y.tolist(), [0, 0, 3, -100, 4])
        self.assertEqual(selected_indices(y, wake_minutes=0).tolist(), [2, 4])

    def test_global_metrics(self):
        metrics = classification_metrics([0, 1, 2, 3, 4], [0, 1, 2, 3, 4])
        self.assertEqual(metrics["accuracy"], 1.)
        self.assertEqual(metrics["macro_f1"], 1.)
        self.assertEqual(metrics["kappa"], 1.)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "metrics.pt")
            torch.save({"metrics": metrics}, path)
            self.assertEqual(torch.load(path, weights_only=True)["metrics"]["accuracy"], 1.)

    def test_model_forward_backward(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        x = torch.randn(2, 3, 1, 3000, device=device)
        labels = torch.tensor([[0, 1, 2], [3, 4, -100]], device=device)
        for mode in ("both",):
            model = SleepNet(mode=mode).to(device)
            logits = model(x, x * 2, torch.tensor([3, 2]))
            self.assertEqual(tuple(logits.shape), (2, 3, 5))
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 5), labels.flatten(), ignore_index=-100)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

if __name__ == "__main__":
    unittest.main()
