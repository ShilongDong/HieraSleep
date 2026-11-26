"""设备选择与无效 GPU 编号检查。"""
import unittest
import contextlib
import io
import tempfile
from pathlib import Path
from unittest.mock import patch
import torch
from training.experiment import resolve_device
from training.checkpoints import capture_rng, restore_rng
import train
from utils.config import ROOT, read_config


class DeviceTests(unittest.TestCase):
    def test_default_uses_complete_perceiver_teacher(self):
        with tempfile.TemporaryDirectory() as temp:
            read = train.read_config
            def local_config(path):
                cfg = read(path)
                cfg.update(device="cpu", output_dir=temp)
                return cfg
            with patch.object(train, "read_config", side_effect=local_config) as load_config, \
                 patch.object(train, "train_fold") as training, \
                 contextlib.redirect_stdout(io.StringIO()):
                for extra in ([], ["--missing-rate", "0"]):
                    with patch("sys.argv", ["train.py", *extra]):
                        train.main()
                    self.assertEqual(load_config.call_args.args[0], ROOT / "configs/edf20_teacher.json")
                    cfg = training.call_args.args[0]
                    self.assertEqual(cfg["model"]["architecture"], "resnet_perceiver_teacher")
                    self.assertFalse(cfg["model"]["apply_modality_mask"])
                    self.assertFalse(cfg["model"]["compensation"])
                    self.assertEqual((cfg.get("missing") or {}).get("rate", 0), 0)
                    path = training.call_args.args[3]
                    self.assertIn("teacher", path.parts)
                    self.assertTrue(path.name.startswith("HieraSleep-Teacher-Aux-DelayedPool-LocalGlobal_"))
            for dataset in ("edf20", "edf78", "isruc1", "ucd", "mhr"):
                cfg = read(ROOT / f"configs/{dataset}_teacher.json")
                self.assertEqual(cfg["model"]["architecture"], "resnet_perceiver_teacher")
                self.assertEqual(cfg["model"]["fusion_depth"], 2)
                self.assertIsNone(cfg['missing'])
                self.assertFalse(cfg["model"]["compensation"])
                self.assertEqual(cfg["n_folds"], 5 if dataset == "isruc1" else 10)
                self.assertTrue(cfg['model']['auxiliary_classification'])
                self.assertEqual(cfg['teacher_loss']['auxiliary_weight'], .2)

    def test_resume_moves_training_cuda_rng_to_selected_gpu(self):
        state = capture_rng({})
        state["cuda"] = [torch.tensor([11], dtype=torch.uint8), torch.tensor([22], dtype=torch.uint8)]
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.set_rng_state_all") as restore_all, \
             patch("torch.cuda.set_rng_state") as restore_selected:
            restore_rng(state, {}, source_device="cuda:0", target_device="cuda:1")
            restore_all.assert_called_once()
            restore_selected.assert_called_once()
            self.assertEqual(restore_selected.call_args.kwargs["device"], 1)
            torch.testing.assert_close(restore_selected.call_args.args[0], state["cuda"][0])

    def test_cli_gpu_overrides_config_and_rejects_invalid_index(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = read_config(ROOT / "configs/edf20_teacher.json")
            cfg.update(device="cpu", output_dir=temp)
            with patch("torch.cuda.is_available", return_value=True), \
                 patch("torch.cuda.device_count", return_value=2), \
                 patch.object(train, "read_config", side_effect=lambda *args: cfg.copy()), \
                 patch.object(train, "train_fold") as training, \
                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with patch("sys.argv", ["train.py", "--gpu", "1"]):
                    train.main()
                self.assertEqual(training.call_args.args[0]["device"], "cuda:1")
                before = set(Path(temp).iterdir())
                training.reset_mock()
                with patch("sys.argv", ["train.py", "--gpu", "2"]), self.assertRaises(ValueError):
                    train.main()
                with patch("sys.argv", ["train.py", "--gpu", "-1"]), self.assertRaises(SystemExit):
                    train.main()
                training.assert_not_called()
                self.assertEqual(set(Path(temp).iterdir()), before)

    def test_select_gpu_index(self):
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.device_count", return_value=2):
            self.assertEqual(str(resolve_device("cuda:1")), "cuda:1")
            self.assertEqual(str(resolve_device("cuda:0")), "cuda:0")
            self.assertEqual(str(resolve_device("cuda")), "cuda")
            self.assertEqual(str(resolve_device("cpu")), "cpu")
            with self.assertRaisesRegex(ValueError, "可见 GPU"):
                resolve_device("cuda:2")

    def test_cpu_fallback_and_invalid_devices(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(str(resolve_device("cuda")), "cpu")
            self.assertEqual(str(resolve_device("cpu")), "cpu")
            with self.assertRaisesRegex(ValueError, "CUDA 不可用"):
                resolve_device("cuda:0")
        for value in ("mps", "cpu:1", "cuda:-1", "invalid"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                resolve_device(value)
