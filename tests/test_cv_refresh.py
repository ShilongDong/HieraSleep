"""续训后重新合并测试预测，以及未完成交叉验证的保护。"""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
import train
from utils.config import save_json


class CVRefreshTests(unittest.TestCase):
    def write_fold(self, root, fold, pred, smoke=False, epoch=1, target_epochs=None, best_epoch=1):
        if not (root / "config.json").exists():
            save_json(root / "config.json", {"n_folds": 2, "epochs": 1})
        directory = root / f"fold_{fold:02d}"
        directory.mkdir(exist_ok=True)
        np.savez(directory / "test_predictions.npz", y=np.array([0, 1]), pred=np.array(pred))
        save_json(directory / "test_metrics.json", {"epochs": 2, "smoke_test": smoke, 'epochs_trained': epoch,
                                                  'best_epoch': best_epoch, 'checkpoint_epoch': best_epoch})
        save_json(directory / "split.json", {"fold": fold, "n_folds": 2,
                                            "data_sha256": {"record.npz": "same-version"}})
        target_epochs = epoch if target_epochs is None else target_epochs
        torch.save({'epoch': epoch, 'best_epoch': best_epoch, 'target_epochs': target_epochs,
                    'config': {'epochs': target_epochs, 'early_stopping': False}}, directory / 'last.pt')
        torch.save({'epoch': best_epoch}, directory / 'best.pt')

    def test_refresh_uses_latest_predictions_and_all_smoke_flags(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write_fold(root, 0, [0, 0])
            self.write_fold(root, 1, [0, 1], smoke=True)
            train.refresh_cv_metrics(root, 2)
            before = json.loads((root / "cv_metrics.json").read_text(encoding='utf-8'))
            self.assertEqual(before["accuracy"], .75)
            self.assertTrue(before["smoke_test"])
            self.write_fold(root, 0, [0, 1])
            train.refresh_cv_metrics(root, 2)
            after = json.loads((root / "cv_metrics.json").read_text(encoding='utf-8'))
            self.assertEqual(after["accuracy"], 1.)
            self.assertEqual(after["epochs"], 4)

    def test_incomplete_folds_cannot_keep_stale_metrics(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            self.write_fold(root, 0, [0, 1])
            self.assertFalse(train.refresh_cv_metrics(root, 2))
            self.assertFalse((root / "cv_metrics.json").exists())
            save_json(root / "cv_metrics.json", {"accuracy": 1.})
            self.assertFalse(train.refresh_cv_metrics(root, 2))
            info = json.loads((root / "cv_metrics.json").read_text(encoding='utf-8'))
            self.assertEqual(info, {"status": "incomplete", "missing_folds": [1]})
            with self.assertRaises(ValueError):
                train.refresh_cv_metrics(root, 2, require_complete=True)

    def test_resume_entrypoint_refreshes_aggregate(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            self.write_fold(root, 0, [0, 0])
            self.write_fold(root, 1, [0, 1], epoch=2)
            train.refresh_cv_metrics(root, 2)
            checkpoint = root / "fold_00/last.pt"
            torch.save({"config": {"n_folds": 2, "epochs": 1},
                        "model_args": {"architecture": "resnet_perceiver_teacher", "mode": "both"},
                        "split": {"fold": 0}}, checkpoint)
            def finish_resume(*args):
                self.write_fold(root, 0, [0, 1], epoch=2)
                save_json(root / 'config.json', args[0])
            with patch("sys.argv", ["train.py", "--resume", str(checkpoint), "--epochs", "2"]), \
                 patch.object(train, "train_fold", side_effect=finish_resume):
                train.main()
            self.assertEqual(json.loads((root / "cv_metrics.json").read_text(encoding='utf-8'))["accuracy"], 1.)

    def test_stale_test_metadata_cannot_report_complete_or_keep_old_metrics(self):
        for key in ('epochs_trained', 'best_epoch', 'checkpoint_epoch'):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
                root = Path(temp)
                for fold in (0, 1): self.write_fold(root, fold, [0, 1], epoch=2, best_epoch=2)
                self.assertTrue(train.refresh_cv_metrics(root))
                metrics_path = root / 'fold_01/test_metrics.json'
                info = json.loads(metrics_path.read_text(encoding='utf-8'))
                info[key] = 1
                save_json(metrics_path, info)
                predictions_before = (root / 'fold_01/test_predictions.npz').read_bytes()
                self.assertFalse(train.refresh_cv_metrics(root))
                incomplete = json.loads((root / 'cv_metrics.json').read_text(encoding='utf-8'))
                self.assertEqual(incomplete['status'], 'incomplete')
                self.assertEqual(incomplete['stale_folds'], [1])
                self.assertNotIn('accuracy', incomplete)
                with self.assertRaisesRegex(ValueError, '尚未更新'):
                    train.refresh_cv_metrics(root, require_complete=True)
                self.assertEqual(predictions_before, (root / 'fold_01/test_predictions.npz').read_bytes())
                info[key] = 2
                save_json(metrics_path, info)
                self.assertTrue(train.refresh_cv_metrics(root, require_complete=True))

    def test_new_best_saved_before_last_is_not_treated_as_tested(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            for fold in (0, 1): self.write_fold(root, fold, [0, 1])
            torch.save({'epoch': 2}, root / 'fold_01/best.pt')
            self.assertFalse(train.refresh_cv_metrics(root))
            info = json.loads((root / 'cv_metrics.json').read_text(encoding='utf-8'))
            self.assertEqual(info['stale_folds'], [1])
            self.assertIn('best.pt', info['fold_reasons']['1'])

    def test_extended_or_unfinished_training_cannot_use_previous_tests(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            for fold in (0, 1): self.write_fold(root, fold, [0, 1])
            save_json(root / 'config.json', {'n_folds': 2, 'epochs': 2})
            self.assertFalse(train.refresh_cv_metrics(root))
            self.assertEqual(json.loads((root / 'cv_metrics.json').read_text(encoding='utf-8'))['stale_folds'], [0, 1])
            # 即使全局配置尚未更新，本折last.pt也明确记录了更高的目标轮数。
            save_json(root / 'config.json', {'n_folds': 2, 'epochs': 1})
            self.write_fold(root, 1, [0, 1], epoch=1, target_epochs=2)
            self.assertFalse(train.refresh_cv_metrics(root))
            self.assertEqual(json.loads((root / 'cv_metrics.json').read_text(encoding='utf-8'))['stale_folds'], [1])

    def test_fresh_early_stopped_fold_can_be_aggregated(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for fold in (0, 1):
                self.write_fold(root, fold, [0, 1], epoch=5, best_epoch=3, target_epochs=100)
                path = root / f'fold_{fold:02d}/last.pt'
                ck = torch.load(path, weights_only=True)
                ck['config'].update(early_stopping=True, patience=2)
                torch.save(ck, path)
            save_json(root / 'config.json', {'n_folds': 2, 'epochs': 100})
            self.assertTrue(train.refresh_cv_metrics(root, require_complete=True))

    def test_missing_checkpoints_cannot_leave_a_complete_summary(self):
        for name in ('last.pt', 'best.pt'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
                root = Path(temp)
                for fold in (0, 1): self.write_fold(root, fold, [0, 1])
                self.assertTrue(train.refresh_cv_metrics(root))
                (root / 'fold_01' / name).unlink()
                self.assertFalse(train.refresh_cv_metrics(root))
                info = json.loads((root / 'cv_metrics.json').read_text(encoding='utf-8'))
                self.assertEqual(info, {'status': 'incomplete', 'missing_folds': [1]})

    def test_requested_fold_count_cannot_shrink_the_experiment(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write_fold(root, 0, [0, 1])
            with self.assertRaisesRegex(ValueError, "汇总折数与实验配置不一致"):
                train.refresh_cv_metrics(root, 1, require_complete=True)
            self.assertFalse((root / "cv_metrics.json").exists())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(train.refresh_cv_metrics(root))
            self.write_fold(root, 1, [0, 1])
            self.assertTrue(train.refresh_cv_metrics(root))
            self.assertEqual(json.loads((root / "cv_metrics.json").read_text(encoding='utf-8'))["n_folds"], 2)

    def test_mixed_data_versions_cannot_overwrite_existing_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write_fold(root, 0, [0, 1])
            self.write_fold(root, 1, [0, 1])
            train.refresh_cv_metrics(root)
            before = (root / "cv_metrics.json").read_bytes()
            path = root / "fold_01/split.json"
            split = json.loads(path.read_text(encoding='utf-8'))
            split["data_sha256"]["record.npz"] = "changed-version"
            save_json(path, split)
            with self.assertRaisesRegex(ValueError, "交叉验证数据版本不一致"):
                train.refresh_cv_metrics(root)
            self.assertEqual((root / "cv_metrics.json").read_bytes(), before)

    def test_distillation_objectives_cannot_mix_in_same_cv_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for fold in range(2):
                self.write_fold(root, fold, [0, 1])
                path = root / f'fold_{fold:02d}/test_metrics.json'
                info = json.loads(path.read_text(encoding='utf-8'))
                info['cafd_variant'] = 'mse_relation_kl_v2'
                save_json(path, info)
            self.assertTrue(train.refresh_cv_metrics(root))
            path = root / 'fold_01/test_metrics.json'
            info = json.loads(path.read_text(encoding='utf-8'))
            info['cafd_variant'] = 'cmad_weighted_mse_stable_v1'
            save_json(path, info)
            with self.assertRaisesRegex(ValueError, '输入条件'):
                train.refresh_cv_metrics(root)

    def test_saved_split_fold_count_must_match_config(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write_fold(root, 0, [0, 1])
            self.write_fold(root, 1, [0, 1])
            save_json(root / "config.json", {"n_folds": 1})
            with self.assertRaisesRegex(ValueError, "保存的划分折数与实验配置不一致"):
                train.refresh_cv_metrics(root)
            self.assertFalse((root / "cv_metrics.json").exists())
