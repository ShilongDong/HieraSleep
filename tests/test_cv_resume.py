"""整次交叉验证恢复：保留完成折、续训中断折、接着创建新折。"""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
import train
from training.resume import plan_cv_resume
from data_loader.splits import make_split, make_cv_splits, data_fingerprints


class CVResumeTests(unittest.TestCase):
    def config(self, root):
        data = root / 'data'
        data.mkdir(exist_ok=True)
        for subject in range(400, 404):
            path = data / f'SC{subject}1E0.npz'
            if not path.exists():
                path.write_bytes(b'original data')
        return {"n_folds": 4, "epochs": 100, "device": "cpu",
                "model": {"architecture": "resnet_perceiver_teacher", "compensation": False, "mask_stage": "after_encoder"},
                'data_dir': str(data), 'seed': 2024, 'val_subjects': 1,
                'permutation_path': None, 'dataset': None}

    def checkpoint(self, root, fold, epoch, complete=False):
        directory = root / f"fold_{fold:02d}"
        directory.mkdir()
        cfg = self.config(root)
        split = make_split(cfg["data_dir"], fold, cfg["seed"], cfg["val_subjects"], cfg["n_folds"])
        torch.save({"config": cfg, "epoch": epoch, "best_epoch": 10,
                    "best_score": .7, "optimizer_state": {}, "scheduler_state": {},
                    "rng": {}, "history": [],
                    "model_args": {"architecture": "resnet_perceiver_teacher", "mode": "both"},
                    "split": split}, directory / "last.pt")
        (directory / "best.pt").touch()
        if complete:
            (directory / "test_metrics.json").write_text(json.dumps({"best_epoch": 10, "checkpoint_epoch": 10,
                                                                    "epochs_trained": epoch}))
            np.savez(directory / "test_predictions.npz", y=[0], pred=[0])
        return directory / "last.pt"

    def test_resume_entrypoint_skips_completed_and_continues_all_remaining_folds(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp).resolve()
            self.checkpoint(root, 0, 100, complete=True)
            resume = self.checkpoint(root, 1, 42)
            # fold_02 尚未开始；fold_03 训练结束但测试被打断。
            final = self.checkpoint(root, 3, 100)
            before = (root / "fold_00/last.pt").read_bytes()
            with patch("sys.argv", ["train.py", "--resume", str(resume), "--all-folds", "--epochs", "100"]), \
                 patch.object(train, "train_fold") as train_fold, \
                 patch.object(train, "refresh_cv_metrics") as refresh:
                train.main()
            self.assertEqual([c.args[1] for c in train_fold.call_args_list], [1, 2, 3])
            self.assertEqual([c.args[-1] for c in train_fold.call_args_list], [resume, None, final])
            refresh.assert_called_once_with(root, 4, require_complete=True)
            self.assertEqual((root / "fold_00/last.pt").read_bytes(), before)

    def test_preflight_rejects_broken_later_fold_before_any_training(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp).resolve()
            resume = self.checkpoint(root, 0, 20)
            self.checkpoint(root, 1, 30)
            (root / "fold_01/last.pt").unlink()
            with patch("sys.argv", ["train.py", "--resume", str(resume), "--all-folds"]), \
                 patch.object(train, "train_fold") as train_fold:
                with self.assertRaisesRegex(FileNotFoundError, "last.pt"):
                    train.main()
                train_fold.assert_not_called()

    def test_changed_settings_and_missing_rng_cannot_silently_start_new_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            resume = self.checkpoint(root, 0, 20)
            moved = {**self.config(root), "device": "cuda:1"}
            self.assertEqual(plan_cv_resume(moved, "both", root, resume)[0][2], "resume")
            changed = {**self.config(root), "learning_rate": .1}
            with self.assertRaisesRegex(ValueError, "配置不一致"):
                plan_cv_resume(changed, "both", root, resume)
            ck = torch.load(resume, weights_only=True)
            ck.pop("rng")
            torch.save(ck, resume)
            with self.assertRaisesRegex(ValueError, "完整续训状态"):
                plan_cv_resume(self.config(root), "both", root, resume)

    def test_stale_test_results_are_reevaluated(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            resume = self.checkpoint(root, 0, 100, complete=True)
            (root / "fold_00/test_metrics.json").write_text(json.dumps({"best_epoch": 9, "checkpoint_epoch": 9}))
            plan = plan_cv_resume(self.config(root), "both", root, resume)
            self.assertEqual(plan[0][2], "resume")

    def test_unchanged_best_epoch_does_not_hide_outdated_training_completion(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            resume = self.checkpoint(root, 0, 100, complete=True)
            path = root / 'fold_00/test_metrics.json'
            info = json.loads(path.read_text())
            cfg = self.config(root)
            self.assertEqual(plan_cv_resume(cfg, 'both', root, resume)[0][2], 'skip')
            for stale_epoch in (99, None):
                stale = dict(info)
                if stale_epoch is None:
                    stale.pop('epochs_trained')
                else:
                    stale['epochs_trained'] = stale_epoch
                path.write_text(json.dumps(stale))
                before = path.read_bytes()
                self.assertEqual(plan_cv_resume(cfg, 'both', root, resume)[0][2], 'resume')
                self.assertEqual(path.read_bytes(), before)

    def test_changed_data_in_completed_fold_blocks_new_folds_without_writes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            resume = self.checkpoint(root, 0, 100, complete=True)
            cfg = self.config(root)
            path = Path(cfg['data_dir']) / 'SC4001E0.npz'
            stamp = path.stat()
            path.write_bytes(b'modified data')
            os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            before = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}
            with patch('sys.argv', ['train.py', '--resume', str(resume), '--all-folds']), \
                 patch.object(train, 'train_fold') as fit, patch.object(train, 'refresh_cv_metrics') as refresh:
                with self.assertRaisesRegex(ValueError, '数据文件内容或路径已改变'):
                    train.main()
                fit.assert_not_called()
                refresh.assert_not_called()
            self.assertFalse((root / 'fold_01').exists())
            self.assertEqual(before, {str(p.relative_to(root)): p.read_bytes()
                                      for p in root.rglob('*') if p.is_file()})

    def test_every_completed_fold_must_have_matching_split_and_data_version(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            resume = self.checkpoint(root, 0, 100, complete=True)
            later = self.checkpoint(root, 1, 100, complete=True)
            ck = torch.load(later, weights_only=True)
            ck['split']['train'], ck['split']['val'] = ck['split']['val'], ck['split']['train']
            torch.save(ck, later)
            with self.assertRaisesRegex(ValueError, '数据划分或排列已改变'):
                plan_cv_resume(self.config(root), 'both', root, resume)
            ck['split'] = make_split(self.config(root)['data_dir'], 1, 2024, 1, 4)
            first_key = next(iter(ck['split']['data_sha256']))
            ck['split']['data_sha256'][first_key] = 'different-version'
            torch.save(ck, later)
            with self.assertRaisesRegex(ValueError, '数据文件内容或路径已改变'):
                plan_cv_resume(self.config(root), 'both', root, resume)

    def test_hashless_checkpoint_cannot_be_skipped(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            resume = self.checkpoint(root, 0, 100, complete=True)
            ck = torch.load(resume, weights_only=True)
            del ck['split']['data_sha256']
            torch.save(ck, resume)
            with self.assertRaisesRegex(ValueError, '没有数据内容哈希'):
                plan_cv_resume(self.config(root), 'both', root, resume)

    def test_cv_snapshot_reads_content_once_and_preserves_individual_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            cfg = self.config(root)
            with patch('data_loader.splits.data_fingerprints', wraps=data_fingerprints) as fingerprints:
                splits = make_cv_splits(cfg['data_dir'], cfg['seed'], cfg['val_subjects'], cfg['n_folds'])
                fingerprints.assert_called_once()
            for fold, split in enumerate(splits):
                self.assertEqual(split, make_split(cfg['data_dir'], fold, cfg['seed'], cfg['val_subjects'], cfg['n_folds']))


if __name__ == "__main__":
    unittest.main()
