"""针对审查问题的回归测试。"""
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import torch
from torch import nn
from data_loader.records import read_record
from data_loader.dataset import SleepDataset
from data_loader.splits import make_split
from training.engine import run_epoch
from training.checkpoints import capture_rng, restore_rng, save_checkpoint, provenance
from utils.config import ROOT, read_config
from training.experiment import train_fold

class FixedModel(nn.Module):
    def forward(self, eeg, eog, lengths):
        return eeg

class RepairTests(unittest.TestCase):
    def test_weighted_global_loss(self):
        batches = []
        for logits, labels in [([[3.,0.,0.,0.,0.],[0.,3.,0.,0.,0.]],[0,1]),
                               ([[0.,0.,0.,0.,3.],[3.,0.,0.,0.,0.]],[4,4])]:
            x = torch.tensor(logits).unsqueeze(0)
            batches.append({"eeg":x,"eog":x,"length":torch.tensor([2]),"labels":torch.tensor(labels).unsqueeze(0)})
        criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.,2.,3.,4.,10.]))
        metrics, _, _ = run_epoch(FixedModel(), batches, criterion, "cpu")
        reference = criterion(torch.cat([b["eeg"].reshape(-1,5) for b in batches]), torch.cat([b["labels"].flatten() for b in batches]))
        self.assertAlmostEqual(metrics["loss"], reference.item(), places=6)

    def test_units_and_label_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp, "SC4001E0.npz")
            x = np.ones((2,1,3000), dtype=np.float32)
            np.savez(p,eeg=x*1e-6,eog=x*1e-6,y=[0,1],fs=100,signal_unit="V")
            np.testing.assert_allclose(read_record(p)[0], x)
            np.savez(p,x_EEG=x*1e-4,x_EOG=x*1e-4,y=[0,1],fs=100,signal_scale=100)
            np.testing.assert_allclose(read_record(p)[0], x)
            for changes in ({"y":[0.9,1.9]}, {"signal_unit":"unknown"}, {"fs":99}, {"epoch_indices":[0.5,1.5]}):
                args = dict(eeg=x,eog=x,y=[0,1],fs=100,signal_unit="uV")
                args.update(changes);np.savez(p,**args)
                with self.assertRaises(ValueError): read_record(p)

    def test_unlabeled_prediction_dataset(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp,"SC4001E0.npz")
            x=np.ones((3,1,3000),dtype=np.float32)
            np.savez(p,eeg=x,eog=x,fs=100,signal_unit="uV",epoch_indices=[0,1,2])
            with self.assertRaises(ValueError): read_record(p)
            stats={key:{"mean":0.,"std":1.} for key in ("eeg","eog")}
            ds=SleepDataset([p],stats,seq_len=2,require_labels=False)
            self.assertEqual([ds[i]["length"] for i in range(len(ds))],[2,1])

    def test_incomplete_nights_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            for subject in range(400,420): Path(temp,f"SC{subject}1E0.npz").touch()
            cfg=read_config(ROOT/"configs/edf20_teacher.json")
            with self.assertRaises(ValueError):
                make_split(temp,n_folds=20,permutation_path=cfg["permutation_path"],dataset="edf20")

    def test_data_content_fingerprints(self):
        with tempfile.TemporaryDirectory() as temp:
            for subject in range(400, 403):
                Path(temp, f"SC{subject}1E0.npz").write_bytes(b"original data")
            original = make_split(temp, val_subjects=1, n_folds=3)
            self.assertEqual(original, make_split(temp, val_subjects=1, n_folds=3))
            path = Path(temp, "SC4001E0.npz")
            stamp = path.stat()
            path.write_bytes(b"modified data")
            import os
            os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            changed = make_split(temp, val_subjects=1, n_folds=3)
            self.assertEqual(original["subjects"], changed["subjects"])
            self.assertNotEqual(original["data_sha256"], changed["data_sha256"])

    def test_failed_resume_preserves_records(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            data.mkdir()
            for subject in range(400, 403):
                (data / f"SC{subject}1E0.npz").write_bytes(b"original data")
            run = root / "experiment"
            directory = run / "fold_00"
            directory.mkdir(parents=True)
            cfg = read_config(ROOT / "configs/edf20_teacher.json")
            cfg.update(data_dir=str(data), dataset=None, n_folds=3,
                       val_subjects=1, permutation_path=None, epochs=3, device="cpu")
            split = make_split(data, val_subjects=1, n_folds=3)
            checkpoint = {"config":cfg, "model_args":{"mode":"both", "architecture":"resnet_perceiver_teacher"}, "split":split,
                          "normalization":{}, "train_class_counts":[1]*5, "epoch":2,
                          "optimizer_state":{}, "scheduler_state":{}, "rng":{},
                          "history":[], "best_score":0.5, "best_epoch":1}
            path = directory / "last.pt"
            (directory / "best.pt").touch()
            records = [run / "config.json"] + [directory / name for name in
                       ("split.json", "normalization.json", "experiment.json", "history.json")]
            for record in records:
                record.write_bytes(b"original experiment record")
            before = {str(p.relative_to(run)):p.read_bytes() for p in run.rglob("*") if p.is_file()}
            def unchanged():
                self.assertEqual(before, {str(p.relative_to(run)):p.read_bytes()
                                         for p in run.rglob("*") if p.is_file() and p != path})
            # 直接调用与命令行调用都必须先拒绝非法轮数，不能改写配置。
            save_checkpoint(path, checkpoint)
            with self.assertRaisesRegex(ValueError, "目标轮数不能更小"):
                train_fold(cfg, 0, "both", run, epochs=1, resume=path)
            unchanged()
            # 新增或删除配置字段同样属于改变实验条件，必须先拒绝。
            for changed_cfg in ({**cfg, "missing": {"strategy":"cim_nested_v1", "rate":0,
                                                   "chunk_epochs":25, "seed":2024}},
                                {key:value for key,value in cfg.items() if key != "class_weights"}):
                with patch("training.experiment.make_split") as splitter:
                    with self.assertRaisesRegex(ValueError, "续训配置 .* 不一致"):
                        train_fold(changed_cfg, 0, "both", run, resume=path)
                    splitter.assert_not_called()
                unchanged()
            import train
            with patch("sys.argv", ["train.py", "--resume", str(path), "--epochs", "1"]):
                with self.assertRaisesRegex(ValueError, "目标轮数不能更小"):
                    train.main()
            unchanged()
            # 文件名、大小及时间戳相同，内容变化也必须拒绝续训。
            changed_path = data / "SC4001E0.npz"
            stamp = changed_path.stat()
            changed_path.write_bytes(b"modified data")
            import os
            os.utime(changed_path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            with self.assertRaisesRegex(ValueError, "数据文件内容或路径已改变"):
                train_fold(cfg, 0, "both", run, resume=path)
            unchanged()
            # 不能将现在的数据哈希补到旧检查点，冒充原训练数据版本。
            del checkpoint["split"]["data_sha256"]
            save_checkpoint(path, checkpoint)
            with self.assertRaisesRegex(ValueError, "旧检查点没有数据内容哈希"):
                train_fold(cfg, 0, "both", run, resume=path)
            unchanged()

    def test_rng_checkpoint_and_provenance(self):
        import random
        generators={"train":torch.Generator().manual_seed(23)}
        state=capture_rng(generators)
        expected=(random.random(),np.random.rand(),torch.rand(3),torch.randperm(7,generator=generators["train"]))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp,"last.pt")
            save_checkpoint(path,{"rng":state,"smoke_test":True,"max_train_batches":2,"max_eval_batches":1})
            saved=torch.load(path,weights_only=True)
            restore_rng(saved["rng"],generators)
            actual=(random.random(),np.random.rand(),torch.rand(3),torch.randperm(7,generator=generators["train"]))
            self.assertEqual(expected[:2],actual[:2]);self.assertTrue(torch.equal(expected[2],actual[2]))
            self.assertTrue(torch.equal(expected[3],actual[3]))
            self.assertTrue(provenance(saved,path)["smoke_test"])

if __name__ == "__main__":
    unittest.main()
