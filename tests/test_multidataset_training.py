"""UCD/MHR 全流程：划分、训练、检查点、评估、推理和交叉验证汇总。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from preprocessing.common import save_record
from data_loader.tasks import task_spec
from data_loader.splits import make_split
from data_loader.dataset import fit_statistics, SleepDataset
from models.sleepnet import SleepNet
from training.experiment import train_fold
from utils.config import ROOT, read_config
from utils.project_paths import data_root


class MultiDatasetTests(unittest.TestCase):
    def test_full_training_evaluation_prediction(self):
        import evaluate, predict
        from train import refresh_cv_metrics
        torch.set_num_threads(2)
        for dataset in ('ucd', 'mhr'):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                data = root / 'data'
                data.mkdir()
                shapes, classes = task_spec(dataset)
                names = json.loads((data_root() / f'splits/{dataset}_records.json').read_text(encoding='utf-8'))
                rng = np.random.default_rng(12)
                n = len(classes)
                for name in names:
                    signals = {key: rng.normal(size=(n, *shape)).astype(np.float32) for key, shape in shapes.items()}
                    save_record(data / name, signals, np.arange(n), np.arange(n),
                                {k: s[1] / 30 for k, s in shapes.items()},
                                {k: ('EDF_NV' if dataset == 'ucd' else 'g' if k == 'motion' else 'bpm') for k in shapes},
                                classes)
                cfg = read_config(ROOT / f'configs/{dataset}_teacher.json')
                cfg.update(data_dir=str(data), device='cpu', epochs=1, sequence_length=n,
                           batch_size=2, model={'feature_dim': 8, 'num_heads': 1,
                           'feedforward_dim': 16, 'dropout': 0., 'architecture': 'resnet_perceiver_teacher', 'apply_modality_mask': False, 'mask_stage': 'after_encoder'},
                           missing=None)
                tested = []
                for fold in range(10):
                    split = make_split(data, fold, val_subjects=4, n_folds=10,
                                       permutation_path=cfg['permutation_path'], dataset=dataset)
                    groups = [set(split['subjects'][k]) for k in ('train', 'val', 'test')]
                    self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
                    tested.extend(groups[2])
                self.assertEqual(len(tested), len(names))
                self.assertEqual(len(set(tested)), len(names))
                run = root / 'run'
                metrics = train_fold(cfg, 0, 'both', run, max_train_batches=1, max_eval_batches=1)
                self.assertEqual(len(metrics['confusion_matrix']), n)
                self.assertFalse(metrics['mask_applied'])
                self.assertEqual(metrics['missing_rate'], 0.)
                self.assertEqual(metrics['mask_stage'], 'none')
                self.assertEqual(metrics['normalization_scope'], 'complete_training_signals')
                ck = run / 'fold_00/best.pt'
                saved = torch.load(ck, map_location='cpu', weights_only=True)
                self.assertEqual(saved['normalization'], fit_statistics(saved['split']['train'], dataset)[0])
                self.assertEqual(saved['model_args']['mask_stage'], 'after_encoder')
                with patch('sys.argv', ['evaluate', '--checkpoint', str(ck), '--batch-size', '2']), patch('torch.cuda.is_available', return_value=False):
                    evaluate.main()
                output = root / 'prediction.npz'
                with patch('sys.argv', ['predict', '--checkpoint', str(ck), '--record', str(data / names[0]), '--output', str(output)]), patch('torch.cuda.is_available', return_value=False):
                    predict.main()
                with np.load(output) as z:
                    self.assertEqual(z['probabilities'].shape, (n, n))
                    self.assertEqual(z['class_names'].tolist(), classes)
                with self.assertRaisesRegex(ValueError, '汇总折数与实验配置不一致'):
                    refresh_cv_metrics(run, 1, require_complete=True)
                self.assertFalse((run / 'cv_metrics.json').exists())
                summary = json.loads((run / 'fold_00/test_metrics.json').read_text())
                self.assertEqual(len(summary['confusion_matrix']), n)
                self.assertTrue(summary['smoke_test'])
                self.assertFalse(summary['mask_applied'])
                self.assertEqual(summary['missing_rate'], 0.)
                self.assertEqual(summary['mask_stage'], 'none')
                self.assertFalse(summary['complete_waveforms_encoded'])
                # 填充位置的任意波形不能改变有效片段结果。
                stats, _ = fit_statistics([data / names[0]], dataset)
                item = SleepDataset([data / names[0]], stats, n+1, dataset=dataset)[0]
                model = SleepNet(dataset=dataset, feature_dim=8, num_heads=1, feedforward_dim=16, dropout=0.).eval()
                signals = {k: item[k][None] for k in shapes}
                with torch.no_grad():
                    before = model(signals, lengths=torch.tensor([n]))
                    changed = {k: v.clone() for k,v in signals.items()}
                    for value in changed.values():
                        value[:, -1] = 1e6
                    after = model(changed, lengths=torch.tensor([n]))
                torch.testing.assert_close(before[:, :n], after[:, :n])


if __name__ == '__main__':
    unittest.main()
