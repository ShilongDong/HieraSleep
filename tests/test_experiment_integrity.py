"""早停后交叉验证恢复和仅补做测试的回归验证。"""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from tests import test_distillation
from data_loader.tasks import task_spec
from preprocessing.common import save_record
from utils.config import ROOT, read_config
from utils.project_paths import data_root
from training.experiment import train_fold
from training.resume import plan_cv_resume
from training.completion import completion_reason


class ExperimentIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setup_run(self, root, early=False):
        shapes, classes = task_spec('ucd')
        names = json.loads((data_root() / 'splits/ucd_records.json').read_text(encoding='utf-8'))
        rng = np.random.default_rng(12)
        files = []
        for name in names:
            path = root / 'data' / name
            save_record(path, {k: rng.normal(size=(5, *s)).astype(np.float32) for k, s in shapes.items()},
                        np.arange(5), np.arange(5), {k: 100 for k in shapes},
                        {k: 'EDF_NV' for k in shapes}, classes)
            files.append(str(path))
        cfg = read_config(ROOT / 'configs/ucd_teacher.json')
        cfg.update(data_dir=str(root/'data'), device='cpu', batch_size=2, sequence_length=5, epochs=1,
                   model=dict(feature_dim=8, num_heads=1, feedforward_dim=16, dropout=0.,
                              architecture='resnet_perceiver_teacher', apply_modality_mask=False,
                              mask_stage='after_encoder', compensation=False))
        if early:
            cfg.update(epochs=5, early_stopping=True, patience=1, learning_rate=0)
            cfg.pop('lr_schedule')
            cfg['lr_milestones'] = [10]
        run = root / 'run'
        train_fold(cfg, 0, 'both', run, max_train_batches=1, max_eval_batches=1)
        return cfg, files, run

    def test_early_stopped_fold_skipped_or_only_retested_without_training(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            cfg, files, run = self.setup_run(root, early=True)
            last = run / 'fold_00/last.pt'
            ck = torch.load(last, weights_only=True)
            self.assertEqual(ck['epoch'], 2)
            self.assertEqual(ck['stop_reason'], 'early_stopping')
            self.assertEqual(plan_cv_resume(cfg, 'both', run, last, 1, 1)[0][2], 'skip')
            # 上限增加也不撤销既定早停；同时兼容旧版没有stop_reason的检查点。
            cfg['epochs'] = 7
            del ck['stop_reason']
            del ck['target_epochs']
            torch.save(ck, last)
            self.assertEqual(plan_cv_resume(cfg, 'both', run, last, 1, 1)[0][2], 'skip')
            (run / 'fold_00/test_metrics.json').unlink()
            (run / 'fold_00/test_predictions.npz').unlink()
            self.assertEqual(plan_cv_resume(cfg, 'both', run, last, 1, 1)[0][2], 'resume')
            before = last.read_bytes()
            history = (run / 'fold_00/history.json').read_bytes()
            with patch('torch.optim.Adam.step', side_effect=AssertionError('早停之后不能再更新参数')):
                train_fold(cfg, 0, 'both', run, max_train_batches=1, max_eval_batches=1, resume=last)
            self.assertEqual(before, last.read_bytes())
            self.assertEqual(history, (run / 'fold_00/history.json').read_bytes())
            metrics = json.loads((run / 'fold_00/test_metrics.json').read_text(encoding='utf-8'))
            self.assertEqual(metrics['epochs_trained'], 2)
            self.assertEqual(metrics['training_stop_reason'], 'early_stopping')

    def test_epoch_limit_can_still_be_extended(self):
        ck = {'config': {'early_stopping': True, 'patience': 10}, 'epoch': 2, 'best_epoch': 1, 'stop_reason': 'epoch_limit'}
        self.assertEqual(completion_reason(ck, 2), 'epoch_limit')
        self.assertIsNone(completion_reason(ck, 5))

    def test_extended_training_interrupted_before_test_is_retested_without_optimizer_updates(self):
        from training import experiment
        from training.distillation import teacher_completion
        fixture = test_distillation.DistillationTests()
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp).resolve()
            _, run, _ = fixture.setup_records(root, auxiliary=True, temporal='local_global')
            directory = run / 'fold_00'
            last = directory / 'last.pt'
            checkpoint = torch.load(last, weights_only=True)
            cfg = checkpoint['config']; cfg['epochs'] = 2
            best_before = (directory / 'best.pt').read_bytes()
            original = experiment.run_epoch
            calls = 0

            def interrupted_epoch(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 3:
                    raise KeyboardInterrupt('末轮已保存，测试尚未更新')
                result = original(*args, **kwargs)
                if calls == 2:
                    # 验证分数持平，最佳轮次保持不变。
                    result[0][cfg.get('selection_metric', 'macro_f1')] = checkpoint['best_score']
                return result

            with patch.object(experiment, 'run_epoch', side_effect=interrupted_epoch), \
                 self.assertRaises(KeyboardInterrupt):
                train_fold(cfg, 0, 'both', run, max_train_batches=1, max_eval_batches=1, resume=last)
            self.assertEqual(calls, 3)
            updated = torch.load(last, weights_only=True)
            self.assertEqual(updated['epoch'], 2)
            self.assertEqual(updated['best_epoch'], checkpoint['best_epoch'])
            metrics_path = directory / 'test_metrics.json'
            self.assertEqual(json.loads(metrics_path.read_text())['epochs_trained'], 1)
            self.assertEqual(plan_cv_resume(cfg, 'both', run, last, 1, 1)[0][2], 'resume')
            with self.assertRaisesRegex(ValueError, '测试结果与当前训练检查点不一致'):
                teacher_completion(directory / 'best.pt')
            last_before = last.read_bytes()
            history_before = (directory / 'history.json').read_bytes()
            with patch('torch.optim.Adam.step', side_effect=AssertionError('补测不应训练')), \
                 patch.object(experiment, 'run_epoch', wraps=original) as evaluate_only:
                metrics = train_fold(cfg, 0, 'both', run, max_train_batches=1, max_eval_batches=1, resume=last)
            evaluate_only.assert_called_once()
            self.assertEqual(last_before, last.read_bytes())
            self.assertEqual(history_before, (directory / 'history.json').read_bytes())
            self.assertEqual(best_before, (directory / 'best.pt').read_bytes())
            self.assertEqual(metrics['epochs_trained'], 2)
            self.assertEqual(teacher_completion(directory / 'best.pt')['completed_epoch'], 2)
            self.assertEqual(plan_cv_resume(cfg, 'both', run, last, 1, 1)[0][2], 'skip')

    def test_changed_data_blocks_next_fold_before_statistics_or_writes(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            cfg, files, run = self.setup_run(Path(temp))
            path = Path(files[0])
            with np.load(path) as z:
                fields = {key: z[key] for key in z.files}
            fields['eeg'] = fields['eeg'] + 1
            np.savez(path, **fields)
            before = {str(p.relative_to(run)): p.read_bytes() for p in run.rglob('*') if p.is_file()}
            with patch('training.experiment.fit_statistics') as fit:
                with self.assertRaisesRegex(ValueError, '交叉验证数据版本不一致'):
                    train_fold(cfg, 1, 'both', run, max_train_batches=1, max_eval_batches=1)
                fit.assert_not_called()
            self.assertFalse((run / 'fold_01').exists())
            self.assertEqual(before, {str(p.relative_to(run)): p.read_bytes()
                                      for p in run.rglob('*') if p.is_file()})

    def test_interrupted_prediction_write_cannot_mark_old_predictions_as_current(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            cfg, _, run = self.setup_run(Path(temp))
            directory = run / 'fold_00'
            old_metrics = (directory / 'test_metrics.json').read_bytes()
            old_predictions = (directory / 'test_predictions.npz').read_bytes()
            cfg['epochs'] = 2
            last = directory / 'last.pt'
            with patch('training.experiment.np.savez', side_effect=OSError('模拟预测写入失败')), \
                 self.assertRaisesRegex(OSError, '预测写入失败'):
                train_fold(cfg, 0, 'both', run, max_train_batches=1, max_eval_batches=1, resume=last)
            self.assertEqual(torch.load(last, weights_only=True)['epoch'], 2)
            self.assertEqual((directory / 'test_metrics.json').read_bytes(), old_metrics)
            self.assertEqual((directory / 'test_predictions.npz').read_bytes(), old_predictions)
            self.assertFalse((directory / 'test_predictions.npz.tmp').exists())
            # 轮次已经完成，恢复仅补做测试，随后正常提交新测试记录。
            with patch('torch.optim.Adam.step', side_effect=AssertionError('补做测试不应更新参数')):
                train_fold(cfg, 0, 'both', run, max_train_batches=1, max_eval_batches=1, resume=last)
            metrics = json.loads((directory / 'test_metrics.json').read_text(encoding='utf-8'))
            self.assertEqual(metrics['epochs_trained'], 2)

    def test_unchanged_data_allows_next_fold(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            cfg, _, run = self.setup_run(Path(temp))
            train_fold(cfg, 1, 'both', run, max_train_batches=1, max_eval_batches=1)
            first = json.loads((run / 'fold_00/split.json').read_text())
            second = json.loads((run / 'fold_01/split.json').read_text())
            self.assertEqual(first['data_sha256'], second['data_sha256'])
            self.assertNotEqual(first['subjects']['test'], second['subjects']['test'])
