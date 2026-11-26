"""首轮中断恢复、实验目录碰撞及教师完成状态的回归检查。"""
import contextlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import train
from tests import test_distillation, test_cv_resume
from training.distillation import load_frozen_teacher, teacher_checkpoint_path
from training.experiment import train_fold
from training.resume import plan_cv_resume
from utils.config import ROOT, read_config


class TrainingStartupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_automatic_collision_is_atomic_and_custom_name_still_protected(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = read_config(ROOT / 'configs/edf20_teacher.json')
            cfg['output_dir'] = temp
            with patch.object(train, 'datetime') as clock:
                clock.now.return_value = datetime(2026, 10, 20, 10, 0)
                with ThreadPoolExecutor(max_workers=4) as pool:
                    paths = list(pool.map(lambda _: train.create_run_directory(cfg, 'both'), range(8)))
                self.assertEqual(len(set(paths)), 8)
                self.assertTrue(all(path.is_dir() for path in paths))
                explicit = train.create_run_directory(cfg, 'both', 'my_run')
                (explicit / 'keep.txt').write_text('original')
                with self.assertRaises(FileExistsError):
                    train.create_run_directory(cfg, 'both', 'my_run')
                self.assertEqual((explicit / 'keep.txt').read_text(), 'original')

    def test_cv_plan_restarts_legacy_initialization_and_accepts_epoch_zero(self):
        fixture = test_cv_resume.CVResumeTests()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            resume = fixture.checkpoint(root, 0, 100, complete=True)
            last = fixture.checkpoint(root, 1, 0)
            ck = torch.load(last, weights_only=True)
            ck.update(best_epoch=0, best_score=-1.)
            torch.save(ck, last)
            (last.parent / 'best.pt').unlink()
            cfg = fixture.config(root)
            self.assertEqual(plan_cv_resume(cfg, 'both', root, resume)[1][2], 'resume')
            metadata = {key: ck[key] for key in ('config', 'model_args', 'split')}
            (last.parent / 'experiment.json').write_text(json.dumps(metadata), encoding='utf-8')
            (last.parent / 'split.json').write_text(json.dumps(ck['split']), encoding='utf-8')
            last.unlink()
            plan = plan_cv_resume(cfg, 'both', root, last)
            self.assertEqual(plan[1], (1, None, 'restart'))
            self.assertFalse(last.exists())  # 规划保持只读。
            with patch('sys.argv', ['train.py', '--resume', str(last), '--all-folds']), \
                 patch.object(train, 'train_fold') as fit, patch.object(train, 'refresh_cv_metrics'), \
                 contextlib.redirect_stdout(io.StringIO()):
                train.main()
            self.assertTrue(fit.call_args_list[0].kwargs['restart_unstarted'])

    def test_first_epoch_interruption_replays_exactly_and_legacy_restart_works(self):
        fixture = test_distillation.DistillationTests()
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp).resolve()
            cfg, teacher_run, _ = fixture.setup_records(root)
            reference = root / 'reference'
            train_fold(cfg, 0, 'both', reference, max_train_batches=1, max_eval_batches=1)
            for legacy in (False, True):
                run = root / ('legacy' if legacy else 'interrupted')
                with patch('training.experiment.run_epoch', side_effect=KeyboardInterrupt), \
                     self.assertRaises(KeyboardInterrupt):
                    train_fold(cfg, 0, 'both', run, max_train_batches=1, max_eval_batches=1)
                last = run / 'fold_00/last.pt'
                initial = torch.load(last, weights_only=True)
                self.assertEqual(initial['epoch'], 0)
                self.assertEqual(initial['history'], [])
                self.assertFalse((last.parent / 'best.pt').exists())
                self.assertIn('completion', initial['teacher_snapshot'])
                plan = plan_cv_resume(cfg, 'both', run, last, 1, 1)
                self.assertEqual(plan[0][2], 'resume')
                if legacy:
                    last.unlink()
                    self.assertEqual(plan_cv_resume(cfg, 'both', run, last, 1, 1)[0][2], 'restart')
                    train_fold(cfg, 0, 'both', run, max_train_batches=1, max_eval_batches=1,
                               restart_unstarted=True)
                else:
                    train_fold(cfg, 0, 'both', run, max_train_batches=1, max_eval_batches=1, resume=last)
                expected = torch.load(reference / 'fold_00/last.pt', weights_only=True)
                actual = torch.load(last, weights_only=True)
                for key in expected['model_state']:
                    torch.testing.assert_close(expected['model_state'][key], actual['model_state'][key], rtol=0, atol=0)

    def test_student_rejects_incomplete_and_stale_teacher_but_accepts_early_stop(self):
        fixture = test_distillation.DistillationTests()
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp).resolve()
            cfg, teacher_run, _ = fixture.setup_records(root)
            directory = teacher_run / 'fold_00'
            last = torch.load(directory / 'last.pt', weights_only=True)
            metrics = json.loads((directory / 'test_metrics.json').read_text())
            best = torch.load(directory / 'best.pt', weights_only=True)
            _, snapshot = load_frozen_teacher(cfg, best['split'], 'cpu')
            self.assertEqual(snapshot['completion']['stop_reason'], 'epoch_limit')
            last['target_epochs'] = 100
            last['config']['epochs'] = 100
            last['stop_reason'] = None
            torch.save(last, directory / 'last.pt')
            with self.assertRaisesRegex(ValueError, '教师尚未完成训练'):
                teacher_checkpoint_path(cfg, 0)
            # 入口失败时还没有创建学生实验目录。
            with patch.object(train, 'read_config', return_value=cfg), \
                 patch('sys.argv', ['train.py', '--config', 'unused.json']), \
                 self.assertRaisesRegex(ValueError, '教师尚未完成训练'):
                train.main()
            self.assertFalse(Path(cfg['output_dir']).exists())
            last['config'].update(early_stopping=True, patience=1)
            last['epoch'] = 2
            torch.save(last, directory / 'last.pt')
            with self.assertRaisesRegex(ValueError, '测试结果与当前训练检查点不一致'):
                teacher_checkpoint_path(cfg, 0)
            metrics['epochs_trained'] = 2
            metrics['training_stop_reason'] = 'early_stopping'
            (directory / 'test_metrics.json').write_text(json.dumps(metrics))
            _, snapshot = load_frozen_teacher(cfg, best['split'], 'cpu')
            self.assertEqual(snapshot['completion']['stop_reason'], 'early_stopping')
            metrics['checkpoint_epoch'] = 0
            (directory / 'test_metrics.json').write_text(json.dumps(metrics))
            with self.assertRaisesRegex(ValueError, '测试结果与当前训练检查点不一致'):
                teacher_checkpoint_path(cfg, 0)
            (directory / 'test_metrics.json').unlink()
            with self.assertRaisesRegex(ValueError, '缺少 test_metrics.json'):
                teacher_checkpoint_path(cfg, 0)


if __name__ == '__main__':
    unittest.main()
