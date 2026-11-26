"""验证辅助脚本使用训练入口实际创建的目录，不启动训练。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import numpy as np
import torch
from scripts import run_edf78_validation as validation
from scripts import verify_edf78 as preprocessing_validation
from train import new_run_name
from evaluation.metrics import classification_metrics
from utils.config import ROOT, read_config, save_json
from utils.project_paths import data_root


class ValidationScriptTests(unittest.TestCase):
    def test_result_directory_matches_training_command(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "outputs/edf78"
            output.mkdir(parents=True)
            (output / "preprocessing_validation.json").write_text(
                json.dumps({"status": "passed", "data_sha256": {}}), encoding="utf-8")
            cfg = {"epochs": 100, "n_folds": 10, "early_stopping": False,
                   "data_dir": str(root / "data"), "output_dir": str(output)}
            process = Mock(stdout=[], pid=123)
            process.wait.return_value = 0
            process.poll.return_value = 0
            with patch.object(validation, "ROOT", root), \
                 patch.object(validation, "read_config", return_value=cfg), \
                 patch.object(validation, "data_fingerprints", return_value={}), \
                 patch.object(validation.subprocess, "Popen", return_value=process) as popen, \
                 patch.object(validation, "check_results", return_value={"status": "passed", "metrics": {}}) as check:
                validation.main()
            command = popen.call_args.args[0]
            custom = command[command.index("--run-name") + 1]
            expected = output / new_run_name(cfg, "both", custom)
            self.assertEqual(check.call_args.args[0], expected)
            self.assertTrue((expected / "full_validation.json").is_file())
            status = json.loads((output / "validation_status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["run_dir"], str(expected))
            self.assertEqual(status["status"], "passed")
            self.assertEqual(status["folds"], 10)

    def test_preprocessing_checks_configured_folds_and_validation_subjects(self):
        cfg = read_config(ROOT / 'configs/edf78_teacher.json')
        names = json.loads((data_root() / 'splits/edf78_records.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp)
            for name in names:
                (data / name).touch()
            cfg['data_dir'] = str(data)
            files = sorted(data.glob('SC*.npz'))
            for n_folds, n_val in ((10, 7), (20, 4)):
                with self.subTest(n_folds=n_folds, val_subjects=n_val):
                    cfg.update(n_folds=n_folds, val_subjects=n_val)
                    folds = preprocessing_validation.verify_splits(cfg, files, {})
                    self.assertEqual(len(folds), n_folds)
                    tested = [s for fold in folds for s in fold['subjects']['test']]
                    self.assertEqual(len(tested), len(set(tested)))
                    self.assertEqual(len(tested), 78)
                    self.assertTrue(all(len(fold['subjects']['val']) == n_val for fold in folds))

    def test_result_check_accepts_ten_folds_and_rejects_inconsistent_counts(self):
        # 构造轻量结果文件验证校验逻辑，不启动训练。
        def read_record(path):
            return None, None, np.array([int(path) % 5]), None

        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            save_json(run / 'config.json', {'n_folds': 10})
            all_y = []
            for fold, test_ids in enumerate(np.array_split(np.arange(78), 10)):
                directory = run / f'fold_{fold:02d}'
                directory.mkdir()
                remaining = [i for i in range(78) if i not in test_ids]
                split = {'fold': fold, 'n_folds': 10, 'data_sha256': {},
                         'train': remaining[7:], 'val': remaining[:7], 'test': test_ids.tolist(),
                         'subjects': {'test': test_ids.tolist()}}
                history = [{'epoch': epoch,
                            **{key: {'epochs': len(split[key]), 'partial_evaluation': False,
                                     'loss': .2, 'accuracy': 1., 'macro_f1': 1.}
                               for key in ('train', 'val')}} for epoch in range(1, 101)]
                save_json(directory / 'history.json', history)
                torch.save({'epoch': 100, 'history': history, 'best_epoch': 1, 'split': split,
                            'smoke_test': False, 'max_train_batches': None, 'max_eval_batches': None},
                           directory / 'last.pt')
                torch.save({'epoch': 1}, directory / 'best.pt')
                y = test_ids % 5
                all_y.extend(y.tolist())
                metrics = classification_metrics(y, y)
                save_json(directory / 'test_metrics.json', {**metrics, 'partial_evaluation': False, 'smoke_test': False})
                np.savez(directory / 'test_predictions.npz', y=y, pred=y)
            save_json(run / 'cv_metrics.json', {**classification_metrics(all_y, all_y), 'smoke_test': False})
            report = {'data_sha256': {}, 'epochs': 78}
            with patch.object(validation, 'read_record', side_effect=read_record):
                result = validation.check_results(run, report)
                self.assertEqual(result['folds'], 10)
                self.assertEqual(len(result['fold_results']), 10)
                save_json(run / 'config.json', {'n_folds': 20})
                with self.assertRaisesRegex(AssertionError, '20 折'):
                    validation.check_results(run, report)
                save_json(run / 'config.json', {'n_folds': 10})
                path = run / 'fold_00/last.pt'
                ck = torch.load(path, weights_only=True)
                ck['split']['n_folds'] = 20
                torch.save(ck, path)
                with self.assertRaisesRegex(AssertionError, '折数与实验配置不一致'):
                    validation.check_results(run, report)
