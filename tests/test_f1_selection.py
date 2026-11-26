"""固定Macro-F1选模、显式教师路径及历史命令兼容。"""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import train
from tests import test_distillation as integration
from tests import test_cv_refresh as cv_fixture
from training import experiment
from training.conditions import input_metadata
from utils.config import ROOT, read_config, validate_training_config


class F1SelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def run_with_scores(self, cfg, run, start=0, epochs=None, resume=None,
                        scores=((.70, .90), (.85, .80), (.85, .95))):
        actual, counter = experiment.run_epoch, start

        def measured(*args, **kwargs):
            nonlocal counter
            result = actual(*args, **kwargs)
            optimizer = args[4] if len(args) > 4 else kwargs.get('optimizer')
            if optimizer is not None:
                counter += 1
            elif getattr(args[1], '_selection_test_group', '') == 'val':
                result[0]['accuracy'], result[0]['macro_f1'] = scores[counter-1]
            return result

        data_loader = experiment.DataLoader

        def marked(dataset, *args, **kwargs):
            loader = data_loader(dataset, *args, **kwargs)
            from data_loader.splits import make_split
            split = make_split(cfg['data_dir'], 0, cfg['seed'], cfg['val_subjects'],
                               cfg['n_folds'], cfg['permutation_path'], cfg['dataset'])
            loader._selection_test_group = 'val' if dataset.files == split['val'] else 'other'
            return loader

        with patch.object(experiment, 'DataLoader', side_effect=marked), \
             patch.object(experiment, 'run_epoch', side_effect=measured):
            experiment.train_fold(cfg, 0, 'both', run, epochs=epochs, resume=resume,
                                  max_train_batches=1, max_eval_batches=1)

    def test_all_defaults_select_f1_and_reject_accuracy_training(self):
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            for role in ('teacher', 'student'):
                cfg = read_config(ROOT/f'configs/{dataset}_{role}.json')
                self.assertEqual(cfg['selection_metric'], 'macro_f1')
                self.assertEqual(input_metadata(cfg, cfg['model'])['selection_metric'], 'macro_f1')
                if role == 'student':
                    self.assertEqual(cfg['lr_milestones'], [60, 80])
                    self.assertFalse(cfg['model'].get('auxiliary_classification', False))
                    section = cfg['distillation']['temporal_prototype_distillation']
                    self.assertEqual(section['weight'], .1)
                    self.assertEqual(section['prototypes_per_class'], 2)
                cfg['selection_metric'] = 'accuracy'
                with self.assertRaisesRegex(ValueError, '固定按验证集Macro-F1'):
                    validate_training_config(cfg)
                # 历史ACC结果仍按真实身份读取，不误标成F1。
                self.assertEqual(input_metadata(cfg, cfg['model'])['selection_metric'], 'accuracy')

    def test_teacher_and_student_choose_f1_best_and_resume_exactly(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            student, teacher_run, _ = integration.DistillationTests().setup_records(root)
            teacher = torch.load(teacher_run/'fold_00/last.pt', weights_only=True)['config']
            for role, original in (('teacher', teacher), ('student', student)):
                with self.subTest(role=role):
                    cfg = copy.deepcopy(original)
                    cfg.update(epochs=3)
                    continuous, resumed = root/f'{role}_f1', root/f'{role}_resumed'
                    self.run_with_scores(cfg, continuous)
                    self.run_with_scores(cfg, resumed, epochs=1)
                    last = resumed/'fold_00/last.pt'
                    self.run_with_scores(cfg, resumed, start=1, resume=last)
                    a = torch.load(continuous/'fold_00/last.pt', weights_only=True)
                    b = torch.load(last, weights_only=True)
                    best = torch.load(last.with_name('best.pt'), weights_only=True)
                    self.assertEqual((b['best_epoch'], best['epoch']), (3, 3))
                    self.assertEqual(b['best_score'], .95)
                    self.assertEqual(best['best_score'], .95)
                    self.assertEqual(a['history'], b['history'])
                    self.assertEqual(b['selection_metric'], 'macro_f1')
                    self.assertEqual(b['history'][2]['selection_score'], .95)
                    for key, value in a['model_state'].items():
                        torch.testing.assert_close(value, b['model_state'][key], rtol=0, atol=0)
                    for name in ('experiment.json', 'test_metrics.json'):
                        info = json.loads((resumed/'fold_00'/name).read_text(encoding='utf-8'))
                        self.assertEqual(info['selection_metric'], 'macro_f1')
                    changed = copy.deepcopy(cfg)
                    changed['selection_metric'] = 'accuracy'
                    with self.assertRaisesRegex(ValueError, '固定按验证集Macro-F1'):
                        experiment.train_fold(changed, 0, 'both', resumed, resume=last,
                                              max_train_batches=1, max_eval_batches=1)

    def test_legacy_f1_config_and_f1_ties_keep_earlier_epoch(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            _, teacher_run, _ = integration.DistillationTests().setup_records(root)
            cfg = torch.load(teacher_run/'fold_00/last.pt', weights_only=True)['config']
            cfg.pop('selection_metric')
            cfg['epochs'] = 3
            self.run_with_scores(cfg, root/'legacy', scores=((.70, .90), (.85, .95), (.95, .95)))
            best = torch.load(root/'legacy/fold_00/best.pt', weights_only=True)
            self.assertEqual(best['epoch'], 2)
            self.assertEqual(best['selection_metric'], 'macro_f1')

    def test_cli_uses_f1_teacher_and_only_accepts_legacy_f1_option(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            default = read_config(ROOT/'configs/edf20_student.json')
            self.assertIsNone(default['distillation']['teacher_run'])
            teacher = str(Path(tmp) / 'teacher')
            for index, extra in enumerate(([], ['--selection-metric', 'macro_f1'])):
                cfg = copy.deepcopy(default)
                cfg['output_dir'] = tmp
                with patch.object(train, 'read_config', return_value=cfg), \
                     patch.object(train, 'train_fold') as fit, \
                     patch('training.distillation.teacher_checkpoint_path', return_value=Path(tmp)/'best.pt'), \
                     patch('sys.argv', ['train.py', '--config', 'unused.json', '--run-name', str(index),
                                        '--teacher-run', teacher, *extra]):
                    train.main()
                actual, _, _, run = fit.call_args.args[:4]
                self.assertEqual(actual['selection_metric'], 'macro_f1')
                self.assertEqual(actual['distillation']['teacher_run'], str(Path(teacher).resolve()))
                self.assertTrue(run.name.endswith('SelectF1'))
            with patch('sys.argv', ['train.py', '--selection-metric', 'accuracy']), \
                 patch.object(train, 'train_fold') as fit, contextlib.redirect_stderr(io.StringIO()), \
                 self.assertRaises(SystemExit) as error:
                train.main()
            self.assertEqual(error.exception.code, 2)
            fit.assert_not_called()

    def test_cv_summary_records_f1_and_rejects_mixed_rules(self):
        fixture = cv_fixture.CVRefreshTests()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for fold in (0, 1):
                fixture.write_fold(root, fold, [0, 1])
                path = root/f'fold_{fold:02d}/test_metrics.json'
                info = json.loads(path.read_text(encoding='utf-8'))
                info.update(selection_metric='macro_f1', selection_mode='max')
                path.write_text(json.dumps(info), encoding='utf-8')
            train.refresh_cv_metrics(root, 2)
            self.assertEqual(json.loads((root/'cv_metrics.json').read_text(encoding='utf-8'))['selection_metric'], 'macro_f1')
            path = root/'fold_01/test_metrics.json'
            info = json.loads(path.read_text(encoding='utf-8'))
            info['selection_metric'] = 'accuracy'
            path.write_text(json.dumps(info), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '各折输入条件'):
                train.refresh_cv_metrics(root, 2)


if __name__ == '__main__':
    unittest.main()
