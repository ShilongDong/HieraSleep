"""ISRUC 标签与配置指定的5折受试者独立划分验证。"""
from pathlib import Path
import contextlib
import io
import tempfile
import unittest
import numpy as np
from unittest.mock import patch
import torch
from preprocessing.isruc import map_labels, select_channels
from data_loader.records import subject_from_name
from data_loader.splits import make_split
from utils.config import ROOT, read_config
from training.distillation import load_frozen_teacher
import train


class ISRUCTests(unittest.TestCase):
    def test_real_teacher_and_student_cli_plan_exactly_five_folds(self):
        for role in ('teacher', 'student'):
            cfg = read_config(ROOT / f'configs/isruc1_{role}.json')
            with tempfile.TemporaryDirectory() as temp:
                cfg.update(output_dir=temp, device='cpu')
                args = ['train.py', '--config', f'configs/isruc1_{role}.json', '--all-folds']
                if role == 'student':
                    args += ['--teacher-run', str(Path(temp) / 'teacher')]
                with patch.object(train, 'read_config', return_value=cfg), \
                     patch.object(train, 'train_fold') as execute, \
                     patch.object(train, 'refresh_cv_metrics') as summary, \
                     patch('training.distillation.teacher_checkpoint_path') as teacher_path, \
                     patch('sys.argv', args), contextlib.redirect_stdout(io.StringIO()):
                    train.main()
                self.assertEqual([call.args[1] for call in execute.call_args_list], list(range(5)))
                self.assertEqual(summary.call_args.args[1], 5)
                if role == 'student':
                    self.assertEqual([call.args[1] for call in teacher_path.call_args_list], list(range(5)))

    def test_teacher_student_configs_and_cross_protocol_teacher_rejection(self):
        teacher = read_config(ROOT / 'configs/isruc1_teacher.json')
        student = read_config(ROOT / 'configs/isruc1_student.json')
        for key in ('dataset', 'n_folds', 'val_subjects', 'seed', 'permutation_path'):
            self.assertEqual(teacher[key], student[key])
        self.assertEqual(teacher['n_folds'], 5)
        with tempfile.TemporaryDirectory() as temp:
            for i in range(1, 101):
                (Path(temp) / f'isruc1_{i:03d}.npz').write_bytes(b'test inventory')
            args = dict(val_subjects=10, permutation_path=teacher['permutation_path'], dataset='isruc1')
            current = make_split(temp, 0, n_folds=5, **args)
            old = make_split(temp, 0, n_folds=10, **args)
            model = torch.nn.Linear(1, 1)
            snapshot = dict(model_args=dict(teacher['model'], dataset='isruc1'),
                            config=teacher, split=current, completion={}, model_state=model.state_dict())
            with patch('training.distillation.build_model', return_value=model) as build:
                loaded, _ = load_frozen_teacher(student, current, torch.device('cpu'), snapshot)
                self.assertIs(loaded, model)
                self.assertFalse(loaded.training)
                self.assertTrue(all(not p.requires_grad for p in loaded.parameters()))
            with patch('training.distillation.build_model') as build:
                with self.assertRaisesRegex(ValueError, '相同训练/验证/测试划分'):
                    load_frozen_teacher(student, current, torch.device('cpu'), {**snapshot, 'split': old})
                legacy_args = {k: v for k, v in snapshot['model_args'].items() if k != 'eeg_eog_delayed_pool'}
                with self.assertRaisesRegex(ValueError, '池化'):
                    load_frozen_teacher(student, current, torch.device('cpu'),
                                        {**snapshot, 'model_args': legacy_args})
                build.assert_not_called()

    def test_labels_and_subject(self):
        self.assertEqual(map_labels([0, 1, 2, 3, 5, 6]).tolist(), [0, 1, 2, 3, 4, -100])
        for bad in (4, 1.5, -1):
            with self.assertRaises(ValueError):
                map_labels([bad])
        self.assertEqual(subject_from_name('isruc1_001.npz'), 'isruc1_001')
        self.assertEqual(subject_from_name('SC4001E0.npz'), '400')
        self.assertEqual(select_channels(['C3-M2', 'E1-M2']), ['C3-M2', 'E1-M2'])
        self.assertEqual(select_channels(['C3', 'LOC', 'A2']), ['C3', 'LOC', 'A2'])
        with self.assertRaises(ValueError):
            select_channels(['C3-A2', 'C3-M2', 'LOC-A2'])

    def test_five_subject_independent_folds(self):
        cfg = read_config(ROOT / 'configs/isruc1_teacher.json')
        with tempfile.TemporaryDirectory() as temp:
            for i in range(1, 101):
                (Path(temp) / f'isruc1_{i:03d}.npz').write_bytes(b'test inventory')
            tested = []
            for fold in range(cfg['n_folds']):
                split = make_split(temp, fold, val_subjects=cfg['val_subjects'], n_folds=cfg['n_folds'],
                                   permutation_path=cfg['permutation_path'], dataset='isruc1')
                train, val, test = [set(split['subjects'][key]) for key in ('train', 'val', 'test')]
                self.assertEqual((len(train), len(val), len(test)), (70, 10, 20))
                self.assertFalse(train & val or train & test or val & test)
                tested.extend(test)
            self.assertEqual(len(tested), 100)
            self.assertEqual(len(set(tested)), 100)
            (Path(temp) / 'isruc1_001(1).npz').write_bytes(b'duplicate')
            with self.assertRaises(ValueError):
                make_split(temp, n_folds=cfg['n_folds'], dataset='isruc1')


if __name__ == '__main__':
    unittest.main()
