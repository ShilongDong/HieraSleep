"""批量脚本的教师先行、同卡五学生并行及失败回收检查，不启动真实训练。"""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from scripts import train_teacher_students as batch


class TeacherStudentBatchTests(unittest.TestCase):
    def manifest(self, directory):
        jobs = [dict(name=name, status='pending', log=str(directory / f'{name}.log'))
                for name in ['teacher_rho0', *[f'student_rho{x:g}' for x in batch.RATES]]]
        return dict(status='running', jobs=jobs)

    def test_commands_share_exact_teacher_and_gpu_zero_for_every_dataset(self):
        for dataset in ('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'):
            cfg, jobs = batch.build_jobs(dataset, 100, 0, 0, 'fixed_test_id')
            self.assertEqual(cfg['n_folds'], 5 if dataset == 'isruc1' else 10)
            self.assertEqual(len(jobs), 6)
            self.assertEqual([job['missing_rate'] for job in jobs], [0., *batch.RATES])
            self.assertIn('teacher', Path(jobs[0]['run_dir']).parts)
            for job in jobs:
                command = job['command']
                self.assertEqual(command[0], sys.executable)
                self.assertEqual(command[command.index('--gpu') + 1], '0')
                self.assertEqual(command[command.index('--epochs') + 1], '100')
                self.assertIn('--all-folds', command)
            for job in jobs[1:]:
                command = job['command']
                self.assertEqual(command[command.index('--teacher-run') + 1], jobs[0]['run_dir'])
                self.assertTrue(Path(job['run_dir']).name.startswith(f"{job['missing_rate']:g}_"))

    def test_teacher_finishes_before_all_five_students_run_concurrently(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            manifest = self.manifest(directory)
            teacher_finished = threading.Event()
            students = threading.Barrier(5)
            def run(job, log_path, group):
                if job['name'] == 'teacher_rho0':
                    self.assertTrue(all(j['status'] == 'pending' for j in manifest['jobs'][1:]))
                    teacher_finished.set()
                else:
                    self.assertTrue(teacher_finished.is_set())
                    self.assertEqual(manifest['jobs'][0]['status'], 'complete')
                    students.wait(timeout=5)
            with patch.object(batch, 'run_job', side_effect=run) as execute:
                batch.execute_jobs(manifest['jobs'], directory, manifest)
            self.assertEqual(execute.call_count, 6)
            saved = json.loads((directory / 'run.json').read_text())
            self.assertEqual(saved['status'], 'complete')
            self.assertTrue(all(job['status'] == 'complete' for job in saved['jobs']))

    def test_teacher_failure_prevents_any_student_start(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            manifest = self.manifest(directory)
            with patch.object(batch, 'run_job', side_effect=RuntimeError('teacher failed')) as execute, \
                 patch.object(batch.ProcessGroup, 'stop') as stop:
                with self.assertRaisesRegex(RuntimeError, 'teacher failed'):
                    batch.execute_jobs(manifest['jobs'], directory, manifest)
            execute.assert_called_once()
            stop.assert_called_once()
            self.assertEqual(manifest['jobs'][0]['status'], 'failed')
            self.assertTrue(all(job['status'] == 'pending' for job in manifest['jobs'][1:]))

    def test_student_failure_cancels_other_running_processes(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            manifest = self.manifest(directory)
            students = threading.Barrier(5)
            stopped = threading.Event()
            def run(job, log_path, group):
                if job['name'] == 'teacher_rho0':
                    return
                students.wait(timeout=5)
                if job['name'] == 'student_rho0.1':
                    raise RuntimeError('student failed')
                if not stopped.wait(timeout=5):
                    raise AssertionError('其他训练进程没有收到停止信号')
                raise RuntimeError('cancelled')
            with patch.object(batch, 'run_job', side_effect=run), \
                 patch.object(batch.ProcessGroup, 'stop', side_effect=stopped.set) as stop:
                with self.assertRaisesRegex(RuntimeError, 'student failed'):
                    batch.execute_jobs(manifest['jobs'], directory, manifest)
            stop.assert_called_once()
            self.assertEqual(manifest['status'], 'failed')
            self.assertNotIn('running', [job['status'] for job in manifest['jobs']])

    def test_dry_run_prints_commands_without_creating_or_training(self):
        with patch('sys.argv', ['train_teacher_students.py', '--dataset', 'edf20', '--gpu', '0', '--dry-run']), \
             patch.object(batch, 'execute_jobs') as execute, \
             patch.object(batch, 'save_json') as save, \
             patch.object(Path, 'mkdir') as mkdir, \
             contextlib.redirect_stdout(io.StringIO()) as output:
            batch.main()
        execute.assert_not_called()
        save.assert_not_called()
        mkdir.assert_not_called()
        self.assertEqual(output.getvalue().count('--all-folds'), 6)

    def test_child_output_logged_and_nonzero_exit_is_reported(self):
        with tempfile.TemporaryDirectory() as temp:
            group = batch.ProcessGroup()
            for code in (0, 3):
                job = dict(name=f'test_{code}', command=[sys.executable, '-u', '-c',
                           f"print('模拟训练输出'); raise SystemExit({code})"])
                path = Path(temp) / f'{code}.log'
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    if code:
                        with self.assertRaisesRegex(RuntimeError, '退出码=3'):
                            batch.run_job(job, path, group)
                    else:
                        batch.run_job(job, path, group)
                self.assertIn('模拟训练输出', path.read_text(encoding='utf-8'))
                self.assertIn(f"[{job['name']}]", output.getvalue())
                self.assertFalse(group.processes)


if __name__ == '__main__':
    unittest.main()
