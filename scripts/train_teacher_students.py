"""先完成完整教师，再并行训练五个缺失率的学生；默认全部使用GPU0。"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train import new_run_directory
from utils.config import read_config, save_json

RATES = (0.1, 0.2, 0.3, 0.4, 0.5)


def build_jobs(dataset, epochs, teacher_gpu, student_gpu, batch_id, *, rates=RATES, teacher_run=None):
    """构造训练命令，使用本次教师或调用方指定的既有教师。"""
    teacher_config = ROOT / f'configs/{dataset}_teacher.json'
    student_config = ROOT / f'configs/{dataset}_student.json'
    teacher_cfg, student_cfg = read_config(teacher_config), read_config(student_config)
    common = ['--mode', 'both', '--all-folds', '--epochs', str(epochs)]
    jobs = []
    if teacher_run is None:
        teacher_name = f'both_{batch_id}'
        teacher_run = new_run_directory(teacher_cfg, 'both', teacher_name)
        jobs.append(dict(name='teacher_rho0', missing_rate=0., run_dir=str(teacher_run),
                         command=[sys.executable, '-B', '-u', str(ROOT / 'train.py'),
                                  '--config', str(teacher_config), *common, '--gpu', str(teacher_gpu),
                                  '--run-name', teacher_name]))
    for rate in rates:
        cfg = {**student_cfg, 'missing': {**student_cfg['missing'], 'rate': rate}}
        name = f'CIMMask_both_{batch_id}'
        run = new_run_directory(cfg, 'both', name)
        jobs.append(dict(name=f'student_rho{rate:g}', missing_rate=rate, run_dir=str(run),
                         command=[sys.executable, '-B', '-u', str(ROOT / 'train.py'),
                                  '--config', str(student_config), '--teacher-run', str(teacher_run),
                                  *common, '--gpu', str(student_gpu), '--missing-rate', f'{rate:g}',
                                  '--run-name', name]))
    return teacher_cfg, jobs


class ProcessGroup:
    """记录本脚本启动的训练进程，失败或中断时回收它们。"""
    def __init__(self):
        self.lock = threading.Lock()
        self.stopped = False
        self.processes = set()

    def start(self, command, environment):
        with self.lock:
            if self.stopped:
                raise RuntimeError('批量实验已停止')
            process = subprocess.Popen(
                command, cwd=ROOT, env=environment,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace', bufsize=1)
            self.processes.add(process)
            return process

    def discard(self, process):
        with self.lock:
            self.processes.discard(process)

    def stop(self):
        with self.lock:
            self.stopped = True
            processes = list(self.processes)
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def run_job(job, log_path, group):
    """按缺失率标记终端输出，每个实验保存独立日志。"""
    environment = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
    process = None
    try:
        with log_path.open('x', encoding='utf-8', buffering=1) as log:
            log.write(json.dumps(job['command'], ensure_ascii=False) + '\n')
            process = group.start(job['command'], environment)
            try:
                for line in process.stdout:
                    print(f"[{job['name']}] {line}", end='', flush=True)
                    log.write(line)
                code = process.wait()
            finally:
                process.stdout.close()
        if code:
            raise RuntimeError(f"{job['name']} 失败，退出码={code}；日志：{log_path}")
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if process is not None:
            group.discard(process)


def execute_jobs(jobs, directory, manifest):
    """教师同步完成后才启动学生线程池；状态文件统一由主线程写入。"""
    manifest_path = directory / 'run.json'
    group = ProcessGroup()
    executor = None
    futures = {}
    active_job = jobs[0]
    try:
        active_job['status'] = 'running'
        save_json(manifest_path, manifest)
        run_job(active_job, Path(active_job['log']), group)
        active_job['status'] = 'complete'
        save_json(manifest_path, manifest)
        executor = ThreadPoolExecutor(max_workers=5)
        for job in jobs[1:]:
            job['status'] = 'running'
            futures[executor.submit(run_job, job, Path(job['log']), group)] = job
        save_json(manifest_path, manifest)
        for future in as_completed(futures):
            active_job = futures[future]
            future.result()
            active_job['status'] = 'complete'
            save_json(manifest_path, manifest)
    except BaseException as error:
        group.stop()
        status = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
        if active_job['status'] != 'complete':
            active_job.update(status=status, error=str(error))
        for future, job in futures.items():
            if job['status'] == 'running' and future.done() and not future.cancelled():
                failure = future.exception()
                if failure is None:
                    job['status'] = 'complete'
                else:
                    job.update(status='failed', error=str(failure))
        for job in jobs:
            if job['status'] == 'running':
                job['status'] = 'cancelled'
        manifest.update(status=status, error=str(error))
        save_json(manifest_path, manifest)
        raise
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
    manifest['status'] = 'complete'
    save_json(manifest_path, manifest)


def main():
    parser = argparse.ArgumentParser(description='HieraSleep 完整教师训练完成后，并行训练五个缺失率的学生')
    parser.add_argument('--dataset', choices=['edf20', 'edf78', 'isruc1', 'ucd', 'mhr'], default='edf20')
    parser.add_argument('--epochs', type=int, default=100, help='教师及每个学生每折训练轮数，默认100')
    parser.add_argument('--gpu', type=int, default=0, help='教师及五个并行学生共同使用的GPU，默认0')
    parser.add_argument('--dry-run', action='store_true', help='只显示六个训练命令，不创建目录或启动训练')
    args = parser.parse_args()
    if args.epochs < 1 or args.gpu < 0:
        parser.error('epochs必须大于0，GPU编号必须非负')
    batch_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + uuid.uuid4().hex[:8]
    cfg, jobs = build_jobs(args.dataset, args.epochs, args.gpu, args.gpu, batch_id)
    for job in jobs:
        print(f"{job['name']}: {subprocess.list2cmdline(job['command'])}", flush=True)
    if args.dry_run:
        return
    directory = Path(cfg['output_dir']) / 'batch_runs' / f'HieraSleep_teacher_students_{batch_id}'
    directory.mkdir(parents=True, exist_ok=False)
    manifest = dict(status='running', dataset=args.dataset, epochs=args.epochs,
                    teacher_run=jobs[0]['run_dir'], jobs=jobs)
    for job in jobs:
        job.update(status='pending', log=str(directory / f"{job['name']}.log"))
    manifest_path = directory / 'run.json'
    save_json(manifest_path, manifest)
    print(f'本次批量实验记录：{manifest_path}', flush=True)
    print('先训练完整教师；完成后五个学生同时启动，全部使用GPU' + str(args.gpu), flush=True)
    execute_jobs(jobs, directory, manifest)
    print(f'教师及五个缺失率学生全部完成：{manifest_path}', flush=True)


if __name__ == '__main__':
    main()
