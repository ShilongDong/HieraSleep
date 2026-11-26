"""串行训练 EDF78、ISRUC-I 和 SVUH-UCD 的完整教师及 0.5 缺失学生。"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import uuid

from train_teacher_students import ROOT, ProcessGroup, build_jobs, run_job


DATASETS = ('edf78', 'isruc1', 'ucd')


def run_serial(jobs, log_dir):
    log_dir.mkdir(parents=True, exist_ok=False)
    processes = ProcessGroup()
    try:
        for index, job in enumerate(jobs, start=1):
            log_path = log_dir / f"{index:02d}_{job['name']}.log"
            print(f"[{index}/{len(jobs)}] 开始 {job['name']}，{job['n_folds']} 折", flush=True)
            run_job(job, log_path, processes)
            summary = Path(job['run_dir']) / 'cv_metrics.json'
            if not summary.is_file():
                raise RuntimeError(f"{job['name']} 缺少交叉验证汇总。日志 {log_path}")
            metrics = json.loads(summary.read_text(encoding='utf-8'))
            if metrics.get('status') != 'complete' or metrics.get('n_folds') != job['n_folds']:
                raise RuntimeError(f"{job['name']} 的交叉验证尚未完成。日志 {log_path}")
            print(f"[{index}/{len(jobs)}] 完成 {job['name']}，结果 {summary}", flush=True)
    finally:
        processes.stop()


def main(datasets=DATASETS):
    parser = argparse.ArgumentParser(description=f"串行训练 {', '.join(datasets)} 的完整教师及 0.5 缺失学生")
    parser.add_argument('--gpu', type=int, default=0, help='教师与学生共同使用的 GPU，默认 0')
    parser.add_argument('--epochs', type=int, default=100, help='教师和学生各自每折的轮数，默认 100')
    parser.add_argument('--dry-run', action='store_true', help='只打印训练命令')
    args = parser.parse_args()
    if args.gpu < 0 or args.epochs < 1:
        parser.error('GPU 编号必须非负，训练轮数必须为正')

    batch_id = 'serial_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + uuid.uuid4().hex[:8]
    log_dir = ROOT / 'outputs' / 'batch_runs' / batch_id
    jobs = []
    for dataset in datasets:
        cfg, pair = build_jobs(dataset, args.epochs, args.gpu, args.gpu, batch_id, rates=(0.5,))
        for job in pair:
            jobs.append({**job, 'name': f"{dataset}_{job['name']}", 'n_folds': cfg['n_folds']})

    print(f"每折 {args.epochs} 轮，GPU {args.gpu}，日志目录 {log_dir}", flush=True)
    for index, job in enumerate(jobs, start=1):
        print(f"[{index}/{len(jobs)}] {job['name']}，{job['n_folds']} 折", flush=True)
        print(subprocess.list2cmdline(job['command']), flush=True)
    if not args.dry_run:
        try:
            run_serial(jobs, log_dir)
        except RuntimeError as error:
            parser.exit(1, f'串行训练已停止。{error}\n')
        print(f'{len(jobs)} 个阶段全部完成，日志目录 {log_dir}', flush=True)


if __name__ == '__main__':
    main()
