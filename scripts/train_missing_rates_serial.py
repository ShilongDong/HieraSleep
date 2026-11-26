"""复用完整教师，串行训练四个缺失率的 HieraSleep 学生。"""

import argparse
from datetime import datetime
from pathlib import Path
import shlex
import subprocess
import sys
import uuid

from train_edf78_teacher_rho05_serial import DEFAULT_EDF20_TEACHER, DEFAULT_ISRUC1_TEACHER
from train_teacher_students import ROOT, build_jobs
from train_three_datasets_serial import run_serial


RATES = (0.1, 0.2, 0.3, 0.4)
DEFAULT_TEACHERS = {
    'edf20': DEFAULT_EDF20_TEACHER,
    'edf78': ROOT / 'outputs/edf78/teacher' / (
        'HieraSleep-Teacher-Aux-DelayedPool-LocalGlobal_both_edf78_teacher_rho05_'
        '20261113_173213_515261_9edf69cf_SelectF1'),
    'isruc1': DEFAULT_ISRUC1_TEACHER,
    'ucd': ROOT / 'outputs/ucd/teacher' / (
        'HieraSleep-Teacher-Aux-DelayedPool-LocalGlobal_both_serial_'
        '20261115_132813_834514_c5570ea2_SelectF1'),
}


def main(dataset=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if dataset is None:
        parser.add_argument('dataset', choices=DEFAULT_TEACHERS)
    parser.add_argument('--gpu', type=int, default=0, help='四组实验共用的 GPU，默认 0')
    parser.add_argument('--epochs', type=int, default=100, help='每折轮数，默认 100')
    parser.add_argument('--teacher-run', type=Path, help='覆盖该数据集的默认教师实验目录')
    parser.add_argument('--dry-run', action='store_true', help='只显示运行计划')
    args = parser.parse_args()
    if args.gpu < 0 or args.epochs < 1:
        parser.error('GPU 编号必须非负，训练轮数必须为正')

    dataset = dataset or args.dataset
    teacher_run = (ROOT / (args.teacher_run or DEFAULT_TEACHERS[dataset]).expanduser()).resolve()
    batch_id = f'{dataset}_missing_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid.uuid4().hex[:8]}'
    cfg, jobs = build_jobs(dataset, args.epochs, args.gpu, args.gpu, batch_id,
                           rates=RATES, teacher_run=teacher_run)
    for job in jobs:
        job['n_folds'] = cfg['n_folds']

    log_dir = ROOT / 'outputs' / dataset / 'batch_runs' / batch_id
    print(f"{dataset}，GPU {args.gpu}，{cfg['n_folds']} 折，每折 {args.epochs} 轮", flush=True)
    print(f'日志目录 {log_dir}', flush=True)
    if args.dry_run:
        format_command = subprocess.list2cmdline if sys.platform == 'win32' else shlex.join
        for job in jobs:
            print(format_command(job['command']), flush=True)
        return

    try:
        run_serial(jobs, log_dir)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'串行训练已停止。{error}\n')
    except KeyboardInterrupt:
        parser.exit(130, '串行训练已中断。\n')


if __name__ == '__main__':
    main()
