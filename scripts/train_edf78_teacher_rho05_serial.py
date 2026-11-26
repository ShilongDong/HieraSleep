"""先训练 EDF78 完整教师，再串行训练 EDF20、EDF78 和 ISRUC-I 的 0.5 缺失学生。"""

import argparse
from datetime import datetime
from pathlib import Path
import shlex
import subprocess
import sys
import uuid

from train_teacher_students import ROOT, build_jobs
from train_three_datasets_serial import run_serial
from training.distillation import teacher_checkpoint_path


DEFAULT_EDF20_TEACHER = ROOT / 'outputs/edf20/teacher' / (
    'HieraSleep-Teacher-Aux-DelayedPool-LocalGlobal_both_20261113_061510_989078_SelectF1')
DEFAULT_ISRUC1_TEACHER = ROOT / 'outputs/isruc1/teacher' / (
    'HieraSleep-Teacher-Aux-DelayedPool-LocalGlobal_both_20261113_082416_161951_SelectF1')


def build_plan(epochs, gpu, batch_id, edf20_teacher, isruc1_teacher):
    specs = (('edf20', edf20_teacher), ('edf78', None), ('isruc1', isruc1_teacher))
    jobs = {}
    for dataset, teacher_run in specs:
        cfg, dataset_jobs = build_jobs(dataset, epochs, gpu, gpu, batch_id, rates=(0.5,),
                                       teacher_run=teacher_run)
        for job in dataset_jobs:
            name = f"{dataset}_{job['name']}"
            jobs[name] = {**job, 'name': name, 'n_folds': cfg['n_folds']}
    return [jobs[name] for name in ('edf78_teacher_rho0', 'edf20_student_rho0.5',
                                    'edf78_student_rho0.5', 'isruc1_student_rho0.5')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, default=0, help='四项实验共用的 GPU 编号，默认 0')
    parser.add_argument('--epochs', type=int, default=100, help='每折训练轮数，默认 100')
    parser.add_argument('--edf20-teacher-run', type=Path, default=DEFAULT_EDF20_TEACHER,
                        help='EDF20 已完成的教师实验目录，默认使用 Ding 已有的 10 折教师')
    parser.add_argument('--isruc1-teacher-run', type=Path, default=DEFAULT_ISRUC1_TEACHER,
                        help='ISRUC-I 已完成的教师实验目录，默认使用 Ding 已有的 5 折教师')
    parser.add_argument('--dry-run', action='store_true', help='只显示训练命令')
    args = parser.parse_args()
    if args.gpu < 0 or args.epochs < 1:
        parser.error('GPU 编号必须非负，训练轮数必须为正')

    existing_teachers = (args.edf20_teacher_run.expanduser().resolve(),
                         args.isruc1_teacher_run.expanduser().resolve())
    batch_id = 'edf78_teacher_rho05_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + uuid.uuid4().hex[:8]
    jobs = build_plan(args.epochs, args.gpu, batch_id, *existing_teachers)
    log_dir = ROOT / 'outputs' / 'batch_runs' / batch_id
    print(f'每折 {args.epochs} 轮，GPU {args.gpu}，日志目录 {log_dir}', flush=True)
    format_command = subprocess.list2cmdline if sys.platform == 'win32' else shlex.join
    for index, job in enumerate(jobs, start=1):
        print(f"[{index}/{len(jobs)}] {job['name']}，{job['n_folds']} 折", flush=True)
        print(format_command(job['command']), flush=True)
    if args.dry_run:
        return

    try:
        for job, teacher_run in zip((jobs[1], jobs[3]), existing_teachers):
            cfg = {'distillation': {'teacher_run': str(teacher_run)}}
            for fold in range(job['n_folds']):
                teacher_checkpoint_path(cfg, fold)
        run_serial(jobs, log_dir)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'串行训练已停止。{error}\n')
    except KeyboardInterrupt:
        parser.exit(130, '串行训练已中断。\n')
    print(f'{len(jobs)} 个阶段全部完成，日志目录 {log_dir}', flush=True)


if __name__ == '__main__':
    main()
