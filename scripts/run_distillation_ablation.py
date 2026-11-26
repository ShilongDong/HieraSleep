"""在 0.5 缺失率下串行运行 HieraSleep 的八组蒸馏消融。"""
import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.config import read_config
from utils.project_paths import project_path


GROUPS = (
    ('CEOnly', ('none',)),
    ('FRD', ('frd',)),
    ('CCD', ('ccd',)),
    ('DPD', ('dpd',)),
    ('FRD_CCD', ('frd', 'ccd')),
    ('FRD_DPD', ('frd', 'dpd')),
    ('CCD_DPD', ('ccd', 'dpd')),
    ('FRD_CCD_DPD', ('frd', 'ccd', 'dpd')),
)


def run_job(name, command, log_path):
    environment = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
    with log_path.open('x', encoding='utf-8', buffering=1) as log:
        print(subprocess.list2cmdline(command), file=log)
        with subprocess.Popen(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                              errors='replace') as process:
            try:
                for line in process.stdout:
                    print(f'[{name}] {line}', end='', flush=True)
                    log.write(line)
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                raise
            return process.wait()


def main():
    parser = argparse.ArgumentParser(description='HieraSleep 串行运行 8 组蒸馏消融，固定缺失率 0.5')
    parser.add_argument('--dataset', choices=('edf20', 'edf78', 'isruc1', 'ucd', 'mhr'), default='edf20')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--teacher-run', help='对应数据集的完整教师目录，默认读取学生配置')
    parser.add_argument('--dry-run', action='store_true', help='仅显示八条训练命令')
    args = parser.parse_args()
    if args.gpu < 0 or args.epochs < 1:
        parser.error('GPU 编号必须非负，训练轮数必须为正')

    config = ROOT / 'configs' / f'{args.dataset}_student.json'
    cfg = read_config(config)
    teacher_run = args.teacher_run or cfg['distillation'].get('teacher_run')
    if not teacher_run:
        parser.error(f'{args.dataset} 需要 --teacher-run 指定完整教师目录')
    teacher = project_path(ROOT / teacher_run)
    batch_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    log_dir = Path(cfg['output_dir']) / 'batch_runs' / f'ablation_rho0.5_{batch_id}'
    base = [sys.executable, '-B', '-u', str(ROOT / 'train.py'), '--config', str(config),
            '--missing-rate', '0.5', '--all-folds',
            '--epochs', str(args.epochs), '--gpu', str(args.gpu),
            '--run-name', f'ablation_{batch_id}']

    print(f'{args.dataset} | ρ=0.5 | GPU {args.gpu} | 每组 {cfg["n_folds"]} 折 × {args.epochs} 轮')
    print(f'日志目录 {log_dir}', flush=True)
    if not args.dry_run:
        log_dir.mkdir(parents=True, exist_ok=False)
    for index, (name, modules) in enumerate(GROUPS, start=1):
        command = [*base, '--distill-modules', *modules]
        if modules != ('none',):
            command += ['--teacher-run', str(teacher)]
        if args.dry_run:
            print(f'[{index}/8 {name}] {subprocess.list2cmdline(command)}')
            continue
        log_path = log_dir / f'{index:02d}_{name}.log'
        print(f'[{index}/8] 开始 {name}', flush=True)
        status = run_job(name, command, log_path)
        if status:
            print(f'{name} 训练失败，退出码 {status}。日志 {log_path}', file=sys.stderr, flush=True)
            return status
        print(f'[{index}/8] 完成 {name}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
