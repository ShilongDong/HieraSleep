"""按实际训练轮次定义学习率，短试跑和续训共用固定的调度计划。"""
import math

import torch


def make_scheduler(optimizer, cfg):
    settings = cfg.get('lr_schedule')
    if settings is not None:
        peak = cfg['learning_rate']
        warmup = settings['warmup_epochs']
        total = settings['total_epochs']
        start, minimum = settings['start_lr'], settings['min_lr']

        def multiplier(index):
            epoch = index + 1
            if epoch <= warmup:
                lr = start + (peak - start) * (epoch - 1) / (warmup - 1)
            else:
                # 第6轮保持峰值，第100轮到最低值；计划结束后保持最低值。
                progress = min(1., max(0., (epoch - warmup - 1) / (total - warmup - 1)))
                lr = minimum + .5 * (peak - minimum) * (1. + math.cos(math.pi * progress))
            return lr / peak

        return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    if 'lr_milestones' in cfg:
        return torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=cfg['lr_milestones'], gamma=.1)
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg['lr_step'], gamma=.1)
