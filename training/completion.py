"""完成轮数与提前停止的统一判定；兼容尚未保存停止原因的旧检查点。"""


def stopped_early(checkpoint):
    cfg = checkpoint.get('config', {})
    if not cfg.get('early_stopping', False):
        return False
    # 旧版本先保存last.pt再判断早停，仍可从保存的epoch/best_epoch准确恢复。
    return checkpoint['epoch'] - checkpoint['best_epoch'] >= cfg['patience']


def completion_reason(checkpoint, target_epochs):
    if stopped_early(checkpoint):
        return 'early_stopping'
    if checkpoint['epoch'] >= target_epochs:
        return 'epoch_limit'
    return None
