"""历史PGFD检查点的只读梯度诊断；不适用于当前FRD实验，不调用optimizer。"""
import argparse
from pathlib import Path
import json
import sys
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

parser = argparse.ArgumentParser()
parser.add_argument('--run', required=True)
parser.add_argument('--gpu', type=int, default=0)
parser.add_argument('--weight', type=float, default=.5)
parser.add_argument('--output', default='tmp/diagnostics/cpd_kl_only_conflicts.json')
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from models.factory import build_model
from training.distillation import distillation_losses, initialize_student_from_teacher
from data_loader.dataset import SleepDataset
from utils.config import seed_everything, TRANSPORT_VARIANT, TDPD_VARIANT

sys.stdout.reconfigure(encoding='utf-8')
torch.set_num_threads(4)
device = torch.device(f'cuda:{args.gpu}')
run = Path(args.run).resolve()
rows = []

def comparison(a, b):
    an, bn = float(a.norm()), float(b.norm())
    return None if an < 1e-12 or bn < 1e-12 else float(torch.dot(a, b) / (an * bn))

for fold in (0, 3, 6):
    directory = run / f'fold_{fold:02d}'
    checkpoint = torch.load(directory / 'last.pt', map_location='cpu', weights_only=True)
    snapshot = checkpoint['teacher_snapshot']
    teacher = build_model(snapshot['model_args']).to(device).eval().requires_grad_(False)
    teacher.load_state_dict(snapshot['model_state'], strict=True)
    bank = {k: v.to(device) if torch.is_tensor(v) else v for k, v in checkpoint['prototype_bank'].items()}
    assert bank['identity']['feature_stage'] == checkpoint['distillation_feature_stage']
    dataset = SleepDataset(checkpoint['split']['train'], checkpoint['normalization'], 25,
                           cache_size=39, missing=checkpoint['config']['missing'], dataset='edf20')
    settings = {**checkpoint['config']['distillation'], 'feature_weight': args.weight}
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(checkpoint['class_weights'], device=device))
    for state in ('initial', 'best', 'last'):
        seed_everything(2024 + fold)
        student = build_model(checkpoint['model_args']).to(device)
        if state == 'initial':
            initialize_student_from_teacher(student, teacher)
            epoch = 0
        elif state == 'best':
            selected = torch.load(directory / 'best.pt', map_location='cpu', weights_only=True)
            student.load_state_dict(selected['model_state'], strict=True)
            epoch = selected['epoch']
            del selected
        else:
            student.load_state_dict(checkpoint['model_state'], strict=True)
            epoch = checkpoint['epoch']
        student.train()
        generator = torch.Generator().manual_seed(2024 + fold)
        loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0, generator=generator)
        named = [(n, p) for n, p in student.named_parameters() if p.requires_grad]
        params = tuple(p for _, p in named)
        groups = {
            'all_parameters': list(range(len(named))),
            'encoders': [i for i, (n, _) in enumerate(named) if n.startswith('encoders.')],
            'fusion': [i for i, (n, _) in enumerate(named)
                       if n.startswith(('cross.', 'fusion_cls', 'modal_embedding'))],
            'temporal': [i for i, (n, _) in enumerate(named) if n.startswith('temporal.')],
        }
        for batch_index, batch in enumerate(loader):
            if batch_index == 8:
                break
            signals = {key: batch[key].to(device) for key in student.input_shapes}
            labels = batch['labels'].to(device)
            valid = labels != -100
            output = student(signals, lengths=batch['length'],
                             modality_mask=batch['modality_mask'].to(device), paired_views=True)
            with torch.no_grad():
                variant = settings.get('prediction_variant')
                options = ({'return_modal_features': True} if variant == TRANSPORT_VARIANT
                           else {'return_temporal_features': True} if variant == TDPD_VARIANT else {})
                target = teacher(signals, lengths=batch['length'], return_details=True, **options)
            views = (output, output['paired']) if output['paired'] is not None else (output,)
            ce = sum(criterion(v['logits'][valid], labels[valid]) for v in views) / len(views)
            terms = [distillation_losses(v, target, valid, settings, labels, bank, criterion.weight,
                                         geometry_bank=checkpoint.get('geometry_bank'))[1] for v in views]
            dkd = sum(t['prediction_distillation_loss'] for t in terms) / len(terms)
            cpd = sum(t['prototype_loss'] for t in terms) / len(terms)
            gradients = [torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
                         for loss in (ce, dkd, cpd)]
            for group, indices in groups.items():
                vectors = [torch.cat([(g[i] if g[i] is not None else torch.zeros_like(params[i])).reshape(-1)
                                      for i in indices]) for g in gradients]
                a, b, c = vectors
                c = args.weight * c
                assert all(torch.isfinite(v).all() for v in vectors)
                main = a + b
                rows.append(dict(fold=fold, state=state, checkpoint_epoch=epoch, batch=batch_index,
                                 group=group, ce=float(ce.detach()), dkd=float(dkd.detach()), cpd=float(cpd.detach()),
                                 cos_cpd_ce=comparison(c, a), cos_cpd_dkd=comparison(c, b),
                                 cos_cpd_main=comparison(c, main),
                                 ratio_cpd_main=float(c.norm() / main.norm().clamp_min(1e-12)),
                                 cos_total_ce=comparison(main + c, a), cos_total_main=comparison(main + c, main),
                                 cos_ce_dkd=comparison(a, b)))
            assert all(p.grad is None for p in teacher.parameters())
            del gradients, vectors, output, views, terms, ce, dkd, cpd, a, b, c, main
        print(root.name, 'fold', fold, state, 'epoch', epoch, '8 batches checked', flush=True)
        del student, params, named, loader
    del teacher, checkpoint, dataset, bank

summary = {}
for state in ('initial', 'best', 'last'):
    summary[state] = {}
    for group in ('all_parameters', 'encoders', 'fusion', 'temporal'):
        selected = [r for r in rows if r['state'] == state and r['group'] == group]
        item = {}
        for key in ('ce', 'dkd', 'cpd', 'cos_cpd_ce', 'cos_cpd_dkd', 'cos_cpd_main',
                    'ratio_cpd_main', 'cos_total_ce', 'cos_total_main', 'cos_ce_dkd'):
            values = [r[key] for r in selected if r[key] is not None]
            item[key] = None if not values else dict(median=float(np.median(values)), min=min(values), max=max(values),
                                                    negative=sum(v < 0 for v in values), count=len(values))
        summary[state][group] = item
destination = root / args.output
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(json.dumps(dict(project=str(root), source_run=str(run),
    note=f'rho=0.5; lambda_CPD={args.weight}; KL-only pre-temporal; 3 folds x 3 states x 8 batches; best/last trained with old objective; no optimizer steps',
    summary=summary, batches=rows), ensure_ascii=False, indent=2), encoding='utf-8')
print('RESULT', destination, flush=True)
for state, groups in summary.items():
    for group, s in groups.items():
        print(state, group, json.dumps(s), flush=True)
