"""局部任务响应的梯度隔离、可用掩码、统计分母、联合训练及精确续训。"""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

import train
from models.factory import build_model
from training.conditions import input_metadata
from training.distillation import initialize_student_from_teacher, distillation_losses
from training.engine import run_epoch
from training.experiment import train_fold
from training.local_response import (LOCAL_RESPONSE_VARIANT, LEGACY_LOCAL_RESPONSE_VARIANT,
    capture_local_tokens, teacher_response_targets,
    weighted_energy, local_response_loss, accumulate_local_metrics, local_epoch_metrics)
from tests import test_distillation as distillation_tests
from tests import test_paired_distillation as paired_tests
from utils.config import ROOT, validate_training_config
from tests.legacy_config import read_legacy_student_config as read_config


class LocalResponseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def config(self, dataset='edf20'):
        cfg = read_config(ROOT/f'configs/{dataset}_student.json')
        cfg['distillation'].pop('teacher_reliability', None)
        cfg['distillation'].pop('module_names', None)
        cfg['model'].pop('local_readout', None)
        cfg['distillation'].pop('modal_prototype_distillation', None)
        cfg['distillation'].pop('temporal_prototype_distillation', None)
        cfg['distillation']['local_response'] = dict(variant=LOCAL_RESPONSE_VARIANT, weight=.1, eps=1e-8)
        return cfg

    def settings(self):
        return self.config()['distillation']

    def models(self, dataset='edf20'):
        helper = distillation_tests.DistillationTests()
        args = dict(helper.arguments(dataset, teacher=True), temporal_module='local_global')
        teacher = build_model(args).eval().requires_grad_(False)
        args.update(architecture='resnet_perceiver_student', apply_modality_mask=True)
        student = build_model(args)
        initialize_student_from_teacher(student, teacher)
        return student, teacher

    def test_target_matches_centered_true_class_gradient_and_is_frozen(self):
        student, teacher = self.models()
        batch = paired_tests.PairedDistillationTests().batch(student)
        signals = {k: batch[k] for k in teacher.input_shapes}
        with capture_local_tokens(teacher, teacher=True) as tokens:
            expected = teacher(signals, lengths=batch['length'], return_details=True)
            valid = batch['labels'] != -100
            logits = expected['logits'][valid]
            score = (logits.gather(1, batch['labels'][valid].unsqueeze(-1)).squeeze(-1)-logits.mean(-1)).sum()
            gradients = torch.autograd.grad(score, tuple(tokens.values()))
        details, targets = teacher_response_targets(teacher, signals, batch['length'], batch['labels'])
        torch.testing.assert_close(details['logits'], expected['logits'].detach())
        self.assertFalse(details['features'].requires_grad)
        for (key, token), gradient in zip(tokens.items(), gradients):
            weights = gradient.abs().mean(1)
            weights = weights/weights.amax(-1, keepdim=True).clamp_min(1e-8)
            attention = nn.functional.normalize((token.detach().square()*weights[:, None]).sum(-1), dim=-1)
            torch.testing.assert_close(targets[key]['weights'], weights)
            torch.testing.assert_close(targets[key]['response'], attention)
            self.assertEqual(token.shape, (5, 94, 8))
            self.assertTrue(all(not v.requires_grad for v in targets[key].values()))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertTrue(all(not encoder.position._forward_pre_hooks for encoder in teacher.encoders.values()))

    def test_input_dependent_common_logit_shift_preserves_targets_and_probabilities(self):
        torch.manual_seed(120)
        student, teacher = self.models()
        batch = paired_tests.PairedDistillationTests().batch(student, complete=True)
        signals = {key: batch[key] for key in teacher.input_shapes}
        original_forward = teacher.forward
        expected, targets = teacher_response_targets(teacher, signals, batch['length'], batch['labels'])

        def shifted_forward(*args, **kwargs):
            output = original_forward(*args, **kwargs)
            return dict(output, logits=output['logits']+3*output['features'][..., :1])

        with patch.object(teacher, 'forward', side_effect=shifted_forward):
            actual, shifted = teacher_response_targets(teacher, signals, batch['length'], batch['labels'])
        valid = batch['labels'] != -100
        torch.testing.assert_close(actual['logits'][valid].softmax(-1), expected['logits'][valid].softmax(-1))
        for key in targets:
            torch.testing.assert_close(shifted[key]['weights'], targets[key]['weights'], rtol=3e-5, atol=2e-6)
            torch.testing.assert_close(shifted[key]['response'], targets[key]['response'], rtol=3e-5, atol=2e-6)
            self.assertTrue(torch.equal(shifted[key]['usable'], targets[key]['usable']))

    def test_legacy_protocol_keeps_original_gradient_and_metadata(self):
        student, teacher = self.models()
        batch = paired_tests.PairedDistillationTests().batch(student)
        signals = {key: batch[key] for key in teacher.input_shapes}
        with capture_local_tokens(teacher, teacher=True) as tokens:
            original = teacher(signals, lengths=batch['length'], return_details=True)
            valid = batch['labels'] != -100
            score = original['logits'][valid].gather(1, batch['labels'][valid].unsqueeze(-1)).sum()
            gradients = torch.autograd.grad(score, tuple(tokens.values()))
        _, targets = teacher_response_targets(teacher, signals, batch['length'], batch['labels'],
                                               variant=LEGACY_LOCAL_RESPONSE_VARIANT)
        for (key, _), gradient in zip(tokens.items(), gradients):
            weights = gradient.abs().mean(1)
            weights = weights/weights.amax(-1, keepdim=True).clamp_min(1e-8)
            torch.testing.assert_close(targets[key]['weights'], weights)
        cfg = self.config()
        self.assertEqual(input_metadata(cfg, cfg['model'])['local_response_teacher_score'],
                         'sum_centered_true_class_logits_over_valid_window_epochs')
        cfg['distillation']['local_response']['variant'] = LEGACY_LOCAL_RESPONSE_VARIANT
        validate_training_config(cfg)
        self.assertEqual(input_metadata(cfg, cfg['model'])['local_response_teacher_score'],
                         'sum_true_class_logits_over_valid_window_epochs')

    def test_missing_and_unusable_nodes_excluded_complete_nodes_included(self):
        torch.manual_seed(32)
        valid = torch.tensor([[1,1,1],[1,0,0]], dtype=torch.bool)
        available = torch.tensor([[[1,1],[0,1],[1,0]],[[1,0],[0,0],[0,0]]], dtype=torch.bool)
        local = {k: torch.randn(4, length, 3, requires_grad=True) for k, length in [('eeg',7),('eog',4)]}
        targets = {k: dict(weights=torch.ones(4,3), response=nn.functional.normalize(torch.rand(4,t.shape[1]), dim=-1),
                          usable=torch.tensor([1,1,1,0], dtype=torch.bool)) for k,t in local.items()}
        loss, terms = local_response_loss(local, targets, available, valid)
        self.assertEqual(int(terms[0]['count']), 2)
        self.assertEqual(int(terms[0]['observed_count']), 3)
        self.assertEqual(int(terms[1]['count']), 2)
        expected = []
        changed = {}
        for m,(key,tokens) in enumerate(local.items()):
            selected = available[...,m][valid] & targets[key]['usable']
            energy = tokens[selected].square().sum(-1)
            expected.append((nn.functional.normalize(energy,dim=-1)-targets[key]['response'][selected]).square().sum(-1).mean())
            changed[key] = tokens.detach().clone()
            changed[key][~selected] = float('nan')
        torch.testing.assert_close(loss, torch.stack(expected).mean())
        after,_ = local_response_loss(changed, targets, available, valid)
        torch.testing.assert_close(after, loss)
        loss.backward()
        for m,(key,tokens) in enumerate(local.items()):
            selected = available[...,m][valid] & targets[key]['usable']
            self.assertEqual(float(tokens.grad[~selected].abs().sum()),0.)
            self.assertGreater(float(tokens.grad[selected].abs().sum()),0.)
            self.assertTrue(torch.isfinite(tokens.grad).all())

    def test_local_loss_only_updates_student_frontend_and_capture_cleans_up(self):
        student, teacher = self.models()
        helper = paired_tests.PairedDistillationTests();batch = helper.batch(student)
        with capture_local_tokens(student) as tokens:
            out = helper.forward(student,batch,return_details=True)
        _, targets = teacher_response_targets(teacher,{k:batch[k] for k in teacher.input_shapes},batch['length'],batch['labels'])
        loss,_ = local_response_loss(tokens,targets,out['available'],out['valid'])
        loss.backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for name,p in student.named_parameters()
                               if '.frontend.' in name and p.grad is not None),0.)
        for name,p in student.named_parameters():
            if '.frontend.' not in name:self.assertIsNone(p.grad,name)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        with self.assertRaisesRegex(RuntimeError,'test interruption'):
            with capture_local_tokens(student):raise RuntimeError('test interruption')
        self.assertTrue(all(not e.position._forward_pre_hooks for e in student.encoders.values()))

    def test_zero_task_gradient_is_skipped_and_remains_finite(self):
        student,teacher = self.models()
        with torch.no_grad():teacher.classifier[-1].weight.zero_()
        helper=paired_tests.PairedDistillationTests();batch=helper.batch(student,complete=True)
        with capture_local_tokens(student) as tokens:
            out=helper.forward(student,batch,return_details=True)
        _,targets=teacher_response_targets(teacher,{k:batch[k] for k in teacher.input_shapes},batch['length'],batch['labels'])
        self.assertTrue(all(not t['usable'].any() for t in targets.values()))
        loss,terms=local_response_loss(tokens,targets,out['available'],out['valid'])
        self.assertEqual(float(loss.detach()),0.)
        loss.backward()
        self.assertTrue(all(int(t['count'])==0 for t in terms.values()))
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in student.parameters()))

    def test_logging_uses_per_view_modal_usable_counts(self):
        states=[{},{}]
        def add(state, rows):
            terms={m:{k:torch.tensor(float(v)) for k,v in row.items()} for m,row in enumerate(rows)}
            accumulate_local_metrics(state,terms)
        add(states[0],[dict(loss=1,count=1,observed_count=2),dict(loss=2,count=3,observed_count=3)])
        add(states[0],[dict(loss=3,count=3,observed_count=3),dict(loss=0,count=0,observed_count=2)])
        add(states[1],[dict(loss=4,count=2,observed_count=2),dict(loss=0,count=0,observed_count=1)])
        metrics=local_epoch_metrics(states,.1)
        # A: ((1+9)/4 + 6/3)/2 = 2.25；B: 4；视图平均=3.125。
        self.assertEqual(metrics['local_response_loss'],3.125)
        self.assertEqual(metrics['weighted_local_response_loss'],.3125)
        self.assertEqual(metrics['local_response_count'],9)
        self.assertEqual(metrics['local_response_observed_count'],13)
        self.assertEqual(metrics['local_response_teacher_skipped'],4)

    def test_joint_engine_five_tasks_matches_manual_loss_and_freezes_teacher(self):
        for dataset in ('edf20','edf78','isruc1','ucd','mhr'):
            with self.subTest(dataset=dataset):
                torch.manual_seed(43)
                student,teacher=self.models(dataset);reference=copy.deepcopy(student)
                settings=self.settings();batch=paired_tests.PairedDistillationTests().batch(student)
                helper=paired_tests.PairedDistillationTests();valid=batch['labels']!=-100
                criterion=nn.CrossEntropyLoss(weight=torch.arange(1,student.num_classes+1).float())
                state={k:v.clone() for k,v in teacher.state_dict().items()}
                with capture_local_tokens(reference) as tokens:
                    out=helper.forward(reference,batch,paired_views=True)
                target,targets=teacher_response_targets(teacher,{k:batch[k] for k in teacher.input_shapes},batch['length'],batch['labels'])
                pieces=[];states=[{},{}]
                for i,view in enumerate((out,out['paired'])):
                    local,terms=local_response_loss(tokens,targets,view['available'],valid)
                    accumulate_local_metrics(states[i],terms)
                    pieces.append(criterion(view['logits'][valid],batch['labels'][valid])+
                        distillation_losses(view,target,valid,settings,labels=batch['labels'])[0]+.1*local)
                expected=torch.stack(pieces).mean();expected.backward()
                nn.utils.clip_grad_norm_(reference.parameters(),5.)
                metrics,_,_=run_epoch(student,[batch],criterion,torch.device('cpu'),torch.optim.SGD(student.parameters(),lr=0.),
                                     teacher_model=teacher,distillation_config=settings)
                self.assertAlmostEqual(metrics['loss'],float(expected.detach()),places=5)
                self.assertAlmostEqual(metrics['local_response_loss'],local_epoch_metrics(states,.1)['local_response_loss'],places=6)
                for name,p in student.named_parameters():
                    torch.testing.assert_close(p.grad,dict(reference.named_parameters())[name].grad,rtol=2e-4,atol=2e-6)
                for name,value in teacher.state_dict().items():torch.testing.assert_close(value,state[name],rtol=0,atol=0)
                self.assertTrue(all(p.grad is None for p in teacher.parameters()))
                self.assertNotIn('weighted_auxiliary_loss',metrics)
                with patch('training.engine.teacher_response_targets',side_effect=AssertionError('推理不应调用教师')):
                    evaluation,_,_=run_epoch(student,[batch],criterion,torch.device('cpu'))
                self.assertNotIn('local_response_loss',evaluation)

    def test_complete_inputs_still_use_first_level_and_all_identical_views_count_once_per_view(self):
        student,teacher=self.models();helper=paired_tests.PairedDistillationTests()
        batch=helper.batch(student,complete=True)
        metrics,_,_=run_epoch(student,[batch],nn.CrossEntropyLoss(),torch.device('cpu'),
                             torch.optim.SGD(student.parameters(),lr=0.),teacher_model=teacher,
                             distillation_config=self.settings())
        self.assertGreater(metrics['local_response_count'],0)
        self.assertEqual(metrics['factual_local_response_loss'],metrics['paired_local_response_loss'])
        self.assertEqual(metrics['paired_branch_active'],0.)

    def test_legacy_names_and_protocol_do_not_change_teacher_or_student_backbone(self):
        for dataset in ('edf20','edf78','isruc1','ucd','mhr'):
            cfg=self.config(dataset)
            self.assertFalse(cfg['model']['compensation'])
            self.assertNotIn('feature_completion',cfg['distillation'])
            self.assertNotIn('student_loss',cfg)
            self.assertNotIn('lr_schedule',cfg)
            self.assertEqual(cfg['lr_milestones'],[60,80])
            run=train.new_run_directory(cfg,'both','test')
            self.assertIn('student_PairedMask_LocalResponse_DKD_CAFD',run.parts)
            self.assertFalse(input_metadata(cfg,cfg['model'])['compensation_enabled'])
            cfg['distillation']['local_response']['weight']=-1
            with self.assertRaisesRegex(ValueError,'local_response.weight'):validate_training_config(cfg)
        student,teacher=self.models()
        self.assertEqual(set(student.state_dict()),set(teacher.state_dict()))

    def test_exact_resume_and_teacher_free_inference(self):
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp)
            cfg,teacher_run,_=distillation_tests.DistillationTests().setup_records(root,temporal='local_global')
            cfg['distillation']['local_response']=self.settings()['local_response']
            cfg['epochs']=2
            train_fold(cfg,0,'both',root/'continuous',max_train_batches=1,max_eval_batches=1)
            train_fold(cfg,0,'both',root/'resumed',epochs=1,max_train_batches=1,max_eval_batches=1)
            teacher_run.rename(root/'teacher_offline')
            last=root/'resumed/fold_00/last.pt'
            train_fold(cfg,0,'both',root/'resumed',resume=last,max_train_batches=1,max_eval_batches=1)
            a=torch.load(root/'continuous/fold_00/last.pt',weights_only=True)
            b=torch.load(last,weights_only=True)
            self.assertEqual(a['history'],b['history'])
            self.assertEqual(b['local_response']['variant'],LOCAL_RESPONSE_VARIANT)
            self.assertIn('local_response_loss',b['history'][0]['train'])
            self.assertNotIn('local_response_loss',b['history'][0]['val'])
            for name,value in a['model_state'].items():torch.testing.assert_close(value,b['model_state'][name],rtol=0,atol=0)
            model=build_model(b['model_args']).eval();model.load_state_dict(b['model_state'],strict=True)
            batch=paired_tests.PairedDistillationTests().batch(model)
            with torch.no_grad():self.assertTrue(torch.isfinite(paired_tests.PairedDistillationTests().forward(model,batch)).all())


if __name__=='__main__':unittest.main()
