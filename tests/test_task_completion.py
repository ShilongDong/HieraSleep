"""固定教师判别引导：输入隔离、梯度、权重分母、A/B和完整保存续训。"""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from models.factory import build_model
from training.distillation import distillation_losses, initialize_student_from_teacher
from training.engine import run_epoch
from training.experiment import train_fold
from training.task_completion import (teacher_task_loss, accumulate_task_metrics, task_epoch_metrics,
                                      TASK_COMPLETION_LOSS)
from tests import test_feature_completion as completion_tests
from tests import test_paired_distillation as paired_tests
from tests import test_distillation as integration_tests
from utils.config import ROOT, read_config


class TaskCompletionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def models(self, dataset='edf20'):
        args = completion_tests.FeatureCompletionTests().arguments(dataset)
        student = build_model(args)
        args = dict(args, architecture='resnet_perceiver_teacher', compensation=False, apply_modality_mask=False)
        args.pop('completion')
        teacher = build_model(args).eval().requires_grad_(False)
        initialize_student_from_teacher(student, teacher)
        return student, teacher

    def settings(self):
        settings = copy.deepcopy(read_config(ROOT/'configs/edf20_student.json')['distillation'])
        settings.pop('modal_prototype_distillation', None)
        settings.pop('temporal_prototype_distillation', None)
        settings['feature_completion'] = dict(loss='teacher_task_ce_v1', weight=.1)
        return settings

    def test_mixed_teacher_input_formula_isolation_and_input_gradient(self):
        torch.manual_seed(41)
        _, teacher = self.models()
        valid = torch.tensor([[True, True, True], [True, True, False]])
        available = torch.tensor([[[0,1],[1,1],[1,0]], [[1,0],[0,1],[0,0]]], dtype=torch.bool)
        missing = valid[...,None] & ~available
        labels = torch.tensor([[0,1,2],[3,4,-100]])
        generated = torch.randn(2,3,2,8,requires_grad=True)
        target = torch.randn_like(generated,requires_grad=True)
        view = dict(completion_predictions=generated,available=available)
        weights = torch.tensor([1.,2.,3.,4.,5.])
        expected_input = torch.where(missing[...,None],generated,target.detach()).masked_fill(~valid[...,None,None],0.)
        expected = teacher.classify_features(teacher.fuse_modalities(expected_input,valid),valid)
        selected = missing.any(-1)
        expected_loss = nn.functional.cross_entropy(expected[selected],labels[selected],weight=weights)
        with patch.object(teacher,'fuse_modalities',wraps=teacher.fuse_modalities) as decoder:
            loss,terms = teacher_task_loss(view,dict(modal_features=target),valid,labels,teacher,weights)
        torch.testing.assert_close(decoder.call_args.args[0],expected_input)
        torch.testing.assert_close(loss,expected_loss)
        self.assertEqual(float(terms['completion_task_weight_sum']),float(weights[labels[selected]].sum()))
        corrupted = target.detach().clone()
        corrupted[missing | ~valid[...,None]] = float('nan')
        after,_ = teacher_task_loss(view,dict(modal_features=corrupted),valid,labels,teacher,weights)
        torch.testing.assert_close(loss,after,rtol=0,atol=0)
        loss.backward()
        self.assertIsNone(target.grad)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertEqual(float(generated.grad[~missing].abs().sum()),0.)
        self.assertGreater(float(generated.grad[missing].abs().sum()),0.)
        self.assertTrue(torch.isfinite(generated.grad).all())

    def test_isolated_guidance_updates_only_generator(self):
        student,teacher = self.models()
        helper = paired_tests.PairedDistillationTests()
        batch = helper.batch(student)
        out = helper.forward(student,batch,return_details=True)
        with torch.no_grad():
            target = teacher({k:batch[k] for k in teacher.input_shapes},lengths=batch['length'],
                             return_details=True,return_modal_features=True)
        loss,_ = teacher_task_loss(out,target,out['valid'],batch['labels'],teacher)
        loss.backward()
        for module in (student.encoders,student.cross,student.temporal,student.classifier):
            self.assertTrue(all(p.grad is None for p in module.parameters()))
        self.assertIsNone(student.generated_embedding.grad)
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in student.completion.parameters() if p.grad is not None),0.)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_smooth_l1_is_diagnostic_not_objective_or_teacher_missing_input(self):
        student,teacher = self.models()
        helper = paired_tests.PairedDistillationTests()
        batch = helper.batch(student)
        out = helper.forward(student,batch,return_details=True)
        with torch.no_grad():
            target = teacher({k:batch[k] for k in teacher.input_shapes},lengths=batch['length'],
                             return_details=True,return_modal_features=True)
        settings = self.settings()
        actual,terms = distillation_losses(out,target,out['valid'],settings,labels=batch['labels'],teacher_model=teacher)
        base = copy.deepcopy(settings);base.pop('feature_completion')
        previous,_ = distillation_losses(out,target,out['valid'],base,labels=batch['labels'])
        torch.testing.assert_close(actual,previous+.1*terms['completion_task_ce'])
        self.assertFalse(terms['completion_smooth_l1'].requires_grad)
        changed = dict(target,modal_features=target['modal_features'].clone())
        changed['modal_features'][out['valid'][...,None] & ~out['available']] += 100.
        after,diagnostics = distillation_losses(out,changed,out['valid'],settings,labels=batch['labels'],teacher_model=teacher)
        torch.testing.assert_close(after,actual,rtol=0,atol=0)
        self.assertGreater(float(diagnostics['completion_smooth_l1']),float(terms['completion_smooth_l1'])+10.)

    def test_weighted_logging_uses_incomplete_class_weight_sum_and_keeps_zero_batches(self):
        state = {}
        for loss,denominator,count,correct in ((2.,9.,1.,1.),(4.,3.,3.,2.),(0.,0.,0.,0.)):
            terms={f'completion_task_{k}':torch.tensor(v) for k,v in
                   dict(ce=loss,weight_sum=denominator,count=count,correct=correct).items()}
            accumulate_task_metrics(state,terms)
        metrics = task_epoch_metrics([state],.1)
        self.assertEqual(metrics['completion_task_ce'],2.5)
        self.assertEqual(metrics['weighted_completion_loss'],.25)
        self.assertEqual(metrics['completion_task_count'],4.)
        self.assertEqual(metrics['completion_task_accuracy'],.75)
        second=dict(weighted_sum=2.,weight_sum=2.,count=2.,correct=0.)
        paired=task_epoch_metrics([state,second],.1)
        self.assertEqual(paired['completion_task_ce'],1.75)

    def test_no_missing_skips_teacher_decoder_and_has_zero_loss(self):
        student,teacher = self.models()
        helper=paired_tests.PairedDistillationTests()
        batch=helper.batch(student,complete=True)
        out=helper.forward(student,batch,return_details=True)
        with patch.object(teacher,'fuse_modalities',side_effect=AssertionError('完整输入不应增加判断路径')):
            loss,terms=teacher_task_loss(out,{},out['valid'],batch['labels'],teacher)
        self.assertEqual(float(loss.detach()),0.)
        self.assertTrue(all(float(v.detach())==0. for v in terms.values()))

    def test_five_tasks_joint_engine_manual_gradients_and_teacher_state_fixed(self):
        helper=paired_tests.PairedDistillationTests()
        for dataset in ('edf20','edf78','isruc1','ucd','mhr'):
            with self.subTest(dataset=dataset):
                torch.manual_seed(31)
                student,teacher=self.models(dataset)
                reference=copy.deepcopy(student)
                frozen={k:v.clone() for k,v in teacher.state_dict().items()}
                batch=helper.batch(student);valid=batch['labels']!=-100
                settings=self.settings();criterion=nn.CrossEntropyLoss(weight=torch.arange(1,student.num_classes+1).float())
                outputs=helper.forward(reference,batch,paired_views=True)
                with torch.no_grad():
                    target=teacher({k:batch[k] for k in teacher.input_shapes},lengths=batch['length'],return_details=True,return_modal_features=True)
                expected=sum(criterion(v['logits'][valid],batch['labels'][valid])+
                    distillation_losses(v,target,valid,settings,labels=batch['labels'],class_weights=criterion.weight,teacher_model=teacher)[0]
                    for v in (outputs,outputs['paired']))/2
                expected.backward();nn.utils.clip_grad_norm_(reference.parameters(),5.)
                with patch.object(teacher,'forward',wraps=teacher.forward) as full_teacher:
                    metrics,_,_=run_epoch(student,[batch],criterion,torch.device('cpu'),torch.optim.SGD(student.parameters(),lr=0.),
                        teacher_model=teacher,distillation_config=settings)
                full_teacher.assert_called_once()
                self.assertAlmostEqual(metrics['loss'],float(expected.detach()),places=5)
                self.assertAlmostEqual(metrics['loss'],metrics['classification_loss']+metrics['weighted_prediction_distillation_loss']+
                    metrics['weighted_cafd_loss']+metrics['weighted_completion_loss'],places=6)
                self.assertEqual(metrics['completion_objective'],TASK_COMPLETION_LOSS)
                self.assertIn('completion_smooth_l1',metrics)
                for name,p in student.named_parameters():
                    torch.testing.assert_close(p.grad,dict(reference.named_parameters())[name].grad,rtol=1e-4,atol=2e-6)
                for name,value in teacher.state_dict().items():
                    torch.testing.assert_close(value,frozen[name],rtol=0,atol=0)
                self.assertTrue(all(p.grad is None for p in teacher.parameters()))
                eval_metrics,_,_=run_epoch(student,[batch],criterion,torch.device('cpu'))
                self.assertNotIn('completion_task_ce',eval_metrics)

    def test_task_objective_exact_resume_and_no_teacher_inference(self):
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp)
            cfg,teacher_run,_=integration_tests.DistillationTests().setup_records(root,temporal='local_global',completion=True,task_guidance=True)
            cfg['epochs']=2
            train_fold(cfg,0,'both',root/'continuous',max_train_batches=1,max_eval_batches=1)
            train_fold(cfg,0,'both',root/'resumed',epochs=1,max_train_batches=1,max_eval_batches=1)
            teacher_run.rename(root/'teacher_offline')
            path=root/'resumed/fold_00/last.pt'
            train_fold(cfg,0,'both',root/'resumed',resume=path,max_train_batches=1,max_eval_batches=1)
            a=torch.load(root/'continuous/fold_00/last.pt',weights_only=True)
            b=torch.load(path,weights_only=True)
            self.assertEqual(a['history'],b['history'])
            self.assertEqual(b['completion_objective'],TASK_COMPLETION_LOSS)
            self.assertTrue(b['completion_reconstruction_is_diagnostic'])
            self.assertIn('completion_task_ce',b['history'][0]['train'])
            self.assertNotIn('completion_task_ce',b['history'][0]['val'])
            for name,value in a['model_state'].items():
                torch.testing.assert_close(value,b['model_state'][name],rtol=0,atol=0)
            model=build_model(b['model_args']).eval();model.load_state_dict(b['model_state'],strict=True)
            batch=paired_tests.PairedDistillationTests().batch(model)
            with torch.no_grad():
                self.assertTrue(torch.isfinite(paired_tests.PairedDistillationTests().forward(model,batch)).all())


if __name__=='__main__':
    unittest.main()
