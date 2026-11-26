"""学生辅助CE与TDPD/CAFD联合梯度、可用性、分母、初始化及独立续训。"""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

import evaluate
import predict
from models.factory import build_model
from tests import test_paired_distillation as paired
from tests import test_distillation as integration
from training.distillation import distillation_losses, initialize_student_from_teacher
from training.engine import run_epoch
from training.experiment import train_fold
from training.schedulers import make_scheduler
from utils.config import ROOT, read_config


class StudentAuxiliaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def model(self,dataset='edf20',teacher=False,auxiliary=True):
        return build_model(dict(architecture='resnet_perceiver_teacher' if teacher else 'resnet_perceiver_student',
                                dataset=dataset,mode='both',feature_dim=8,num_heads=1,feedforward_dim=16,
                                dropout=.1,perceiver_num_latents=2,perceiver_depth=1,fusion_depth=2,
                                apply_modality_mask=not teacher,mask_stage='after_encoder',compensation=False,
                                temporal_module='local_global',local_kernel_size=3,auxiliary_classification=auxiliary))

    def settings(self,dataset='edf20'):
        settings = read_config(ROOT/f'configs/{dataset}_student.json')['distillation']
        settings.pop('modal_prototype_distillation', None)
        settings.pop('temporal_prototype_distillation', None)
        settings.pop('feature_completion', None)
        settings.pop('local_response', None)  # 历史辅助CE协议独立回归
        return settings

    def targets(self,model):
        return ({'prototypes':torch.randn(model.num_classes*3,8),
                 'class_ids':torch.arange(model.num_classes).repeat_interleave(3)},
                {'prototypes':torch.randn(model.num_classes*3,8)})

    def manual_auxiliary(self,view,labels,criterion):
        terms={}
        for column,(key,prediction) in enumerate(view['auxiliary_logits'].items()):
            selected=(labels!=-100)&view['available'][:,:,column]
            y=labels[selected]
            value=criterion(prediction[selected],y) if len(y) else view['logits'].sum()*0.
            count=float(criterion.weight[y].sum()) if criterion.weight is not None else len(y)
            terms[key]=(value,count,len(y))
        return terms

    def test_joint_gradients_for_five_tasks_and_only_observed_valid_heads(self):
        helper=paired.PairedDistillationTests()
        for dataset in ('edf20','edf78','isruc1','ucd','mhr'):
            with self.subTest(dataset=dataset):
                torch.manual_seed(49)
                model=self.model(dataset);manual=copy.deepcopy(model)
                teacher=self.model(dataset,teacher=True).eval().requires_grad_(False)
                teacher_state={k:v.clone() for k,v in teacher.state_dict().items()}
                batch=helper.batch(model);settings=self.settings(dataset);bank,geometry=self.targets(model)
                criterion=nn.CrossEntropyLoss(weight=torch.arange(1,model.num_classes+1).float())
                valid=batch['labels']!=-100
                rng=torch.get_rng_state()
                out=helper.forward(manual,batch,paired_views=True,return_auxiliary=True)
                with torch.no_grad():
                    target=teacher({k:batch[k] for k in model.input_shapes},lengths=batch['length'],
                                   return_details=True,return_temporal_features=True)
                objectives=[]
                for view in (out,out['paired']):
                    value=criterion(view['logits'][valid],batch['labels'][valid])
                    value=value+distillation_losses(view,target,valid,settings,batch['labels'],bank,criterion.weight,geometry)[0]
                    terms=self.manual_auxiliary(view,batch['labels'],criterion)
                    value=value+.1*sum(term[0] for term in terms.values())
                    objectives.append(value)
                    for col,(key,prediction) in enumerate(view['auxiliary_logits'].items()):
                        selected=valid&view['available'][:,:,col]
                        self.assertEqual(float(prediction[~selected].detach().abs().sum()),0.)
                expected=sum(objectives)/2
                expected.backward();nn.utils.clip_grad_norm_(manual.parameters(),5.,error_if_nonfinite=True)
                torch.set_rng_state(rng)
                calls={key:0 for key in model.encoders}
                def record(key):
                    def hook(*args):calls[key]+=1
                    return hook
                handles=[encoder.register_forward_hook(record(key)) for key,encoder in model.encoders.items()]
                teacher_heads=[head.register_forward_hook(lambda *args: self.fail('蒸馏教师不运行辅助头'))
                               for head in teacher.auxiliary_heads.values()]
                try:
                    with patch.object(teacher,'forward',wraps=teacher.forward) as target_call:
                        metrics,y,p=run_epoch(model,[batch],criterion,torch.device('cpu'),
                                              torch.optim.SGD(model.parameters(),lr=0),teacher_model=teacher,
                                              distillation_config=settings,prototype_bank=bank,geometry_bank=geometry,
                                              student_loss_config={'auxiliary_weight':.1})
                        target_call.assert_called_once()
                finally:
                    for handle in handles+teacher_heads:handle.remove()
                self.assertTrue(all(count==1 for count in calls.values()))
                self.assertAlmostEqual(metrics['loss'],float(expected.detach()),places=5)
                self.assertEqual(metrics['epochs'],5)
                self.assertEqual(p.tolist(),out['logits'][valid].argmax(-1).tolist())
                expected_parameters=dict(manual.named_parameters())
                for name,param in model.named_parameters():
                    other=expected_parameters[name].grad
                    if other is None:self.assertIsNone(param.grad)
                    else:torch.testing.assert_close(param.grad,other)
                for name,value in teacher.state_dict().items():
                    torch.testing.assert_close(value,teacher_state[name],rtol=0,atol=0)
                self.assertTrue(all(param.grad is None for param in teacher.parameters()))

    def test_missing_modalities_have_no_auxiliary_head_gradient_in_single_view(self):
        model=self.model();teacher=self.model(teacher=True).eval().requires_grad_(False)
        batch=paired.PairedDistillationTests().batch(model)
        batch['modality_mask'][:,:,0]=False;batch['modality_mask'][:,:,1]=True
        settings=self.settings();settings.pop('training_views');bank,geometry=self.targets(model)
        metrics,_,_=run_epoch(model,[batch],nn.CrossEntropyLoss(),torch.device('cpu'),
                              torch.optim.SGD(model.parameters(),lr=0),teacher_model=teacher,
                              distillation_config=settings,prototype_bank=bank,geometry_bank=geometry,
                              student_loss_config={'auxiliary_weight':.1})
        self.assertEqual(metrics['eeg_classification_loss'],0.)
        self.assertEqual(metrics['eeg_auxiliary_epochs'],0)
        self.assertTrue(all(p.grad is None for p in model.auxiliary_heads['eeg'].parameters()))
        self.assertTrue(any(p.grad is not None for p in model.auxiliary_heads['eog'].parameters()))

    def test_complete_batch_reuses_a_and_matches_single_view_update(self):
        torch.manual_seed(63)
        model=self.model();single=copy.deepcopy(model)
        teacher=self.model(teacher=True).eval().requires_grad_(False)
        batch=paired.PairedDistillationTests().batch(model,complete=True)
        settings=self.settings();bank,geometry=self.targets(model)
        criterion=nn.CrossEntropyLoss()
        rng=torch.get_rng_state()
        first,_,_=run_epoch(model,[batch],criterion,torch.device('cpu'),
                            torch.optim.Adam(model.parameters(),lr=1e-4),teacher_model=teacher,
                            distillation_config=settings,prototype_bank=bank,geometry_bank=geometry,
                            student_loss_config={'auxiliary_weight':.1})
        settings=copy.deepcopy(settings);settings.pop('training_views')
        torch.set_rng_state(rng)
        second,_,_=run_epoch(single,[batch],criterion,torch.device('cpu'),
                             torch.optim.Adam(single.parameters(),lr=1e-4),teacher_model=teacher,
                             distillation_config=settings,prototype_bank=bank,geometry_bank=geometry,
                             student_loss_config={'auxiliary_weight':.1})
        self.assertEqual(first['paired_branch_active'],0.)
        self.assertEqual(first['loss'],second['loss'])
        for name,value in model.state_dict().items():
            torch.testing.assert_close(value,single.state_dict()[name],rtol=0,atol=0)

    def test_auxiliary_log_means_use_each_view_observed_class_weight_denominator(self):
        torch.manual_seed(73)
        model=self.model();teacher=self.model(teacher=True).eval().requires_grad_(False)
        helper=paired.PairedDistillationTests();batches=[helper.batch(model),helper.batch(model)]
        batches[1]['labels']=torch.tensor([[1,-100,-100],[1,-100,-100]])
        batches[1]['length']=torch.tensor([1,1])
        batches[1]['modality_mask'][:,:,0]=False;batches[1]['modality_mask'][:,:,1]=True
        captured=[];handle=model.register_forward_hook(lambda module,args,out:captured.append(out))
        criterion=nn.CrossEntropyLoss(weight=torch.tensor([1.,5.,2.,3.,4.]))
        bank,geometry=self.targets(model)
        try:
            metrics,_,_=run_epoch(model,batches,criterion,torch.device('cpu'),
                                  torch.optim.SGD(model.parameters(),lr=0),teacher_model=teacher,
                                  distillation_config=self.settings(),prototype_bank=bank,geometry_bank=geometry,
                                  student_loss_config={'auxiliary_weight':.1})
        finally:handle.remove()
        means=[]
        for prefix in ('factual','paired'):
            branch={}
            for column,key in enumerate(model.auxiliary_heads):
                labels=[];predictions=[]
                for batch,out in zip(batches,captured):
                    view=out if prefix=='factual' else out['paired']
                    selected=(batch['labels']!=-100)&view['available'][:,:,column]
                    labels.append(batch['labels'][selected]);predictions.append(view['auxiliary_logits'][key][selected].detach())
                y=torch.cat(labels);pred=torch.cat(predictions);branch[key]=float(criterion(pred,y)) if len(y) else 0.
                self.assertAlmostEqual(metrics[f'{prefix}_{key}_classification_loss'],branch[key],places=6)
                self.assertEqual(metrics[f'{prefix}_{key}_auxiliary_epochs'],len(y))
            means.append(branch)
        expected=.1*sum((means[0][key]+means[1][key])/2 for key in model.auxiliary_heads)
        self.assertAlmostEqual(metrics['weighted_auxiliary_loss'],expected,places=6)
        self.assertAlmostEqual(metrics['loss'],metrics['classification_loss']+metrics['weighted_prediction_distillation_loss']
                               +metrics['weighted_cafd_loss']+expected,places=6)

    def test_auxiliary_heads_copy_from_teacher_and_evaluation_skips_heads(self):
        teacher=self.model(teacher=True);student=self.model()
        initialize_student_from_teacher(student,teacher)
        for name,value in student.state_dict().items():
            torch.testing.assert_close(value,teacher.state_dict()[name],rtol=0,atol=0)
        batch=paired.PairedDistillationTests().batch(student)
        handles=[head.register_forward_hook(lambda *args:self.fail('独立评估不运行辅助头'))
                 for head in student.auxiliary_heads.values()]
        try:
            metrics,_,_=run_epoch(student,[batch],nn.CrossEntropyLoss(),torch.device('cpu'))
        finally:
            for handle in handles:handle.remove()
        self.assertNotIn('weighted_auxiliary_loss',metrics)

    def test_new_student_exact_resume_and_inference_without_teacher_source(self):
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp);cfg,teacher_run,names=integration.DistillationTests().setup_records(
                root,auxiliary=True,temporal='local_global')
            cfg['model']['auxiliary_classification']=True
            # 显式保留历史辅助头/余弦实验的恢复检查，默认配置已回到无辅助头与阶梯学习率。
            cfg['student_loss']={'auxiliary_weight':.1}
            cfg.pop('lr_milestones',None)
            cfg['lr_schedule']={'name':'warmup_cosine','warmup_epochs':5,'total_epochs':100,
                                'start_lr':1e-5,'min_lr':1e-6}
            cfg['epochs']=2
            train_fold(cfg,0,'both',root/'continuous',max_train_batches=1,max_eval_batches=1)
            cfg['epochs']=1
            train_fold(cfg,0,'both',root/'resumed',max_train_batches=1,max_eval_batches=1)
            last=root/'resumed/fold_00/last.pt';checkpoint=torch.load(last,weights_only=True)
            self.assertTrue(checkpoint['student_auxiliary_enabled'])
            self.assertFalse(checkpoint['teacher_auxiliary_enabled'])
            self.assertIn('StudentAux',checkpoint['method'])
            self.assertAlmostEqual(checkpoint['history'][0]['lr'],1e-5)
            self.assertIn('weighted_auxiliary_loss',checkpoint['history'][0]['train'])
            self.assertNotIn('weighted_auxiliary_loss',checkpoint['history'][0]['val'])
            teacher_run.rename(root/'teacher_offline')
            cfg['epochs']=2
            train_fold(cfg,0,'both',root/'resumed',max_train_batches=1,max_eval_batches=1,resume=last)
            expected=torch.load(root/'continuous/fold_00/last.pt',weights_only=True)
            actual=torch.load(last,weights_only=True)
            self.assertEqual(expected['history'],actual['history'])
            for key,value in actual['model_state'].items():
                torch.testing.assert_close(value,expected['model_state'][key],rtol=0,atol=0)
            best=root/'resumed/fold_00/best.pt'
            with patch('sys.argv',['evaluate.py','--checkpoint',str(best)]),patch('torch.cuda.is_available',return_value=False):
                evaluate.main()
            output=root/'prediction.npz'
            with patch('sys.argv',['predict.py','--checkpoint',str(best),'--record',str(root/'data'/names[0]),'--output',str(output)]),patch('torch.cuda.is_available',return_value=False):
                predict.main()
            self.assertTrue(output.exists())

    def test_five_configs_restore_no_student_auxiliary_and_original_multistep(self):
        for dataset in ('edf20','edf78','isruc1','ucd','mhr'):
            cfg=read_config(ROOT/f'configs/{dataset}_student.json')
            self.assertNotIn('auxiliary_classification',cfg['model'])
            self.assertNotIn('student_loss',cfg)
            self.assertNotIn('lr_schedule',cfg)
            self.assertEqual(cfg['lr_milestones'],[60,80])
            self.assertEqual(cfg['learning_rate'],1e-4)
            model=build_model({**cfg['model'],'dataset':dataset,'mode':'both'})
            self.assertFalse(model.auxiliary_classification)
            self.assertFalse(model.auxiliary_heads)
            optimizer=torch.optim.Adam([nn.Parameter(torch.ones(()))],lr=cfg['learning_rate'])
            scheduler=make_scheduler(optimizer,cfg);rates=[]
            for _ in range(100):rates.append(optimizer.param_groups[0]['lr']);optimizer.step();scheduler.step()
            self.assertTrue(all(abs(lr-1e-4)<1e-14 for lr in rates[:60]))
            self.assertTrue(all(abs(lr-1e-5)<1e-14 for lr in rates[60:80]))
            self.assertTrue(all(abs(lr-1e-6)<1e-14 for lr in rates[80:]))
