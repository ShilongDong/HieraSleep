"""条件几何、Sinkhorn值/梯度、训练集原型隔离及A/B训练接口。"""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import train
from tests.legacy_config import read_legacy_student_config
from tests import test_paired_distillation as paired
from tests import test_prototypes as proto
from training.checkpoints import capture_rng
from training.distillation import distillation_losses, prediction_distillation_dkd
from training.engine import run_epoch
from training.geometry_transport import observed_geometry, sinkhorn_divergence, geometry_transport_dkd
from training.modal_prototypes import prepare_geometry_bank, geometry_identity, validate_geometry_bank
from utils.config import ROOT, TRANSPORT_VARIANT, read_config, validate_training_config


class GeometryTransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def settings(self):
        d=proto.PrototypeTests().settings();d.pop('dkd_beta')
        d.update(prediction_variant=TRANSPORT_VARIANT,feature_weight=.5,transport_beta=1.,
                 geometry_temperature=.2,sinkhorn_epsilon=.2,sinkhorn_iterations=1000,
                 sinkhorn_tolerance=1e-6,transport_probability_floor=1e-6)
        return d

    def bank(self,modalities=2,classes=5,width=8,requires_grad=False):
        g=torch.Generator().manual_seed(101)
        return {'prototypes':F.normalize(torch.randn(modalities,classes,3,width,generator=g),dim=-1).requires_grad_(requires_grad)}

    def test_geometry_uses_only_available_teacher_features_and_is_local(self):
        torch.manual_seed(7)
        for m,c in ((2,3),(2,5),(3,5)):
            f=torch.randn(12,m,8,requires_grad=True);p=self.bank(m,c,requires_grad=True)['prototypes']
            mask=torch.ones(12,m,dtype=torch.bool);mask[::2,0]=False;mask[1::2,1]=False
            cost,fallback=observed_geometry(f,mask,p)
            changed=f.detach().clone();changed[~mask]=float('nan')
            identical,_=observed_geometry(changed,mask,p)
            torch.testing.assert_close(cost,identical,atol=0,rtol=0)
            self.assertFalse(cost.requires_grad);self.assertFalse(fallback.any())
            torch.testing.assert_close(cost,cost.transpose(-1,-2),atol=0,rtol=0)
            self.assertEqual(float(cost.diagonal(dim1=-2,dim2=-1).abs().sum()),0.)
            torch.testing.assert_close(cost.sum((1,2))/(c*(c-1)),torch.ones(12))
            self.assertGreater(float((cost[0]-cost[2]).abs().sum()),1e-4)
        same=torch.ones(2,3,3,8)
        cost,fallback=observed_geometry(torch.randn(4,2,8),torch.ones(4,2),same)
        self.assertTrue(fallback.all())
        torch.testing.assert_close(cost,(1-torch.eye(3)).expand(4,-1,-1))

    def test_three_classes_do_not_cancel_conditional_geometry(self):
        # K=1隔离查询软匹配；先以全部三类统一尺度，余下一个类别对仍随模态变化。
        p=torch.tensor([[[[1.,0.]],[[0.,1.]],[[1.,1.]]],
                        [[[1.,0.]],[[0.,1.]],[[-1.,0.]]]])
        cost,_=observed_geometry(torch.ones(2,2,2),torch.tensor([[1,0],[0,1]]),p)
        self.assertGreater(float((cost[0,1,2]-cost[1,1,2]).abs()),.01)

    def test_sinkhorn_gradients_match_finite_difference_and_value_is_symmetric(self):
        torch.manual_seed(13)
        for k in (2,4):
            x=torch.randn(3,k,6,dtype=torch.double)
            c=(x[:,:,None]-x[:,None,:]).square().sum(-1)
            c=c/(c.sum((1,2))[:,None,None]/(k*(k-1)))
            a=torch.randn(3,k,dtype=torch.double,requires_grad=True).softmax(-1)
            z=torch.randn(3,k,dtype=torch.double,requires_grad=True)
            args=dict(tolerance=1e-10,max_iterations=3000)
            value,info=sinkhorn_divergence(a,z.softmax(-1),c,**args)
            grad=torch.autograd.grad(value.mean(),z)[0]
            for row,col in ((0,0),(2,k-1)):
                e=1e-4;up=z.detach().clone();down=up.clone();up[row,col]+=e;down[row,col]-=e
                plus,_=sinkhorn_divergence(a,up.softmax(-1),c,**args)
                minus,_=sinkhorn_divergence(a,down.softmax(-1),c,**args)
                self.assertAlmostEqual(float((plus-minus).mean()/(2*e)),float(grad[row,col]),places=6)
            swapped,_=sinkhorn_divergence(z.detach().softmax(-1),a.detach(),c,**args)
            torch.testing.assert_close(value,swapped,atol=1e-9,rtol=1e-8)
            self.assertLess(float(info['error'].max()),1e-10)
            equal,_=sinkhorn_divergence(z.detach().softmax(-1),z.softmax(-1),c,**args)
            equal_grad=torch.autograd.grad(equal.mean(),z)[0]
            self.assertLess(float(equal.max()),1e-9);self.assertLess(float(equal_grad.abs().max()),1e-8)

    def test_tckd_is_bit_identical_and_only_student_gets_gradient(self):
        torch.manual_seed(17)
        for m,c in ((2,3),(2,5),(3,5)):
            s=torch.randn(12,c,requires_grad=True);t=torch.randn(12,c,requires_grad=True)
            labels=(t.detach().argmax(-1)+1)%c # 故意全为教师判错片段，不能被过滤。
            f=torch.randn(12,m,8,requires_grad=True);bank=self.bank(m,c,requires_grad=True)
            mask=torch.ones(12,m,dtype=torch.bool);mask[::2,0]=False;mask[1::2,1]=False
            settings=self.settings()
            loss,terms=geometry_transport_dkd(s,t,labels,mask,f,bank,settings)
            _,old=prediction_distillation_dkd(s,t,labels,2.)
            torch.testing.assert_close(terms['tckd_loss'],old['tckd_loss'],atol=0,rtol=0)
            torch.testing.assert_close(loss,terms['tckd_loss']+terms['transport_loss'])
            self.assertNotIn('nckd_loss',terms)
            loss.backward();self.assertTrue(torch.isfinite(s.grad).all());self.assertGreater(float(s.grad.norm()),0.)
            self.assertIsNone(t.grad);self.assertIsNone(f.grad);self.assertIsNone(bank['prototypes'].grad)

    def test_extreme_logits_and_degenerate_geometry_remain_finite(self):
        torch.manual_seed(19)
        for c in (3,5):
            s=(torch.randn(6,c)*1e4).requires_grad_();t=torch.randn(6,c)*1e4
            f=torch.randn(6,2,8)
            loss,_=geometry_transport_dkd(s,t,torch.arange(6)%c,torch.ones(6,2),f,self.bank(2,c),self.settings())
            loss.backward();self.assertTrue(torch.isfinite(s.grad).all());self.assertTrue(torch.isfinite(loss))

    def test_geometry_bank_is_train_only_cached_rng_preserving_and_self_contained(self):
        teacher=paired.PairedDistillationTests().model(teacher=True).eval().requires_grad_(False)
        generator=torch.Generator().manual_seed(23)
        dataset=[]
        for _ in range(4):
            row={k:torch.randn(5,*shape,generator=generator) for k,shape in teacher.input_shapes.items()}
            row.update(length=5,labels=torch.arange(5));dataset.append(row)
        dataset[-1]['length']=3;dataset[-1]['labels'][3:]=-100
        for k in teacher.input_shapes:dataset[-1][k][3:]=float('nan')
        snapshot=dict(provenance={'sha256':'fixed_teacher'},normalization={k:dict(mean=0.,std=1.) for k in teacher.input_shapes},
                      model_args={'feature_dim':8},class_names=teacher.class_names)
        split=dict(fold=0,train=['train.npz'],val=['val.npz'],test=['test.npz'],data_sha256={'train.npz':'train','val.npz':'val','test.npz':'test'})
        before={k:v.clone() for k,v in teacher.state_dict().items()}
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            cfg=dict(dataset='edf20',sequence_length=5,batch_size=2,num_workers=0,output_dir=temp,seed=2024,distillation=self.settings())
            rng=capture_rng({})
            with patch('training.modal_prototypes.SleepDataset',return_value=dataset) as factory, \
                 patch.object(teacher,'fuse_modalities',side_effect=AssertionError('must not fuse')):
                bank=prepare_geometry_bank(cfg,teacher,snapshot,split,torch.device('cpu'))
            self.assertEqual(factory.call_args.args[0],split['train']);self.assertIsNone(factory.call_args.kwargs['missing'])
            self.assertEqual(tuple(bank['prototypes'].shape),(2,5,3,8));self.assertEqual(bank['class_counts'],[4,4,4,3,3])
            torch.testing.assert_close(capture_rng({})['torch'],rng['torch'],atol=0,rtol=0)
            cfg['missing']={'rate':.5}
            with patch('training.modal_prototypes.build_geometry_bank',side_effect=AssertionError('cache must be reused')):
                cached=prepare_geometry_bank(cfg,teacher,snapshot,split,torch.device('cpu'))
            torch.testing.assert_close(cached['prototypes'],bank['prototypes'],atol=0,rtol=0)
            for p in (Path(temp)/'geometry_cache').glob('*.pt'):p.unlink()
            with patch('training.modal_prototypes.build_geometry_bank',side_effect=AssertionError('checkpoint bank must be used')):
                restored=prepare_geometry_bank(cfg,teacher,snapshot,split,torch.device('cpu'),bank)
            self.assertEqual(restored['key'],bank['key'])
            bad=copy.deepcopy(split);bad['data_sha256']['train.npz']='changed'
            with self.assertRaises(ValueError):prepare_geometry_bank(cfg,teacher,snapshot,bad,torch.device('cpu'),bank)
            identity=geometry_identity(cfg,snapshot,split,teacher.input_shapes);identity['modalities'].reverse()
            with self.assertRaises(ValueError):validate_geometry_bank(bank,identity)
        for k,v in teacher.state_dict().items():torch.testing.assert_close(v,before[k],atol=0,rtol=0)

    def test_both_views_match_manual_gradient_and_padding_inference_are_isolated(self):
        helper=paired.PairedDistillationTests()
        for dataset in ('edf20','ucd','mhr'):
            torch.manual_seed(29)
            model=helper.model(dataset);manual=copy.deepcopy(model)
            teacher=helper.model(dataset,teacher=True).eval().requires_grad_(False)
            batch=helper.batch(model);settings=self.settings()
            bank=proto.PrototypeTests().bank(classes=model.num_classes,requires_grad=True)
            geometry=self.bank(len(model.input_shapes),model.num_classes,requires_grad=True)
            criterion=nn.CrossEntropyLoss(weight=torch.arange(1,model.num_classes+1).float())
            valid=batch['labels']!=-100
            out=helper.forward(manual,batch,paired_views=True)
            with torch.no_grad():target=teacher({k:batch[k] for k in teacher.input_shapes},lengths=batch['length'],return_details=True,return_modal_features=True)
            expected=sum(criterion(v['logits'][valid],batch['labels'][valid])+distillation_losses(
                v,target,valid,settings,batch['labels'],bank,criterion.weight,geometry)[0] for v in (out,out['paired']))/2
            expected.backward();torch.nn.utils.clip_grad_norm_(manual.parameters(),5.,error_if_nonfinite=True)
            metrics,_,_=run_epoch(model,[batch],criterion,torch.device('cpu'),torch.optim.SGD(model.parameters(),lr=0.),
                                  teacher_model=teacher,distillation_config=settings,prototype_bank=bank,geometry_bank=geometry)
            self.assertAlmostEqual(metrics['loss'],float(expected.detach()),places=5)
            for p,q in zip(model.parameters(),manual.parameters()):
                if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=3e-6,rtol=3e-4)
            self.assertNotIn('nckd_loss',metrics);self.assertEqual(metrics['distillation_epochs'],5)
            self.assertTrue(all(p.grad is None for p in teacher.parameters()))
            self.assertIsNone(geometry['prototypes'].grad);self.assertIsNone(bank['prototypes'].grad)
            with patch.object(teacher,'forward',side_effect=AssertionError('inference must not call teacher')):
                evaluation,_,_=run_epoch(model,[batch],criterion,torch.device('cpu'),teacher_model=teacher)
            self.assertNotIn('transport_loss',evaluation)

    def test_legacy_cgtd_configs_and_paths_remain_supported(self):
        for dataset in ('edf20','edf78','isruc1','ucd','mhr'):
            cfg=read_legacy_student_config(ROOT/f'configs/{dataset}_student.json');s=cfg['distillation'];s.update(self.settings());s.pop('dkd_beta',None)
            s.pop('modal_distillation', None)  # 历史CGTD命名与配置不启用新增第一级。
            s.pop('target_weight',None);s.pop('distribution_weight',None)
            self.assertEqual(s['prediction_variant'],TRANSPORT_VARIANT);self.assertEqual(s['feature_weight'],.5)
            self.assertNotIn('dkd_beta',s)
            self.assertIn('student_PairedMask_CGTD_PGFD',train.new_run_directory(cfg,'both','test').parts)
            for key,value in (('sinkhorn_epsilon',0),('sinkhorn_iterations',0),('transport_beta',-1),('transport_probability_floor',1)):
                bad=copy.deepcopy(cfg);bad['distillation'][key]=value
                with self.assertRaises(ValueError):validate_training_config(bad)
