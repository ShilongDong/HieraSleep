"""CIM 式特征遮挡顺序、批次统计行为与非法检查点拒绝。"""
import copy
import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest
import torch
from models.sleepnet import SleepNet
from training.conditions import input_metadata
from train import new_run_name

class CIMMaskTests(unittest.TestCase):
    def model(self, dataset=None, stage='after_encoder'):
        return SleepNet(architecture="resnet_perceiver_student", dataset=dataset, feature_dim=16, num_heads=2,
                        feedforward_dim=32, dropout=0, apply_modality_mask=True, mask_stage=stage)

    def test_all_valid_waveforms_encoded_then_features_masked(self):
        torch.set_num_threads(2)
        model=self.model().train()
        x={k:torch.randn(2,3,1,3000) for k in ('eeg','eog')}
        mask=torch.tensor([[[1,0],[0,1],[1,1]],[[0,1],[1,0],[0,0]]])
        calls={}
        hooks=[]
        for key,encoder in model.encoders.items():
            hooks.append(encoder.register_forward_pre_hook(lambda module,args,key=key: calls.update({key:args[0].detach().clone()})))
        fusion={}
        hooks.append(model.cross.register_forward_pre_hook(lambda module,args,kwargs: fusion.update(tokens=args[0].detach(),mask=kwargs['padding_mask'].detach()),with_kwargs=True))
        out=model(x,lengths=[3,2],modality_mask=mask)
        valid=torch.tensor([[1,1,1],[1,1,0]],dtype=torch.bool)
        for key in x:
            torch.testing.assert_close(calls[key],x[key][valid])
        expected_mask=~mask[valid].bool()
        torch.testing.assert_close(fusion['mask'][:,1:],expected_mask)
        # 缺失特征确实置零；融合前只剩模态身份嵌入，同时作为 Key/Value 被屏蔽。
        token_features=fusion['tokens'][:,1:]-model.modal_embedding.detach()
        torch.testing.assert_close(token_features[expected_mask],torch.zeros_like(token_features[expected_mask]))
        self.assertTrue(torch.isfinite(out).all())
        for hook in hooks:
            hook.remove()

    def test_missing_branch_still_updates_batchnorm(self):
        model=self.model().train()
        x=torch.randn(1,2,1,3000)
        bn=model.encoders['eeg'].frontend.stem[1]
        before=bn.num_batches_tracked.clone()
        out=model(x,x*2,modality_mask=torch.tensor([[[0,1],[0,1]]]))
        self.assertEqual(int(bn.num_batches_tracked-before),1)
        self.assertTrue(torch.isfinite(out).all())
        out.sum().backward()
        # EEG 整个批次遮挡：没有直接分类梯度，但训练统计仍更新。
        for p in model.encoders['eeg'].parameters():
            if p.grad is not None:
                self.assertTrue(torch.equal(p.grad,torch.zeros_like(p.grad)))

    def test_eval_missing_truth_and_padding_do_not_change_logits(self):
        model=self.model().eval()
        x={k:torch.randn(2,3,1,3000) for k in ('eeg','eog')}
        mask=torch.tensor([[[1,0],[0,1],[1,1]],[[0,1],[1,0],[0,0]]])
        changed={k:v.clone() for k,v in x.items()}
        for column,key in enumerate(x):
            changed[key][mask[:,:,column]==0]=10000.
            changed[key][1,2]=float('nan')
        with torch.no_grad():
            torch.testing.assert_close(model(x,lengths=[3,2],modality_mask=mask),
                                       model(changed,lengths=[3,2],modality_mask=mask))

    def test_zero_rate_matches_complete_teacher(self):
        for dataset in ('edf20','ucd','mhr'):
            after=self.model(dataset).eval()
            before=SleepNet(dataset=dataset, feature_dim=16, num_heads=2, feedforward_dim=32, dropout=0, apply_modality_mask=False).eval()
            before.load_state_dict(after.state_dict(),strict=True)
            x={k:torch.randn(1,2,*shape) for k,shape in after.input_shapes.items()}
            mask=torch.ones(1,2,len(x))
            with torch.no_grad():
                torch.testing.assert_close(after(x,modality_mask=mask),before(x,modality_mask=mask))
        self.assertEqual(SleepNet(architecture='resnet_perceiver_student', apply_modality_mask=True).mask_stage,'after_encoder')
        self.assertFalse(SleepNet().apply_modality_mask)
        for stage in ('invalid', 'before_encoder'):
            with self.assertRaisesRegex(ValueError, '仅支持 after_encoder'):
                self.model(stage=stage)

    def test_metadata_and_new_run_name_distinguish_protocol(self):
        cfg={'missing':{'rate':.3},'model':{'architecture':'resnet_perceiver_student','apply_modality_mask':True,'mask_stage':'after_encoder'}}
        info=input_metadata(cfg,cfg['model'])
        self.assertEqual(info['mask_stage'],'after_encoder')
        self.assertTrue(info['complete_waveforms_encoded'])
        self.assertEqual(info['normalization_scope'],'complete_training_signals')
        self.assertTrue(new_run_name(cfg,'both').startswith('0.3_MSResNet-Perceiver-CAFD_CIMMask_both_'))
        self.assertEqual(input_metadata(cfg,{'apply_modality_mask':True})['mask_stage'],'after_encoder')
        self.assertEqual(input_metadata(cfg,{})['mask_stage'],'none')

    def test_before_encoder_checkpoint_rejected_without_rewriting_results(self):
        import train, evaluate, predict
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint = root / 'last.pt'
            torch.save({'model_args': {'architecture': 'resnet_perceiver_student', 'mask_stage': 'before_encoder'}}, checkpoint)
            original = checkpoint.read_bytes()
            for module, argv in (
                (train, ['train.py', '--resume', str(checkpoint)]),
                (evaluate, ['evaluate.py', '--checkpoint', str(checkpoint)]),
                (predict, ['predict.py', '--checkpoint', str(checkpoint), '--record', 'unused.npz',
                           '--output', str(root / 'prediction.npz')])):
                with self.subTest(entrypoint=module.__name__), patch('sys.argv', argv):
                    with self.assertRaisesRegex(ValueError, '仅支持 after_encoder'):
                        module.main()
            self.assertEqual(original, checkpoint.read_bytes())
            self.assertEqual({p.name for p in root.iterdir()}, {'last.pt'})

if __name__ == '__main__':
    unittest.main()
