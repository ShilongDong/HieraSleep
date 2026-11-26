"""缺失真值隔离、可用信号归一化和完整模态兼容性。"""
import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from models.sleepnet import SleepNet
from data_loader.dataset import fit_statistics
from data_loader.missing import DEFAULT_MISSING, stored_mask_fields
from training.engine import run_epoch
from training.conditions import input_metadata

class MissingBaselineTests(unittest.TestCase):
    def model(self, dataset=None, enabled=True):
        return SleepNet(architecture="resnet_perceiver_student" if enabled else "resnet_perceiver_teacher",
                        dataset=dataset, feature_dim=16, num_heads=2,
                        feedforward_dim=32, dropout=0, apply_modality_mask=enabled)

    def test_eval_missing_truth_cannot_affect_logits_or_gradients(self):
        torch.set_num_threads(2)
        a = self.model().eval()
        b = copy.deepcopy(a)
        mask = torch.tensor([[[1,0],[0,1],[1,1]], [[0,1],[1,0],[0,0]]])
        x = {k: torch.randn(2,3,1,3000, requires_grad=True) for k in ('eeg','eog')}
        changed = {k: v.detach().clone() for k,v in x.items()}
        for column,key in enumerate(x):
            changed[key][mask[:,:,column] == 0] = 10000.
        before = a(x, lengths=[3,2], modality_mask=mask)
        after = b(changed, lengths=[3,2], modality_mask=mask)
        torch.testing.assert_close(before, after)
        for key, value in a.named_buffers():
            if 'running_' in key or 'num_batches_tracked' in key:
                torch.testing.assert_close(value, dict(b.named_buffers())[key])
        loss = torch.nn.functional.cross_entropy(before.reshape(-1,5), torch.tensor([0,1,2,3,4,-100]), ignore_index=-100)
        loss.backward()
        for column,key in enumerate(x):
            self.assertTrue(torch.equal(x[key].grad[mask[:,:,column] == 0], torch.zeros_like(x[key].grad[mask[:,:,column] == 0])))
            self.assertGreater(float(x[key].grad[mask[:,:,column] == 1].abs().sum()), 0)
        self.assertTrue(torch.isfinite(loss))

    def test_entire_modal_branch_encoded_but_direct_gradient_masked(self):
        model = self.model().train()
        x = torch.randn(1,2,1,3000)
        buffers = {k:v.clone() for k,v in model.encoders['eeg'].named_buffers()}
        mask = torch.tensor([[[0,1],[0,1]]])
        out = model(x * 2, x, modality_mask=mask)
        self.assertTrue(torch.isfinite(out).all())
        out.sum().backward()
        self.assertTrue(all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in model.encoders['eeg'].parameters()))
        counts = [name for name in buffers if name.endswith('num_batches_tracked')]
        for name in counts:
            self.assertEqual(int(dict(model.encoders['eeg'].named_buffers())[name] - buffers[name]), 1)
        with self.assertRaises(ValueError):
            model(x,x,modality_mask=torch.zeros_like(mask))
        with self.assertRaises(ValueError):
            model(x,x,modality_mask=torch.ones(1,2,3))

    def test_rate_zero_matches_complete_teacher_and_all_tasks_forward(self):
        for dataset in ('edf20','ucd','mhr'):
            legacy = self.model(dataset,False).eval()
            masked = self.model(dataset).eval()
            masked.load_state_dict(legacy.state_dict(),strict=True)
            signals = {k:torch.randn(1,3,*shape) for k,shape in legacy.input_shapes.items()}
            mask = torch.ones(1,3,len(signals))
            mask[:,-1] = 0
            with torch.no_grad():
                reference = legacy(signals,lengths=[2])
                actual = masked(signals,lengths=[2],modality_mask=mask)
                torch.testing.assert_close(reference,actual)
                mask[:,0,0] = 0
                missing = masked(signals,lengths=[2],modality_mask=mask)
                self.assertTrue(torch.isfinite(missing).all())
                self.assertTrue(torch.equal(missing[:,-1],torch.zeros_like(missing[:,-1])))

    def test_engine_uses_mask_and_keeps_complete_teacher_behavior(self):
        masked=self.model().eval()
        legacy=self.model(enabled=False).eval()
        legacy.load_state_dict(masked.state_dict())
        batch={'eeg':torch.randn(1,2,1,3000),'eog':torch.randn(1,2,1,3000),
               'length':torch.tensor([2]),'labels':torch.tensor([[0,1]]),
               'modality_mask':torch.tensor([[[1,0],[1,0]]])}
        criterion=torch.nn.CrossEntropyLoss()
        first=run_epoch(masked,[batch],criterion,'cpu')[0]
        old_first=run_epoch(legacy,[batch],criterion,'cpu')[0]
        batch['eog']=torch.full_like(batch['eog'],10000.)
        second=run_epoch(masked,[batch],criterion,'cpu')[0]
        self.assertEqual(first,second)
        self.assertNotEqual(old_first['loss'],run_epoch(legacy,[batch],criterion,'cpu')[0]['loss'])
        self.assertFalse(input_metadata({'missing':DEFAULT_MISSING}, {})['mask_applied'])

    def test_statistics_exclude_missing_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'SC4001E0.npz'
            idx=np.arange(200)
            bank=stored_mask_fields(idx,p,DEFAULT_MISSING)
            self.assertTrue(np.all(bank["mask_r05"].sum(0) > 0))
            signals={k:np.arange(200*3000,dtype=np.float32).reshape(200,1,3000) for k in ('eeg','eog')}
            def save():
                np.savez(p,**signals,y=idx%5,epoch_indices=idx,fs=100,signal_unit='uV',**bank)
            save()
            before,counts=fit_statistics([p],missing=DEFAULT_MISSING)
            for column,key in enumerate(signals):
                signals[key][bank['mask_r05'][:,column] == 0]=1e9
            save()
            after,new_counts=fit_statistics([p],missing=DEFAULT_MISSING)
            self.assertEqual(before,after)
            np.testing.assert_array_equal(counts,new_counts)
            self.assertNotEqual(before,fit_statistics([p])[0])

if __name__ == '__main__':
    unittest.main()
