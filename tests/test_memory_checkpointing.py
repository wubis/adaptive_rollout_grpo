import os
os.environ['USE_TF']='0'
from copy import deepcopy
import unittest
import torch
from peft import LoraConfig,get_peft_model
from transformers import Qwen2Config,Qwen2ForCausalLM

from test_learning_controls import groups_for
from learning_controls import init_metrics
from smoke_fixed8 import update_policy
from memory_checkpointing import enable,update


class MemoryCheckpointTests(unittest.TestCase):
    def test_real_qwen_lora_three_update_loss_gradient_parameter_and_adam_parity(self):
        threads=torch.get_num_threads();torch.set_num_threads(1)
        try:
            torch.manual_seed(41)
            cfg=Qwen2Config(vocab_size=31,hidden_size=16,intermediate_size=32,num_hidden_layers=2,
                num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=2048,attention_dropout=0.)
            cfg._attn_implementation='eager'
            base=Qwen2ForCausalLM(cfg).float()
            plain=get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',r=2,lora_alpha=4,lora_dropout=0,
                target_modules=['q_proj','v_proj'],bias='none')).eval()
            checkpointed=deepcopy(plain);enable(checkpointed)
            a=torch.optim.AdamW(plain.parameters(),lr=1e-4,weight_decay=0,foreach=False)
            b=torch.optim.AdamW(checkpointed.parameters(),lr=1e-4,weight_decay=0,foreach=False)
            for _ in range(3):
                groups=groups_for(plain,[8,8]);left=init_metrics();right=init_metrics()
                left['mixed_groups']=right['mixed_groups']=2
                update_policy(plain,groups,left,optimizer=a,require_mixed=False)
                update(checkpointed,groups,right,b)
                self.assertAlmostEqual(left['loss'],right['loss'],places=7)
                self.assertFalse(checkpointed.training)
                for p,q in zip(plain.parameters(),checkpointed.parameters()):
                    torch.testing.assert_close(p,q,atol=2e-7,rtol=2e-6)
                    if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=2e-7,rtol=2e-6)
                for p,q in zip(a.state.values(),b.state.values()):
                    for key in p:torch.testing.assert_close(p[key],q[key],atol=2e-7,rtol=2e-6)
        finally:torch.set_num_threads(threads)

    def test_nonzero_dropout_is_rejected_before_execution(self):
        model=torch.nn.Sequential(torch.nn.Dropout(.1))
        with self.assertRaisesRegex(ValueError,'zero dropout'):enable(model)


if __name__=='__main__':unittest.main()
