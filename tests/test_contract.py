import numpy as np
import pytest
import torch
from saivr.pavr import PAVR, VisualBlock
from saivr.finding_errors import classify, is_missing
from saivr.omission import analyze
from saivr.inference import load_volume, discover

def test_attention_matches_physical_eviction():
    torch.manual_seed(4)
    q,k,v=[torch.randn(1,2,9,4) for _ in range(3)]
    mask=PAVR.attention_mask(torch.ones(1,9),[[VisualBlock(2,2,6)]],torch.float32)
    result=torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask)
    for t in range(9):
        eligible=[i for i in range(t+1) if not (t>=6 and 2<=i<4)]
        expected=torch.nn.functional.scaled_dot_product_attention(q[:,:,t:t+1],k[:,:,eligible],v[:,:,eligible])
        torch.testing.assert_close(result[:,:,t:t+1],expected)
    cache=PAVR.evict(((k,v),),2,2)
    torch.testing.assert_close(cache[0][0],k[:,:,[0,1,4,5,6,7,8]])

def test_global_and_report_history_remain():
    m=PAVR.attention_mask(torch.tensor([[1,1,1,1,1,1,0]]),[[VisualBlock(2,1,4)]],torch.float32)[0,0]
    assert m[5,0]==0 and m[5,3]==0 and m[5,2]<-1e20 and m[5,6]<-1e20
    with pytest.raises(ValueError):PAVR.evict(((torch.zeros(1,1,4,2),torch.zeros(1,1,4,2)),),3,2)

def test_omission_false_negation_and_missing_sentinels():
    assert is_missing('Answer: no answer\n\nExplanation: not described.')
    assert not is_missing('Answer: no')
    assert classify('no','No pleural effusion.','Pleural effusion')['category']=='false_negation'
    assert classify('no answer','The heart is normal.','Pleural effusion')['category']=='omission'
    assert classify('no','Pleural effusion is present.','Pleural effusion')['category']=='correct'
    assert classify('no','Pleural effusion is present. No pleural effusion.','Pleural effusion')['category']=='unclear'

def test_all_positive_questions_kept_in_denominator():
    q=lambda name,a:dict(question=[name,'abnormal','question','yes'],answer={'value':a})
    c=[dict(id='a',patient_id='p',report='No pleural effusion.',items=[q('Pleural effusion','no'),q('Emphysema','no answer')]),
       dict(id='b',patient_id='p',report='Emphysema.',items=[q('Emphysema','yes')])]
    stats,rows=analyze(c,20)
    assert stats['n_questions']==3 and stats['n_patients']==1
    assert stats['categories']['false_negation']['rate']==pytest.approx(1/3)
    assert stats['categories']['omission']['ci95']==[1/3,1/3]

def test_inference_volume_contract(tmp_path):
    p=tmp_path/'ct.npz';np.savez(p,ct=np.stack([np.full((3,4),-1000),np.full((3,4),200)]))
    x=load_volume(p,'radchest',256)
    assert x.shape==(2,3,224,224) and torch.isfinite(x).all()
    assert torch.all(x[1]>x[0])
    assert discover(tmp_path,'radchest')[0][0]=='ct.npz'
    with pytest.raises(ValueError):discover(tmp_path,'amos')

def test_teacher_forcing_backprop_and_checkpoint_completeness(tmp_path):
    from torch import nn
    from transformers import LlamaConfig, LlamaForCausalLM
    from safetensors.torch import save_file
    from saivr import SAIVRModel, CTMemory
    from saivr.checkpoints import load_weights, is_release_weight
    class Tokens:
        eos_token_id=2
        def convert_tokens_to_ids(self,s): return 3
        def encode(self,s,add_special_tokens=False): return [3]
    class Patches(nn.Module):
        def __init__(self):
            super().__init__(); self.proj=nn.Linear(5,16)
        def forward(self,x): return self.proj(x)
    decoder=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,
        num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=2))
    model=SAIVRModel(decoder,Tokens(),CTMemory(Patches(),dim=16,depth=2,readout_depth=2,num_heads=2),
        anatomies=['lung','heart','pleura'],global_queries=2,anatomy_queries=2,dim=16,pavr=True)
    # Both examples include two anatomy tags/findings and distinct visual blocks.
    ids=torch.tensor([[1,3,3,4,5,3,3,6,7,8,3,3,9,2]]*2)
    labels=ids.clone();labels[:,0:3]=-100;labels[ids==3]=-100
    model.train()
    result=model(ids,torch.ones_like(ids),labels,[torch.randn(3,4,5)]*2,[[0,1],[0,1]],[[3,8],[3,8]])
    assert torch.isfinite(result.loss)
    result.loss.backward()
    assert model.global_queries.grad.abs().sum()>0
    assert model.anatomy_queries.grad[:2].abs().sum()>0
    assert model.anatomy_queries.grad[2].eq(0).all()
    assert all(p.grad is None for p in model.memory.contextualizer.parameters())
    state={k:v.detach().contiguous() for k,v in model.state_dict().items() if is_release_weight(k)}
    path=tmp_path/'compact.safetensors';save_file(state,path)
    assert load_weights(model,path)['learned_tensors']==len(state)
    missing=next(k for k in state if k.startswith('memory.contextualizer.'));del state[missing];save_file(state,path)
    with pytest.raises(RuntimeError,match='missing='):load_weights(model,path)

@pytest.mark.parametrize('prefix', ['memory.perceiver.', 'memory.compressor.', 'bridge.compressor.'])
def test_perceiver_checkpoint_names_preserve_outputs(tmp_path, prefix):
    from torch import nn
    from safetensors.torch import save_file
    from saivr import Perceiver
    from saivr.checkpoints import load_weights
    torch.manual_seed(12)
    model=nn.Module()
    model.memory=nn.Module()
    model.memory.perceiver=Perceiver(dim=16,depth=2,num_heads=2)
    queries, memory=torch.randn(1,4,16), torch.randn(1,12,16)
    expected=model.memory.perceiver(queries,memory).detach()
    state={prefix+k[len('memory.perceiver.'):]:v.detach().clone()
           for k,v in model.state_dict().items()}
    path=tmp_path/'saivr.safetensors'
    save_file(state,path)
    with torch.no_grad():
        for parameter in model.parameters(): parameter.zero_()
    assert load_weights(model,path)['learned_tensors']==len(state)
    torch.testing.assert_close(model.memory.perceiver(queries,memory),expected,rtol=0,atol=0)
