"""CPU checks for actual Q4 runtime qualification and paired decision gate."""
import sys
from pathlib import Path
import numpy as np
import pytest
import torch
from safetensors.torch import save_file
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
import fixed_refit_q4_runtime as q
import q4_execution as ex
import q4_fast
import torch.nn.functional as F

def test_runtime_actions_and_locked_payload(tmp_path):
    m,n=64,64
    s={"codec":ex.NAME,"shape":[m,n],"group":64}
    p=torch.cat((torch.full((m*n//2,),0x88,dtype=torch.uint8),
                 torch.ones(m,n//64,dtype=torch.bfloat16).view(torch.uint8).flatten()))
    c=p.clone(); c[0]=0x89
    path=tmp_path/"locked.safetensors"
    save_file({"payload":c},str(path))
    artifact={"file":path.name,"sha256":q.sha(path),"bytes":p.nbytes}
    assert torch.equal(q.payload(p,s,artifact,tmp_path),c)
    x=torch.randn(16,n).bfloat16(); dy=torch.randn(16,m).bfloat16()
    for budget in (0,256):
        y,dx=q.actions(x,dy,c,s,budget,"torch",True)
        w=ex.decode(c,s,0,m)
        assert torch.equal(y,F.linear(q4_fast.rotate(x),w))
        assert torch.equal(dx,q4_fast.rotate((dy@w).float()).bfloat16())
    artifact["bytes"]+=1
    with pytest.raises(ValueError,match="bytes"): q.payload(p,s,artifact,tmp_path)
    artifact["bytes"]-=1
    c[0]=255; save_file({"payload":c},str(path)); artifact["sha256"]=q.sha(path)
    with pytest.raises(ValueError,match="illegal code"): q.payload(p,s,artifact,tmp_path)

def test_paired_gate_and_memory():
    def row(a,b,mem=10):
        def v(x,m):
            return {"samples_ms":[x]*q.REPEAT,"cuda_event_samples_ms":[x]*q.REPEAT,
                    "extra_allocated_bytes":m}
        return {"timing":{"control":v(a,10),"refined":v(b,mem)}}
    assert q.timing_gate([row(10,10.1),row(20,20.2)])["pass"]
    assert not q.timing_gate([row(10,10.3)])["pass"]
    assert not q.timing_gate([row(10,10,11)])["pass"]
    with pytest.raises(ValueError): q.timing_gate([])
    with pytest.raises(ValueError): q.timing_gate([row(10,float("nan"))])

def test_heldout_energy_aggregation():
    y=torch.ones(4,2); dx=y*2
    bank={"records":[{"cluster":"a","stratum":i} for i in range(4)]}
    e=q.energies(y*.5,dx*.5,y,dx,[1]*4,bank,["a"],.01)
    a=np.asarray(e["energy"])
    assert a.shape==(1,4,2,2)
    assert np.all(a[...,0]/a[...,1]==.25)
