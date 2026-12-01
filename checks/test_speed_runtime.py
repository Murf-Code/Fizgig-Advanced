import sys
from pathlib import Path
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
import native_codec as codec
import q4_execution as ex
import speed_runtime as rt
import qh_overlay_runtime as overlay

@pytest.mark.parametrize("name",["q4-had",overlay.NAME])
def test_replay_cache_scope_and_grad(name,monkeypatch):
    w=torch.randn(128,128).bfloat16()
    if name=="q4-had":
        p,s=codec.encode(w,name); p=ex.repack(p,s); s=ex.execution_spec(s)
    else: p,s=overlay.encode(w,codec._pack,codec._unpack)
    layer=torch.nn.Linear(128,128,bias=False,device="meta")
    rt.install(layer,p,s,"reuse","torch")
    x=torch.randn(5,128).bfloat16().requires_grad_()
    dy=torch.randn_like(x)
    calls=[]; old=rt.dense
    def counted(*a): calls.append(1); return old(*a)
    monkeypatch.setattr(rt,"dense",counted)
    y=layer(x); dx=torch.autograd.grad(y,x,dy)[0]
    assert len(calls)==2
    calls.clear()
    with rt.replay_scope(1):
        y2=layer(x); dx2=torch.autograd.grad(y2,x,dy)[0]
    assert len(calls)==1 and torch.equal(y,y2) and torch.equal(dx,dx2)
    calls.clear()
    with rt.replay_scope(0):
        torch.autograd.grad(layer(x),x,dy)
    assert len(calls)==2
    assert layer.weight.grad is None
    with pytest.raises(RuntimeError):
        with rt.replay_scope(1): raise RuntimeError("test")
    assert rt._budget.get() is None
