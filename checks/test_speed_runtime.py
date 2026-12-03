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


@pytest.mark.parametrize("dtype",[torch.bfloat16,torch.float32])
@pytest.mark.parametrize("rank",[4,32,64])
def test_shared_rotation_actual_runtime(dtype,rank):
    from fizgig.families.lora import LoRALinear
    torch.manual_seed(31)
    layers=[]
    for n in (128,64,64,128,256,256):
        p,s=codec.encode(torch.randn(n,128).bfloat16(),"q4-had")
        p=ex.repack(p,s); s=ex.execution_spec(s)
        base=torch.nn.Linear(128,n,bias=False,device="meta")
        rt.install(base,p,s,"reuse","torch")
        layer=LoRALinear(base)
        layer.adapters["test"]=torch.nn.Sequential(torch.nn.Linear(128,rank,bias=False),torch.nn.Linear(rank,n,bias=False))
        layer.scales["test"]=1.
        layers.append(layer)
    x0=torch.randn(2,7,128).to(dtype)
    dy=[torch.randn(2,7,l.base.out_features).bfloat16() for l in layers]
    def run(mode):
        rt.configure_observers(count=True)
        x=x0.clone().requires_grad_()
        for l in layers:
            l.zero_grad(set_to_none=True); l.base._speed_config=(mode,"torch")
        with rt.replay_scope(1):
            ys=[]
            for inds in ((0,1,2,3),(4,5)):
                with rt.rotation_scope(),torch.autocast("cpu",dtype=torch.bfloat16):
                    ys.extend(layers[i](x) for i in inds)
            torch.autograd.backward(ys,dy)
        stats=rt.observer_snapshot()
        return [y.detach() for y in ys]+[x.grad]+[p.grad.clone() for l in layers for p in l.adapters.parameters()],stats
    try:
        a,sa=run("reuse"); b,sb=run("reuse_rotation")
        assert all(torch.equal(x,y) for x,y in zip(a,b))
        assert sa["forward_rotations"]==6
        assert sb["forward_rotations"]==(2 if dtype==torch.bfloat16 else 6)
        assert sb.get("rotation_hits",0)==(4 if dtype==torch.bfloat16 else 0)
        assert sa["decode_calls"]==sb["decode_calls"]==6
    finally: rt.configure_observers()

def test_rotation_scope_mutation_exception_and_inference():
    x=torch.randn(2,128).bfloat16()
    rt.configure_observers(count=True)
    try:
        with pytest.raises(RuntimeError):
            with rt.rotation_scope():
                a=rt.forward_rotate(x,True)
                assert rt.forward_rotate(x,True) is a
                x.add_(1)
                assert rt.forward_rotate(x,True) is not a
                raise RuntimeError("fault")
        assert rt._rotation.get() is None
        with torch.inference_mode(),rt.rotation_scope():
            y=torch.randn(2,128).bfloat16()
            a=rt.forward_rotate(y,True)
            assert rt.forward_rotate(y,True) is not a
        assert rt.observer_snapshot()["rotation_hits"]==1
    finally: rt.configure_observers()


def test_rotation_report_distinguishes_timing_and_profile():
    from phase14_rotation import summarize
    row={"forward_requests":8,"forward_rotations":4,"rotation_hits":4,"decode_calls":8}
    trace={"steps":[{"operations":dict(row)} for _ in range(12)]}
    assert summarize(trace,"reuse_rotation",False)["rotation_hits"]==4
    with pytest.raises(ValueError): summarize(trace,"reuse",False)
    with pytest.raises(ValueError): summarize(trace,"reuse_rotation",True)
    for step in trace["steps"]: step["operations"]["cuda_event_ms"]={"decode":5.}
    assert summarize(trace,"reuse_rotation",True)["median_cuda_event_ms"]["decode"]==5.
    with pytest.raises(ValueError): summarize(trace,"reuse_rotation",False)
