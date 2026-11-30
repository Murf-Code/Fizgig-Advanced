"""Local opt-in tests of the hash-pinned optimizer, not a substitute for Krea2 training."""
import copy
import io
import os
from types import SimpleNamespace
import pytest
import torch

from fizgig.training.closeout_probe import check_r13_sources,load_r13
from fizgig.training.optimizers import create_optimizer,parse_optimizer_args
from fizgig.training.vesper import COMPACT_ARGS
from fizgig.training.vesper_checkpoint import selector_state,restore_selector,rng_state,restore_rng

# CPU-only closeout selects CPU fixtures; hide CUDA devices in the process
# as well to isolate global RNG capture/restore on a GPU host.
CPU_ONLY = os.environ.get("FIZGIG_R13_CPU_ONLY") == "1"
if CPU_ONLY and os.environ.get("FIZGIG_REQUIRE_CUDA") == "1":
    raise RuntimeError("CPU-only exact source test conflicts with required CUDA")
DEVICES = ["cpu"] if CPU_ONLY else ["cpu","cuda"]


@pytest.fixture(params=DEVICES)
def exact_device(request):
    dev = request.param
    try:
        check_r13_sources()
    except ValueError as exc:
        if os.environ.get("FIZGIG_REQUIRE_R13") == "1":
            pytest.fail(str(exc))
        pytest.skip(str(exc))
    if dev == "cuda" and not torch.cuda.is_available():
        if os.environ.get("FIZGIG_REQUIRE_CUDA") == "1":
            pytest.fail("CUDA required by this run")
        pytest.skip("CUDA unavailable")
    return dev


def equal(a,b):
    if torch.is_tensor(a):
        torch.testing.assert_close(a,b,rtol=0,atol=0,equal_nan=True)
    elif isinstance(a,dict):
        assert a.keys() == b.keys()
        for k in a: equal(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b): equal(x,y)
    else:
        import math
        if isinstance(a,float) and isinstance(b,float) and math.isnan(a):
            assert math.isnan(b)
        else:
            assert a == b


def pairs(dev):
    gen = torch.Generator().manual_seed(734)
    return [(torch.nn.Parameter(torch.randn(4,12,generator=gen).to(dev)*.1),
             torch.nn.Parameter(torch.randn(16,4,generator=gen).to(dev)*.1)) for _ in range(3)]


def make(ps,mode="compact",guard=True):
    args = COMPACT_ARGS.replace("research_r13=compact",f"research_r13={mode}")
    if guard:
        opt,_ = create_optimizer("lora_tsd",ps,.005,args)
        assert type(opt) is load_r13(mode)
    else:
        kw = parse_optimizer_args(args)
        del kw["research_r13"]
        opt = load_r13(mode)(ps,lr=.005,**kw)
    opt.set_adapter_scales([1.,.5,1.5][:len(ps)])
    return opt


def grads(ps, i):
    gen = torch.Generator().manual_seed(812+i)
    for j,(a,b) in enumerate(ps):
        if i == 2 and j == 1:
            a.grad=b.grad=None
        else:
            g = torch.randn(b.shape[0],a.shape[1],generator=gen).to(a.device)
            s = [1.,.5,1.5][j]
            a.grad = s*(b.detach().T@g)
            b.grad = s*(g@a.detach().T)


def snapshot(opt):
    return copy.deepcopy(([(p.detach().clone(),None if p.grad is None else p.grad.clone())
                           for g in opt.param_groups for p in g["params"]],
                          opt.state_dict(),getattr(opt,"_step_count",None),
                          getattr(opt,"last_tangent_clip_ratio",None),
                          getattr(opt,"last_tangent_norm",None),list(opt._adapter_scales)))


@pytest.mark.parametrize("mode",["compact","reference"])
def test_exact_guard_preserves_valid_updates_and_rejects_bad_late_pairs(exact_device,mode):
    p,q = pairs(exact_device),pairs(exact_device)
    guarded,plain = make(p,mode),make(q,mode,False)
    clipped = False
    for i in range(5):
        grads(p,i); grads(q,i)
        if i in (3,4):
            for a,b in p+q:
                if a.grad is not None:
                    a.grad.mul_(10000)
                    b.grad.mul_(10000)
        guarded.step(); plain.step()
        equal(snapshot(guarded),snapshot(plain))
        clipped |= 0 < float(guarded.last_tangent_clip_ratio) < 1
    assert clipped, "Exact source test must exercise active tangent clipping"
    for failure in ("incomplete","nan","inf","scale","clip"):
        grads(p,6)
        a,b=p[-1]
        if failure=="incomplete": b.grad=None
        elif failure=="nan": b.grad[0,0]=float("nan")
        elif failure=="inf": b.grad[0,0]=float("inf")
        elif failure=="scale": guarded._adapter_scales[-1]=float("nan")
        elif failure=="clip":
            old_clip=guarded.param_groups[-1].get("tangent_clip")
            guarded.param_groups[-1]["tangent_clip"]=float("nan")
        before=snapshot(guarded)
        with pytest.raises((ValueError,FloatingPointError)):
            guarded.step()
        equal(snapshot(guarded),before)
        guarded.set_adapter_scales([1.,.5,1.5])
        if failure=="clip":
            if old_clip is None: del guarded.param_groups[-1]["tangent_clip"]
            else: guarded.param_groups[-1]["tangent_clip"]=old_clip



@pytest.mark.parametrize("mode",["compact","reference"])
@pytest.mark.parametrize("failure",["lr","max_delta_norm"])
def test_exact_guard_rejects_invalid_late_pair_configuration(exact_device,mode,failure):
    ps = pairs(exact_device)
    opt = make(ps,mode)
    grads(ps,0)
    opt.step()
    grads(ps,1)
    opt.param_groups[-1][failure] = float("nan")
    before = snapshot(opt)
    with pytest.raises((ValueError,FloatingPointError)):
        opt.step()
    equal(snapshot(opt),before)


def fixture(dev,fast=False):
    from fizgig.krea2.driver import Krea2Driver
    from fizgig.families.lora import TRAINABLE
    d=Krea2Driver()
    d.set_options({"training_method":"selective_global_replay"})
    ps=pairs(dev)
    wrapped={}
    for i,(a,b) in enumerate(ps):
        down=torch.nn.Linear(12,4,bias=False,device=dev)
        up=torch.nn.Linear(4,16,bias=False,device=dev)
        down.weight=a; up.weight=b
        wrapped[f"blocks.{i}.attn.wq"]=SimpleNamespace(
            adapters={TRAINABLE:torch.nn.Sequential(down,up)},
            scales={TRAINABLE:[1.,.5,1.5][i]})
    d.configure_selective_global_replay(SimpleNamespace(blocks=[None]*len(ps)),
        SimpleNamespace(wrapped=wrapped),effective_score=True)
    d._vesper_fast=fast
    d._vesper_shadow=False
    return d,ps,make(ps)


def apply(d,ps,opt,i):
    active=d.selective_active_blocks()
    old=[(a.detach().clone(),b.detach().clone(),
          copy.deepcopy(opt.state.get(a,{})),copy.deepcopy(opt.state.get(b,{}))) for a,b in ps]
    grads(ps,i+50)
    for j,(a,b) in enumerate(ps):
        if j not in active:
            a.grad=b.grad=None
        elif d.selective_probe_due:
            anchor=d._selective_anchor[j].to(a.device)
            a0=anchor[:a.numel()].view_as(a)
            b0=anchor[a.numel():].view_as(b)
            # Deliberate sign reversal on one block to exercise true suspension.
            G=b.detach()@a.detach()-b0@a0
            G=G if j==0 else -G
            scale=[1.,.5,1.5][j]
            a.grad=scale*(b.detach().T@G)
            b.grad=scale*(G@a.detach().T)
    snap=d.selective_snapshot_before_step()
    opt.step()
    for j,(a,b) in enumerate(ps):
        if j not in active:
            equal((a,b,opt.state.get(a,{}),opt.state.get(b,{})),old[j])
    d.finish_selective_optimizer_step(snap)
    return active


def test_exact_driver_selection_checkpoint_and_reactivation(exact_device):
    ref,p,opt=fixture(exact_device)
    fast,q,other=fixture(exact_device,True)
    masks=[]
    for i in range(25):
        ra=apply(ref,p,opt,i)
        fa=apply(fast,q,other,i)
        assert ra==fa
        masks.append(ra)
        equal(snapshot(opt),snapshot(other))
        if i==10:
            # Actual torch.save/load, not an in-memory copy of the moments.
            buf=io.BytesIO()
            torch.save({"weights":[(a.detach(),b.detach()) for a,b in q],
                        "optimizer":other.state_dict(),"selector":selector_state(fast),
                        "counter":getattr(other,"_step_count",None)},buf)
            buf.seek(0)
            saved=torch.load(buf,map_location="cpu",weights_only=True)
            fast,q,other=fixture(exact_device,True)
            with torch.no_grad():
                for (a,b),(x,y) in zip(q,saved["weights"]):
                    a.copy_(x); b.copy_(y)
            other.load_state_dict(saved["optimizer"])
            if saved["counter"] is not None: other._step_count=saved["counter"]
            restore_selector(fast,saved["selector"])
    assert any(len(m)<len(p) for m in masks)
    assert any(len(b)>len(a) for a,b in zip(masks,masks[1:]))


def test_private_rng_roundtrip():
    import random
    import numpy as np
    a,b=torch.Generator().manual_seed(14),torch.Generator().manual_seed(15)
    saved=rng_state(a,b)
    def draw():
        return (torch.rand(4,generator=a),torch.rand(4,generator=b),
                torch.rand(4),random.random(),float(np.random.rand()))
    expected=draw()
    restore_rng(saved,a,b)
    equal(draw(),expected)


def test_epoch_payload_weights_only_rng_and_history_roundtrip():
    from fizgig.training.vesper_checkpoint import pack,restore
    noise,loader=torch.Generator().manual_seed(41),torch.Generator().manual_seed(42)
    driver=SimpleNamespace(selective_global_replay=False)
    optimizer=SimpleNamespace(_adapter_scales=[.5,1.],_step_count=2)
    datasets=[SimpleNamespace(seed=123),SimpleNamespace(seed=456)]
    contract={"steps_per_epoch":2,"epochs":3}
    rows=[{"update":i,"active_blocks":[0,1],"input_hash":str(i)} for i in (1,2)]
    state=pack(driver,optimizer,noise,loader,datasets,case="test",profile="short",
               epoch=1,step=2,contract=contract,rows=rows,validation=[],initial="initial",previous={0,1})
    buf=io.BytesIO()
    torch.save(state,buf); buf.seek(0)
    state=torch.load(buf,map_location="cpu",weights_only=True)
    expected=(torch.rand(8,generator=noise),torch.rand(8,generator=loader))
    optimizer._step_count=0
    datasets[0].seed=0
    restore(state,driver,optimizer,noise,loader,datasets,epoch=1,step=2,contract=contract)
    equal(expected,(torch.rand(8,generator=noise),torch.rand(8,generator=loader)))
    assert optimizer._step_count==2 and datasets[0].seed==123
    with pytest.raises(ValueError,match="dataset"):
        restore(state,driver,optimizer,noise,loader,datasets,epoch=1,step=2,contract={"steps_per_epoch":2,"epochs":4})


def test_exact_compact_rejects_poisoned_optimizer_state_before_update(exact_device):
    """Exercise the trainer's new finite boundary using the actual pinned optimizer."""
    from fizgig.training.vesper import require_finite_optimizer
    from fizgig.training.numerical_safety import tensor_leaves
    ps=pairs(exact_device)
    opt=make(ps)
    grads(ps,0)
    opt.step()
    require_finite_optimizer(opt,"after valid step")
    grads(ps,1)
    tensors=[t for _,t in tensor_leaves(list(opt.state.values()))
             if t.is_floating_point() and t.numel()>0]
    assert tensors, "The exact compact optimizer must expose initialized moments"
    with torch.no_grad():
        t=tensors[0]
        old=t.clone()
        t.fill_(float("nan"))
    before=snapshot(opt)
    with pytest.raises(RuntimeError,match="nonfinite"):
        require_finite_optimizer(opt,"before poisoned step")
    equal(snapshot(opt),before)
    with torch.no_grad():
        t.copy_(old)
    require_finite_optimizer(opt,"restored moments")
    opt.step()
    require_finite_optimizer(opt,"after restored update")
