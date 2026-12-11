"""Controlled CPU integration for mathematical internal edits.

These are planted representation associations in actual miniature Krea 2
transformers, not a claim of new visual identity acquisition. No optimizer,
autograd or real-dataset holdout is used. Float32 isolates the edit algebra;
the separate packed BF16 fixture and future CUDA test qualify low precision.
"""
import copy
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from fizgig.families.lora import LoRALinear, FamilyLoRA
from fizgig.families.registry import get
from fizgig.krea2.latent_forge_directional import profile_case
from fizgig.training.latent_forge.directional import protected_mapping, directional_factors
from fizgig.training.latent_forge.family_backend import FamilyBackend
from fizgig.training.latent_forge.groups import FactorGroup
from fizgig.training.latent_forge.hybrid import ResponseFit
from fizgig.training.latent_forge.session import ForgeSession
from fizgig.training.latent_forge.solvers import directional_response
from test_krea2_global_replay import _tiny_dit


def rng(seed):
    return torch.Generator().manual_seed(seed)


def rms(x):
    return float(x.double().square().mean().sqrt())


@contextmanager
def hook(module, fn):
    handle=module.register_forward_hook(fn)
    try:
        yield
    finally:
        handle.remove()


@pytest.fixture
def fp32_cpu(monkeypatch):
    import fizgig.krea2.driver as driver_module
    monkeypatch.setattr(driver_module,"DTYPE",torch.float32)
    n=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(n)


def model_at(path,rank=2,seed=705):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model=_tiny_dit(layers=3,patch=2).requires_grad_(False)
        pristine=copy.deepcopy(model)
        parent_path,_,leaf=path.rpartition(".")
        parent=model.get_submodule(parent_path)
        layer=LoRALinear(getattr(parent,leaf))
        layer.add("lora",rank,float(rank),True)
        setattr(parent,leaf,layer)
        model.eval()
    backend=FamilyBackend(SimpleNamespace(dit=model,driver=get("krea2").load_driver(),
                                           wrapped={path:layer}),device="cpu")
    return backend,layer,pristine


def challenge(backend,concept,seed,t=.4):
    cond={"hidden_states":torch.randn(1,2,1,16,generator=rng(1000+concept)),
          "attention_mask":torch.tensor([[True,False]])}
    clean=torch.randn(1,2,4,4,generator=rng(seed))
    return backend.make_case(clean,cond,source_id=f"{concept}-{seed}",seed=seed+5000,min_t=t,max_t=t)


def read_key(backend,layer,case):
    captured=[]
    def observe(_m,args,out):
        # text-only projection with one gathered valid token
        captured.append((args[0].detach().clone(),out.detach().clone()))
    with hook(layer,observe):
        backend.predict(case)
    assert len(captured)==1
    x,y=captured[0]
    assert x.shape[:2]==y.shape[:2] and x.shape[0]==1 and x.shape[1]>=1
    return x[0,0].double(),y[0,0].double()


def teacher(backend,layer,case,value):
    def write(_m,_args,out):
        changed=out.clone()
        changed[:,0]+=value.to(out)
        return changed
    with hook(layer,write):
        return backend.predict(case)


def packed(group,a,b):
    return torch.cat((a.reshape(-1),b.reshape(-1))).to(group.dtype)


@pytest.fixture
def association(fp32_cpu):
    # The text-only write is upstream of every main attention/gating block.
    path="txtmlp.3"
    backend,layer,pristine=model_at(path)
    group=FactorGroup.both(backend,[path])
    anchors=[challenge(backend,i,12+i) for i in range(3)]
    keys=torch.stack([read_key(backend,layer,c)[0] for c in anchors],dim=1)
    assert torch.linalg.matrix_rank(keys)==3
    values=[torch.randn(16,generator=rng(44+i),dtype=torch.float64)*.5 for i in range(2)]
    # New response targets are specified as local writes, not teacher weights.
    a,b,_=protected_mapping(keys[:,1:2],values[0][:,None],keys[:,[0,2]],
                             preservation=10.,damping=1e-9,max_rank=1)
    a2,b2,_=protected_mapping(keys[:,2:3],values[1][:,None],keys[:,[0,1]],
                               preservation=10.,damping=1e-9,max_rank=1)
    zeros_a=torch.zeros_like(a)
    zeros_b=torch.zeros_like(b)
    first=packed(group,torch.cat((a,zeros_a),0),torch.cat((b,zeros_b),1))
    combined=packed(group,torch.cat((a,a2),0),torch.cat((b,b2),1))
    return SimpleNamespace(backend=backend,layer=layer,pristine=pristine,path=path,
                           group=group,anchors=anchors,keys=keys,values=values,
                           first=first,combined=combined)


def test_miniature_transformer_new_association(association):
    f=association
    before=f.group.pack(f.backend)
    for seed,t in [(101,.15),(102,.5),(103,.85)]:
        on=challenge(f.backend,1,seed,t)
        off=challenge(f.backend,0,seed,t)
        # Identical image, noise, timestep across on/off, unseen by mapping.
        assert torch.equal(on.state["xt"],off.state["xt"])
        assert torch.equal(on.state["t"],off.state["t"])
        base=f.backend.predict(on)
        desired=teacher(f.backend,f.layer,on,f.values[0])
        prediction=f.group.predictor(f.backend)(f.first,on)
        change=rms(desired-base)
        assert change>1e-5
        assert rms(prediction-desired)<max(2e-6,.01*change)
        off_base=f.backend.predict(off)
        assert rms(f.group.predictor(f.backend)(f.first,off)-off_base)<2e-6
    assert torch.equal(f.group.pack(f.backend),before)
    assert all(p.grad is None for p in f.backend.model.parameters())


@pytest.fixture
def internal(fp32_cpu):
    path="blocks.1.mlp.down"
    backend,layer,_=model_at(path,rank=1,seed=701)
    group=FactorGroup.both(backend,[path])
    u=torch.randn(16,1,generator=rng(71),dtype=torch.float64)
    u/=u.norm()
    a,b=directional_factors(u,torch.tensor([.2],dtype=torch.float64),
                            lambda q:q.T@layer.base.weight.double())
    candidate=packed(group,a,b)
    return backend,layer,group,path,u,candidate


def test_internal_projection_propagates_and_matches_hook_and_prefix(internal):
    backend,layer,group,path,u,candidate=internal
    case=challenge(backend,1,201)
    base=backend.predict(case)
    def projection(_m,_args,out):
        return out+(.2*((out.double()-layer.base.bias.double())@u)@u.T).to(out)
    with hook(layer,projection):
        desired=backend.predict(case)
    got=group.predictor(backend)(candidate,case)
    change=rms(desired-base)
    assert change>1e-6
    assert rms(got-desired)<max(2e-6,.01*change)
    # Actual downstream attention, residual modulation, output head included.
    with group.prefix_predictor(backend) as predict:
        baseline=group.pack(backend)
        torch.testing.assert_close(predict(baseline,case),base,atol=2e-6,rtol=2e-6)
        torch.testing.assert_close(predict(candidate,case),got,atol=2e-6,rtol=2e-6)
    assert all(p.grad is None for p in backend.model.parameters())


def test_causal_localization_planted_write_and_random_control(internal):
    backend,layer,group,path,u,candidate=internal
    case=challenge(backend,1,202)
    base,reference=profile_case(backend,case)
    captured=[]
    def plant(_m,_args,out):
        change=(.2*((out.double()-layer.base.bias.double())@u)@u.T).to(out)
        captured.append(change.detach().clone())
        return out+change
    with hook(layer,plant):
        donor,edited=profile_case(backend,case)
    assert len(reference)==len(edited)==6
    # Identify first diverging write from observed summaries, not teacher name.
    changed=[name for name in reference
             if rms(edited[name]["image"]["mean"]-reference[name]["image"]["mean"])>1e-7
             or rms(edited[name]["text"]["mean"]-reference[name]["text"]["mean"])>1e-7]
    assert changed and changed[0]==path
    # Causal intervention, not just observation: transfer the discovered write
    # for this matched input. Random output-space direction with same write RMS.
    with hook(backend.model.get_submodule(changed[0]),lambda _m,_a,y:y+captured[0]):
        patched=backend.predict(case)
    torch.testing.assert_close(patched,donor,rtol=0,atol=0)
    v=torch.randn(u.shape,generator=rng(72),dtype=u.dtype)
    v-=u@(u.T@v)
    v/=v.norm()
    random=(captured[0].double()@u)@v.T
    random=(random*(rms(captured[0])/max(rms(random),1e-20))).to(captured[0])
    with hook(layer,lambda _m,_a,y:y+random):
        control=backend.predict(case)
    assert rms(donor-base)>1e-6
    assert rms(control-donor)>rms(patched-donor)+1e-6
    assert rms(group.predictor(backend)(candidate,case)-donor)<max(2e-6,.01*rms(donor-base))
    assert all(not m._forward_hooks for m in backend.model.modules())


def test_hybrid_native_response_fit_preserves_off_condition(association):
    f=association
    # Fix mapped A once; scale two structured B directions in a tiny response
    # space. Teacher is an independently specified output write.
    edits=f.group.unpack(f.combined)
    a=edits[(f.path,"A")]
    b=edits[f.path]
    zero=torch.zeros_like(b)
    directions=[torch.zeros_like(b),torch.zeros_like(b)]
    for i,d in enumerate(directions):
        d[:,i]=b[:,i]
    def predict(bfactor,case):
        return f.backend.predict_many(case,{(f.path,"A"):a,f.path:bfactor})
    fit=ResponseFit(2)
    for seed in (301,302,303):
        on=challenge(f.backend,1,seed)
        off=challenge(f.backend,0,seed)
        p,j=directional_response(lambda q:predict(q,on),zero,directions,step=.15)
        q,k=directional_response(lambda v:predict(v,off),zero,directions,step=.15)
        desired=teacher(f.backend,f.layer,on,.3*f.values[0]).double()
        off_desired=f.backend.predict(off).double()
        fit.add_pair(j,k,desired-p,(desired-off_desired)-(p-q),off_weight=4.)
        other=challenge(f.backend,2,seed)
        _,other_j=directional_response(lambda v:predict(v,other),zero,directions,step=.15)
        fit.add(other_j,torch.zeros_like(p),weight=4.)
    c,report=fit.solve(damping=1e-8,radius=2.)
    edited=sum((float(c[i])*d for i,d in enumerate(directions)),zero.clone())
    assert report["predicted_loss"]<.15*report["baseline_loss"]
    for seed in (401,402):
        on=challenge(f.backend,1,seed,.65)
        desired=teacher(f.backend,f.layer,on,.3*f.values[0])
        base=f.backend.predict(on)
        assert rms(predict(edited,on)-desired)<.35*rms(base-desired)
        for i in (0,2):
            other=challenge(f.backend,i,seed,.65)
            assert rms(predict(edited,other)-f.backend.predict(other))<max(2e-6,.05*rms(base-desired))
    # Bound active weighted response, not just coefficient norm.
    _,bounded=fit.solve(damping=1e-8,radius=report["response_norm"]/3)
    assert bounded["trust_multiplier"]>0
    assert bounded["response_norm"]<=report["response_norm"]/3*(1+1e-10)


def test_sequential_concept_preservation_fixed_rank(association):
    f=association
    assert f.group.unpack(f.combined)[(f.path,"A")].shape[0]==2
    for seed in (501,502):
        old=challenge(f.backend,1,seed,.2)
        new=challenge(f.backend,2,seed,.8)
        off=challenge(f.backend,0,seed,.5)
        p=f.group.predictor(f.backend)
        desired=teacher(f.backend,f.layer,new,f.values[1])
        change=rms(desired-f.backend.predict(new))
        assert change>1e-6
        assert rms(p(f.combined,new)-desired)<max(2e-6,.01*change)
        assert rms(p(f.combined,old)-p(f.first,old))<2e-6
        assert rms(p(f.combined,off)-f.backend.predict(off))<2e-6
    assert torch.count_nonzero(f.backend.read_factor(f.path))==0


def test_internal_adapter_export_ordinary_frozen_reload(association,tmp_path):
    f=association
    session=ForgeSession(f.backend,f.group,identity="planted-associations")
    session.factor=f.combined.clone()  # export fixture, not a gate acceptance
    path=tmp_path/"internal.safetensors"
    session.export(path)
    driver=get("krea2").load_driver()
    fresh=FamilyLoRA(f.pristine,driver,device="cpu")
    assert fresh.add_file(str(path),"research")==1
    f.pristine.eval()
    loaded=fresh.wrapped[f.path]
    a,b=loaded.adapters["research"]
    expected=f.group.unpack(f.combined)
    torch.testing.assert_close(a.weight,expected[(f.path,"A")].bfloat16(),rtol=0,atol=0)
    torch.testing.assert_close(b.weight,expected[f.path].bfloat16(),rtol=0,atol=0)
    assert loaded.scales["research"]==1.
    panel=[]
    for concept in (0,1,2):
        case=challenge(f.backend,concept,601+concept,.6)
        with torch.no_grad():
            reloaded=driver.latent_forge_predict(f.pristine,case.state,case.conditioning)
        got=f.group.predictor(f.backend)(f.combined,case)
        base=f.backend.predict(case)
        # Frozen loader stores BF16, so compare functional drift, not bitwise FP32.
        panel.append((rms(reloaded-got),rms(got-base)))
    # BF16 factor rounding can produce small cancellation error on protected
    # rows. Normalize their drift to the actual learned response, not zero.
    signal=max(change for _,change in panel)
    assert signal>1e-5
    assert all(error<max(2e-5,.12*max(signal,change)) for error,change in panel)
    assert torch.count_nonzero(f.backend.read_factor(f.path))==0


def test_hybrid_contrast_only_cheat_rejected_and_dense_parity():
    # Direction 0 improves contrast by damaging off; direction 1 adds on value.
    j=torch.tensor([[0.,1.],[0.,1.]],dtype=torch.float64)
    k=torch.tensor([[-1.,0.],[-1.,0.]],dtype=torch.float64)
    r=torch.ones(2,dtype=torch.float64)
    fit=ResponseFit(2)
    fit.add_pair(j,k,r,r,off_weight=10.)
    c,_=fit.solve(damping=1e-8,radius=10.)
    dense=torch.cat((j,j-k,k*10**.5))/2**.5
    target=torch.cat((r,r,torch.zeros_like(r)))/2**.5
    expected=torch.linalg.solve(dense.T@dense+1e-8*torch.eye(2,dtype=dense.dtype),dense.T@target)
    torch.testing.assert_close(c,expected,rtol=1e-9,atol=1e-9)
    assert abs(float(c[0]))<1e-5 and float(c[1])>.99
    with pytest.raises(MemoryError):
        ResponseFit(2,max_elements=3).add(j,r)


def test_packed_bf16_internal_write_through_transformer():
    from fizgig.krea2 import refined_int4_runtime as rt
    from fizgig.krea2.latent_forge_directional import effective_transpose_action
    nthreads=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        path="blocks.1.mlp.down"
        backend,layer,_=model_at(path,rank=1,seed=808)
        base=layer.base
        m,n=base.out_features,base.in_features
        assert n%64==0
        codes=torch.randint(0,256,(m*n//2,),generator=rng(811),dtype=torch.uint8)
        scales=(.01+.02*torch.rand(m,n//64,generator=rng(812))).bfloat16()
        payload=torch.cat((codes,scales.contiguous().view(torch.uint8).flatten()))
        spec=dict(shape=[m,n],codec=rt.NAME,group=64)
        rt.install(base,payload,spec,backend="torch")
        u=torch.randn(m,1,generator=rng(813),dtype=torch.float64)
        u/=u.norm()
        a,b=directional_factors(u,torch.tensor([.5],dtype=torch.float64),
                      lambda q:effective_transpose_action(payload,spec,q,chunk_rows=4))
        group=FactorGroup.both(backend,[path])
        candidate=packed(group,a,b)
        case=challenge(backend,1,814)
        initial=backend.predict(case)
        def projection(_m,_args,out):
            return out+(.5*((out.double()-base.bias.to(out).double())@u)@u.T).to(out)
        with hook(layer,projection):
            desired=backend.predict(case)
        got=group.predictor(backend)(candidate,case)
        change=rms(desired-initial)
        assert change>1e-4
        # Compare functional BF16 error to the actual planted response, not
        # the original output magnitude. Numerical equivalence is approximate.
        assert rms(got-desired)<.5*change
        assert torch.equal(backend.predict(case),initial)
        assert torch.equal(base.weight,payload)
        assert all(p.grad is None for p in backend.model.parameters())
    finally:
        torch.set_num_threads(nthreads)


def test_source_disjoint_localization_rejects_spurious_and_lexical_sites():
    from fizgig.training.latent_forge.representation import shortlist_interactions,paired_interaction
    # Large lexical shifts cancel in matched target/decoy contrast.
    lexical=torch.tensor([[100.,0.,0.]]).repeat(6,1)
    identity=torch.tensor([[0.,1.,0.]]).repeat(6,1)
    zeros=torch.zeros_like(identity)
    stable=paired_interaction(lexical+identity,zeros,lexical,zeros)["pairs"]
    d={"site-stable":stable,"site-spurious":10*stable,"site-lexical":zeros,
       "site-second":.5*stable,"site-third":.25*stable}
    v={"site-stable":.8*stable,"site-spurious":-stable,"site-lexical":zeros,
       "site-second":.4*stable,"site-third":.2*stable}
    scales={name:1. for name in d}
    ids=[f"discovery-{i}" for i in range(6)]
    held=[f"development-{i}" for i in range(6)]
    chosen,rows=shortlist_interactions(d,v,ids,held,scales)
    assert [row["site"] for row in chosen]==["site-stable","site-second"]
    assert not next(row for row in rows if row["site"]=="site-spurious")["passed"]
    assert not next(row for row in rows if row["site"]=="site-lexical")["passed"]
    with pytest.raises(ValueError,match="distinct source"):
        shortlist_interactions(d,v,ids,ids,scales)
