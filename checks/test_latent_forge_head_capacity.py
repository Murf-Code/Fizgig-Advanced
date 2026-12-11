"""CPU-only capacity math checks; no claim of native CUDA parity."""
import pytest
import torch
from fizgig.training.latent_forge.head_capacity import HeadStats, supervised_basis, native_metrics


def test_weighted_oracle_matches_dense_lstsq():
    g=torch.Generator().manual_seed(19)
    stats=HeadStats(5,3)
    xs,es=[],[]
    for n,w in ((9,.5),(21,1.5),(13,.7)):
        x=torch.randn(n,5,generator=g,dtype=torch.float64)
        e=torch.randn(n,3,generator=g,dtype=torch.float64)
        stats.add(x,e,w)
        scale=(w/e.numel())**.5
        xs.append(x*scale); es.append(e*scale)
    x,e=torch.cat(xs),torch.cat(es)
    oracle,report=stats.solve(relative_damping=0.)
    expected=torch.linalg.lstsq(x,e).solution.T
    torch.testing.assert_close(oracle,expected,atol=1e-10,rtol=1e-10)
    assert report['oracle_relative_gain']==pytest.approx(1-float((e-x@expected.T).square().sum()/e.square().sum()))


def test_rank_deficient_and_duplicate_invariant():
    g=torch.Generator().manual_seed(44)
    x=torch.randn(40,2,generator=g,dtype=torch.float64)
    x=torch.cat((x,x[:,:1]),dim=1)
    e=torch.randn(40,2,generator=g,dtype=torch.float64)
    first=HeadStats(3,2); second=HeadStats(3,2)
    first.add(x,e)
    for _ in range(4): second.add(x,e)
    a,ra=first.solve(); b,rb=second.solve()
    assert ra['effective_rank']==rb['effective_rank']==2
    torch.testing.assert_close(a,b)
    assert ra['damping']==pytest.approx(rb['damping'])
    assert ra['oracle_relative_gain']==pytest.approx(rb['oracle_relative_gain'])


def test_supervised_basis_recovers_missing_equal_rank_direction():
    h=torch.eye(8,dtype=torch.float64).repeat(8,1)
    e=h[:,4:6].clone()
    random=torch.eye(8,dtype=torch.float64)[:2]
    trained=supervised_basis(h.T@e,random)
    scores=[]
    for a in (random,trained):
        s=HeadStats(2,2); s.add(h@a.T,e)
        _,r=s.solve(relative_damping=0.)
        scores.append(r['oracle_relative_gain'])
    assert scores[0]==pytest.approx(0.)
    assert scores[1]==pytest.approx(1.)
    assert float(trained.norm())==pytest.approx(float(random.norm()))


def test_functional_bound_and_analytic_line():
    x=torch.eye(4,dtype=torch.float64)
    e=2*x
    s=HeadStats(4,4); s.add(x,e)
    direction,_=s.solve(relative_damping=0.)
    bounded,f=s.bounded(direction,residual_fraction=.125)
    assert f==pytest.approx(.125)
    assert s.coefficients(2*bounded)[1]/s.loss==pytest.approx(.25**2)
    best,grid=s.choose_fraction(direction*.8)
    assert best==pytest.approx(1.25)
    assert max(row['predicted_relative_gain'] for row in grid)==pytest.approx(1.)
    wrong,_=s.choose_fraction(-direction)
    assert wrong==0.


def test_native_metric_uses_paired_response():
    before=torch.zeros(4,2,dtype=torch.bfloat16)
    target=torch.ones_like(before)
    m=native_metrics(before,target*.5,target)
    assert m['relative_gain']==pytest.approx(.75)
    assert m['response_rms']==pytest.approx(.5)
    assert m['changed_elements']==8


def test_provisional_gate_uses_sources_not_draws():
    from fizgig.training.latent_forge.accumulation import provisional_gate
    cases=[dict(source="a",baseline=1.,edited=.99)]*40
    cases += [dict(source=k,baseline=1.,edited=1.001) for k in "bc"]
    report=provisional_gate(cases)
    assert not report["passed"]
    assert report["positive_sources"]==1
    assert report["relative_gain"]==pytest.approx(.008/3)
    assert provisional_gate([dict(source=k,baseline=1.,edited=.999) for k in "abc"])["passed"]
    assert not provisional_gate([dict(source=k,baseline=1.,edited=.99999) for k in "abc"])["passed"]


def test_radius_feedback_is_bounded_and_independent_of_gate():
    from fizgig.training.latent_forge.accumulation import next_radius
    assert next_radius(.25,.001,-.001,False)==pytest.approx(.125)
    assert next_radius(.025,.001,0.,False)==.025
    assert next_radius(.1,.001,.0009,True)==pytest.approx(.125)
    assert next_radius(.25,.001,.001,True)==.25
    assert next_radius(.1,.001,.001,False)==.1


def test_small_independently_scored_corrections_accumulate():
    from fizgig.training.latent_forge.accumulation import provisional_gate
    g=torch.Generator().manual_seed(23)
    truth=torch.randn(2,3,generator=g,dtype=torch.float64)
    b=torch.zeros_like(truth)
    held=torch.randn(16,3,generator=g,dtype=torch.float64)
    previous=float((held@(truth-b).T).square().mean())
    for _ in range(4):
        x=torch.randn(24,3,generator=g,dtype=torch.float64)
        s=HeadStats(3,2)
        s.add(x,x@(truth-b).T)
        direction,_=s.solve()
        direction,_=s.bounded(direction,residual_fraction=.125)
        candidate=b+direction
        cases=[]
        for j in range(6):
            q=torch.randn(12,3,generator=g,dtype=torch.float64)
            target=q@truth.T
            cases.append(dict(source=str(j),**native_metrics(q@b.T,q@candidate.T,target)))
        assert provisional_gate(cases)["passed"]
        b=candidate
        now=float((held@(truth-b).T).square().mean())
        assert now<previous
        previous=now


def test_directional_factors_compose_and_preserve_bias():
    from fizgig.training.latent_forge.directional import directional_factors, compose_incumbent_action
    g=torch.Generator().manual_seed(75)
    w=torch.randn(7,9,generator=g,dtype=torch.float64)
    u=torch.linalg.qr(torch.randn(7,2,generator=g,dtype=w.dtype)).Q
    v=torch.linalg.qr(torch.randn(7,1,generator=g,dtype=w.dtype)).Q
    gamma=torch.tensor([-.05,.13],dtype=w.dtype)
    s=.4
    a,b=directional_factors(u,gamma,lambda q:q.T@w,scale=s)
    expected=w+u@torch.diag(gamma)@u.T@w
    torch.testing.assert_close(w+s*b@a,expected)
    c,d=directional_factors(v,torch.tensor([-.2],dtype=w.dtype),
        compose_incumbent_action(lambda q:q.T@w,a,b,scale=s),scale=s)
    edited=w+s*torch.cat((b,d),1)@torch.cat((a,c),0)
    torch.testing.assert_close(edited,expected-.2*v@v.T@expected)
    x=torch.randn(9,3,generator=g,dtype=w.dtype)
    bias=torch.randn(7,1,generator=g,dtype=w.dtype)
    y=w@x+bias
    torch.testing.assert_close(y+s*b@a@x,y+u@torch.diag(gamma)@u.T@(y-bias))
    with pytest.raises(ValueError,match="orthonormal"):
        directional_factors(2*u,gamma,lambda q:q.T@w)


def test_protected_mapping_dual_weighted_dense_parity_and_rank():
    from fizgig.training.latent_forge.directional import protected_mapping
    g=torch.Generator().manual_seed(3)
    k=torch.randn(9,4,generator=g,dtype=torch.float64)
    p=torch.randn(9,3,generator=g,dtype=k.dtype)
    r=torch.randn(7,4,generator=g,dtype=k.dtype)
    weights=torch.tensor([.5,1.,2.,.2],dtype=k.dtype)
    a,b,info=protected_mapping(k,r,p,preservation=3.,damping=.02,scale=.7,weights=weights)
    lhs=(k*weights)@k.T+3*p@p.T+.02*torch.eye(9,dtype=k.dtype)
    expected=torch.linalg.solve(lhs,((r*weights)@k.T).T).T
    torch.testing.assert_close(.7*b@a,expected,atol=1e-9,rtol=1e-9)
    a2,b2,info2=protected_mapping(k,r,p,preservation=3.,damping=.02,scale=.7,weights=weights,max_rank=2)
    assert a2.shape==(2,9) and b2.shape==(7,2)
    assert info2["discarded_energy_fraction"]==pytest.approx(float((expected-.7*b2@a2).square().sum()/expected.square().sum()))
    with pytest.raises(ValueError,match="anchor budget"):
        protected_mapping(k,r,p,max_anchors=4)


def test_protected_mapping_creates_missing_internal_response():
    from fizgig.training.latent_forge.directional import protected_mapping, directional_factors
    # Toy nonlinear network: key is invisible to W, preservation key already works.
    w=torch.tensor([[0.,1.,0.],[0.,0.,1.]],dtype=torch.float64)
    k=torch.eye(3,dtype=w.dtype)[:,:1]
    p=torch.eye(3,dtype=w.dtype)[:,1:]
    r=torch.tensor([[.8],[-.4]],dtype=w.dtype)
    u=r/r.norm()
    a,b=directional_factors(u,torch.tensor([.5],dtype=w.dtype),lambda q:q.T@w)
    assert torch.count_nonzero(b@a@k)==0
    a,b,_=protected_mapping(k,r,p,preservation=20.,damping=1e-6,max_rank=1)
    edited=w+b@a
    torch.testing.assert_close(torch.tanh(edited@k),torch.tanh(r),atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(edited@p,w@p)


def test_refined_int4_directional_contraction_matches_dense_and_native_hook():
    from fizgig.krea2 import refined_int4_runtime as rt
    from fizgig.krea2.latent_forge_directional import effective_transpose_action
    from fizgig.training.latent_forge.directional import directional_factors
    from fizgig.families.lora import LoRALinear
    g=torch.Generator().manual_seed(85)
    m,n=9,128
    codes=torch.randint(0,256,(m*n//2,),generator=g,dtype=torch.uint8)
    scales=(torch.rand(m,n//64,generator=g)*.03+.01).bfloat16()
    payload=torch.cat((codes,scales.contiguous().view(torch.uint8).flatten()))
    spec=dict(shape=[m,n],codec=rt.NAME,group=64)
    u=torch.linalg.qr(torch.randn(m,2,generator=g,dtype=torch.float64)).Q
    h=rt.matrices(torch.device("cpu"))[0].double()
    w=(rt.decode(payload,spec,0,m).double().reshape(-1,64)@h.T).reshape(m,n)
    a,b=directional_factors(u,torch.tensor([-.05,.10],dtype=u.dtype),
        lambda q:effective_transpose_action(payload,spec,q,chunk_rows=3),scale=1.)
    torch.testing.assert_close(a,u.T@w,atol=1e-12,rtol=1e-12)
    base=torch.nn.Linear(n,m,bias=True,dtype=torch.bfloat16)
    base.bias.requires_grad_(False)
    rt.install(base,payload,spec,backend="torch")
    x=torch.randn(4,6,n,generator=g).bfloat16()
    with torch.no_grad():
        y=base(x)
        # Weight-only hook: subtract bias before projecting.
        hook=y.double()+((y.double()-base.bias.double())@u*torch.tensor([-.05,.1],dtype=u.dtype))@u.T
        layer=LoRALinear(base)
        layer.add("lora",2,2,True,A=a,B=b)
        actual=layer(x).double()
        rms=lambda t:float(t.square().mean().sqrt())
        assert rms(actual-hook)<.1*rms(hook-y.double())+.01
        assert torch.count_nonzero(actual-y.double())>0


def test_profiler_masks_padding_budget_and_hook_cleanup():
    from fizgig.training.latent_forge.representation import capture_writes
    from fizgig.krea2.latent_forge_directional import write_masks,write_sites
    from types import SimpleNamespace
    blocks=[SimpleNamespace(attn=SimpleNamespace(wo=torch.nn.Identity()),
                            mlp=SimpleNamespace(down=torch.nn.Identity())) for _ in range(28)]
    sites=write_sites(SimpleNamespace(blocks=blocks))
    assert len(sites)==56
    regions=write_masks(3,torch.tensor([[True,True,False]]),
                        subject=torch.tensor([[True,False,True]]))
    x=torch.arange(8*4,dtype=torch.float32).reshape(1,8,4)
    x[:,5:]=1e5
    with capture_writes(sites,{k:regions for k in sites},max_trailing_padding=2) as result:
        for module in sites.values(): module(x)
    assert len(result)==56
    for v in result.values():
        torch.testing.assert_close(v["text"]["mean"],x[0,3:5].mean(0))
        torch.testing.assert_close(v["subject"]["mean"],x[0,[0,2]].mean(0))
    assert all(not m._forward_hooks for m in sites.values())
    with pytest.raises(MemoryError):
        with capture_writes(sites,{k:regions for k in sites},max_summary_bytes=1,max_trailing_padding=2):
            next(iter(sites.values()))(x)
    assert all(not m._forward_hooks for m in sites.values())
    with pytest.raises(ValueError,match="not gathered"):
        write_masks(3,torch.tensor([[True,False,True]]))


def test_matched_interaction_cancels_lexical_confound():
    from fizgig.training.latent_forge.representation import paired_interaction,sign_permutation_null
    g=torch.Generator().manual_seed(8)
    target=torch.randn(8,4,generator=g,dtype=torch.float64)
    decoy=torch.randn(8,4,generator=g,dtype=torch.float64)
    lexical=torch.tensor([10.,0.,0.,0.],dtype=target.dtype)
    identity=torch.tensor([0.,0.,1.,0.],dtype=target.dtype)
    result=paired_interaction(target+lexical+identity,target,decoy+lexical,decoy)
    torch.testing.assert_close(result["direction"],identity)
    null=sign_permutation_null(result["pairs"],draws=256,seed=11)
    assert null["tail_probability"]<.05
    assert null==sign_permutation_null(result["pairs"],draws=256,seed=11)
