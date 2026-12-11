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
