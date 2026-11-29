import torch
import pytest
from fizgig.training.backward_suite import dequant,RecomputeRMS,SwiProduct,GradientStash,lora_forward,passes
import torch.nn.functional as F

@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16,torch.float16])
def test_ops(dtype):
    torch.manual_seed(42)
    w=torch.randint(-127,128,(63,33),dtype=torch.int8); orig=w.clone(); s=torch.rand(63)
    assert torch.equal(dequant(w,s,dtype),w.to(dtype)*s.reshape(-1,1).to(dtype))
    assert torch.equal(w,orig)
    x=torch.randn(4,32,dtype=dtype).requires_grad_(); scale=torch.rand(32); g=torch.randn_like(x)
    a=F.rms_norm(x.float(),(32,),eps=1e-5,weight=scale.float()+1.).to(dtype); b=RecomputeRMS.apply(x,scale,1e-5)
    assert torch.equal(a,b); assert torch.equal(torch.autograd.grad(a,x,g)[0],torch.autograd.grad(b,x,g)[0])
    u=torch.randn_like(x).requires_grad_(); a=F.silu(x)*u; b=SwiProduct.apply(x,u)
    assert torch.equal(a,b); assert all(torch.equal(c,d) for c,d in zip(torch.autograd.grad(a,(x,u),g),torch.autograd.grad(b,(x,u),g)))
    class C:
        def save_for_backward(self,*args): self.saved=args
    wd=torch.randn(8,32);wu=torch.randn(32,8);c=C();a=F.linear(F.linear(x,wd.to(dtype)),wu.to(dtype))*.37
    assert torch.equal(a,lora_forward(c,x,wd,wu,.37))

def test_stash():
    p=torch.nn.Parameter(torch.randn(3,3));x=torch.randn(2,3);f=lambda:(x@p).square().sum()
    f().backward();ref=p.grad.clone();p.grad=None
    with GradientStash([p],True) as s: f().backward()
    assert s.evidence()['bytes']==36 and p.grad is None and torch.equal(s.read(p),ref)
    assert not s.handles and not s.saved
    with pytest.raises(RuntimeError):
        with GradientStash([p],True,cap=1): pass


def test_checkpoint_recompute():
    from torch.utils.checkpoint import checkpoint
    x=torch.randn(2,32,dtype=torch.bfloat16,requires_grad=True); u=torch.randn_like(x).requires_grad_(); scale=torch.rand(32)
    def f(x,u,optimized):
        r=RecomputeRMS.apply(x,scale,1e-5) if optimized else F.rms_norm(x.float(),(32,),eps=1e-5,weight=scale+1).to(x.dtype)
        return SwiProduct.apply(r,u) if optimized else F.silu(r)*u
    a=checkpoint(lambda x,u:f(x,u,False),x,u,use_reentrant=False); b=checkpoint(lambda x,u:f(x,u,True),x,u,use_reentrant=False)
    assert torch.equal(a,b)
    assert all(torch.equal(c,d) for c,d in zip(torch.autograd.grad(a.sum(),(x,u)),torch.autograd.grad(b.sum(),(x,u))))


def test_gate():
    import copy
    row=dict(state='z',output_matches_reference=True,input_sha256='i',factor_sha256='f',output_sha256='o',metrics={'m':{'reference':1.,'error':.01}})
    base=dict(status='finished',fixed_trials=[row]*4,memory_phase_peaks_bytes={p:[100*2**20,0] for p in ('forward','backward')})
    candidate=copy.deepcopy(base); candidate['memory_phase_peaks_bytes']['backward'][0]-=9*2**20
    assert passes(candidate,[base,base])[0]
    candidate['fixed_trials'][0]['metrics']['m']['error']=.03
    assert not passes(candidate,[base,base])[0]
    assert not passes(base,[base,base])[0]


def test_swap15_gate(tmp_path):
    import copy, json
    from fizgig.training.backward_suite import choose, FOLLOWUP_FEATURES
    row=dict(state='z',output_matches_reference=True,input_sha256='i',factor_sha256='f',output_sha256='o',metrics={'m':{'reference':1.,'error':.01}})
    control=dict(status='finished',fixed_trials=[row]*4)
    prior=dict(copy.deepcopy(control),memory_config=[dict(swap=16,suite_features=list(FOLLOWUP_FEATURES))],
               performance=dict(vram_source='nvml_device_used',vram_total_gb=11.99,vram_peak_gb=11.05),
               memory_phases=[dict(pressure_after=dict(num_alloc_retries=0,num_ooms=0))])
    runs=[dict(control,case='suite-control'),dict(control,case='suite-repeat'),dict(prior,case='suite-followup16')]
    def save(): (tmp_path/'matrix-geometry-report.json').write_text(json.dumps(dict(runs=runs)))
    save()
    assert choose('suite-followup16',tmp_path/'suite-followup16')==FOLLOWUP_FEATURES
    assert choose('suite-swap15',tmp_path/'suite-swap15')==FOLLOWUP_FEATURES
    prior['performance']['vram_peak_gb']=11.5; save()
    with pytest.raises(RuntimeError,match='headroom'): choose('suite-swap15',tmp_path/'suite-swap15')
    prior['performance']['vram_peak_gb']=11.05
    prior['memory_phases'][0]['pressure_after']['num_alloc_retries']=1; save()
    with pytest.raises(RuntimeError,match='pressure'): choose('suite-swap15',tmp_path/'suite-swap15')


def test_round9_gate(tmp_path):
    import json
    from fizgig.training.backward_suite import choose_updates, PERFORMANCE_FEATURES
    root=tmp_path/'matrix-geometry-report.json'
    def complete(name):
        return dict(case=name,status='finished',feasibility=dict(updates=20),pair_steps=[{}]*20,pair_complete=[{}])
    a,b,c=[complete(n) for n in ('r9-control18','r9-repeat18','r9-perf-bf16-18')]
    c['performance']=dict(vram_source='nvml_device_used',vram_total_gb=11.99,vram_peak_gb=10.8)
    root.write_text(json.dumps(dict(runs=[a,b,c])))
    assert choose_updates('r9-control18',tmp_path/'control',18)==()
    assert choose_updates('r9-perf-fp32-18',tmp_path/'perf',18)==PERFORMANCE_FEATURES
    assert choose_updates('r9-perf-bf16-16',tmp_path/'perf16',16)==PERFORMANCE_FEATURES
    c['performance']['vram_peak_gb']=11.5
    root.write_text(json.dumps(dict(runs=[a,b,c])))
    with pytest.raises(RuntimeError,match='headroom'): choose_updates('r9-perf-bf16-16',tmp_path/'perf16',16)


def test_early_clear_matches_late_clear_and_preserves_pending():
    from fizgig.training.backward_suite import forward_gradient_inventory
    import copy
    torch.manual_seed(42)
    a=torch.nn.Linear(8,4);b=copy.deepcopy(a)
    oa=torch.optim.SGD(a.parameters(),lr=.01,momentum=.95)
    ob=torch.optim.SGD(b.parameters(),lr=.01,momentum=.95)
    for step in range(4):
        x=torch.randn(3,8)
        old=forward_gradient_inventory(oa,list(a.parameters()),0,False)
        new=forward_gradient_inventory(ob,list(b.parameters()),0,True)
        assert old['before']==new['before'] and new['after']==0
        la=a(x).square().mean();lb=b(x).square().mean()
        oa.zero_grad(set_to_none=True)
        la.backward();lb.backward()
        assert all(torch.equal(p.grad,q.grad) for p,q in zip(a.parameters(),b.parameters()))
        torch.nn.utils.clip_grad_norm_(a.parameters(),1.)
        torch.nn.utils.clip_grad_norm_(b.parameters(),1.)
        oa.step();ob.step()
        assert all(torch.equal(p,q) for p,q in zip(a.parameters(),b.parameters()))
        assert all(torch.equal(oa.state[p]['momentum_buffer'],ob.state[q]['momentum_buffer']) for p,q in zip(a.parameters(),b.parameters()))
    old=[p.grad.clone() for p in b.parameters()]
    inv=forward_gradient_inventory(ob,list(b.parameters()),1,True)
    assert inv['before']==inv['after']>0
    assert all(torch.equal(p.grad,g) for p,g in zip(b.parameters(),old))


def test_common_gradient_cpu_fork():
    from fizgig.training.memory_pair import common_gradient_cpu
    torch.manual_seed(7)
    before=[torch.randn(4,8),torch.zeros(12,4)]
    grads=[torch.zeros_like(before[0]),torch.randn_like(before[1])]
    alternate=[g.clone() for g in grads]; alternate[1][0,0]+=.01
    r=common_gradient_cpu(before,grads,alternate,1.)
    assert r['same_gradient_bitwise']
    assert r['same_gradient']['update_relative'] < 1e-10
    assert r['measured_gradient_perturbation']['grad_error'] > 0
    assert torch.count_nonzero(before[1]).item()==0
