from fizgig.training.selective_effective_shadow import advance, ProbeAudit, summarize
import torch

def test_shadow_ema_and_fallback():
    assert advance([None,None],{0:-.2,1:-.1},.5)==([-.2,-.1],[1])
    assert advance([-.2,-.1],{1:.3},.5)[1]==[0,1]
    assert advance([None,None],{0:0.,1:0.},.5)[1]==[1]

def test_same_probe():
    torch.manual_seed(7)
    a,b=torch.randn(3,8,dtype=torch.float64),torch.randn(9,3,dtype=torch.float64)
    g=torch.randn(9,8,dtype=torch.float64)
    from fizgig.training.selective_effective_score import block_score
    audit=ProbeAudit(8)
    p,q=audit.pair((a,b,a+.01,b-.01,b.T@g,g@a.T,1.))
    audit.block(0,block_score([p]),[q])
    report,ema=audit.finish([None],None,.5,1.)
    assert report["mask_match"] and report["blocks"][0]["matched"]
    assert not report["pair_mismatches"]
    assert summarize([],None)["status"]=="incomplete"


def test_guarded_ema_tie_and_all_uphill():
    from fizgig.training.selective_effective_shadow import guarded_decision
    def block(s): return {"score":s,"reason":None,"observability":1.}
    ref={0:block(-.2),1:block(.1)}
    cand={0:block(-.2+1e-13),1:block(.1)}
    old=[.2,.1]
    vals,mask,fallback=guarded_decision(old,ref,cand,.5)
    assert mask==[1] and 0 in fallback and vals[0]==0.
    ref={0:block(-.2),1:block(-.2)}
    cand={0:block(-.2+1e-13),1:block(-.2)}
    assert guarded_decision([None,None],ref,cand,.5)[1]==[1]


def test_guard_is_candidate_only_and_lazy():
    from fizgig.training.selective_effective_shadow import guarded_candidate_decision
    def b(s,obs=1.): return {"score":s,"observability":obs,"reason":None}
    calls=[]
    refs={0:b(-.2),1:b(.4),2:b(.1),3:b(None)}
    def ref(i):
        calls.append(i)
        return refs[i]
    c={0:b(-.2+1e-13),1:b(.4),2:b(.1,1e-12),3:b(None)}
    vals,mask,fallback=guarded_candidate_decision([.2,.1,.1,.1],c,ref,.5)
    assert calls==[0,2,3] and fallback==calls
    assert vals[0]==0. and mask==[1,2,3]

def test_guarded_history_bounded_perturbation_stress():
    # Stress the policy with constructed errors below the empirical margin;
    # this does not prove the fast pair kernel always meets that margin.
    import random
    from fizgig.training.selective_effective_shadow import guarded_candidate_decision
    rng=random.Random(394)
    def b(s): return {"score":s,"observability":1.,"reason":None}
    for trajectory in range(80):
        ref_hist=[None]*28
        fast_hist=[None]*28
        for probe in range(12):
            if probe%3==0:
                ref_scores={i:rng.uniform(-1.,1.) for i in range(28)}
            elif probe%3==1:
                ref_scores={i:-(v or 0.) for i,v in enumerate(ref_hist)}
            else:
                ref_scores={i:-.7 for i in range(28)}
            ref_blocks={i:b(s) for i,s in ref_scores.items()}
            cand_blocks={i:b(max(-1.,min(1.,s+rng.uniform(-1e-13,1e-13)))) for i,s in ref_scores.items()}
            ref_hist,mask=advance(ref_hist,ref_scores,.5)
            fast_hist,other,_=guarded_candidate_decision(fast_hist,cand_blocks,ref_blocks.get,.5)
            # A separate history can contain a rounding residual even after
            # recomputing a tied current block. Such disagreement must be
            # visible, not hidden by sharing the reference EMA history.
            if mask!=other:
                assert any(abs(v or 0.)<=1e-9 for v in ref_hist) or (
                    max(v for v in ref_hist if v is not None)<=0.)
            assert max(abs(a-b) for a,b in zip(ref_hist,fast_hist))<1e-9

def test_guarded_summary_rejects_all_fallback_or_missing_exercise():
    rows=[{"update":i,"active_blocks":list(range(14 if 8<i<16 else 28)),
           "reactivated_blocks":list(range(14,28)) if i==16 else [],
           "inactive_state_unchanged":True} for i in range(1,27)]
    for i in (8,16,24):
        rows[i-1]["selective_probe"]={"speed_shadow":{
            "step":i,"pairs":224,"blocks":{j:{"matched":True,"missing":False} for j in range(28)},
            "valid_reference_blocks":28,"invalid_pairs":0,"pair_mismatches":0,
            "mask_match":True,"guarded_mask_match":True,"guarded_history_mask_match":True,
            "fallbacks":224,"guarded_history_reference_fallbacks":[],"guarded_history_unresolved":[],
            "reference_pair_seconds":2.,"candidate_pair_seconds":1.,"shared_and_audit_seconds":0.,
            "estimated_block_reference_seconds":0.}}
    assert summarize(rows,"measured")["status"]=="review_required"
    for r in rows:
        if "selective_probe" in r:
            r["selective_probe"]["speed_shadow"]["fallbacks"]=2
    assert summarize(rows,"measured")["status"]=="passed"
    for r in rows: r["reactivated_blocks"]=[]
    assert summarize(rows,"measured")["status"]=="review_required"


def test_reference_current_score_does_not_erase_old_ema_error():
    from fizgig.training.selective_effective_shadow import guarded_candidate_decision, history_uncertainty
    def b(v): return {"score":v,"reason":None,"observability":1.}
    old_ref=[.2,.4]
    old_fast=[.2+1e-13,.4]
    blocks={0:b(-.2),1:b(.4)}
    new_ref,mask_ref=advance(old_ref,{0:-.2,1:.4},.5)
    vals,mask,fallback=guarded_candidate_decision(old_fast,blocks,blocks.get,.5)
    assert 0 in fallback and mask!=mask_ref
    error,unresolved=history_uncertainty(old_fast,[1e-9,0.],vals,fallback,.5)
    assert unresolved==[0] and error[0]>0.
    # Exact old history, exact current fallback resolves the tie.
    vals,_,fallback=guarded_candidate_decision(old_ref,blocks,blocks.get,.5)
    assert history_uncertainty(old_ref,[0.,0.],vals,fallback,.5)[1]==[]
