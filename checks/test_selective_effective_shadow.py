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
