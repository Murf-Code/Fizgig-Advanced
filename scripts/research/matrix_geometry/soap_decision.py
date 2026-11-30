"""Common-gradient SOAP decision screen: not a diffusion-quality test."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import statistics
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"src"))
import torch
from fizgig.training.soap import SOAP
from fizgig.training.soap_memory import CompactSOAP,ChunkedSOAP
from fizgig.training.closeout_probe import payload


def params(rank,width,device):
    g=torch.Generator().manual_seed(82)
    return [torch.nn.Parameter(torch.randn(rank,width,generator=g).to(device)*.01),
            torch.nn.Parameter(torch.randn(width,rank,generator=g).to(device)*.01)]


def gradients(ps,step):
    g=torch.Generator().manual_seed(1700+step)
    return [torch.randn(tuple(p.shape),generator=g).to(p.device) for p in ps]


def opt_for(case,ps,rank,refresh,lr):
    common=dict(lr=lr,precondition_frequency=refresh,max_precond_dim=512)
    if case=="native512": return SOAP(ps,**common)
    if case=="chunked512": return ChunkedSOAP(ps,chunk_rows=max(1,rank//2),**common)
    return CompactSOAP(ps,compact_rank=rank,variance_transport=case,**common)


def same(a,b):
    if torch.is_tensor(a):
        return a.dtype==b.dtype and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


def effective_delta(old,ps):
    a0,b0=[p.double() for p in old]
    a,b=[p.detach().double() for p in ps]
    l=torch.cat((b,b-b0),dim=1)
    r=torch.cat((a-a0,a0),dim=0)
    return float(((l.T@l)*(r@r.T)).sum().clamp_min(0).sqrt())


def run(case,rank,width,refresh,updates,lr,device):
    cuda=device=="cuda"
    sync=torch.cuda.synchronize if cuda else lambda:None
    ps=params(rank,width,device)
    opt=opt_for(case,ps,rank,refresh,lr)
    rows=[];checkpoint_ok=None;checkpoint=None
    for i in range(1,updates+1):
        gs=gradients(ps,i)
        for p,g in zip(ps,gs): p.grad=g
        old=[p.detach().clone() for p in ps]
        sync()
        if cuda:
            baseline=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        opt.step()
        sync()
        row={"update":i,"seconds":time.perf_counter()-start}
        if cuda:
            row.update(allocated_peak=torch.cuda.max_memory_allocated(),
                       reserved_peak=torch.cuda.max_memory_reserved(),
                       extra_allocated_peak=max(0,torch.cuda.max_memory_allocated()-baseline))
        row["effective_delta"]=effective_delta(old,ps)
        row["state_bytes"]=payload(opt.state_dict()["state"])
        row["finite"]=all(bool(torch.isfinite(p).all()) for p in ps)
        if not row["finite"]: raise FloatingPointError(f"{case} nonfinite weights")
        if i>1 and (i-1)%refresh==0:
            row["refresh"]=True
            for key in ("refresh_added_variance","refresh_transported_variance","refresh_mass_error"):
                values=[opt.state[p].get(key) for p in ps]
                if all(v is not None for v in values): row[key]=sum(float(v) for v in values)
        rows.append(row)
        if checkpoint is not None:
            # Independent resumed fork is deliberately outside timed/peak region.
            q=params(rank,width,device)
            resumed=opt_for(case,q,rank,refresh,lr)
            checkpoint.seek(0)
            saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
            with torch.no_grad():
                for p,v,g in zip(q,saved["weights"],gs):
                    p.copy_(v); p.grad=g.clone()
            resumed.load_state_dict(saved["optimizer"])
            resumed.step()
            sync()
            checkpoint_ok=all(same(a,b) for a,b in zip(ps,q)) and same(opt.state_dict(),resumed.state_dict())
            if not checkpoint_ok: raise RuntimeError(f"{case} checkpoint continuation mismatch")
            del q,resumed,saved
            checkpoint=None
            if cuda: torch.cuda.empty_cache()
        if i==refresh+1:
            checkpoint=io.BytesIO()
            torch.save({"weights":[p.detach().cpu() for p in ps],
                        "optimizer":opt.state_dict()},checkpoint)
    h=hashlib.sha256()
    for p in ps:
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return {"case":case,"checkpoint_bitwise":checkpoint_ok,"rows":rows,
            "final_weights_sha256":h.hexdigest(),
            "median_update_seconds":statistics.median(r["seconds"] for r in rows[1:]),
            "refresh_count":sum(bool(r.get("refresh")) for r in rows)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--rank",type=int,default=32)
    p.add_argument("--width",type=int,default=6144)
    p.add_argument("--refresh",type=int,default=4)
    p.add_argument("--updates",type=int,default=11)
    p.add_argument("--lr",type=float,default=.00025)
    p.add_argument("--cases", nargs="+", choices=("native512","chunked512","diagonal","momentum"),
                   default=("diagonal","momentum"), help="Current decision: transport comparison only; native/chunked are historical controls")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.rank<1 or a.width<a.rank or a.refresh<1 or a.updates<2*a.refresh+2 or a.lr<=0:
        p.error("positive rank/LR, width>=rank and at least two refreshes plus one update required")
    if a.device=="cuda" and not torch.cuda.is_available(): p.error("CUDA required; no CPU fallback")
    rows=[]
    if len(set(a.cases)) != len(a.cases): p.error("duplicate cases")
    for case in a.cases:
        print("Running",case,flush=True)
        try:
            result=run(case,a.rank,a.width,a.refresh,a.updates,a.lr,a.device)
            result["status"]="measured"
        except Exception as exc:
            result={"case":case,"status":"failed","error":str(exc)}
        rows.append(result)
        if a.device=="cuda": torch.cuda.empty_cache()
        a.output.write_text(json.dumps({"torch":str(torch.__version__),"device":a.device,
             "rank":a.rank,"width":a.width,"refresh":a.refresh,"updates":a.updates,"lr":a.lr,
             "scope":"synthetic common-gradient offline replay; no learning quality claim","runs":rows},indent=2,allow_nan=False))
    if any(r["status"]!="measured" for r in rows): sys.exit(1)

if __name__=="__main__":
    main()
