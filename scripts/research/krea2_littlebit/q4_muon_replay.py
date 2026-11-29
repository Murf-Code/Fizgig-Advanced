"""First-step optimizer replay at identical synthetic reduced-model checkpoint."""
import argparse
import gc
from pathlib import Path
import sys
import torch
from fit_queue import atomic_json
from cuda_equivalence import run, norm_error

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"src"))
from fizgig.training.muon import BatchedMuon, _adjust_lr

def compare(a,b):
    r=norm_error(a,b)
    aa,bb=a.double().flatten(),b.double().flatten()
    den=float(aa.norm()*bb.norm())
    r["cosine"]=float(aa@bb)/den if den else None
    return r

def reconstruct(c):
    h=c["h"].reshape(-1,c["h"].shape[-1]).double()
    d=c["cotangent"].reshape(-1,c["cotangent"].shape[-1]).double()
    return (d.T@h).float()

def poly(g,group):
    a,b,c=group["ns_coefficients"]
    # Empty momentum at the first step, in float64.
    x=g.double()
    mom=group["momentum"]
    buf=x*(1-mom)
    x=x.lerp(buf,mom) if group["nesterov"] else buf
    tall=x.shape[0]>x.shape[1]
    if tall: x=x.T
    x=x/x.norm().clamp(min=group["eps"])
    for _ in range(group["ns_steps"]):
        gram=x@x.T
        x=a*x+(b*gram+c*(gram@gram))@x
    return x.T if tall else x

def proposals(c,g,method):
    A,B=c["A"],c["B"]
    group=c["group"]
    if c["optimizer"]!="BatchedMuon":
        raise RuntimeError("expected BatchedMuon; found "+c["optimizer"])
    keys=("lr","weight_decay","momentum","nesterov","ns_coefficients","eps","ns_steps","adjust_lr_fn")
    if method=="fp64-poly":
        def update(p,grad):
            return p.double()*(1-group["lr"]*group["weight_decay"])-_adjust_lr(group["lr"],group["adjust_lr_fn"],p.shape)*poly(grad,group)
        an,bn=update(A,c["grad_A"]),update(B,g)
    else:
        an,bn=[torch.nn.Parameter(p.cuda().clone()) for p in (A,B)]
        an.grad=c["grad_A"].cuda().clone()
        bn.grad=g.cuda().clone()
        if method=="native-muon":
            opt=BatchedMuon([an,bn],**{k:group[k] for k in keys})
        else:
            opt=torch.optim.AdamW([an,bn],lr=group["lr"],weight_decay=group["weight_decay"],betas=(.9,.999),eps=1e-8)
        opt.step()
        an,bn=an.detach().cpu(),bn.detach().cpu()
    delta=(bn.double()@an.double()-B.double()@A.double())*c["scale"]
    return an,bn,delta

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    if a.out.exists(): ap.error("choose fresh output")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available(): ap.error("CUDA required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    report={"status":"running","scope":"synthetic width512 rank4 first-step tproj.1, empty optimizer state",
            "torch":torch.__version__,"device":torch.cuda.get_device_name(),"captures":{},"comparisons":{},
            "precision":{"tf32":False,"bf16_reduced_precision_reduction":False}}
    captures={}
    try:
        for name in ("legacy","grouped","bf16-partial","fp32-partial"):
            print("[Muon replay]",name,flush=True)
            c={}
            run(0,"q4-had",name=="grouped",512,name if name.endswith("partial") else None,replay_capture=c)
            captures[name]=c
            gc.collect()
            torch.cuda.empty_cache()
            if not torch.equal(c["A"],captures["legacy"]["A"]) or not torch.equal(c["B"],captures["legacy"]["B"]):
                raise ValueError("initial factors mismatch")
            if c["group"]!=captures["legacy"]["group"]:
                raise ValueError("optimizer settings mismatch")
            if c["B"].count_nonzero() or c["grad_A"].count_nonzero():
                raise ValueError("not the zero-up first-step control")
            exact=reconstruct(c)
            r={"optimizer":c["optimizer"],"group":c["group"],"operand_shape":list(c["h"].shape),
               "gradient_shape":list(c["grad_B"].shape),"gradient_vs_reconstruction":compare(c["grad_B"],exact),
               "stored_singular_values":torch.linalg.svdvals(c["grad_B"].double()).tolist(),
               "reconstructed_singular_values":torch.linalg.svdvals(exact.double()).tolist()}
            report["captures"][name]=r
            atomic_json(a.out,report)
        # Keep small CPU operands, not full model weights; optional independent replay.
        torch.save(captures,a.out.with_suffix(".pt"))
        proposed={}
        gen=torch.Generator().manual_seed(987)
        x=torch.randn(16,captures["legacy"]["A"].shape[1],generator=gen,dtype=torch.float64)
        for name,c in captures.items():
            proposed[name]={}
            for source,g in (("stored",c["grad_B"]),("reconstructed-fp32",reconstruct(c))):
                for method in ("native-muon","fp64-poly","adamw"):
                    label=source+"/"+method
                    an,bn,d=proposals(c,g,method)
                    proposed[name][label]=d
                    if source=="stored" and method=="native-muon":
                        report["captures"][name]["native_replay_factor_parity"]={
                            "A":compare(an,c["A_after"]),"B":compare(bn,c["B_after"])}
        base=captures["legacy"]
        for name,c in captures.items():
            report["comparisons"][name]={
                "stored_gradient":compare(c["grad_B"],base["grad_B"]),
                "reconstructed_gradient":compare(reconstruct(c),reconstruct(base)),
                "proposals":{k:{"effective_delta":compare(d,proposed["legacy"][k]),
                                 "synthetic_activation_action":compare(x@d.T,x@proposed["legacy"][k].T)}
                             for k,d in proposed[name].items()}}
        report["status"]="completed"
    except Exception as e:
        report.update(status="error",error=str(e))
        raise
    finally:
        atomic_json(a.out,report)

if __name__=="__main__":
    main()
