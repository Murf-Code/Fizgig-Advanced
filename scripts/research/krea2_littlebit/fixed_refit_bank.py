"""Frozen raw-BF16 teacher capture for fixed-format Q4/hybrid refits.

No LoRA, optimizer, trainer monkeypatch, or packed-weight runtime. Explicit
reviewed source clusters and hashed existing Krea2 latent/text cache pairs.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from fixed_format_refit import KEYS
from valid_tokens import valid_rows
from fit_queue import atomic_json

PROTOCOL = "qh-bf16-bank-v1"
TIMESTEPS = (.125,.375,.625,.875)
ROWS = 16
SPLITS = ("fit","selection","confirmation")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def split_clusters(clusters):
    """Deterministic balanced split of one reviewed representative per cluster."""
    if len(set(clusters))!=len(clusters) or len(clusters)<32 or any(not isinstance(c,str) or not c.strip() for c in clusters):
        raise ValueError("need >=32 distinct reviewed source-cluster representatives")
    order=sorted(clusters,key=lambda c:hashlib.sha256(("qh-refit-v1:"+c).encode()).digest())
    n=len(order)//4
    return dict(zip(SPLITS,(order[:len(order)-2*n],order[len(order)-2*n:len(order)-n],order[-n:])))


def plan_splits(items,confirmation_lock=None):
    clusters=[v["cluster"] for v in items]
    if confirmation_lock is None:
        return split_clusters(clusters)
    if (not isinstance(confirmation_lock,str) or len(confirmation_lock)!=64
        or any(c not in "0123456789abcdef" for c in confirmation_lock)
        or len(clusters)!=16 or len(set(clusters))!=16
        or any(v["cluster"]!=v["source_sha256"] for v in items)):
        raise ValueError("fresh confirmation requires 16 distinct source hashes and a pinned lock")
    return {"fit":[],"selection":[],"confirmation":sorted(clusters)}


def freeze_plan(manifest,raw,output,confirmation_lock=None):
    if output.exists(): raise FileExistsError(output)
    data=json.loads(manifest.read_text(encoding="utf-8"))
    if data.get("source_clusters_reviewed") is not True:
        raise ValueError("review near-duplicates/crops/caption variants before declaring source clusters")
    items=[]
    for row in data["items"]:
        item={"cluster":row["cluster"]}
        for k in ("source","latent","text"):
            p=(manifest.parent/row[k]).resolve()
            item[k]=str(p)
            item[k+"_sha256"]=sha(p)
        if "caption" in row:
            p=(manifest.parent/row["caption"]).resolve()
            item["caption"]=str(p); item["caption_sha256"]=sha(p)
            if row.get("caption_sha256")!=item["caption_sha256"]:
                raise ValueError("caption changed since source review")
        if row.get("source_sha256",item["source_sha256"])!=item["source_sha256"]:
            raise ValueError("image changed since source review")
        items.append(item)
    for k in ("source","latent"):
        if len({v[k+"_sha256"] for v in items})!=len(items):
            raise ValueError("duplicate source or latent across representatives")
    split=plan_splits(items,confirmation_lock)
    plan={"protocol":PROTOCOL,"raw_sha256":sha(raw),"items":items,"splits":split,
          "timesteps":list(TIMESTEPS),"rows":ROWS,"keys":list(KEYS),
          "source_clusters_reviewed":True}
    if confirmation_lock is not None: plan["confirmation_lock_sha256"]=confirmation_lock
    plan["plan_sha256"]=digest(plan)
    output.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(output,plan)
    return plan


def load_plan(path,keys=None):
    keys=KEYS if keys is None else tuple(keys)
    plan=json.loads(Path(path).read_text(encoding="utf-8"))
    claimed=plan.pop("plan_sha256")
    if digest(plan)!=claimed or plan.get("protocol")!=PROTOCOL:
        raise ValueError("frozen capture plan hash/protocol mismatch")
    if (plan["splits"]!=plan_splits(plan["items"],plan.get("confirmation_lock_sha256"))
        or plan["keys"]!=list(keys) or plan["timesteps"]!=list(TIMESTEPS)
        or plan["rows"]!=ROWS or plan["source_clusters_reviewed"] is not True):
        raise ValueError("invalid fixed capture plan")
    for k in ("source","latent"):
        if len({v[k+"_sha256"] for v in plan["items"]})!=len(plan["items"]):
            raise ValueError("duplicate source/latent identity")
    plan["plan_sha256"]=claimed
    return plan


def load_inputs(item,device):
    for k in ("source","latent","text"):
        if sha(item[k])!=item[k+"_sha256"]:
            raise ValueError("source/cache changed: "+k)
    if "caption" in item and sha(item["caption"])!=item["caption_sha256"]:
        raise ValueError("caption changed after capture plan")
    lat=load_file(item["latent"])
    keys=[k for k in lat if k.startswith("latent_") and not k.startswith("latent_control_")]
    # Native Krea2 cache files store cond__ tensors and may trim padding.
    from fizgig.dataset.compact_text import load as load_text
    text=load_text(item["text"])
    prefixed={"cond__hidden_states","cond__attention_mask"}
    legacy={"hidden_states","attention_mask"}
    if prefixed<=set(text) and not (legacy & set(text)):
        h,m=text["cond__hidden_states"],text["cond__attention_mask"]
    elif legacy<=set(text) and not (prefixed & set(text)):
        h,m=text["hidden_states"],text["attention_mask"]
    else:
        raise ValueError("expected unambiguous Krea2 text cache")
    if len(keys)!=1:
        raise ValueError("expected one Krea2 image latent")
    x=lat[keys[0]]
    if (x.ndim!=3 or x.shape[0]!=16 or min(x.shape[1:])<2 or any(n%2 for n in x.shape[1:])
        or h.ndim!=3 or m.ndim!=1 or h.shape[0]!=len(m) or not m.bool().any()
        or not ((m==0)|(m==1)).all() or not torch.isfinite(x).all()
        or not torch.isfinite(h).all()):
        raise ValueError("invalid cached teacher input")
    return x[None].to(device=device,dtype=torch.bfloat16),{
        "hidden_states":h[None].to(device=device,dtype=torch.bfloat16),
        "attention_mask":m[None].to(device=device,dtype=torch.bool)}


class Observer:
    """Capture only the replayed forward and its actual output cotangent."""
    def __init__(self,model,keys=None):
        self.keys=KEYS if keys is None else tuple(keys)
        self.active=False
        self.values={}
        modules=dict(model.named_modules())
        self.handles=[modules[k[:-7]].register_forward_hook(self.hook(k)) for k in self.keys]

    @contextmanager
    def scope(self):
        if self.active: raise RuntimeError("nested replay scope")
        self.active=True
        try: yield
        finally: self.active=False

    def hook(self,key):
        def observe(module,args,y):
            if not self.active: return
            if not y.requires_grad or key+".x" in self.values:
                raise RuntimeError("missing or duplicate replay observation")
            x=args[0].detach().reshape(-1,args[0].shape[-1])
            if len(x)!=self.layout[1]["sequence_tokens"] or y.numel()//y.shape[-1]!=len(x):
                raise RuntimeError("unexpected replay token geometry")
            idx=self.layout[0].to(x.device)
            sample=x.index_select(0,idx).cpu().contiguous()
            def backward(dy):
                if not self.active or key+".dy" in self.values:
                    raise RuntimeError("unexpected teacher gradient lifetime")
                g=dy.detach().reshape(-1,dy.shape[-1]).index_select(0,idx).cpu().contiguous()
                self.values[key+".x"]=sample
                self.values[key+".dy"]=g
            y.register_hook(backward)
        return observe

    def start(self,driver,model,latent,cond):
        _,mask=driver._text(cond,latent.device)
        count=(latent.shape[-2]//model.config.patch)*(latent.shape[-1]//model.config.patch)
        mask=F.pad(mask,(0,(-(count+mask.shape[1]))%256),value=False)
        self.layout=valid_rows(count,mask,ROWS)
        self.values={}

    def finish(self):
        if set(self.values)!={k+s for k in self.keys for s in (".x",".dy")}:
            raise RuntimeError("incomplete frozen teacher replay capture")
        if any(not torch.isfinite(v).all() for v in self.values.values()):
            raise ValueError("nonfinite teacher action")
        return self.values

    def close(self):
        for h in self.handles: h.remove()


def pilot_cluster(plan):
    """Fit-only source with largest actual padded token count; never unseal other splits."""
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))
    from fizgig.krea2.attention import _TRIM_MULTIPLE
    trim=max(1,_TRIM_MULTIPLE)
    items={i['cluster']:i for i in plan['items']}
    def size(c):
        item=items[c]
        with safe_open(item['latent'],framework='pt',device='cpu') as f:
            keys=[k for k in f.keys() if k.startswith('latent_') and not k.startswith('latent_control_')]
            if len(keys)!=1: raise ValueError('invalid pilot latent inventory')
            shape=f.get_slice(keys[0]).get_shape()
            if len(shape)!=3 or shape[0]!=16 or any(n<2 or n%2 for n in shape[1:]):
                raise ValueError('invalid pilot latent shape')
        with safe_open(item['text'],framework='pt',device='cpu') as f:
            keys=[k for k in ('cond__attention_mask','attention_mask') if k in f.keys()]
            if len(keys)!=1: raise ValueError('invalid pilot text mask')
            count=int(f.get_tensor(keys[0]).bool().sum())
        tokens=shape[1]*shape[2]//4+((count+trim-1)//trim)*trim
        return ((tokens+255)//256,tokens,c)
    return max(plan['splits']['fit'],key=size)


def configure_capture_device():
    """Use the actual indexed CUDA device for allocator configuration."""
    index=torch.cuda.current_device()
    device=torch.device("cuda",index)
    free,total=torch.cuda.mem_get_info(index)
    if free<=512*2**20: raise RuntimeError("insufficient GPU headroom")
    fraction=min(1.,(free-512*2**20)/total)
    torch.cuda.set_per_process_memory_fraction(fraction,index)
    print(f"[BF16 bank] {device}: allocator fraction {fraction:.4f}, free {free/2**30:.2f} GiB",flush=True)
    return device


def capture(repo,raw,plan_path,split,out,swaps=26,pilot=False,keys=None):
    keys=KEYS if keys is None else tuple(keys)
    plan=load_plan(plan_path,keys)
    if sha(raw)!=plan["raw_sha256"]: raise ValueError("raw teacher hash mismatch")
    if out.exists(): raise FileExistsError(out)
    if pilot and split!="fit": raise ValueError("pilot is fit-only")
    if plan.get("confirmation_lock_sha256") is not None and (split!="confirmation" or pilot):
        raise ValueError("fresh qualification plan permits confirmation only")
    clusters=[pilot_cluster(plan)] if pilot else plan["splits"][split]
    sys.path.insert(0,str(repo.resolve()/"src"))
    from fizgig.krea2.driver import Krea2Driver
    from fizgig.krea2.utils import dit_layout
    from native_codec import ELIGIBLE
    if dit_layout(str(raw))!="": raise ValueError("quantized checkpoint is not raw BF16")
    if not torch.cuda.is_available() or not 1<=swaps<=26:
        raise ValueError("CUDA and explicit 1..26 block swaps required")
    with safe_open(str(raw),framework="pt",device="cpu") as f:
        if not ELIGIBLE<=set(f.keys()) or any(f.get_slice(k).get_dtype()!="BF16" for k in ELIGIBLE):
            raise ValueError("raw BF16 main-projection inventory required")
    device=configure_capture_device()
    driver=Krea2Driver()
    driver.set_options({"training_method":"global_replay"})
    model=driver.load_dit(str(raw),"cpu").eval().requires_grad_(False)
    # Validate the actual loaded operator before any ring weight is replaced.
    with safe_open(str(raw),framework="pt",device="cpu") as f:
        params=dict(model.named_parameters())
        if any(params[k].dtype!=torch.bfloat16 or not torch.equal(params[k],f.get_tensor(k)) for k in sorted(ELIGIBLE)):
            raise ValueError("loaded teacher differs from raw BF16")
        if any(p.requires_grad or p.dtype!=torch.bfloat16 for p in params.values()):
            raise ValueError("teacher must be fully frozen BF16")
    del params
    driver.enable_block_swap(model,swaps,device,supports_backward=True,send_only=True)
    if not hasattr(model.offloader,"copier"): raise RuntimeError("H2D-only ring required")
    observer=Observer(model,keys)
    driver._littlebit_replay_scope=observer.scope
    out.mkdir(parents=True,exist_ok=False)
    records=[]
    by_cluster={i["cluster"]:i for i in plan["items"]}
    try:
        for cluster in clusters:
            latent,cond=load_inputs(by_cluster[cluster],device)
            for stratum,t in enumerate(TIMESTEPS):
                # Noise is fixed by source identity and stratum; repeated
                # execution of the same manifest realizes the same teacher task.
                seed=int(hashlib.sha256((cluster+":"+str(stratum)).encode()).hexdigest()[:15],16)
                noise=torch.randn(latent.shape,generator=torch.Generator().manual_seed(seed))
                torch.cuda.synchronize(device)
                start=time.perf_counter()
                observer.start(driver,model,latent,cond)
                with torch.enable_grad():
                    loss=driver._block_local_training_loss(model,latent,noise,torch.tensor([t]),cond)
                    driver.backward_training_loss()
                torch.cuda.synchronize(device)
                seconds=time.perf_counter()-start
                if not math.isfinite(float(loss)): raise ValueError("nonfinite frozen teacher loss")
                values=observer.finish()
                name=f"capture-{len(records):05d}.safetensors"
                path=out/name
                save_file(values,str(path))
                records.append({"cluster":cluster,"stratum":stratum,"timestep":t,"noise_seed":seed,
                                "file":name,"sha256":sha(path),"tokens":observer.layout[1],"loss":float(loss),
                                "seconds":seconds,"free_bytes":torch.cuda.mem_get_info(device)[0]})
                print(f"[BF16 bank {split}] {len(records)}/{len(clusters)*len(TIMESTEPS)}",flush=True)
                if torch.cuda.mem_get_info(device)[0]<512*2**20:
                    raise RuntimeError("teacher capture lost required GPU headroom")
        if sha(raw)!=plan["raw_sha256"]: raise ValueError("teacher changed")
        if any(p.grad is not None for p in model.parameters()): raise RuntimeError("teacher parameters accumulated gradients")
        atomic_json(out/"bank.json",{"status":"completed","protocol":PROTOCOL,"split":"pilot" if pilot else split,
                   "plan_sha256":plan["plan_sha256"],"raw_sha256":plan["raw_sha256"],"keys":list(keys),
                   "records":records,"swaps":swaps,"teacher":"frozen-raw-bf16-no-adapters",
                   "peak_allocated_bytes":torch.cuda.max_memory_allocated(device),
                   "peak_reserved_bytes":torch.cuda.max_memory_reserved(device)})
    finally:
        observer.close()
        del driver._littlebit_replay_scope


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="mode",required=True)
    p=sub.add_parser("plan")
    for k in ("manifest","raw","output"): p.add_argument("--"+k,type=Path,required=True)
    p=sub.add_parser("capture")
    for k in ("repo","raw","plan","out"): p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--split",choices=SPLITS,required=True)
    p.add_argument("--swaps",type=int,default=26)
    p.add_argument("--pilot",action="store_true")
    a=ap.parse_args()
    if a.mode=="plan": freeze_plan(a.manifest,a.raw,a.output)
    else: capture(a.repo,a.raw,a.plan,a.split,a.out,a.swaps,a.pilot)


if __name__=="__main__": main()
