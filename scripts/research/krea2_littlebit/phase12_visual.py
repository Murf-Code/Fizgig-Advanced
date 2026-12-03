"""Fixed three-prompt, three-seed visual panel; separate encoder, DiT and VAE processes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from phase11_portable_lora import ROOT, ARMS, RAW_SHA, read, write, sha, verify

CATEGORIES=("familiar","trained","novel")
SEEDS=(42,314,2718)
LABELS=("no_adapter",*ARMS)
PROMPT_TEMPLATE={"approved":False,"prompts":{
    "familiar":"A red fox sitting in a sunlit woodland clearing, detailed illustration.",
    "trained":"REPLACE WITH A KNOWN SUBJECT REPRESENTED IN THE SELECTED TRAINING IMAGES",
    "novel":"A red fox wearing a blue raincoat, holding a yellow umbrella on a rainy city street, detailed illustration."}}

def validate_prompts(value):
    if set(value)!={"approved","prompts"} or value["approved"] is not True or set(value["prompts"])!=set(CATEGORIES):
        raise ValueError("Approve all three visual prompts before training")
    prompts=list(value["prompts"].values())
    if any(not isinstance(p,str) or not p.strip() or "REPLACE WITH" in p.upper() for p in prompts) or len(set(prompts))!=3:
        raise ValueError("Choose three distinct nonempty visual prompts, including a trained subject")
    return value

def keys():
    return [f"{label}--{kind}--{seed}" for label in LABELS for kind in CATEGORIES for seed in SEEDS]

def stage(mode,m,out):
    import torch
    sys.path.insert(0,str(ROOT/"src"))
    from fizgig.families.registry import get
    driver=get("krea2").load_driver(); driver.set_options({})
    device=torch.device("cuda")
    if mode=="encode":
        verify(m["te"],m["te_sha256"])
        te=driver.load_text_encoder(m["te"],device)
        data={}
        for kind in CATEGORIES:
            print("[visual] encoding",kind,flush=True)
            data[kind]=driver.encode_text(te,[m["prompts"]["prompts"][kind]])[0]
        torch.save(data,out/"conditioning.pt")
        return
    if mode=="render":
        from fizgig.families import quant
        from fizgig.families.lora import FamilyLoRA
        import native_codec as codec
        verify(m["raw"],RAW_SHA)
        data=torch.load(out/"conditioning.pt",map_location="cpu",weights_only=True)
        if set(data)!=set(CATEGORIES): raise ValueError("conditioning inventory mismatch")
        print("[visual] loading common raw BF16",flush=True)
        model,swaps=quant.load_base(driver,m["raw"],device,"bf16",26,supports_backward=False)
        if swaps!=26: raise ValueError("wrong visual swap layout")
        net=FamilyLoRA(model,driver,device=device)
        expected={k[:-7] for k in codec.ELIGIBLE}
        latents=out/"latents"; latents.mkdir(exist_ok=False)
        for label in LABELS:
            if label!="no_adapter":
                path=m["adapters"][label]; verify(path,m["adapter_sha256"][label])
                values=net.read_file(path)
                if set(values)!=expected or any(v[0]!="lora" or v[1].shape[0]!=32 or not torch.isfinite(v[1]).all() or not torch.isfinite(v[2]).all() for v in values.values()):
                    raise ValueError("invalid preview adapter")
                del values
                if net.add_file(path,label)!=len(expected) or {k for k,v in net.wrapped.items() if label in v.adapters}!=expected:
                    raise ValueError("incomplete preview adapter")
            try:
                model.eval(); driver.block_swap_mode(model,inference=True)
                for kind in CATEGORIES:
                    for seed in SEEDS:
                        key=f"{label}--{kind}--{seed}"
                        print("[visual]",key,flush=True)
                        def progress(i,n):
                            print(f"[visual] {key} step {i+1}/{n}",flush=True)
                        v=driver.generate(model,data[kind],768,768,steps=20,seed=seed,cfg=1.0,on_step=progress)
                        if v.shape!=(1,16,1,96,96) or not torch.isfinite(v).all(): raise ValueError("invalid preview latent")
                        torch.save(v.detach().cpu(),latents/(key+".pt"))
                driver.block_swap_mode(model,inference=False)
            finally:
                if label!="no_adapter": net.remove(label)
        return
    if mode=="decode":
        verify(m["vae"],m["vae_sha256"])
        vae=driver.load_vae(m["vae"],device)
        folder=out/"previews"; folder.mkdir(exist_ok=False)
        if {f.stem for f in (out/"latents").glob("*.pt")}!=set(keys()): raise ValueError("incomplete latent panel")
        for key in keys():
            v=torch.load(out/"latents"/(key+".pt"),map_location="cpu",weights_only=True)
            if v.shape!=(1,16,1,96,96) or not torch.isfinite(v).all(): raise ValueError("invalid decode latent")
            driver.decode(vae,v,768,768).save(folder/(key+".png"))
            print("[visual] decoded",key,flush=True)
        return
    raise ValueError(mode)

def run(manifest,out):
    m=read(manifest); validate_prompts(m["prompts"])
    if m["raw_sha256"]!=RAW_SHA or set(m["adapters"])!=set(ARMS) or set(m["adapter_sha256"])!=set(ARMS):
        raise ValueError("wrong visual model inventory")
    out.mkdir(parents=True,exist_ok=False)
    report={"status":"running","recipe":{"prompts":m["prompts"],"seeds":list(SEEDS),"width":768,"height":768,"steps":20,"cfg":1.0,"strength":1.0},
            "manifest_sha256":sha(manifest),"images":{}}
    rp=out/"visual-report.json"
    write(rp,report)
    try:
        for mode in ("encode","render","decode"):
            print("[visual]",mode,flush=True)
            subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),"--manifest",str(manifest),
                            "--out",str(out),"--stage",mode],cwd=ROOT,check=True)
        report["images"]={f"previews/{key}.png":sha(out/"previews"/(key+".png")) for key in keys()}
        verify(manifest,report["manifest_sha256"])
        for label,path in m["adapters"].items(): verify(path,m["adapter_sha256"][label])
        report["status"]="completed"
    except BaseException as exc:
        report.update(status="error",error=str(exc)); raise
    finally:
        write(rp,report)
    return 0

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--stage",choices=("encode","render","decode"))
    a=ap.parse_args(); out=a.out.resolve(); manifest=a.manifest.resolve()
    if a.stage:
        m=read(manifest); validate_prompts(m["prompts"]); stage(a.stage,m,out)
    else:
        return run(manifest,out)
    return 0

if __name__=="__main__":
    sys.exit(main())
