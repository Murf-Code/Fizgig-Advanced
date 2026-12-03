"""Common RAW BF16 visual comparison through Fizgig's actual trainer preview renderer."""
import argparse
from pathlib import Path
import shutil
import sys
from phase11_portable_lora import ROOT,ARMS,RAW_SHA,read,write,sha,verify
from caption_panel import LABELS,keys
from final_quality_visual import validate,comparison

def recipe(desc,mode,lowmem,cap_canvas):
    if mode=="turbo":
        speed=desc.preview_speed()
        steps,strength=desc.preview_speed_defaults()
        cfg=desc.preview_cfg
        settings=speed.settings
        negative=None
    elif mode=="raw":
        settings=desc.default_sampling()
        steps,cfg,strength=settings.steps,settings.cfg,0.0
        negative=desc.preview_negative
        if cfg>1 and negative is None: raise ValueError("guided RAW requires negative conditioning")
    else: raise ValueError("unknown preview mode")
    w,h=desc.preview_width,desc.preview_height
    if lowmem and desc.preview_small_card_cap: w,h=cap_canvas(w,h,desc.preview_small_card_cap)
    return {"mode":mode,"width":w,"height":h,"steps":steps,"cfg":cfg,"turbo_strength":strength,
            "sampler":settings.sampler,"scheduler":settings.scheduler,"options":dict(settings.options),
            "negative":negative,"strength":1.0,"precision":"bf16","swaps":26,"lowmem":lowmem}

def verify_inputs(m):
    validate(m)
    for k in ("raw","vae","te"): verify(m[k],m[k+"_sha256"])
    for k in ARMS: verify(m["adapters"][k],m["adapter_sha256"][k])
    if m["preview_mode"]=="turbo": verify(m["turbo"],m["turbo_sha256"])
    elif m["preview_mode"]!="raw" or m.get("turbo") or m.get("turbo_sha256"): raise ValueError("unexpected speed adapter")

def run(manifest,out):
    import torch
    from PIL import Image
    sys.path.insert(0,str(ROOT/"src"))
    from fizgig.families.registry import get
    from fizgig.families import quant
    from fizgig.families.lora import FamilyLoRA
    from fizgig.families.train import _render_previews,_small_card_previews,_cap_canvas,SPEED
    import native_codec as codec
    m=read(manifest); verify_inputs(m); input_sha=sha(manifest)
    out.mkdir(parents=True,exist_ok=False)
    rp=out/"visual-report.json"
    desc=get("krea2"); driver=desc.load_driver(); driver.set_options({})
    device=torch.device("cuda"); lowmem=_small_card_previews()
    actual=recipe(desc,m["preview_mode"],lowmem,_cap_canvas)
    report={"status":"running","input_sha256":input_sha,"recipe":actual,"seeds":m["seeds"],
            "renderer":"fizgig.families.train._render_previews","turbo_sha256":m.get("turbo_sha256"),"images":{}}
    write(rp,report)
    try:
        te=driver.load_text_encoder(m["te"],device)
        try:
            data=dict(zip(m["prompts"],driver.encode_text(te,list(m["prompts"].values()))))
            neg=driver.encode_text(te,[actual["negative"]])[0] if actual["cfg"]>1 else None
        finally:
            driver.unload_text_encoder(te); del te; torch.cuda.empty_cache()
        vae=driver.load_vae(m["vae"],device)
        model,swaps=quant.load_base(driver,m["raw"],device,"bf16",26,supports_backward=False)
        if swaps!=26: raise ValueError("unexpected preview swaps")
        net=FamilyLoRA(model,driver,device=device); expected={k[:-7] for k in codec.ELIGIBLE}
        speed=None
        if actual["mode"]=="turbo":
            speed=desc.preview_speed().settings
            n=net.add_file(m["turbo"],SPEED,actual["turbo_strength"])
            if n<=0: raise ValueError("Turbo LoRA matched no modules; no silent fallback")
            driver.frozen_file_added(model,m["turbo"],actual["turbo_strength"],"speed")
            net.set_enabled(SPEED,False); net.move_adapter(SPEED,"cpu")
            report["turbo_modules"]=n
        folder=out/"previews"; folder.mkdir()
        for label in LABELS:
            if label!="no_adapter":
                p=m["adapters"][label]; verify(p,m["adapter_sha256"][label])
                values=net.read_file(p)
                if set(values)!=expected or any(v[0]!="lora" or v[1].shape[0]!=32 or not torch.isfinite(v[1]).all() or not torch.isfinite(v[2]).all() for v in values.values()): raise ValueError("invalid adapter")
                del values
                if net.add_file(p,label,1.0)!=len(expected) or {k for k,w in net.wrapped.items() if label in w.adapters}!=expected: raise ValueError("incomplete adapter")
            try:
                for sample,cond in data.items():
                    for seed in m["seeds"]:
                        key=f"{label}--{sample}--{seed}"
                        print("[Fizgig preview]",key,flush=True)
                        # One prompt per call: native seed+i rule preserves the exact common seed.
                        with torch.no_grad():
                            paths=_render_previews(driver,model,net,vae,[cond],str(folder),10,output_name=key,
                            steps=actual["steps"],cfg=actual["cfg"],neg=neg,width=actual["width"],height=actual["height"],
                            seed=seed,speed=speed,lowmem=lowmem,swapped=True)
                        if len(paths)!=1: raise ValueError("expected one native image")
                        dest=folder/(key+".png"); Path(paths[0]).rename(dest)
                        with Image.open(dest) as im:
                            if im.size!=(actual["width"],actual["height"]): raise ValueError("preview shape mismatch")
                            im.verify()
                        report["images"]["previews/"+dest.name]=sha(dest); write(rp,report)
            finally:
                if label!="no_adapter": net.remove(label)
        if set(report["images"])!={f"previews/{k}.png" for k in keys(m)}: raise ValueError("incomplete native preview panel")
        verify(manifest,input_sha); verify_inputs(m)
        comparison(out,m)
        page=out/"comparison.html"
        text=page.read_text(encoding="utf-8").replace("Common raw BF16 base, 768 square, 20 steps, CFG1, strength1.",
            f"Fizgig native previews on common RAW BF16, {actual['width']}x{actual['height']}, {actual['steps']} steps, CFG {actual['cfg']}, Turbo strength {actual['turbo_strength']}, trained LoRA strength 1.")
        page.write_text(text,encoding="utf-8")
        report["status"]="completed"
    except BaseException as exc:
        report.update(status="interrupted" if isinstance(exc,KeyboardInterrupt) else "error",error=str(exc)); raise
    finally: write(rp,report)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True); p.add_argument("--out",type=Path,required=True)
    a=p.parse_args(); run(a.manifest,a.out)
    return 0

if __name__=="__main__": sys.exit(main())
