"""Review actual dataset captions, then render an immutable panel with saved Phase12 LoRAs.
No training, no fitting, no mutation of parent run. Local HTML includes original references.
"""
import argparse
import html
import json
import os
from pathlib import Path
import shutil
import sys
import zipfile
from phase11_portable_lora import ROOT,BASE,ARMS,RAW_SHA,SUFFIXES,sha,digest,read,write,verify
from phase13_capacity import PARENT_SHA,INPUT_HASHES

SEEDS=(42,)
LABELS=("no_adapter",*ARMS)
CUSTOM="A ceramic teapot and two cups on a wooden table beside a rain-streaked window, still life photograph."
UNSEEN_COUNT=24

def caption(p):
    text=Path(p).read_text(encoding="utf-8-sig")
    if not text.strip(): raise ValueError("empty caption: "+str(p))
    return text

def normalized(s): return " ".join(s.casefold().split())

def entry(p,role):
    cap=p.with_suffix(".txt")
    return {"source":str(p.resolve()),"source_sha256":sha(p),"caption_sha256":sha(cap),
            "prompt":caption(cap),"role":role}

def pool(folder,training,excluded,*,limit=UNSEEN_COUNT):
    seen=set(excluded); captions={normalized(r["prompt"]) for r in training}; stems=set(); rows=[]
    for p in sorted(folder.iterdir(),key=lambda x:(digest(["caption-panel-v1",x.name]),x.name)):
        if not p.is_file() or p.suffix.lower() not in SUFFIXES or not p.with_suffix(".txt").is_file() or p.stem.casefold() in stems: continue
        h=sha(p)
        if h in seen: continue
        try: row=entry(p,"unused")
        except (ValueError,UnicodeError): continue
        if row["source_sha256"]!=h: raise ValueError("source changed during inventory")
        c=normalized(row["prompt"])
        if c in captions: continue
        rows.append(row); seen.add(h); captions.add(c); stems.add(p.stem.casefold())
        if len(rows)==limit: break
    return rows

def load_parent(parent):
    verify(parent/"phase12-report.json",PARENT_SHA)
    r=read(parent/"phase12-report.json")
    if r["status"]!="completed" or r["protocol"]!="q4-extended-learning-v1": raise ValueError("completed Phase12 required")
    verify(parent/"reviewed-sources.json",r["selection_sha256"])
    rows=read(parent/"reviewed-sources.json")["sources"]
    training=[]
    for row in rows:
        p=parent/"selected-images"/Path(row["source"]).name
        verify(p,row["source_sha256"]); verify(p.with_suffix(".txt"),row["caption_sha256"])
        if row["role"]=="train": training.append(entry(p,"train"))
    if len(training)!=50 or len(rows)!=60: raise ValueError("invalid Phase12 source inventory")
    return r,rows,training

def excluded_hashes(parent,rows):
    from phase12_extended_learning import parent_plans
    old=parent_plans(parent.parent)
    return {r["source_sha256"] for r in rows}|{r["source_sha256"] for plan in old for r in plan["items"]}

def validate_panel(panel,inventory):
    if set(panel)!={"approved","near_duplicates_reviewed","samples"} or panel["approved"] is not True or panel["near_duplicates_reviewed"] is not True:
        raise ValueError("Approve prompts and review unseen sources for near duplicates before rendering")
    rows=panel["samples"]
    if len(rows)!=6 or [r.get("role") for r in rows]!=["train","train","unused","unused","unused","custom"]:
        raise ValueError("Need two training, three unused and one unrelated custom prompt")
    prompts=[]; ids=set()
    for i,r in enumerate(rows):
        if r["role"]=="custom":
            if set(r)!={"role","prompt"}: raise ValueError("unexpected custom fields")
            text=r["prompt"]
        else:
            if set(r)!={"role","id"} or r["id"] in ids: raise ValueError("duplicate/invalid sample ID")
            ids.add(r["id"])
            if r["id"] not in inventory: raise ValueError("unknown sample ID")
            source=inventory[r["id"]]
            if source["role"]!=r["role"]: raise ValueError("sample role mismatch")
            verify(source["source"],source["source_sha256"])
            verify(Path(source["source"]).with_suffix(".txt"),source["caption_sha256"])
            text=caption(Path(source["source"]).with_suffix(".txt"))
            if text!=source["prompt"]: raise ValueError("caption changed")
        if not isinstance(text,str) or not text.strip(): raise ValueError("empty prompt")
        prompts.append(text)
    if len({normalized(x) for x in prompts})!=6: raise ValueError("duplicate prompts")
    return {f"sample{i+1}":p for i,p in enumerate(prompts)}

def make_review(out,inventory,selection):
    from PIL import Image,ImageOps
    thumbs=out/"references"; thumbs.mkdir(exist_ok=True)
    parts=['<!doctype html><html><meta charset="utf-8"><title>Caption panel review</title><style>body{font:16px system-ui;background:#17191d;color:#eee;margin:24px}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:16px}article{background:#25282d;padding:12px;border-radius:8px}img{width:100%;height:220px;object-fit:contain}p{white-space:pre-wrap;overflow-wrap:anywhere}code{color:#a7d5ff}</style><h1>Caption panel review</h1><p>Choose two training captions and three unused captions below. Save the approved selection over panel-selection.json. Review unused images against training references and prior sources for near duplicates. Captions are verbatim; only the custom prompt is editable.</p><main>']
    parts[0]=parts[0].removesuffix("<main>")
    parts.append('<form id="panel"><h2>Choose samples</h2>')
    for i,row in enumerate(selection["samples"]):
        if row["role"]=="custom":
            parts.append('<p><label>Unrelated custom prompt<br><textarea id="custom" rows="5" style="width:95%">'+html.escape(row["prompt"])+'</textarea></label></p>')
            continue
        opts=[]
        for key,source in inventory.items():
            if source["role"]==row["role"]:
                selected=" selected" if key==row["id"] else ""
                opts.append(f'<option value="{html.escape(key)}"{selected}>{html.escape(key+" - "+Path(source["source"]).name)}</option>')
        parts.append(f'<p><label>{row["role"]} {i+1}: <select class="sample" data-role="{row["role"]}">'+ "".join(opts)+'</select></label></p>')
    parts.append("""<p><label><input type="checkbox" id="duplicates" required> I reviewed the selected unused sources for near duplicates.</label></p>
    <p><label><input type="checkbox" id="approved" required> I approve all six prompts.</label></p>
    <button type="submit">Save approved selection</button> <span id="status"></span></form>
    <script>
    document.getElementById('panel').addEventListener('submit',function(e){
      e.preventDefault();
      const samples=Array.from(document.querySelectorAll('.sample'),s=>({role:s.dataset.role,id:s.value}));
      const status=document.getElementById('status');
      const custom=document.getElementById('custom').value;
      if(new Set(samples.map(s=>s.id)).size!==5 || !custom.trim()){status.textContent='Choose five different references and a custom prompt.';return;}
      samples.push({role:'custom',prompt:custom});
      const data={approved:true,near_duplicates_reviewed:true,samples};
      const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
      const a=document.createElement('a');a.href=url;a.download='panel-selection.json';a.click();
      status.textContent='Save or copy the downloaded JSON over panel-selection.json in this review folder.';
    });
    </script><h2>Reference gallery</h2><main>""")
    for id,row in inventory.items():
        with Image.open(row["source"]) as im:
            thumb=ImageOps.exif_transpose(im).convert("RGB"); thumb.thumbnail((480,480)); thumb.save(thumbs/(id+".jpg"),quality=90)
        parts.append(f'<article><h3>{html.escape(id)} · {html.escape(row["role"])}</h3><img src="references/{id}.jpg"><code>{html.escape(Path(row["source"]).name)}</code><p>{html.escape(row["prompt"])}</p></article>')
    parts.append("</main></html>")
    (out/"review.html").write_text("\n".join(parts),encoding="utf-8")

def prepare(parent,images,out):
    r,rows,training=load_parent(parent)
    unused=pool(images,training,excluded_hashes(parent,rows))
    if len(unused)<3: raise ValueError("Need at least three unused unique captioned images")
    inv={**{f"T{i+1:02}":v for i,v in enumerate(training)},**{f"U{i+1:02}":v for i,v in enumerate(unused)}}
    out.mkdir(parents=True,exist_ok=False)
    first=next(iter(inv))
    second=next((k for k,v in inv.items() if v["role"]=="train" and normalized(v["prompt"])!=normalized(inv[first]["prompt"])),None)
    if second is None: raise ValueError("Need two distinct training captions")
    selection={"approved":False,"near_duplicates_reviewed":False,
          "samples":[{"role":"train","id":first},{"role":"train","id":second},
                     *[{"role":"unused","id":f"U{i:02}"} for i in range(1,4)],{"role":"custom","prompt":CUSTOM}]}
    make_review(out,inv,selection)
    write(out/"inventory.json",{"protocol":"caption-panel-v1","parent_sha256":PARENT_SHA,"images":str(images),"sources":inv,
          "reference_hashes":{k:sha(out/"references"/(k+".jpg")) for k in inv}})
    write(out/"panel-selection.json",selection)
    print("Review:",out/"review.html",flush=True)
    print("Edit and approve:",out/"panel-selection.json",flush=True)
    return 0

def keys(m): return [f"{label}--{sample}--{seed}" for label in LABELS for sample in m["prompts"] for seed in m["seeds"]]

def stage(mode,m,out):
    import torch
    sys.path.insert(0,str(ROOT/"src"))
    from fizgig.families.registry import get
    driver=get("krea2").load_driver(); driver.set_options({})
    device=torch.device("cuda")
    if mode=="encode":
        verify(m["te"],m["te_sha256"]); te=driver.load_text_encoder(m["te"],device)
        data={}
        for k,p in m["prompts"].items():
            print("[caption panel] encoding",k,flush=True)
            data[k]=driver.encode_text(te,[p])[0]
        torch.save(data,out/"conditioning.pt")
    elif mode=="render":
        from fizgig.families import quant
        from fizgig.families.lora import FamilyLoRA
        import native_codec as codec
        verify(m["raw"],RAW_SHA)
        verify(out/"conditioning.pt",m["conditioning_sha256"])
        data=torch.load(out/"conditioning.pt",map_location="cpu",weights_only=True)
        if set(data)!=set(m["prompts"]): raise ValueError("conditioning inventory mismatch")
        model,swaps=quant.load_base(driver,m["raw"],device,"bf16",26,supports_backward=False)
        if swaps!=26: raise ValueError("wrong visual swap layout")
        net=FamilyLoRA(model,driver,device=device); expected={k[:-7] for k in codec.ELIGIBLE}
        latents=out/"latents"; latents.mkdir(exist_ok=False)
        for label in LABELS:
            if label!="no_adapter":
                p=m["adapters"][label]; verify(p,m["adapter_sha256"][label])
                values=net.read_file(p)
                if set(values)!=expected or any(v[0]!="lora" or v[1].shape[0]!=32 or not torch.isfinite(v[1]).all() or not torch.isfinite(v[2]).all() for v in values.values()): raise ValueError("invalid adapter")
                del values
                if net.add_file(p,label)!=len(expected) or {k for k,v in net.wrapped.items() if label in v.adapters}!=expected: raise ValueError("incomplete adapter")
            try:
                model.eval(); driver.block_swap_mode(model,inference=True)
                for sample in m["prompts"]:
                    for seed in m["seeds"]:
                        key=f"{label}--{sample}--{seed}"
                        def progress(i,n): print(f"[caption panel] {key} step {i+1}/{n}",flush=True)
                        v=driver.generate(model,data[sample],768,768,steps=20,seed=seed,cfg=1.0,on_step=progress)
                        if v.shape!=(1,16,1,96,96) or not torch.isfinite(v).all(): raise ValueError("invalid latent")
                        torch.save(v.detach().cpu(),latents/(key+".pt"))
            finally:
                driver.block_swap_mode(model,inference=False)
                if label!="no_adapter": net.remove(label)
    elif mode=="decode":
        verify(m["vae"],m["vae_sha256"]); vae=driver.load_vae(m["vae"],device)
        folder=out/"previews"; folder.mkdir(exist_ok=False)
        if set(m["latent_sha256"])!=set(keys(m)): raise ValueError("latent inventory mismatch")
        for k in keys(m):
            p=out/"latents"/(k+".pt"); verify(p,m["latent_sha256"][k])
            v=torch.load(p,map_location="cpu",weights_only=True)
            if v.shape!=(1,16,1,96,96) or not torch.isfinite(v).all(): raise ValueError("invalid decode latent")
            driver.decode(vae,v,768,768).save(folder/(k+".png"))
    else: raise ValueError(mode)

def comparison(out,m):
    parts=['<!doctype html><html><meta charset="utf-8"><title>Caption comparisons</title><style>body{font:16px system-ui;background:#17191d;color:#eee;margin:20px}section{border-bottom:1px solid #555;padding:16px 0}main{display:grid;grid-template-columns:repeat(5,minmax(140px,1fr));gap:10px}img{width:100%;aspect-ratio:1;object-fit:contain}p{white-space:pre-wrap;overflow-wrap:anywhere}figure{margin:0}figcaption{font-size:14px}</style><h1>Phase12 saved LoRAs — caption comparisons</h1><p>Common raw BF16 base, 768 square, seed42, 20 steps, CFG1. References are intended subject/style, not pixel ground truth.</p>']
    for i,(sample,prompt) in enumerate(m["prompts"].items()):
        parts.append(f'<section><h2>{sample} · {m["selection"][i]["role"]}</h2><p>{html.escape(prompt)}</p><main>')
        row=m["selection"][i]
        if row["role"]!="custom": parts.append(f'<figure><img src="../references/{row["id"]}.jpg"><figcaption>Original reference</figcaption></figure>')
        else: parts.append("<div>No reference (custom prompt)</div>")
        for label in LABELS:
            parts.append(f'<figure><img src="previews/{label}--{sample}--42.png"><figcaption>{label}</figcaption></figure>')
        parts.append("</main></section>")
    (out/"comparison.html").write_text("\n".join(parts)+"</html>",encoding="utf-8")

def render(parent,out):
    from filelock import FileLock
    from compression_suite import stream
    r,rows,training=load_parent(parent)
    inv=read(out/"inventory.json"); sel=read(out/"panel-selection.json")
    if inv["protocol"]!="caption-panel-v1" or inv["parent_sha256"]!=PARENT_SHA: raise ValueError("inventory identity mismatch")
    sources=inv["sources"]; excluded=excluded_hashes(parent,rows)
    known={v["source_sha256"]:v for v in training}
    for id,v in sources.items():
        if v["role"]=="train":
            if v!=known.get(v["source_sha256"]): raise ValueError("training reference mismatch")
        elif v["role"]=="unused":
            if v["source_sha256"] in excluded or Path(v["source"]).parent!=Path(inv["images"]) or normalized(v["prompt"]) in {normalized(t["prompt"]) for t in training}: raise ValueError("unused reference overlap")
        else: raise ValueError("unknown role")
    prompts=validate_panel(sel,sources)
    if set(inv["reference_hashes"])!=set(sources): raise ValueError("reference inventory mismatch")
    for row in sel["samples"]:
        if row["role"]!="custom": verify(out/"references"/(row["id"]+".jpg"),inv["reference_hashes"][row["id"]])
    if len({sources[row["id"]]["source_sha256"] for row in sel["samples"] if row["role"]!="custom"})!=5: raise ValueError("duplicate selected source")
    from fit_queue import arg
    template=r["template"]; raw=arg(template,"--dit"); vae=arg(template,"--vae"); te=arg(template,"--text_encoder")
    adapters={k:str(parent/k/"adapter.safetensors") for k in ARMS}
    hashes={k:r["arms"][k]["final_sha256"] for k in ARMS}
    for k,p in adapters.items(): verify(p,hashes[k])
    for p in (raw,vae,te): verify(p,r["model_hashes"][p])
    if r["model_hashes"][raw]!=RAW_SHA: raise ValueError("raw base mismatch")
    dest=out/"render"; dest.mkdir(exist_ok=False)
    m={"raw":raw,"raw_sha256":RAW_SHA,"vae":vae,"vae_sha256":r["model_hashes"][vae],"te":te,"te_sha256":r["model_hashes"][te],
       "adapters":adapters,"adapter_sha256":hashes,"prompts":prompts,"selection":sel["samples"],"seeds":SEEDS}
    report={"status":"running","selection_sha256":sha(out/"panel-selection.json"),"inventory_sha256":sha(out/"inventory.json"),"parent_sha256":PARENT_SHA,"images":{}}
    manifest=dest/"manifest.json"; rp=dest/"caption-panel-report.json"
    write(rp,report)
    try:
        for mode in ("encode","render","decode"):
            write(manifest,m); h=sha(manifest)
            rc=stream([sys.executable,"-u",str(Path(__file__).resolve()),"--out",str(dest),"--stage",mode,"--manifest-sha",h],dest/(mode+".log"),ROOT)
            if rc: raise RuntimeError("caption panel failed: "+mode)
            verify(manifest,h)
            if mode=="encode": m["conditioning_sha256"]=sha(dest/"conditioning.pt")
            if mode=="render": m["latent_sha256"]={k:sha(dest/"latents"/(k+".pt")) for k in keys(m)}
        report["images"]={f"previews/{k}.png":sha(dest/"previews"/(k+".png")) for k in keys(m)}
        verify(out/"panel-selection.json",report["selection_sha256"]); verify(out/"inventory.json",report["inventory_sha256"])
        validate_panel(sel,sources)
        for k,p in adapters.items(): verify(p,hashes[k])
        for row in sel["samples"]:
            if row["role"]!="custom": verify(out/"references"/(row["id"]+".jpg"),inv["reference_hashes"][row["id"]])
        comparison(dest,m)
        report.update(status="completed",recipe=m,manifest_sha256=sha(manifest))
    except BaseException as e:
        report.update(status="interrupted" if isinstance(e,KeyboardInterrupt) else "error",error=str(e)); raise
    finally:
        write(rp,report)
        with zipfile.ZipFile(out/"caption-panel-results.zip","w",zipfile.ZIP_DEFLATED) as z:
            for p in sorted(out.rglob("*")):
                if p.is_file() and p.suffix in (".json",".html",".jpg",".png",".log"): z.write(p,p.relative_to(out).as_posix())
        print("Results:",out/"caption-panel-results.zip",flush=True)
    return 0

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent",type=Path,default=BASE/"q4-expanded-v1/extended-learning-v1")
    p.add_argument("--out",type=Path,default=BASE/"q4-expanded-v1/caption-panel-v1")
    p.add_argument("--images",type=Path)
    g=p.add_mutually_exclusive_group(required=True); g.add_argument("--prepare-only",action="store_true"); g.add_argument("--render",action="store_true"); g.add_argument("--stage",choices=("encode","render","decode"))
    p.add_argument("--manifest-sha")
    a=p.parse_args(); a.out=a.out.resolve(); a.parent=a.parent.resolve()
    if a.stage:
        verify(a.out/"manifest.json",a.manifest_sha); stage(a.stage,read(a.out/"manifest.json"),a.out); return 0
    from filelock import FileLock
    if a.out==a.parent or a.parent in a.out.parents or a.out in a.parent.parents: p.error("separate output required")
    with FileLock(str(a.parent/"phase12.lock"),timeout=0):
        if a.prepare_only:
            if not a.images: p.error("--images required")
            images=a.images.resolve()
            if a.out==images or images in a.out.parents: p.error("output outside image folder required")
            return prepare(a.parent,images,a.out)
        return render(a.parent,a.out)
if __name__=="__main__": sys.exit(main())
