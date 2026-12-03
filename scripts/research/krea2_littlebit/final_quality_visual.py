"""Final seven-prompt, two-seed common BF16 panel; independent recovery CLI."""
import argparse
import html
from pathlib import Path
import sys
from phase11_portable_lora import ROOT,ARMS,RAW_SHA,read,write,sha,verify
from caption_panel import LABELS,keys,stage,normalized,CUSTOM

def validate(m):
    if m["raw_sha256"]!=RAW_SHA or set(m["adapters"])!=set(ARMS) or set(m["adapter_sha256"])!=set(ARMS):
        raise ValueError("invalid final panel model inventory")
    if m["seeds"]!=[42,314] or list(m["prompts"])!=[f"sample{i}" for i in range(1,8)]:
        raise ValueError("invalid final panel recipe")
    prompts=list(m["prompts"].values())
    if any(not isinstance(p,str) or not p.strip() for p in prompts) or len({normalized(p) for p in prompts})!=7 or prompts[-1]!=CUSTOM:
        raise ValueError("invalid final prompts")
    if [r["role"] for r in m["selection"]]!=["train","train","unused","unused","unused","custom","custom"]:
        raise ValueError("invalid final panel selection")
    if any(not isinstance(r.get("id"),str) or not r["id"].isalnum() for r in m["selection"][:5]):
        raise ValueError("invalid reference ID")
    return m

def comparison(out,m):
    parts=['<!doctype html><html><meta charset="utf-8"><title>Final quality comparisons</title><style>body{font:16px system-ui;background:#17191d;color:#eee;margin:20px}section{border-bottom:1px solid #555;padding:16px 0}main{display:grid;grid-template-columns:repeat(5,minmax(140px,1fr));gap:10px}img{width:100%;aspect-ratio:1;object-fit:contain}p{white-space:pre-wrap;overflow-wrap:anywhere}figure{margin:0}figcaption{font-size:14px}</style><h1>Ferwilder final quality comparison</h1><p>Common raw BF16 base, 768 square, 20 steps, CFG1, strength1. References are intended subject/style, not pixel ground truth.</p>']
    for i,(sample,prompt) in enumerate(m["prompts"].items()):
        row=m["selection"][i]
        parts.append(f'<section><h2>{sample} · {html.escape(row["role"])}</h2><p>{html.escape(prompt)}</p>')
        for seed in m["seeds"]:
            parts.append(f'<h3>Seed {seed}</h3><main>')
            if row["role"]!="custom": parts.append(f'<figure><img src="../references/{row["id"]}.jpg"><figcaption>Original reference</figcaption></figure>')
            else: parts.append("<div>No reference (custom prompt)</div>")
            for label in LABELS:
                parts.append(f'<figure><img src="previews/{label}--{sample}--{seed}.png"><figcaption>{label}</figcaption></figure>')
            parts.append("</main>")
        parts.append("</section>")
    (out/"comparison.html").write_text("\n".join(parts)+"</html>",encoding="utf-8")

def run(manifest,out):
    from compression_suite import stream
    m=validate(read(manifest))
    input_sha=sha(manifest)
    for path,h in ((m["raw"],RAW_SHA),(m["te"],m["te_sha256"]),(m["vae"],m["vae_sha256"])):
        verify(path,h)
    for k,p in m["adapters"].items(): verify(p,m["adapter_sha256"][k])
    out.mkdir(parents=True,exist_ok=False)
    report={"status":"running","input_sha256":input_sha,"recipe":{"width":768,"height":768,"steps":20,"cfg":1.0,"strength":1.0,"seeds":m["seeds"]},"images":{}}
    rp=out/"visual-report.json"; current=out/"manifest.json"; write(rp,report)
    try:
        for mode in ("encode","render","decode"):
            write(current,m); h=sha(current)
            rc=stream([sys.executable,"-u",str(Path(__file__).resolve()),"--manifest",str(current),"--out",str(out),"--stage",mode,"--manifest-sha",h],out/(mode+".log"),ROOT)
            if rc: raise RuntimeError("visual stage failed: "+mode)
            verify(current,h)
            if mode=="encode": m["conditioning_sha256"]=sha(out/"conditioning.pt")
            if mode=="render": m["latent_sha256"]={k:sha(out/"latents"/(k+".pt")) for k in keys(m)}
        report["images"]={f"previews/{k}.png":sha(out/"previews"/(k+".png")) for k in keys(m)}
        verify(manifest,input_sha)
        for k,p in m["adapters"].items(): verify(p,m["adapter_sha256"][k])
        comparison(out,m)
        report.update(status="completed",manifest_sha256=sha(current))
    except BaseException as e:
        report.update(status="interrupted" if isinstance(e,KeyboardInterrupt) else "error",error=str(e)); raise
    finally: write(rp,report)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True); p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stage",choices=("encode","render","decode")); p.add_argument("--manifest-sha")
    a=p.parse_args()
    if a.stage:
        verify(a.manifest,a.manifest_sha)
        stage(a.stage,validate(read(a.manifest)),a.out)
    else: run(a.manifest,a.out)
    return 0
if __name__=="__main__": sys.exit(main())
