"""Locked final Ferwildir identity comparison; never launch training.

Known historical batches, not newest-file selection. Provenance is documentary
(the old runs did not record per-source file hashes), not cryptographic proof
of unchanged historical data. Any missing/contradictory record stops the queue.
"""
import csv
import hashlib
import html
import json
import random
from pathlib import Path
import toml

PAIR="ferwildir-compare-20261211-053755-f805a4"
FORGE="ferwildir-accumulation-20261211-123203-5676e0"
MUON_EPOCH=4  # preselected before the locked grid, based on prior endpoint review
SEEDS=(8421,19037,41609,73183)
CONTEXTS=(
 "anthro wolf male, solo, head and shoulders, looking over shoulder, warm window light",
 "anthro wolf male, solo, full body, sitting on a stone bench, autumn park",
 "anthro wolf male, solo, running across a snowy field, dynamic side view",
 "anthro wolf male, solo, reading a book in a library, seated, three quarter view",
 "anthro wolf male, solo, wearing a raincoat, standing at a bus stop, rainy evening",
 "anthro wolf male, solo, surprised expression, close-up, neutral gray backdrop",
 "anthro wolf male, solo, kneeling to tie a shoelace, indoor gym, low angle",
 "anthro wolf male, solo, carrying groceries in a market, full body, daylight",
)
ARMS=("base","muon","forge")
# Two exact trigger-off counterparts; no palette/markings in any caption.
OFF=(0,4)
HOLDOUT_NAMES={"image (144)","image (164)","image (174)","image (185)"}

def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))

def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""): h.update(b)
    return h.hexdigest()

def one(paths,label):
    found=list(dict.fromkeys(p.resolve() for p in paths if p.is_file()))
    if len(found)!=1:
        raise ValueError(f"Expected one {label}; found {len(found)}. Restore the original research files (not a new run).")
    return found[0]

def same(a,b):
    return Path(a).resolve()==Path(b).resolve()

def dataset_record(path):
    d=toml.loads(Path(path).read_text(encoding="utf-8-sig"))
    g=d["general"]; ds=d["datasets"]
    if len(ds)!=1 or g.get("num_repeats")!=1 or g.get("batch_size")!=1 or list(g.get("resolution",[]))!=[704,704]:
        raise ValueError("Historical dataset layout differs from the locked pilot")
    hold=read_json(g["holdout_file"])
    paths=hold.get("paths") or []
    if not paths:
        # Successful training returns held images and empties paths. Recover
        # ONLY from the recorded returned names and original dataset folder.
        returned=hold.get("returned") or []
        if len(returned)!=4 or {Path(x).stem for x in returned}!=HOLDOUT_NAMES:
            raise ValueError("Historical returned holdout names differ")
        # Returned names document the historical split even if the images
        # or dataset folder subsequently moved. Resolve references separately.
        paths=returned
    if len(paths)!=4 or {Path(x).stem for x in paths}!=HOLDOUT_NAMES:
        raise ValueError("Historical holdout split differs from the locked pilot")
    return Path(ds[0]["image_directory"]).resolve(),{Path(x).stem for x in paths}

def provenance(root,dataset_dir,selected_folder):
    root=Path(root); dataset_dir=Path(dataset_dir)
    muon_name=PAIR+"-muon"
    muon_dirs=[root/muon_name,root/PAIR/"muon"]
    forge_dir=root/FORGE/"accumulation"
    fr=forge_dir/"latent-forge-accumulation-report.json"
    if not fr.is_file(): raise ValueError(f"Missing original Forge report: {fr}")
    f=read_json(fr); c=f["config"]
    if f.get("status")!="completed" or f.get("accepted_count")!=3 or c.get("name")!=FORGE+"-accumulation":
        raise ValueError("Expected the completed three-correction accumulation run")
    forge=Path(f["final_checkpoint"]).resolve()
    if not forge.is_file() or forge.parent!=forge_dir.resolve():
        raise ValueError("Missing original cumulative final adapter; no substitute is selected")
    muon=one([d/(muon_name+f"-{MUON_EPOCH:06d}.safetensors") for d in muon_dirs],"predeclared Muon-ME epoch 4 checkpoint")
    from safetensors import safe_open
    with safe_open(str(muon),framework="pt",device="cpu") as sf:
        md=sf.metadata() or {}
    if ("muon" not in md.get("ss_optimizer","").lower() or md.get("ss_epoch")!=str(MUON_EPOCH)
        or "krea2" not in md.get("ss_network_module","").lower()
        or float(md.get("ss_network_dim",0))!=32 or float(md.get("ss_network_alpha",0))!=32):
        raise ValueError("Muon-ME checkpoint metadata does not match the predeclared control")
    with safe_open(str(forge),framework="pt",device="cpu") as sf:
        fm=sf.metadata() or {}
        if fm.get("ss_training_method")!="latent_forge_readout_research":
            raise ValueError("Forge checkpoint is not a Latent Forge export")
    mt=one([dataset_dir/(muon_name+"_web.toml")]+[d/(muon_name+"_web.toml") for d in muon_dirs],"Muon-ME dataset TOML")
    rt=one([root/(PAIR+"-readout")/"latent-forge-real-report.json",root/PAIR/"readout"/"latent-forge-real-report.json"],"original paired readout report")
    r=read_json(rt)
    if r.get("status")!="completed": raise ValueError("Original paired run record incomplete")
    rc=r["config"]
    for key in ("raw","archive","vae","te"):
        if not same(c[key],rc[key]) or not Path(c[key]).is_file():
            raise ValueError(f"Original paired and cumulative {key} differ or are missing")
    df,hf=dataset_record(c["dataset_config"]); dm,hm=dataset_record(mt)
    # Training is finished. Compare recorded source IDs, not live folder
    # selections or absolute paths (e.g. original vs resized copies).
    if hf!=hm or hf!={Path(x).stem for x in c["holdout_paths"]}:
        raise ValueError("Historical Muon-ME and Forge holdout IDs differ")
    if {Path(x).stem for x in rc["holdout_paths"]}!=hf:
        raise ValueError("Original paired holdout IDs differ from cumulative holdout")
    fs={x for group in f["splits"].values() for x in group}
    if len(fs)!=28 or fs!=set(r["train_sources"]):
        raise ValueError("Recorded paired/cumulative source inventories differ")
    # Current dataset contents are irrelevant to inference. Prefer original
    # reference paths; only look for the four known names in recorded folders
    # and the selected folder if a reference was moved. Do not retrain.
    warnings=[]
    if df!=dm:
        warnings.append("Historical dataset folder paths differ; matched holdout/source IDs, not file bytes.")
    selected=Path(selected_folder).resolve() if selected_folder else None
    if selected!=df:
        warnings.append("Current dataset selection differs from the original; ignored for inference.")
    refs=[]
    for original in sorted(c["holdout_paths"]):
        p=Path(original)
        if not p.is_file():
            folders=list(dict.fromkeys(x for x in (df,dm,selected) if x is not None and x.is_dir()))
            matches=[q for folder in folders for q in folder.iterdir() if q.is_file() and q.stem==p.stem and q.suffix.lower() in (".png",".jpg",".jpeg",".webp",".bmp")]
            try:
                p=one(matches,f"reference {p.stem}")
            except ValueError as exc:
                warnings.append(str(exc)+"; supply the original reference separately before scoring.")
                continue
            warnings.append(f"Reference {p.stem} recovered from a different location; historical bytes unverified.")
        refs.append(str(p.resolve()))
    if len(refs)!=4:
        warnings.append("Reference gallery incomplete; do not score until the original reference images are available.")
    # Historical paired configuration establishes the planned base. It is not
    # a per-checkpoint historical byte hash; retain that limitation explicitly.
    return dict(raw=c["raw"],archive=c["archive"],vae=c["vae"],te=c["te"],
        muon=str(muon),forge=str(forge),muon_metadata=md,forge_metadata=fm,
        records=[str(fr),str(rt),str(mt),c["dataset_config"]],
        references=refs,train_sources=sorted(fs),provenance_warnings=warnings,
        provenance_limit="Matched historical batch records, checkpoint metadata and recorded source IDs; no historical per-source or Muon base byte hashes. Old holdouts are reference examples, not fresh independent validation.")

def panel():
    rows=[]
    for i,context in enumerate(CONTEXTS):
        for seed in SEEDS:
            rows.append(dict(family=i+1,kind="target",seed=seed,prompt="Ferwildir, "+context))
            if i in OFF: rows.append(dict(family=i+1,kind="off",seed=seed,prompt=context))
    return rows

def blind_manifest():
    rows=[]
    rng=random.Random(932018)
    for pair,row in enumerate(panel(),1):
        order=list(ARMS);rng.shuffle(order)
        for i,arm in enumerate(order):
            rows.append(dict(row,pair=pair,arm=arm,id=f"P{pair:02d}-{chr(65+i)}"))
    return rows

def make_plan(values,python,repo_dir,dataset_dir,image_folder):
    from fizgig.families.launch import LaunchPlan,Stage
    plan=LaunchPlan()
    try:
        out=Path(values["LORA_OUTPUT_DIR"]).resolve()
        # New output is root / unique batch / identity; prior batches are siblings.
        p=provenance(out.parent.parent,dataset_dir,image_folder)
        cfg=dict(p,output=str(out),width=768,height=768,steps=32,cfg=1.,swap=26,
                 manifest=blind_manifest())
        cp=out/"identity-config.json"
        plan.dirs.append(str(out))
        plan.files.append((str(cp),json.dumps(cfg,indent=2)))
        plan.stages.append(Stage("Latent Forge locked identity comparison",[python,"-u",str(Path(repo_dir)/"checks"/"run_latent_forge_identity.py"),str(cp)]))
        plan.console.append("Locked existing Muon-ME epoch 4 and Forge final adapter. Historical records agree; historical source bytes cannot be independently recovered.")
        plan.console.extend("[identity provenance] "+w for w in p["provenance_warnings"])
        plan.console.append("Inference only: 96 target + 24 trigger-off images; three exported arms, matched seeds, no training or cache changes.")
    except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
        plan.problems.append(str(exc))
    return plan

def scoring_files(out,manifest,references=()):
    """Blind HTML and CSV expose only pair labels; key is in separate folder."""
    out=Path(out)
    public=out/"blind"; public.mkdir(exist_ok=True)
    with (public/"scores.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["id","family","kind","seed","identity_0_or_1","adherence_0_or_1","near_copy_0_or_1","notes"])
        for row in manifest: w.writerow([row[k] for k in ("id","family","kind","seed")]+["","","",""])
    parts=["<!doctype html><meta charset=utf-8><title>Blind Ferwildir comparison</title><style>body{font:16px system-ui;background:#151515;color:#eee;margin:24px}section{margin:24px 0}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}img{width:100%;height:auto}figure{margin:0}p{max-width:90ch}</style>",
        "<h1>Blind identity comparison</h1><p>Use character references chosen before reviewing the grid. Rate identity and prompt adherence independently (1=clear pass, 0=fail or ambiguous); mark near-copies. For trigger-off images, identity=1 means leakage, not success. Record scores.csv before opening the private key. Group seeds by prompt family.</p>"]
    if references:
        from PIL import Image
        refs=public/"references"; refs.mkdir(exist_ok=False)
        parts.append("<h2>Historical identity references</h2><p>These four were previously held out of training but have informed earlier research; they are not a new independent test set.</p><div class='grid'>")
        for i,p in enumerate(references):
            name=f"reference-{i+1}.png"
            with Image.open(p) as im:
                image=im.convert("RGB"); image.info.clear(); image.thumbnail((768,768)); image.save(refs/name)
            parts.append(f'<figure><img src="references/{name}"><figcaption>Reference {i+1}</figcaption></figure>')
        parts.append("</div>")
    for pair in sorted({r["pair"] for r in manifest}):
        group=[r for r in manifest if r["pair"]==pair];r=group[0]
        parts.append(f'<section><h2>Pair {pair:02d} · {r["kind"]} · seed {r["seed"]}</h2><p>{html.escape(r["prompt"])}</p><div class="grid">')
        for row in group:
            i=row["id"];parts.append(f'<figure><img loading="lazy" src="images/{i}.png"><figcaption>{i}</figcaption></figure>')
        parts.append("</div></section>")
    (public/"index.html").write_text("\n".join(parts),encoding="utf-8")
