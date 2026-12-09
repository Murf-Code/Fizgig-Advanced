"""Build matched ordinary dataset controls from a verified TCR export.

No trainer invocation or source modifications. Destination must be a new
directory outside the prepared export. Output contains ordinary files only.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

def sha(p):
    if not p.is_file() or p.is_symlink():
        raise ValueError("Missing or nonregular file: "+str(p))
    return hashlib.sha256(p.read_bytes()).hexdigest()

def name(s):
    if not isinstance(s,str) or Path(s).name!=s or "/" in s or "\\" in s or s in ("",".",".."):
        raise ValueError("Invalid manifest name")
    return s

def controls(prepared,output):
    root=Path(prepared).resolve()
    dest=Path(output).resolve()
    if dest==root or root in dest.parents or dest in root.parents or dest.exists():
        raise ValueError("Use new separate output directory")
    train=root/"train";meta=root/"tcr"
    ready=json.loads((root/"READY.json").read_text(encoding="utf-8"))
    if ready.get("schema")!="tcr-ready-v1":
        raise ValueError("Invalid READY")
    for file,key in (("manifest.json","manifestSha256"),("plan.json","planSha256"),("caption-schedule.json","scheduleSha256")):
        if sha(meta/file)!=ready[key]:raise ValueError("Changed metadata")
    manifest=json.loads((meta/"manifest.json").read_text(encoding="utf-8"))
    original={r["source"]:r for r in manifest["originals"] if r["split"]=="train"}
    expected={}
    def add(file,digest):
        file=name(file)
        if file in expected:raise ValueError("Duplicate filename")
        expected[file]=digest
    for file,r in original.items():
        add(file,r["imageSha256"]);add(Path(file).stem+".txt",r["captionSha256"])
        if r["mask"]:add(r["mask"]["file"],r["mask"]["sha256"])
    for r in manifest["variants"]:
        if r["source"] not in original:raise ValueError("Unknown derivative source")
        add(r["image"],r["imageSha256"]);add(r["caption"],r["captionSha256"])
        if r["mask"]:add(r["mask"],r["maskSha256"])
    if {p.name for p in train.iterdir()}!=set(expected) or any(sha(train/f)!=h for f,h in expected.items()):
        raise ValueError("Prepared dataset changed")
    dest.mkdir()
    try:
        arms={a:dest/a for a in ("A-baseline","B-full-caption-repeats","C-targeted-caption-repeats","D-augmented-targeted")}
        for folder in arms.values():folder.mkdir()
        def copy(file,folder,target=None):
            out=folder/name(target or file)
            if out.exists():raise ValueError("Output collision")
            shutil.copyfile(train/name(file),out)
        for file,r in original.items():
            for folder in arms.values():
                copy(file,folder);copy(Path(file).stem+".txt",folder)
                if r["mask"]:copy(r["mask"]["file"],folder)
        for r in manifest["variants"]:
            source=r["source"];s=original[source]
            # Preserve original encoding/extension on ordinary duplicate
            # controls. Never write JPEG bytes under a PNG filename.
            derivative=Path(r["image"]).stem+Path(source).suffix
            for key in ("B-full-caption-repeats","C-targeted-caption-repeats"):
                folder=arms[key];copy(source,folder,derivative)
                copy(Path(source).stem+".txt" if key.startswith("B-") else r["caption"],folder,Path(derivative).stem+".txt")
                if s["mask"]:copy(s["mask"]["file"],folder,Path(derivative).stem+"-masklabel.png")
            folder=arms["D-augmented-targeted"]
            copy(r["image"],folder);copy(r["caption"],folder)
            if r["mask"]:copy(r["mask"],folder)
        result={"schema":"tcr-experiment-controls-v1","readySha256":sha(root/"READY.json"),
                "sourceEntries":len(original),"matchedAdditions":len(manifest["variants"]),
                "derivativeSources":[r["source"] for r in manifest["variants"]],
                "arms":{key:len(original)+(0 if key.startswith("A-") else len(manifest["variants"])) for key in arms},
                "mode":"dataset-controls-only","trainingExecuted":False}
        with open(dest/"experiment.json","x",encoding="utf-8") as f:json.dump(result,f,indent=2)
        return result
    except BaseException:
        shutil.rmtree(dest)
        raise

if __name__=="__main__":
    print(json.dumps(controls(*sys.argv[1:]),indent=2))
