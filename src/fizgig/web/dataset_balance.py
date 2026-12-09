"""Native Dataset Balance materialization. Browser plans; Python validates and writes.

No external JS runtime, subprocess, caller-selected output path, or source writes.
The trainer independently validates the immutable prepared inventory on admission.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import base64
import io
import random
import tempfile
import importlib.util
import json
from pathlib import Path
import re
import shutil
import threading
import uuid
from contextlib import nullcontext

_lock = threading.Lock()
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".avif", ".jxl"}


def busy():
    return _lock.locked()


def validated_settings(key, value):
    """Bound the persisted UI settings; never persist a review, file contents or plan."""
    if not isinstance(key,str) or not key or len(key)>4096 or not isinstance(value,dict):
        raise ValueError("Invalid Dataset Balance settings")
    clean={}
    for k,lo,hi in (("rep",0,100),("sup",0,100),("epochs",1,100),("slots",1,32)):
        v=value.get(k)
        if type(v) is not int or not lo<=v<=hi:
            raise ValueError("Invalid Dataset Balance setting: "+k)
        clean[k]=v
    for k in ("exposure","contrast","crop","rotation","jitter","flip"):
        if type(value.get(k)) is not bool:
            raise ValueError("Invalid Dataset Balance augmentation setting")
        clean[k]=value[k]
    marks=value.get("marks")
    if not isinstance(marks,list) or len(marks)>10000:
        raise ValueError("Invalid Dataset Balance tag marks")
    pairs={}
    for pair in marks:
        if not isinstance(pair,list) or len(pair)!=2 or pair[1] not in ("boost","suppress"):
            raise ValueError("Invalid Dataset Balance tag mark")
        tag=_norm(pair[0])
        if len(tag)>512:
            raise ValueError("Tag is too long")
        pairs[tag]=pair[1]
    clean["marks"]=[list(p) for p in pairs.items()]
    overrides=value.get("overrides",[])
    if not isinstance(overrides,list) or len(overrides)>10000:
        raise ValueError("Invalid exposure overrides")
    manual={}
    for pair in overrides:
        if (not isinstance(pair,list) or len(pair)!=2 or type(pair[1]) is not int or
                not 0<=pair[1]<=9007199254740991 or _norm(pair[0]) not in pairs):
            raise ValueError("Invalid exposure override")
        manual[_norm(pair[0])]=pair[1]
    clean["overrides"]=[list(p) for p in manual.items()]
    return key,clean


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _name(n):
    if (not isinstance(n, str) or not n or n in (".", "..") or
            re.search(r'[<>:"/\\|?*\x00-\x1f]', n) or n.endswith((".", " ")) or
            re.match(r"^(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)", n, re.I)):
        raise ValueError("Unsafe flat filename")
    return n


def _norm(tag):
    if not isinstance(tag, str) or not tag.strip() or any(c in tag for c in ",\r\n"):
        raise ValueError("Expected atomic tag")
    return " ".join(tag.strip().lower().replace("_", " ").split())


def _stable(p):
    if p.is_symlink() or not p.is_file():
        raise ValueError("Expected regular file: " + p.name)
    a = p.stat()
    b = p.read_bytes()
    c = p.stat()
    ident = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    if p.is_symlink() or ident(a) != ident(c) or len(b) != a.st_size:
        raise ValueError("Source changed during read: " + p.name)
    return b


def _index(folder):
    out = {}
    for p in folder.iterdir():
        key = p.name.lower()
        if key in out or p.is_symlink():
            raise ValueError("Duplicate filename or symlink: " + p.name)
        out[key] = p
    return out


def _mask(n):
    return Path(n).stem + "-masklabel.png"


def _write(p, b):
    with p.open("xb") as out:
        out.write(b)
    return _sha(b)


def _json(p, obj):
    return _write(p, (json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8"))


def _augment_module(repo, name="augment"):
    path = Path(repo) / "scripts" / "research" / "tcr" / (name+".py")
    spec = importlib.util.spec_from_file_location("_fizgig_balance_"+name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Dataset Balance augmentation module is missing")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _caption_tags(text):
    tags,seen=[],set()
    for part in re.split(r"[,\r\n]+",text):
        tag=part.strip()
        if not tag:
            continue
        key=_norm(tag)
        if key not in seen:
            seen.add(key)
            tags.append(tag)
    return tags


def _inventory(source, rows):
    index = _index(source)
    masks = index.get("masks")
    if any(p.is_dir() and p != masks for p in index.values()) or (masks and not masks.is_dir()):
        raise ValueError("Dataset Balance needs a flat still-image folder")
    mask_index = _index(masks) if masks else {}
    actual = {p.name for p in index.values() if p.suffix.lower() in IMAGE_EXT and
              not p.stem.lower().endswith("-masklabel")}
    records, stems, groups = {}, set(), {}
    for r in rows:
        n = _name(r["id"])
        stem = Path(n).stem.lower()
        if n not in actual or n in records or stem in stems:
            raise ValueError("Missing or duplicate reviewed image: " + n)
        stems.add(stem)
        split, group = r.get("split", "train"), r.get("group")
        if split not in ("train", "holdout", "excluded") or not isinstance(group, str) or not group.strip():
            raise ValueError("Invalid source review: " + n)
        if split != "excluded":
            if groups.setdefault(group, split) != split:
                raise ValueError("Source group crosses holdout boundary")
        rec = dict(row=r, split=split, group=group, image=index[n.lower()])
        records[n] = rec
        if split == "excluded":
            continue
        caption = index.get(stem + ".txt")
        if caption is None:
            raise ValueError("Missing caption: " + n)
        cb = _stable(caption)
        # Match Caption Workbench's decoder, using the same stable bytes
        # already captured for source identity validation.
        if cb[:2] in (b"\xff\xfe",b"\xfe\xff"):
            text=cb.decode("utf-16",errors="replace").strip()
        else:
            try:
                text=cb.decode("utf-8-sig").strip()
            except UnicodeDecodeError:
                text=cb.decode("cp1252",errors="replace").strip()
        if split == "train":
            tags = r["tags"]
            if (not isinstance(tags,list) or not 1<=len(tags)<=256 or
                    text!=r.get("sourceCaption",", ".join(tags)) or _caption_tags(text)!=tags):
                raise ValueError("Caption changed after preview: " + n)
            keys = [_norm(t) for t in tags]
            optional = {_norm(t) for t in r.get("optionalTags", [])}
            if len(set(keys)) != len(keys) or not optional <= set(keys):
                raise ValueError("Invalid optional tags: " + n)
            rec.update(keys=keys, labels=dict(zip(keys, tags)), optional=optional, core=set(keys)-optional | {keys[0]})
        a, b = index.get(_mask(n).lower()), mask_index.get(_mask(n).lower())
        if a and b:
            raise ValueError("Ambiguous mask: " + n)
        rec.update(caption=caption, caption_bytes=cb, mask=a or b)
    if set(records) != actual:
        raise ValueError("Image missing from reviewed manifest")
    return records


def _validate(records, opts, plan, legacy, pool):
    """Check the browser's result against the source review, count limits,
    protected tags, actual caption text, pool slots and epoch identities.
    No arbitrary paths or unreviewed additions are accepted from the client.
    """
    train = {n:r for n,r in records.items() if r["split"] == "train"}
    n = len(train)
    if not n:
        raise ValueError("No training images")
    epochs, slots = opts["epochs"], opts["suppression"]["maxVariants"]
    strength, sup = opts["plan"]["strength"], opts["suppression"]["strength"]
    if (type(epochs) is not int or not 1 <= epochs <= 100 or type(slots) is not int or not 1 <= slots <= 32 or
        any(type(v) is not int or not 0 <= v <= 100 for v in (strength, sup))):
        raise ValueError("Invalid Dataset Balance limits")
    target = {_norm(t) for t in opts["plan"]["targetTags"]}
    suppressed = {_norm(t) for t in opts["suppression"]["tags"]}
    if target & suppressed or opts["suppression"].get("scope") != "prepared-all" or opts["suppression"].get("reserveEmpty"):
        raise ValueError("Invalid Dataset Balance tag assignment")
    def exposure_map(raw, allowed):
        if not isinstance(raw,list) or len(raw)>10000:
            raise ValueError("Invalid exposure targets")
        result={}
        for pair in raw:
            if (not isinstance(pair,list) or len(pair)!=2 or type(pair[1]) is not int or
                    not 0<=pair[1]<=9007199254740991 or _norm(pair[0]) not in allowed):
                raise ValueError("Invalid exposure target")
            result[_norm(pair[0])]=pair[1]
        return result
    boosts=exposure_map(opts["plan"].get("boostTargets",[]),target)
    suppress_targets=exposure_map(opts["suppression"].get("exposureTargets",[]),suppressed)
    released=set(opts["suppression"].get("releaseFirstTags",[]))
    if released != set(opts["plan"].get("releaseFirstTags",[])) or not released <= set(suppress_targets):
        raise ValueError("Invalid first-tag override")
    for r in train.values():
        if len(r["keys"])>1 and r["keys"][0] in released and r["keys"][0] in r.get("optional",set()):
            r["core"]=r["core"]-{r["keys"][0]}
    adds = plan["additions"]
    max_tag_mode=opts["plan"].get("budgetMode")=="max-tag"
    if max_tag_mode:
        counts=Counter(t for r in train.values() for t in r["keys"])
        maximum=max(counts.values(),default=0)
        requested=maximum*strength//100
        if any(v<counts[t] for t,v in boosts.items()) or any(v>counts[t] for t,v in suppress_targets.items()):
            raise ValueError("Exposure target does not match selected action")
        if boosts:
            requested=min(maximum,(requested if target-set(boosts) else 0)+sum(v-counts[t] for t,v in boosts.items()))
        eligible=any(r["row"].get("eligible") is True and target.intersection(r["keys"]) for r in train.values())
        if (plan.get("maximumBudget")!=maximum or plan.get("requested")!=requested or
                (not boosts and len(adds)!=(requested if eligible else 0)) or
                (boosts and (len(adds)>requested or not eligible and len(adds)))):
            raise ValueError("Invalid maximum-tag repetition budget")
    else:
        requested=(n*20//100)*strength//100
    if (plan.get("schema") != "tcr-pretraining-plan-v1" or plan["baseline"] != n or
        plan["allocated"] != len(adds) or len(adds) > requested):
        raise ValueError("Invalid repetition budget")
    if (pool.get("schema") != "tcr-unified-pool-v1" or pool.get("reserveEmpty") or
        pool["epochs"] != epochs or pool["maxVariants"] != slots or pool["strength"] != sup or
        set(pool["selected"]) != suppressed or len(pool["entries"]) != n+len(adds) or
        (n+len(adds))*epochs > 1500000):
        raise ValueError("Invalid caption pool")
    if (legacy.get("schema") != "tcr-caption-schedule-v1" or legacy["epochs"] != epochs or
        legacy["entries"] != len(adds) or legacy["seed"] != pool["seed"] or
        len(legacy["snapshots"]) != epochs):
        raise ValueError("Invalid repetition schedule")
    expect = {"original:"+name:(name, r["keys"], r["core"]) for name,r in train.items()}
    group_counts = Counter()
    for i,a in enumerate(adds,1):
        name = a["source"]
        r = train.get(name)
        if r is None or r["row"].get("eligible") is not True or a["target"] not in target:
            raise ValueError("Unapproved repetition")
        group_counts[r["group"]] += 1
        if not max_tag_mode and group_counts[r["group"]] > 2:
            raise ValueError("Source repetition cap exceeded")
        keys = a["tags"]
        if max_tag_mode and not (target & set(r["keys"])) <= set(keys):
            raise ValueError("Repetition removed selected boost tag")
        core = r["core"] | {a["target"]} | (set(keys) & target)
        if not core <= set(keys) <= set(r["keys"]) or len(set(keys)) != len(keys):
            raise ValueError("Repetition removed protected tags")
        expect[f"derived:{i:06d}"] = name, keys, core
    entries = {}
    for e in pool["entries"]:
        ident = e["id"]
        if ident not in expect or ident in entries:
            raise ValueError("Unexpected prepared caption entry")
        name, base, core = expect[ident]
        r = train[name]
        variants = e["variants"]
        if (e["source"] != name or e["baseTags"] != base or
            e["kind"] != ("original" if ident.startswith("original:") else "derived") or
            not 1 <= len(variants) <= slots or variants[0]["tags"] != base):
            raise ValueError("Invalid base caption entry")
        texts = set()
        for v in variants:
            keys = v["tags"]
            if not keys or len(set(keys)) != len(keys) or not core <= set(keys) <= set(r["keys"]):
                raise ValueError("Caption removed protected tags")
            if ident.startswith("original:") and (set(base)-set(keys) - suppressed or
                    set(keys)-set(base) or (r["row"].get("eligible") is not True and keys != base)):
                raise ValueError("Unreviewed suppression")
            text = ", ".join(r["labels"][k] for k in keys)
            if v["caption"] != text or text in texts:
                raise ValueError("Invalid or duplicate caption variation")
            texts.add(text)
        entries[ident] = e
    if set(entries) != set(expect) or len(pool["snapshots"]) != epochs:
        raise ValueError("Incomplete caption inventory")
    for i, ep in enumerate(pool["snapshots"],1):
        a = ep["assignment"]
        if ep["epoch"] != i or len(a) != len(entries) or any(
            type(k) is not int or not 0 <= k < len(e["variants"]) for k,e in zip(a,pool["entries"])):
            raise ValueError("Invalid epoch assignment")
    for i, a in enumerate(adds,1):
        v = legacy["snapshots"][0]["entries"][i-1]
        e = entries[f"derived:{i:06d}"]
        if (v["id"] != f"tcr_{i:06d}" or v["source"] != a["source"] or
                v["target"] != a["target"] or v["caption"] != e["variants"][0]["caption"]):
            raise ValueError("Inconsistent derived base caption")
    return entries


def _operations(opts):
    mode = opts["mode"]
    if mode not in ("control", "photometric", "combined"):
        raise ValueError("Unsupported Dataset Balance preparation mode")
    photo = opts.get("photometric", {})
    geo = opts.get("geometry", {})
    flags = {k: photo.get(k,False) for k in ("exposure","contrast")}
    flags.update({k: geo.get(k,False) for k in ("crop","rotation","jitter")})
    flags["flip"] = opts.get("flip",False)
    if any(type(v) is not bool for v in flags.values()):
        raise ValueError("Invalid augmentation selection")
    if mode == "control" and any(flags.values()):
        raise ValueError("Control mode cannot augment")
    if mode == "photometric" and (not (flags["exposure"] or flags["contrast"]) or
                                   any(flags[k] for k in ("crop","rotation","jitter","flip"))):
        raise ValueError("Invalid photometric selection")
    if mode == "combined" and not any(flags.values()):
        raise ValueError("Select at least one augmentation")
    return flags


class _Transform:
    """One deterministic candidate pipeline; identical for Preview and Apply.

    A refused transform leaves the previous valid image/mask pair intact and is
    counted explicitly. Never substitute an unreviewed operation.
    """
    def __init__(self, repo, opts):
        self.repo = repo
        self.flags = _operations(opts)
        self.aug = _augment_module(repo) if any(self.flags.values()) else None
        self.detector = None
        self.detector_identity = None
        self.detector_error = None

    def _ocr(self):
        if self.detector is None and self.detector_error is None:
            try:
                from fizgig.user_data import user_file
                mod = _augment_module(self.repo,"text_detector")
                self.detector = mod.TextDetector(mod.ensure_model(user_file("models/tcr-ppocr-v5-mobile.onnx")))
                self.detector_identity = mod.MODEL_SHA, mod.RECIPE
            except Exception as e:
                self.detector_error = "Text detector unavailable: " + str(e)
        return self.detector

    def candidate(self, source, mask, row, index, seed, work):
        current, cmask = source, mask
        applied, skipped, details = [], [], {}
        flags = self.flags
        geometry = [k for k in ("crop","rotation","jitter") if flags[k]]
        if geometry:
            # Rotation/jitter necessarily crop valid content. The UI states
            # this explicitly; approval covers the protected central region.
            if row.get("centerSafe") is not True:
                skipped.extend((k,"Protected central region not reviewed") for k in geometry)
            else:
                operations = list(dict.fromkeys(["crop", *geometry]))
                approval = {"imageSha256":_sha(_stable(source)),
                            "maskSha256":_sha(_stable(mask)) if mask else None,
                            "regions":[[.12,.12,.88,.88]],"operations":operations}
                target, target_mask = work/"geometry.png", work/"geometry-mask.png" if mask else None
                try:
                    info = self.aug.geometric(source,target,index,seed,approval,mask,target_mask)
                    current,cmask = target,target_mask
                    applied.extend(operations)
                    details["geometry"] = info
                except ValueError as e:
                    skipped.extend((k,str(e)) for k in geometry)
        if flags["flip"]:
            if random.Random((int(seed)<<32)^int(index)^0xF11F).random() >= .5:
                skipped.append(("flip","Random draw: no flip"))
            elif row.get("mirrorSafe") is not True:
                skipped.append(("flip","Text-free and mirror-safe content not reviewed"))
            elif any(re.search(r"\b(text|signature|watermark|logo|lettering|left|right|asymmetr\w*|writing|speech bubble)\b",_norm(t)) for t in row["tags"]):
                skipped.append(("flip","Caption indicates text or asymmetry"))
            elif self._ocr() is None:
                skipped.append(("flip",self.detector_error))
            else:
                original_record = self.detector.scan(source)
                if (original_record.get("status")!="clear" or original_record.get("regions") or
                        original_record.get("imageSha256") != _sha(_stable(source)) or
                        (original_record.get("modelSha256"),original_record.get("recipe")) != self.detector_identity):
                    skipped.append(("flip","Text detected, uncertain or unavailable"))
                else:
                    approval={"imageSha256":_sha(_stable(current)),
                              "maskSha256":_sha(_stable(cmask)) if cmask else None,
                              "textFreeReviewed":True,"mirrorSafeReviewed":True}
                    target,target_mask=work/"flip.png",work/"flip-mask.png" if cmask else None
                    try:
                        info=self.aug.reviewed_flip(current,target,approval,self.detector,cmask,target_mask,
                                                    evidence_identity=self.detector_identity)
                        current,cmask=target,target_mask
                        applied.append("flip")
                        details["flip"]=info
                    except ValueError as e:
                        skipped.append(("flip",str(e)))
        photo=[k for k in ("exposure","contrast") if flags[k]]
        if photo:
            if row.get("photometricApproved") is not True:
                skipped.extend((k,"Photometric repeat not approved") for k in photo)
            else:
                target=work/"photo.png"
                try:
                    info=self.aug.augment(current,target,index,seed,exposure=flags["exposure"],
                                          contrast_enabled=flags["contrast"])
                    current=target
                    applied.extend(photo)
                    details["photometric"]=info
                except ValueError as e:
                    skipped.extend((k,str(e)) for k in photo)
        return current,cmask,{"mode":"combined" if applied else "control","flip":"flip" in applied,
                             "applied":applied,"skipped":[{"operation":k,"reason":v} for k,v in skipped],
                             **details}


def _proof(name, source, mask, candidate, candidate_mask, outcome):
    return {"source":name,"sourceSha256":_sha(_stable(source)),
            "sourceMaskSha256":_sha(_stable(mask)) if mask else None,
            "imageSha256":_sha(_stable(candidate)),
            "maskSha256":_sha(_stable(candidate_mask)) if candidate_mask else None,
            "applied":outcome["applied"],"skipped":[r["operation"] for r in outcome["skipped"]]}


def _proof_digest(proofs):
    return _sha(json.dumps(proofs,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode("utf-8"))


def _thumb(path):
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im)
        if "A" in im.mode or "transparency" in im.info:
            bg=Image.new("RGBA",im.size,"white");bg.alpha_composite(im.convert("RGBA"));im=bg.convert("RGB")
        else:
            im=im.convert("RGB")
        im.thumbnail((360,360))
        out=io.BytesIO();im.save(out,format="JPEG",quality=82)
    return "data:image/jpeg;base64,"+base64.b64encode(out.getvalue()).decode("ascii")


def _request(recipe):
    if not isinstance(recipe, dict) or recipe.get("schema") != "tcr-workbench-recipe-v2":
        raise ValueError("Invalid native Dataset Balance recipe")
    raw = recipe.get("sourceFolder")
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Choose a source dataset")
    source = Path(raw).resolve(strict=True)
    if not source.is_dir() or source == source.parent:
        raise ValueError("Choose a non-root dataset folder")
    if source.name=="train" and (source.parent/"READY.json").is_file() and (source.parent/"tcr"/"manifest.json").is_file():
        raise ValueError("This is a prepared Dataset Balance copy. Return to the original dataset to adjust it.")
    opts=recipe["options"]
    _operations(opts)
    records=_inventory(source,recipe["input"]["images"])
    plan,legacy,pool=(recipe[k] for k in ("plan","legacy","schedule"))
    entries=_validate(records,opts,plan,legacy,pool)
    return source,opts,records,plan,legacy,pool,entries


def preview_augmentation(recipe, repo_dir):
    if not _lock.acquire(blocking=False):
        raise RuntimeError("Dataset Balance preparation is already running")
    try:
        source,opts,records,plan,legacy,pool,entries=_request(recipe)
        transform=_Transform(repo_dir,opts)
        planned=bool(plan["additions"])
        # If no repeat was allocated, offer a clearly labeled demonstration
        # on an eligible original. It is never materialized by Apply.
        targets={_norm(t) for t in opts["plan"]["targetTags"]}
        eligible=[n for n,r in records.items() if r["split"]=="train" and r["row"].get("eligible") is True]
        preferred=[n for n in eligible if targets.intersection(records[n]["keys"])]
        names=[a["source"] for a in plan["additions"]] if planned else (preferred or eligible)
        if not names:
            return {"ok":True,"total":0,"planned":False,"reason":"No eligible source images for augmentation."}
        index=recipe.get("previewIndex",0)
        if type(index) is not int or not 0<=index<len(names):
            raise ValueError("Invalid augmentation preview index")
        name=names[index]
        r=records[name]
        with tempfile.TemporaryDirectory(prefix="fizgig-balance-preview-") as tmp:
            work=Path(tmp)
            original=work/("source"+Path(name).suffix.lower())
            _write(original,_stable(r["image"]))
            mask=work/"source-mask.png" if r["mask"] else None
            if mask:
                _write(mask,_stable(r["mask"]))
            candidate,cmask,outcome=transform.candidate(original,mask,r["row"],index,pool["seed"],work)
            proof=_proof(name,original,mask,candidate,cmask,outcome)
            sample={"source":name,"before":_thumb(original),"after":_thumb(candidate),
                    "applied":outcome["applied"],"skipped":outcome["skipped"]}
            # Show a proposed crop on the same source before the user has
            # reviewed it. This is a disposable visualization, never a
            # training derivative or a proof of an approved transformation.
            # Keep the actual transform's protected-region/mask constraints.
            # Flip still requires mirror review and the pinned text detector.
            needs_crop=any(v["operation"] in ("crop","rotation","jitter") and
                           v["reason"]=="Protected central region not reviewed" for v in outcome["skipped"])
            if needs_crop:
                proposed_dir=work/"proposal"
                proposed_dir.mkdir()
                proposed,_,proposal=transform.candidate(
                    original,mask,{**r["row"],"centerSafe":True},index,pool["seed"],proposed_dir)
                if set(proposal["applied"])-set(outcome["applied"]):
                    sample["proposal"]={"after":_thumb(proposed),"applied":proposal["applied"],
                                        "skipped":proposal["skipped"]}
            return {"ok":True,"index":index,"total":len(names),"planned":planned,
                    "digest":_proof_digest([proof]) if planned else None,"sample":sample}
    finally:
        _lock.release()


def _replacement_root(source, pin):
    """Only replace a native sibling copy with the exact previously applied identity."""
    if not isinstance(pin, dict):
        return None
    raw = pin.get("root")
    if not isinstance(raw, str) or not raw:
        return None
    candidate = Path(raw)
    if (candidate.is_symlink() or not re.fullmatch(r"balanced-[0-9a-f]{32}", candidate.name)
            or not candidate.is_dir()):
        return None
    root = candidate.resolve()
    if root.parent != source.parent or root == source or root in source.parents:
        return None
    try:
        if Path(pin.get("source") or "").resolve() != source:
            return None
        ready_bytes = (root / "READY.json").read_bytes()
        ready = json.loads(ready_bytes)
        if (ready.get("schema") != "tcr-ready-v1" or _sha(ready_bytes) != pin.get("readySha256")
                or _sha((root / "tcr" / "manifest.json").read_bytes()) != ready.get("manifestSha256")):
            return None
        # Never replace a prepared directory associated with another source.
        if ready.get("source") and Path(ready["source"]).resolve() != source:
            return None
    except (OSError, ValueError, TypeError, AttributeError):
        return None
    return root


def _publish_replacement(dest, root):
    """Publish a fully prepared copy, preserving the old copy if rename fails."""
    backup = root.parent / (".balance-retired-" + uuid.uuid4().hex)
    root.rename(backup)
    try:
        dest.rename(root)
    except BaseException:
        backup.rename(root)
        raise
    # A cleanup failure must not report the successfully published plan as failed.
    shutil.rmtree(backup, ignore_errors=True)
    return root, str(backup) if backup.exists() else None


def prepare(recipe, repo_dir, replacement_guard=None):
    if not _lock.acquire(blocking=False):
        raise RuntimeError("Dataset Balance preparation is already running")
    dest = None
    try:
        source,opts,records,plan,legacy,pool,entries=_request(recipe)
        mode=opts["mode"]
        transform=_Transform(repo_dir,opts)
        # Verify every viewed planned example, without rendering unseen
        # repetitions twice. Unseen candidates are first generated on Apply.
        samples=recipe.get("previewProofs",{})
        if not isinstance(samples,dict) or len(samples)>len(plan["additions"]) or any(
            not isinstance(k,str) or not k.isascii() or not k.isdigit() or str(int(k))!=k or
            not 0<=int(k)<len(plan["additions"]) or not isinstance(v,str) or
            re.fullmatch(r"[0-9a-f]{64}",v) is None for k,v in samples.items()):
            raise ValueError("Invalid augmentation preview proofs")
        if any(transform.flags.values()) and plan["additions"] and not samples:
            raise ValueError("Preview image augmentation before Apply")
        proposed=source.parent / ("balanced-" + uuid.uuid4().hex)
        proposed.mkdir()
        dest=proposed
        train, held, meta = (dest / n for n in ("train", "holdout", "tcr"))
        train.mkdir(); meta.mkdir()
        originals, variants = [], []
        for name,r in records.items():
            if r["split"] == "excluded":
                continue
            folder = train if r["split"] == "train" else held
            folder.mkdir(exist_ok=True)
            ib, cb = _stable(r["image"]), _stable(r["caption"])
            if cb != r["caption_bytes"]:
                raise ValueError("Caption changed after preview: " + name)
            image_sha = _write(folder/name, ib)
            # Canonicalize only the prepared training copy. The native
            # encoder verifies its base caption against the planned pool.
            prepared_cb=(", ".join(r["row"]["tags"])+"\n").encode("utf-8") if r["split"]=="train" else cb
            caption_sha = _write(folder/(Path(name).stem+".txt"), prepared_cb)
            mask = None
            if r["mask"]:
                mask = {"file": _mask(name), "sha256": _write(folder/_mask(name), _stable(r["mask"]))}
            originals.append(dict(source=name, split=r["split"], group=r["group"],
                                  imageSha256=image_sha, captionSha256=caption_sha, sourceCaptionSha256=_sha(cb), mask=mask))
        for i,a in enumerate(plan["additions"],1):
            name, r = a["source"], records[a["source"]]
            ident = f"tcr_{i:06d}"
            base = "__"+ident
            if any(Path(n).stem.lower()==base.lower() for n in records):
                raise ValueError("Derived name collides with source")
            caption=base+".txt"
            mask=base+"-masklabel.png" if r["mask"] else None
            src,smask=train/name,train/_mask(name) if mask else None
            with tempfile.TemporaryDirectory(prefix="candidate-",dir=dest) as tmp:
                candidate,cmask,outcome=transform.candidate(src,smask,r["row"],i-1,pool["seed"],Path(tmp))
                if str(i-1) in samples and _proof_digest([_proof(name,src,smask,candidate,cmask,outcome)])!=samples[str(i-1)]:
                    raise ValueError("Augmentation preview changed; preview again before applying")
                image=base+candidate.suffix.lower()
                v=dict(id=ident,source=name,target=a["target"],image=image,caption=caption,mask=mask,
                       augmentation=outcome,imageSha256=_write(train/image,_stable(candidate)),
                       captionSha256=_write(train/caption,(entries[f"derived:{i:06d}"]["variants"][0]["caption"]+"\n").encode("utf-8")))
                if mask:
                    v["maskSha256"]=_write(train/mask,_stable(cmask))
            variants.append(v)
        manifest=dict(schema="tcr-prepared-v1",mode=mode,automaticProtection=False,augmentationReview=None,
                      unifiedPool="unified-pool.json",baseline=plan["baseline"],
                      holdout=sum(r["split"]=="holdout" for r in originals),added=len(variants),
                      epochs=pool["epochs"],seed=pool["seed"],originals=originals,variants=variants,
                      limitations=["Fixed prepared inventory; caption assignments are planned, not learned strength."])
        ready=dict(schema="tcr-ready-v1",source=str(source),manifestSha256=_json(meta/"manifest.json",manifest),
                   planSha256=_json(meta/"plan.json",plan),scheduleSha256=_json(meta/"caption-schedule.json",legacy),
                   unifiedSha256=_json(meta/"unified-pool.json",pool))
        digest=_json(dest/"READY.json",ready)
        replacement = recipe.get("replacePrepared")
        replaced, preserved, cleanup = False, None, None
        if replacement:
            old = _replacement_root(source, replacement)
            if old is None:
                preserved = "Previous prepared identity unavailable or changed"
            elif replacement_guard is None:
                preserved = "Previous prepared copy could not be checked for job references"
            else:
                with replacement_guard(old) as reason:
                    if reason:
                        preserved = reason
                    elif _replacement_root(source, replacement) != old:
                        preserved = "Previous prepared identity changed during preparation"
                    else:
                        # Keep dest pointing at the staging directory until publication
                        # succeeds; the exception cleanup must never delete the old copy.
                        published, cleanup = _publish_replacement(dest, old)
                        dest = None
                        replaced = True
                        return dict(ok=True,source=str(source),root=str(published),train=str(published/"train"),readySha256=digest,
                                    baseline=manifest["baseline"],added=manifest["added"],epochs=manifest["epochs"],
                                    replaced=True,cleanupPending=cleanup)
        return dict(ok=True,source=str(source),root=str(dest),train=str(train),readySha256=digest,
                    baseline=manifest["baseline"],added=manifest["added"],epochs=manifest["epochs"],
                    replaced=replaced,preservedReason=preserved)
    except Exception:
        if dest is not None and dest.is_dir():
            shutil.rmtree(dest)
        raise
    finally:
        _lock.release()
