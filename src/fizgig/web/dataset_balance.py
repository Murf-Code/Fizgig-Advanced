"""Native Dataset Balance materialization. Browser plans; Python validates and writes.

No external JS runtime, subprocess, caller-selected output path, or source writes.
The trainer independently validates the immutable prepared inventory on admission.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import threading
import uuid

_lock = threading.Lock()
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".avif", ".jxl"}


def busy():
    return _lock.locked()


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


def _augment_module(repo):
    path = Path(repo) / "scripts" / "research" / "tcr" / "augment.py"
    spec = importlib.util.spec_from_file_location("_fizgig_balance_augment", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Dataset Balance augmentation module is missing")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
        text = cb.decode("utf-8-sig").strip()
        if split == "train":
            tags = r["tags"]
            if not isinstance(tags, list) or not tags or text != ", ".join(tags):
                raise ValueError("Caption changed after preview: " + n)
            keys = [_norm(t) for t in tags]
            optional = {_norm(t) for t in r.get("optionalTags", [])}
            if len(set(keys)) != len(keys) or not optional <= set(keys):
                raise ValueError("Invalid optional tags: " + n)
            rec.update(keys=keys, labels=dict(zip(keys, tags)), core=set(keys)-optional | {keys[0]})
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
    adds = plan["additions"]
    if (plan.get("schema") != "tcr-pretraining-plan-v1" or plan["baseline"] != n or
        plan["allocated"] != len(adds) or len(adds) > (n*20//100)*strength//100):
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
        if group_counts[r["group"]] > 2:
            raise ValueError("Source repetition cap exceeded")
        keys = a["tags"]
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


def prepare(recipe, repo_dir):
    if not isinstance(recipe, dict) or recipe.get("schema") != "tcr-workbench-recipe-v2":
        raise ValueError("Invalid native Dataset Balance recipe")
    raw = recipe.get("sourceFolder")
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Choose a source dataset")
    source = Path(raw).resolve(strict=True)
    if not source.is_dir() or source == source.parent:
        raise ValueError("Choose a non-root dataset folder")
    opts = recipe["options"]
    mode = opts["mode"]
    if mode not in ("control", "photometric"):
        raise ValueError("Unsupported Dataset Balance preparation mode")
    photo = opts.get("photometric", {})
    if mode == "photometric" and (any(type(photo.get(k)) is not bool for k in ("exposure","contrast")) or
                                    not (photo["exposure"] or photo["contrast"])):
        raise ValueError("Select at least one photometric operation")
    if not _lock.acquire(blocking=False):
        raise RuntimeError("Dataset Balance preparation is already running")
    dest = None
    try:
        records = _inventory(source, recipe["input"]["images"])
        plan, legacy, pool = (recipe[k] for k in ("plan", "legacy", "schedule"))
        entries = _validate(records, opts, plan, legacy, pool)
        augment = _augment_module(repo_dir) if mode == "photometric" else None
        dest = source.parent / ("balanced-" + uuid.uuid4().hex)
        dest.mkdir()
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
            caption_sha = _write(folder/(Path(name).stem+".txt"), cb)
            mask = None
            if r["mask"]:
                mask = {"file": _mask(name), "sha256": _write(folder/_mask(name), _stable(r["mask"]))}
            originals.append(dict(source=name, split=r["split"], group=r["group"],
                                  imageSha256=image_sha, captionSha256=caption_sha, mask=mask))
        for i,a in enumerate(plan["additions"],1):
            name, r = a["source"], records[a["source"]]
            ident = f"tcr_{i:06d}"
            base = "__"+ident
            if any(Path(n).stem.lower()==base.lower() for n in records):
                raise ValueError("Derived name collides with source")
            image = base + (Path(name).suffix.lower() if mode=="control" else ".png")
            caption = base+".txt"
            mask = base+"-masklabel.png" if r["mask"] else None
            src, dst = train/name, train/image
            if mode == "photometric":
                if r["row"].get("photometricApproved") is not True:
                    raise ValueError("Photometric repeat was not approved")
                outcome = augment.augment(src,dst,i-1,pool["seed"],exposure=photo["exposure"],
                                          contrast_enabled=photo["contrast"])
            else:
                _write(dst,_stable(src))
                outcome = {"mode":"control","flip":False}
            v=dict(id=ident,source=name,target=a["target"],image=image,caption=caption,mask=mask,
                   augmentation=outcome,imageSha256=_sha(_stable(dst)),
                   captionSha256=_write(train/caption,(entries[f"derived:{i:06d}"]["variants"][0]["caption"]+"\n").encode("utf-8")))
            if mask:
                v["maskSha256"] = _write(train/mask,_stable(train/_mask(name)))
            variants.append(v)
        manifest=dict(schema="tcr-prepared-v1",mode=mode,automaticProtection=False,augmentationReview=None,
                      unifiedPool="unified-pool.json",baseline=plan["baseline"],
                      holdout=sum(r["split"]=="holdout" for r in originals),added=len(variants),
                      epochs=pool["epochs"],seed=pool["seed"],originals=originals,variants=variants,
                      limitations=["Fixed prepared inventory; caption assignments are planned, not learned strength."])
        ready=dict(schema="tcr-ready-v1",manifestSha256=_json(meta/"manifest.json",manifest),
                   planSha256=_json(meta/"plan.json",plan),scheduleSha256=_json(meta/"caption-schedule.json",legacy),
                   unifiedSha256=_json(meta/"unified-pool.json",pool))
        digest=_json(dest/"READY.json",ready)
        return dict(ok=True,source=str(source),root=str(dest),train=str(train),readySha256=digest,
                    baseline=manifest["baseline"],added=manifest["added"],epochs=manifest["epochs"])
    except Exception:
        if dest is not None and dest.is_dir():
            shutil.rmtree(dest)
        raise
    finally:
        _lock.release()
