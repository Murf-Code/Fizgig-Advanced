"""Optional research adapter to the existing Fizgig tag-variant writer and loader.

Opt-in research pilot. Use isolated prepared text caches and a frozen,
non-reference encoder. Epoch assignments are one-based and fail closed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from fizgig.dataset import tag_variants as tv


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


class PlannedCache:
    """One prepared entry, its exact caption strings and epoch assignments."""

    def __init__(self, entry, assignments, settings, encoder_stamp, *, architecture):
        self.entry = entry["id"]
        self.texts = [v["caption"] for v in entry["variants"]]
        self.assignments = tuple(assignments)
        self.settings = settings
        self.encoder_stamp = encoder_stamp
        self.arch = architecture
        if not encoder_stamp.startswith("sha256:"):
            raise ValueError("Require frozen encoder fingerprint")
        if not self.texts or len(set(self.texts)) != len(self.texts) or any(not t.strip() for t in self.texts):
            raise ValueError("Invalid caption pool")
        if settings.caption_dropout or settings.tag_dropout or settings.shuffle:
            raise ValueError("Uncoordinated shuffle/dropout must be disabled in exact schedule pilot")
        if len(self.texts) > settings.wanted:
            raise ValueError("Pool exceeds existing variant settings")
        if not self.assignments or any(type(i) is not int or not 0 <= i < len(self.texts) for i in self.assignments):
            raise ValueError("Invalid epoch assignment")
        self.base = self.texts[0]
        self.recipe = "tcr-v1:" + hashlib.sha256(_canonical({
            "id": self.entry, "texts": self.texts, "assignments": self.assignments,
            "architecture": architecture, "encoder": encoder_stamp,
            "settings": {"keep_first": settings.keep_first, "keep_words": settings.keep_words,
                         "variants": settings.variants, "cap": settings.cap},
        }).encode("utf-8")).hexdigest()
        self._validated = None

    def _base_check(self, te):
        md, keys = tv._header(te)
        if (md is None or md.get("caption1") != self.base or md.get("text_encoder") != self.encoder_stamp
                or md.get("architecture") != self.arch or not keys):
            raise ValueError("Stale or incompatible base text cache")

    def build(self, encode, te, *, compact=False, clean=None):
        """Use the native atomic variant writer. Never silently edit a live cache."""
        te = str(te)
        self._base_check(te)
        path = tv.variants_path(te)
        if Path(path).exists():
            md, _ = tv._header(path)
            if md is None or not md.get("recipe", "").startswith("tcr-v1:"):
                raise ValueError("Refusing to replace ordinary or unreadable variant cache")
        n = tv.write_variants(encode, te, self.base, self.settings, arch=self.arch,
                              compact=compact, clean=clean, planned_captions=self.texts,
                              plan_recipe=self.recipe)
        self._validated = None
        self._check(te)
        return n

    def _check(self, te):
        path = tv.variants_path(te)
        stamp = (str(te), tv._stamp(te), tv._stamp(path))
        if stamp == self._validated:
            return
        self._base_check(te)
        md, keys = tv._header(path)
        if (md is None or md.get("fizgig_tags") != "1" or md.get("recipe") != self.recipe
                or md.get("architecture") != self.arch or md.get("source") != self.base
                or md.get("text_encoder") != self.encoder_stamp
                or json.loads(md.get("captions", "null")) != self.texts
                or json.loads(md.get("orig", "null")) != [0] or md.get("empty") != "0"):
            raise ValueError("Missing, stale or incompatible planned cache")
        if any(not any(k.startswith(f"v{i}__") for k in keys) for i in range(1, len(self.texts))):
            raise ValueError("Incomplete planned conditioning")
        if stamp != (str(te), tv._stamp(te), tv._stamp(path)):
            raise ValueError("Cache changed during validation")
        self._validated = stamp

    def choose(self, te, epoch):
        """Exact assignment; repeat occurrences within an epoch share the choice."""
        if type(epoch) is not int or not 1 <= epoch <= len(self.assignments):
            raise ValueError("Epoch outside prepared schedule")
        self._check(str(te))
        index = self.assignments[epoch - 1]
        return tv.ORIG if index == 0 else index

    def load(self, te, epoch):
        """Native text cache loading, including existing compact/Krea validation."""
        te = str(te)
        pick = self.choose(te, epoch)
        if pick == tv.ORIG:
            from fizgig.dataset import compact_text, cache_validation
            return (cache_validation.read(te, expected=self.encoder_stamp)
                    if tv._strict_encoder(te) else compact_text.load(te, ["cond__"]))
        return tv.VariantPicker.load(te, pick)


def from_schedule(schedule, settings, encoder_stamp, *, architecture):
    """Return per-entry adapters from a unified offline JSON schedule.

    No automatic cache file discovery or active-trainer installation.
    """
    if schedule.get("schema") != "tcr-unified-pool-v1" or schedule.get("reserveEmpty", 0):
        raise ValueError("Exact pilot requires unified schedule without independent empty dropout")
    rows = schedule["entries"]
    snapshots = schedule["snapshots"]
    if len(snapshots) != schedule["epochs"] or any(
        ep["epoch"] != i + 1 or len(ep["assignment"]) != len(rows)
        for i, ep in enumerate(snapshots)
    ):
        raise ValueError("Invalid epoch schedule")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate entry IDs")
    return {r["id"]: PlannedCache(r, [ep["assignment"][i] for ep in snapshots], settings,
                                  encoder_stamp, architecture=architecture)
            for i, r in enumerate(rows)}


def prepared_adapters(prepared, settings, encoder_stamp, *, architecture):
    """Bind an exported, hash-checked unified pool to ordinary prepared filenames.

    Return {entry ID: (image filename, adapter)}. Cache paths and frozen
    encoder calls remain explicit; this never scans or modifies active caches.
    """
    root = Path(prepared)
    meta = root / "tcr"
    ready = json.loads((root / "READY.json").read_text(encoding="utf-8"))
    def checked(file, digest):
        data = (meta / file).read_bytes()
        if hashlib.sha256(data).hexdigest() != ready.get(digest):
            raise ValueError("Prepared metadata hash mismatch: " + file)
        return json.loads(data)
    if ready.get("schema") != "tcr-ready-v1":
        raise ValueError("Invalid prepared export")
    manifest = checked("manifest.json", "manifestSha256")
    if manifest.get("unifiedPool") != "unified-pool.json":
        raise ValueError("No unified pool in prepared export")
    schedule = checked("unified-pool.json", "unifiedSha256")
    checked("plan.json", "planSha256")
    checked("caption-schedule.json", "scheduleSha256")
    adapters = from_schedule(schedule, settings, encoder_stamp, architecture=architecture)
    original = {"original:" + r["source"]: (r["source"], r["imageSha256"], r["captionSha256"])
                for r in manifest["originals"] if r["split"] == "train"}
    derived = {"derived:" + str(i+1).zfill(6): (r["image"], r["imageSha256"], r["captionSha256"])
               for i,r in enumerate(manifest["variants"])}
    expected = {**original, **derived}
    if set(expected) != set(adapters):
        raise ValueError("Unified pool entry identity mismatch")
    result = {}
    for key, (filename, image_sha, caption_sha) in expected.items():
        if Path(filename).name != filename or "\\" in filename or "/" in filename:
            raise ValueError("Unsafe prepared filename")
        image = root / "train" / filename
        caption = image.with_suffix(".txt")
        if (hashlib.sha256(image.read_bytes()).hexdigest() != image_sha
                or hashlib.sha256(caption.read_bytes()).hexdigest() != caption_sha):
            raise ValueError("Prepared file changed: " + filename)
        if caption.read_text(encoding="utf-8-sig").strip() != adapters[key].base:
            raise ValueError("Prepared base caption mismatch: " + filename)
        result[key] = (filename, adapters[key])
    return result


# The experimental live path supports ordinary single-folder Anima and Krea 2 stills.
# Explicit per-run parameters or the legacy headless environment opt in.
ENV_ROOT = "FIZGIG_TCR_PREPARED"
ENV_HASH = "FIZGIG_TCR_READY_SHA256"


def requested(prepared=None, ready_hash=None):
    import os
    return bool(prepared is not None or ready_hash is not None or os.environ.get(ENV_ROOT) or os.environ.get(ENV_HASH))


class PreparedPilot:
    def __init__(self, datasets, model, architecture, *, layout_only=False, prepared=None, ready_hash=None):
        import os
        if prepared is not None or ready_hash is not None:
            root, expected = prepared, ready_hash
        else:
            root, expected = os.environ.get(ENV_ROOT), os.environ.get(ENV_HASH)
        if not root or not expected or len(expected)!=64:
            raise ValueError("TCR requires explicit prepared root and READY SHA-256")
        if architecture not in ("anima", "krea2drv") or len(datasets)!=1 or (not layout_only and not model):
            raise ValueError("Dataset Balance requires one ordinary Anima or Krea 2 image dataset and a text encoder")
        self.root=Path(root).resolve()
        self.ready_hash=expected.lower()
        self.ds=datasets[0]
        ds=self.ds
        if (Path(ds.image_directory).resolve()!=self.root/"train" or
            Path(ds.cache_directory).resolve()!=self.root/"cache" or
            ds.num_repeats!=1 or ds.balance_buckets or ds.has_control or ds.is_reg or ds.holdout_only or
            ds.holdout_stems or ds.item_prefix or ds.caption_extension!=".txt" or
            getattr(ds.datasource,"caption_replace",None) or ds.tag_settings.active or
            (getattr(ds,"mask_directory",None) and Path(ds.mask_directory).resolve()!=self.root/"train")):
            raise ValueError("TCR requires the prepared train/ folder, isolated cache/, repeats=1, ordinary buckets, unchanged .txt captions and no independent dropout")
        if getattr(ds,"smart_bucket_plan",None):
            raise ValueError("TCR initial pilot uses ordinary buckets only")
        self.verify_files()
        if layout_only:
            return
        from fizgig.families.cache import encoder_stamp
        if not Path(model).is_file():
            raise ValueError("TCR requires an explicitly fingerprinted encoder file")
        self.encoder=encoder_stamp(model,strict=True)
        self.settings=ds.tag_settings
        self.arch=architecture
        bindings=prepared_adapters(self.root,self.settings,self.encoder,architecture=architecture)
        self.by_path={}
        for _,(filename,adapter) in bindings.items():
            te=(self.root/"cache"/(Path(filename).stem+"_"+architecture+"_te.safetensors")).resolve()
            if str(te) in self.by_path:
                raise ValueError("Prepared entries share cache path")
            self.by_path[str(te)]=adapter
        self.epochs=len(next(iter(self.by_path.values())).assignments) if self.by_path else 0
        if not self.epochs or any(len(a.assignments)!=self.epochs for a in self.by_path.values()):
            raise ValueError("Empty or inconsistent TCR epoch schedule")
        self.contract={"readySha256":self.ready_hash,"encoder":self.encoder,"architecture":architecture,
                       "epochs":self.epochs,"recipes":hashlib.sha256(_canonical(
                           sorted(a.recipe for a in self.by_path.values())).encode()).hexdigest(),
                       "batchSize":ds.batch_size}

    def verify_files(self):
        """Revalidate immutable prepared files and inventory before each epoch."""
        def sha(path):
            if path.is_symlink() or not path.is_file():
                raise ValueError("Prepared file missing or symlink: "+str(path))
            return hashlib.sha256(path.read_bytes()).hexdigest()
        if sha(self.root/"READY.json")!=self.ready_hash:
            raise ValueError("Prepared READY identity changed")
        ready=json.loads((self.root/"READY.json").read_text(encoding="utf-8"))
        if ready.get("schema")!="tcr-ready-v1":
            raise ValueError("Invalid READY")
        meta=self.root/"tcr"
        for name,key in (("manifest.json","manifestSha256"),("plan.json","planSha256"),
                         ("caption-schedule.json","scheduleSha256"),("unified-pool.json","unifiedSha256")):
            if sha(meta/name)!=ready.get(key):
                raise ValueError("Prepared metadata changed: "+name)
        manifest=json.loads((meta/"manifest.json").read_text(encoding="utf-8"))
        expected={}
        def add(name,digest):
            if Path(name).name!=name or "\\" in name or "/" in name or name in expected:
                raise ValueError("Unsafe or duplicate prepared path")
            expected[name]=digest
        for r in manifest["originals"]:
            if r["split"]!="train":continue
            add(r["source"],r["imageSha256"]);add(Path(r["source"]).stem+".txt",r["captionSha256"])
            if r["mask"]:add(r["mask"]["file"],r["mask"]["sha256"])
        for r in manifest["variants"]:
            add(r["image"],r["imageSha256"]);add(r["caption"],r["captionSha256"])
            if r["mask"]:add(r["mask"],r["maskSha256"])
        folder=self.root/"train"
        if folder.is_symlink() or {p.name for p in folder.iterdir()}!=set(expected):
            raise ValueError("Prepared training inventory changed")
        for name,want in expected.items():
            if sha(folder/name)!=want:
                raise ValueError("Prepared training file changed: "+name)

    def build(self,items,encode,*,compact=False,clean=None):
        seen=set();encoded=0
        for it in items:
            te=str(Path(it.text_encoder_output_cache_path).resolve())
            if te in seen or te not in self.by_path or it.caption!=self.by_path[te].base:
                raise ValueError("Unexpected or changed prepared caption/cache entry")
            seen.add(te)
            encoded+=self.by_path[te].build(encode,te,compact=compact,clean=clean)
        if seen!=set(self.by_path):
            raise ValueError("Prepared cache inventory incomplete")
        self.verify_files()
        return encoded

    def install(self):
        bm=self.ds.batch_manager
        paths=[str(Path(it.text_encoder_output_cache_path).resolve()) for b in bm.buckets.values() for it in b]
        if len(paths)!=len(set(paths)) or set(paths)!=set(self.by_path) or bm.balance_buckets or bm.quota is not None:
            raise ValueError("Prepared bucket inventory is not exactly one occurrence per entry")
        picker=PlannedPicker(self.by_path,self.settings)
        for p in paths:
            picker.info(p)
        bm.variants=picker
        return picker


class PlannedPicker:
    """Same interface as VariantPicker; strict failure instead of fallback."""
    strict_planned=True
    seed=0

    def __init__(self,by_path,settings):
        self.by_path=by_path
        self.s=settings

    def adapter(self,te):
        return self.by_path[str(Path(te).resolve())]

    def info(self,te):
        a=self.adapter(te)
        a._check(str(Path(te).resolve()))
        return len(a.texts),False

    def choose(self,key,te,epoch,occ=0):
        if occ!=0:
            raise ValueError("Unexpected repeated prepared occurrence")
        a=self.adapter(te)
        return a.choose(str(Path(te).resolve()),epoch)

    def load(self,te,choice):
        import torch
        a=self.adapter(te)
        resolved=str(Path(te).resolve())
        a._check(resolved)
        if type(choice) is not int or not 0<choice<len(a.texts):
            raise ValueError("Invalid planned selection")
        data=tv.VariantPicker.load(resolved,choice)
        _,keys=tv._header(resolved)
        base={k for k in keys if k.startswith("cond__")}
        if set(data)!=base or not data or any(
            v.is_floating_point() and not torch.isfinite(v).all() for v in data.values()
        ):
            raise ValueError("Incomplete or nonfinite planned conditioning")
        return data


def require_resume(contract,saved,resuming):
    if resuming and contract!=saved:
        raise ValueError("TCR checkpoint contract changed; restore exact prepared plan or start from weights")
