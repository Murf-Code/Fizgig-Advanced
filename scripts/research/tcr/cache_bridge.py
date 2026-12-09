"""Optional research adapter to the existing Fizgig tag-variant writer and loader.

Not wired into the trainer. Use isolated prepared text caches and a frozen,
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
