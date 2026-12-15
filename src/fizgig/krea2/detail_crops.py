"""Prepare separate, inspectable crop images and captions without modifying originals."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PIL import Image, ImageOps
from fizgig.dataset import masks, taggers, wd_tagger as wd
from fizgig.dataset.image_dataset import glob_images
from fizgig.dataset.annotation_format import parse_annotation
from fizgig.dataset.crop_recaption import CropCaptioner
from fizgig.dataset import prepared_crops
from fizgig.krea2.combined_crops import judge


def choose(image, mask, ratio, caption, counts, total, tagger, threshold, rare, verify):
    w, h = (max(1, round(n * ratio**.5)) for n in image.size)
    dx, dy = image.width - w, image.height - h
    boxes = [(dx//2, dy//2), (0, 0), (dx, 0), (0, dy), (dx, dy)]
    best = None
    for x, y in dict.fromkeys(boxes):
        box = (x, y, x+w, y+h)
        if mask is not None and not mask.crop(box).getbbox():
            continue
        result = dict(caption=caption, score=0, dropped=[], visible={})
        if tagger is not None and parse_annotation(caption).tags:
            result = judge(tagger, threshold, caption, image.crop(box), counts, total)
            if not verify:
                result.update(caption=caption, dropped=[])
            if not result["caption"].strip():
                continue
        if best is None or result["score"] > best["score"]:
            best = dict(box=box, **result)
        if not rare:
            break
    return best or dict(box=(0, 0, *image.size), caption=caption, fallback=True)


def choose_variants(image, mask, ratio, caption, counts, total, tagger, threshold, rare, verify, level=1):
    """Retain the exact old winner, then greedily cover distinct rare tags.

    Each added crop must contain a vision-verified, original-caption tag
    absent from all retained crops. Level 1 performs the old five-position
    search only. Higher levels use a 5x5 overlapping grid.
    """
    first = choose(image, mask, ratio, caption, counts, total, tagger, threshold, rare, verify)
    selected = [first]
    if level <= 1 or not rare or tagger is None or first.get("fallback"):
        return selected
    limit = max(1, int(total * .25))
    def eligible(result):
        return {k: v for k, v in result.get("visible", {}).items() if 1 <= counts.get(k, 0) <= limit}
    covered = set(eligible(first))
    x0, y0, x1, y1 = first["box"]
    w, h = x1 - x0, y1 - y0
    dx, dy = image.width - w, image.height - h
    options = []
    for x, y in dict.fromkeys((round(dx * i / 4), round(dy * j / 4))
                              for j in range(5) for i in range(5)):
        box = (x, y, x+w, y+h)
        if box == first["box"] or (mask is not None and not mask.crop(box).getbbox()):
            continue
        result = judge(tagger, threshold, caption, image.crop(box), counts, total)
        if not result["caption"].strip():
            continue
        if not verify:
            result.update(caption=caption, dropped=[])
        options.append(dict(box=box, **result))
    def overlap(a, b):
        intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        return intersection / (2*w*h - intersection)
    while options and len(selected) < level:
        best, gain = None, 0.
        for option in options:
            if any(overlap(option["box"], old["box"]) >= .85 for old in selected):
                continue
            score = sum(v / counts[k] for k, v in eligible(option).items() if k not in covered)
            if score > gain:
                best, gain = option, score
        if best is None:
            break
        selected.append(dict(best, added_tags=sorted(set(eligible(best)) - covered)))
        covered.update(eligible(best))
        options.remove(best)
    return selected


def choose_additive(image, mask, ratio, caption, counts, total, tagger, threshold,
                    detail, rare, verify, level):
    """One general close-up, then up to N distinct vision-confirmed rare close-ups.

    The detail view does not consume the rare budget. Reject full-image
    fallbacks, empty masks and near-identical geometry across both systems.
    """
    picks = []
    if detail:
        first = choose(image, mask, ratio, caption, counts, total, tagger if verify else None,
                       threshold, False, verify)
        if not first.get("fallback") and tuple(first["box"]) != (0, 0, *image.size):
            picks.append(dict(first, kind="detail"))
    if not rare or tagger is None:
        return picks
    limit = max(1, int(total * .25))
    w, h = (max(1, round(n * ratio**.5)) for n in image.size)
    dx, dy = image.width - w, image.height - h
    if not dx and not dy:
        return picks

    def overlap(a, b):
        intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        return intersection / max(1, 2*w*h - intersection)

    options = []
    for x, y in dict.fromkeys((round(dx*i/4), round(dy*j/4)) for j in range(5) for i in range(5)):
        box = (x, y, x+w, y+h)
        if any(overlap(box, p["box"]) >= .85 for p in picks) or (mask is not None and not mask.crop(box).getbbox()):
            continue
        result = judge(tagger, threshold, caption, image.crop(box), counts, total)
        if not result["caption"].strip():
            continue
        eligible = {k: v for k, v in result.get("visible", {}).items() if 1 <= counts.get(k, 0) <= limit}
        if not eligible:
            continue
        if not verify:
            result.update(caption=caption, dropped=[])
        options.append((dict(box=box, kind="rare", **result), eligible))
    covered = set()
    for _ in range(level):
        candidates = [(sum(v/counts[k] for k, v in tags.items() if k not in covered), i)
                      for i, (pick, tags) in enumerate(options)
                      if not any(overlap(pick["box"], old["box"]) >= .85 for old in picks)]
        gain, index = max(candidates, default=(0, -1))
        if gain <= 0:
            break
        pick, tags = options.pop(index)
        picks.append(dict(pick, added_tags=sorted(set(tags) - covered)))
        covered.update(tags)
    return picks


def _variant_name(pic, pick, pixels, mask):
    """Content-addressed cache stem: a changed crop/caption cannot reuse an old latent."""
    digest = sha256()
    digest.update(str(pic.resolve()).encode("utf-8"))
    digest.update(repr(pick["box"]).encode("ascii"))
    digest.update(pick["caption"].encode("utf-8"))
    digest.update(pixels.tobytes())
    if mask is not None:
        digest.update(mask.tobytes())
    return "fgrare_" + digest.hexdigest()[:24]


def _pixels_and_mask(pic):
    with Image.open(pic) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    mask_path = masks.mask_for(pic)
    mask = None
    if mask_path:
        with Image.open(mask_path) as raw_mask:
            mask = ImageOps.exif_transpose(raw_mask).convert("L").resize(image.size)
    return image, mask


def _visual_tags(tagger, pixels, threshold):
    """Internal-only visual vocabulary for prose sources, not written as captions."""
    scores = tagger.scores(pixels)
    who = getattr(tagger, "who", wd.WHO)
    return [key for key, score in sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
            if tagger.categories.get(key) in (wd.GENERAL, *who)
            and score >= wd.bar_for(key, tagger.categories[key], threshold)]


def prepare(path):
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    counts, texts, jobs = Counter(), {}, []
    destinations = {}
    additive = cfg.get("rare_crop_policy") == "additive-v2"
    from fizgig.training import holdout
    holdout_file = cfg.get("holdout_file")
    held_paths = holdout.read(holdout_file).get("paths") if holdout_file else []
    if holdout_file and not held_paths:
        raise ValueError("The planned validation hold-out list is missing or empty. Restart from Setup.")
    held_count = 0
    validated_targets = []
    for src in cfg["sources"]:
        held = holdout.held_stems(holdout_file, src["folder"], held_paths)
        target = Path(src["target"])
        if target.resolve() == Path(src["folder"]).resolve():
            raise ValueError("Crop output must not overwrite the source folder.")
        validated_targets.append((target, held, src["ext"]))
        for name in sorted(glob_images(src["folder"], caption_extension=src["ext"])):
            pic = Path(name)
            if pic.stem in held:
                held_count += 1
                continue
            # Different extensions can share a caption/stem. Both would write the
            # same generated PNG and latent cache, so reject before any output.
            dest = (str(Path(src["target"]).resolve()).casefold(), pic.stem.casefold())
            previous = destinations.setdefault(dest, pic)
            if previous != pic:
                raise ValueError(f"Ambiguous detail crop destination: {previous} and {pic}. Rename one image.")
            if pic not in texts:
                text = pic.with_suffix(src["ext"]).read_text(encoding="utf-8-sig").strip()
                texts[pic] = text
                counts.update({wd.norm(t) for t in parse_annotation(text).tags})
            jobs.append((pic, src))
    # All sources and destination identities have now been validated.
    # Do not create directories or remove stale holdout crops before this point.
    for target, held, ext in validated_targets:
        target.mkdir(parents=True, exist_ok=True)
        for stem in held:
            for suffix in (".png", "-masklabel.png", ext):
                (target / (stem + suffix)).unlink(missing_ok=True)
    if held_count:
        print(f"[detail] Excluded {held_count} hold-out source visits before crop selection and tag counting", flush=True)
    reviewed = cfg.get("prepared_crops") if additive else None
    def reviewed_for(src):
        return reviewed if reviewed and Path(src["folder"]).resolve() == Path(reviewed["root"]) else None
    def automatic_flags(src):
        d, r = prepared_crops.covered(reviewed_for(src), cfg.get("detail", False), cfg["rare"])
        return cfg.get("detail", False) and not d, cfg["rare"] and not r
    auto = [(pic, src) for pic, src in jobs if not additive or any(automatic_flags(src))]
    tagger, threshold = None, 0
    if auto and (cfg["rare"] or cfg["verify"]):
        name, module, folder = taggers.research_tagger()
        print(f"[detail] Checking crop tags with {name}", flush=True)
        tagger, threshold = module.Tagger(folder), module.KEEP_SCORE
    recaption = cfg.get("crop_recaption")
    audit = []
    level = int(cfg.get("rare_crop_level", 1)) if cfg["rare"] else 1
    if not 1 <= level <= 4:
        raise ValueError("Rare crop coverage must be between 1 and 4.")
    generated = defaultdict(set)
    crop_index = defaultdict(list)
    used = set(destinations)
    stats = defaultdict(lambda: [0, 0, set()])
    # Geometry and vision-tag scoring finish before any language model is loaded.
    selections = []
    selection_texts = dict(texts)
    captioner = None
    try:
        if recaption is not None and cfg["rare"] and tagger is not None:
            for pic, text in texts.items():
                if parse_annotation(text).kind != "prose":
                    continue
                with Image.open(pic) as raw:
                    image = ImageOps.exif_transpose(raw).convert("RGB")
                tags = _visual_tags(tagger, image, threshold)
                if tags:
                    selection_texts[pic] = ", ".join(tags)
                    counts.update(set(tags))
        for pic, src in jobs:
            image, mask = _pixels_and_mask(pic)
            ratio = min(.5, src["mp"]/cfg["stages"][0]["mp"])
            if additive:
                detail, rare = automatic_flags(src)
                picks = prepared_crops.picks(reviewed_for(src), pic, cfg.get("detail", False),
                                             cfg["rare"], level, src["ext"])
                if detail or rare:
                    picks.extend(choose_additive(image, mask, ratio, selection_texts[pic], counts, len(texts),
                                                 tagger, threshold, detail, rare, cfg["verify"], level))
            else:
                picks = choose_variants(image, mask, ratio, selection_texts[pic], counts, len(texts), tagger, threshold,
                                        cfg["rare"], cfg["verify"], level)
            selections.append((pic, src, picks))
    finally:
        if tagger is not None:
            tagger.close()
            tagger = None

    if recaption is not None and any(parse_annotation(texts[pic]).kind != "tags" and
                                     any(not p.get("prepared") for p in picks) for pic, src, picks in selections):
        captioner = CropCaptioner(recaption.get("model"), path.with_suffix(".crop-caption-cache"))
    skipped = 0
    try:
        for i, (pic, src, picks) in enumerate(selections, 1):
            target = Path(src["target"])
            image, mask = _pixels_and_mask(pic)
            variants = []
            for number, pick in enumerate(picks):
                if pick.get("prepared"):
                    pixels, crop_mask = _pixels_and_mask(Path(pick["prepared_image"]))
                else:
                    pixels = image.crop(pick["box"])
                    crop_mask = mask.crop(pick["box"]) if mask is not None else None
                if captioner is not None and not pick.get("prepared") and parse_annotation(texts[pic]).kind != "tags":
                    try:
                        pick = dict(pick, caption=captioner.caption(
                            pixels, texts[pic], pick["caption"], pick.get("added_tags", ()), src.get("trigger", "")),
                            caption_model=(recaption.get("model") or {}).get("captioner", ""))
                    except Exception as exc:
                        # A wrong full-image caption is worse than no extra visit.
                        # Original images remain in the training dataset.
                        skipped += 1
                        print(f"[detail] Skipping crop of {pic.name}: caption generation failed ({exc})", flush=True)
                        continue
                stem = _variant_name(pic, pick, pixels, crop_mask) if additive or number else pic.stem
                if additive or number:
                    identity = (str(target.resolve()).casefold(), stem.casefold())
                    if identity in used:
                        raise ValueError("Rare crop cache key collision: " + stem)
                    used.add(identity)
                    generated[target].add(stem)
                    variants.append(dict({**pick, "key": src.get("item_prefix", "") + stem,
                                          "tag_counts": (pick.get("tag_counts", {}) if pick.get("prepared")
                                                         else {tag: counts[tag] for tag in pick.get("visible", {})})}))
                pixels.save(target / (stem + ".png"))
                out = target / (stem + "-masklabel.png")
                if crop_mask is not None:
                    crop_mask.save(out)
                else:
                    out.unlink(missing_ok=True)
                (target / (stem + src["ext"])).write_text(pick["caption"], encoding="utf-8")
                crop_index[target].append(dict(image=stem + ".png", caption=stem + src["ext"],
                                               source=pic.name, kind=pick.get("kind", "detail" if not number else "rare"),
                                               box=pick["box"], rare_tags=pick.get("added_tags", [])))
            if additive:
                audit.append(dict(source=str(pic), source_key=src.get("item_prefix", "") + pic.stem,
                                  mp=src["mp"], source_count=len(texts), exposures=variants))
                stat = stats[src["mp"]]
                stat[0] += sum(p["kind"] == "detail" for p in variants)
                stat[1] += sum(p["kind"] == "rare" for p in variants)
                for pick in variants:
                    stat[2].update(pick.get("added_tags", []))
                print(f"[detail] {i}/{len(jobs)} · {pic.name} · {len(variants)} additive crops", flush=True)
                continue
            first = picks[0]
            audit.append(dict(source=str(pic), source_key=src.get("item_prefix", "") + pic.stem,
                              mp=src["mp"], source_count=len(texts),
                              tag_counts={tag: counts[tag] for tag in first.get("visible", {})},
                              **first, **({"variants": variants} if variants else {})))
            stat = stats[src["mp"]]
            stat[0] += 1
            stat[1] += len(variants)
            for variant in variants:
                stat[2].update(variant["added_tags"])
            print(f"[detail] {i}/{len(jobs)} · {pic.name} · {len(first.get('dropped', []))} tags removed"
                  + (f" · {len(variants)} extra rare crops" if variants else ""), flush=True)
        # Only delete artifacts owned by a previous successful preparation.
        # The dataset cache reader ignores old latents whose image is gone.
        for src in cfg["sources"]:
            target = Path(src["target"])
            manifest = target / ".rare-crop-variants.json"
            old = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else []
            current = generated[target]
            for stem in set(old) - current:
                if (not isinstance(stem, str) or not stem.startswith("fgrare_")
                        or len(stem) != 31 or any(c not in "0123456789abcdef" for c in stem[7:])):
                    continue
                for ext in (".png", "-masklabel.png", src["ext"]):
                    (target / (stem + ext)).unlink(missing_ok=True)
            tmp = manifest.with_suffix(".tmp")
            tmp.write_text(json.dumps(sorted(current)), encoding="utf-8")
            tmp.replace(manifest)
            index = target / "crop-index.json"
            tmp = index.with_suffix(".tmp")
            tmp.write_text(json.dumps(crop_index[target], indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(index)
            print(f"[detail] Crop images and captions: {target}", flush=True)
        for mp, (sources, extra, tags) in sorted(stats.items()):
            if additive:
                print(f"[detail] {mp:g} MP · {sources} detail + {extra} rare crops · all additional each epoch", flush=True)
                continue
            print(f"[detail] {mp:g} MP · {sources} base crops + {extra} rare variants · "
                  f"{len(tags)} additional tag types · "
                  + ("all verified rare crops are additive training exposures" if cfg.get("rare_crop_policy") == "additive-v1"
                     else "ordinary detail crop selection"), flush=True)
    finally:
        if captioner is not None:
            captioner.close()
            print(f"[detail] Crop captions: {captioner.generated} generated, {captioner.reused} cached, "
                  f"{skipped} skipped", flush=True)
    path.with_suffix(".audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    if cfg.get("crop_audit"):
        # Keep a readable latest-preparation report in the source dataset.
        # The original run audit and cache remain authoritative for training.
        import tempfile
        report = Path(cfg["crop_audit"])
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=report.parent,
                                             prefix=".fizgig-crop-audit-", suffix=".tmp",
                                             delete=False) as f:
                tmp = Path(f.name)
                json.dump({
                    "run": path.name,
                    "views": [{"source_folder": src["folder"], "mp": src["mp"],
                               "crop_folder": src["target"]} for src in cfg["sources"]],
                    "caption_model": (recaption or {}).get("model"),
                    "captions_skipped": skipped,
                    "records": audit,
                }, f, indent=2, ensure_ascii=False)
            tmp.replace(report)
            print(f"[detail] Crop audit: {report}", flush=True)
        except OSError as exc:
            print(f"[detail] Could not write dataset crop audit ({exc}); run audit is available.", flush=True)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
