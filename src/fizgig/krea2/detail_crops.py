"""Prepare separate, inspectable crop images and captions without modifying originals."""
from collections import Counter
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PIL import Image, ImageOps
from fizgig.dataset import masks, taggers, wd_tagger as wd
from fizgig.dataset.image_dataset import glob_images
from fizgig.dataset.tag_variants import split_tags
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
        if tagger is not None and split_tags(caption):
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


def prepare(path):
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    counts, texts, jobs = Counter(), {}, []
    destinations = {}
    for src in cfg["sources"]:
        for name in sorted(glob_images(src["folder"], caption_extension=src["ext"])):
            pic = Path(name)
            # Different extensions can share a caption/stem. Both would write the
            # same generated PNG and latent cache, so reject before any output.
            dest = (str(Path(src["target"]).resolve()).casefold(), pic.stem.casefold())
            previous = destinations.setdefault(dest, pic)
            if previous != pic:
                raise ValueError(f"Ambiguous detail crop destination: {previous} and {pic}. Rename one image.")
            if pic not in texts:
                text = pic.with_suffix(src["ext"]).read_text(encoding="utf-8-sig").strip()
                texts[pic] = text
                counts.update({wd.norm(t) for t in split_tags(text) or []})
            jobs.append((pic, src))
    tagger, threshold = None, 0
    if cfg["rare"] or cfg["verify"]:
        name, module, folder = taggers.research_tagger()
        print(f"[detail] Checking crop tags with {name}", flush=True)
        tagger, threshold = module.Tagger(folder), module.KEEP_SCORE
    audit = []
    try:
        for i, (pic, src) in enumerate(jobs, 1):
            target = Path(src["target"])
            target.mkdir(parents=True, exist_ok=True)
            with Image.open(pic) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
            mask_path = masks.mask_for(pic)
            mask = None
            if mask_path:
                with Image.open(mask_path) as raw_mask:
                    mask = ImageOps.exif_transpose(raw_mask).convert("L").resize(image.size)
            ratio = min(.5, src["mp"]/cfg["stages"][0]["mp"])
            pick = choose(image, mask, ratio, texts[pic], counts, len(texts), tagger, threshold,
                          cfg["rare"], cfg["verify"])
            image.crop(pick["box"]).save(target / (pic.stem + ".png"))
            out = target / (pic.stem + "-masklabel.png")
            if mask is not None:
                mask.crop(pick["box"]).save(out)
            else:
                out.unlink(missing_ok=True)
            (target / (pic.stem + src["ext"])).write_text(pick["caption"], encoding="utf-8")
            audit.append(dict(source=str(pic), mp=src["mp"], source_count=len(texts),
                              tag_counts={tag: counts[tag] for tag in pick.get("visible", {})}, **pick))
            print(f"[detail] {i}/{len(jobs)} · {pic.name} · {len(pick.get('dropped', []))} tags removed", flush=True)
    finally:
        if tagger is not None:
            tagger.close()
    path.with_suffix(".audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
