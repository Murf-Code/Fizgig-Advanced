"""Prepare matched C50 controls and vision-ranked alternate crops once per comparison."""
from collections import Counter
import gc
import json
import shutil
from pathlib import Path
from time import perf_counter

from PIL import Image
from safetensors.torch import save_file
import torch

from fizgig.dataset import taggers, wd_tagger as wd
from fizgig.krea2.patch_tags import image_tags, without_style_trigger
from fizgig.dataset.annotation_format import parse_annotation
from fizgig.dataset.tag_variants import split_tags
from fizgig.krea2.patch_experiment import read, save
from fizgig.krea2.patch_ratios import checksum
from fizgig.krea2.staged_resolution import encode


def captions(source, cfg, rows):
    counts, texts = Counter(), {}
    trigger = without_style_trigger(cfg["trigger"]).rstrip(",")
    for row in rows:
        name = row["source"]
        if Path(name).name != name or name not in cfg["images"]:
            raise ValueError("Unexpected pilot filename")
        path = (Path(cfg["folder"]) / name).with_suffix(cfg["ext"])
        tags = split_tags(image_tags(path))
        if not tags:
            raise ValueError(f"Combined FaPS needs comma-separated image tags in {path}")
        tags = [t for t in tags if wd.norm(t) != wd.norm(trigger)]
        counts.update({wd.norm(t) for t in tags})
        texts[name] = ", ".join(([trigger] if trigger else []) + tags)
    return texts, counts


def judge(tagger, threshold, text, pixels, counts, total):
    scores = tagger.scores(pixels)
    who = getattr(tagger, "who", wd.WHO)
    caption, dropped = wd.trim(text, scores, tagger.categories, keep_score=threshold, who=who,
                               stand_ins=getattr(tagger, "stand_ins", None), renames=getattr(tagger, "renames", None),
                               prefixes=getattr(tagger, "prefixes", ()))
    visible = {}
    for tag in parse_annotation(caption).tags:
        key = wd.norm(tag)
        category = tagger.categories.get(key)
        if 0 < counts[key] < total and category in (wd.GENERAL, *who):
            score = float(scores.get(key, 0))
            if score >= wd.bar_for(key, category, threshold):
                visible[key] = score
    return dict(caption=caption, dropped=dropped, visible=visible,
                score=sum(v / counts[k] for k, v in visible.items()))


def candidates(image, mask, scale, origin, judge_crop):
    w, h = [max(16, round(n * (scale / 100)**.5 / 16) * 16) for n in image.size]
    dx, dy = image.width - w, image.height - h
    positions = [tuple(origin), (0, 0), (dx, 0), (0, dy), (dx, dy), (dx//32*16, dy//32*16)]
    if scale == 75:
        positions = positions[:1]
    options = []
    for x, y in dict.fromkeys(positions):
        box = x, y, x+w, y+h
        if mask is not None and not mask.crop(box).getbbox():
            continue
        options.append(dict(box=box, **judge_crop(image.crop(box))))
    if not options or options[0]["box"][:2] != tuple(origin):
        raise ValueError("Invalid masked control crop")
    return options


@torch.no_grad()
def prepare(root, driver):
    start = perf_counter()
    source = root.parent
    info = json.loads(read(root / "stages.json"))
    if not info["swap_profile"]:
        raise ValueError("Combined FaPS needs a verified swap calibration for this GPU and checkpoint")
    cfg = json.loads(read(source / "experiment.json"))
    plan = json.loads(read(source / "cache/ready.json"))
    rows = json.loads(read(source / "sources.json"))
    texts, counts = captions(source, cfg, rows)
    name, module, folder = taggers.research_tagger()
    tagger = module.Tagger(folder)
    audit = dict(tagger=name, threshold=module.KEEP_SCORE, counts=counts, sources={})
    probes, prompts = [], {}
    dest = root / "views"
    try:
        for row in rows:
            item = plan["sources"][row["image"]]
            key = str(item["index"])
            image = Image.open(source / "cache" / key / "native.png").convert("RGB")
            mask = Image.open(source / row["mask"]).convert("L") if item["mask"] else None
            text = texts[row["source"]]
            record = audit["sources"][key] = dict(source=row["source"], text=text, views={})
            for scale in (75, 50, 25):
                control = "detail" if scale == 25 else f"crop{scale}"
                origin = item["origin"] if scale == 25 else [a*8 for a in info["offsets"][key][control]]
                choices = candidates(image, mask, scale, origin,
                                     lambda pic, tagger=tagger: judge(tagger, module.KEEP_SCORE, text, pic, counts, len(rows)))
                record["views"][control] = choices[0]
                if scale != 75:
                    best = max(choices, key=lambda c: c["score"])
                    view = f"cropRare{scale}"
                    record["views"][view] = best
                    record[view] = choices
                    for tag, score in best["visible"].items():
                        probes.append((counts[tag], -score, tag, best["caption"], row["source"]))
            for view, result in record["views"].items():
                prompts[dest / key / f"{view}-cond.safetensors"] = result["caption"]
            print(f"Verified crop tags for {row['source']}", flush=True)
    finally:
        tagger.close()
    del tagger
    gc.collect()
    torch.cuda.empty_cache()
    save(root / "crop-audit.json", audit)
    if not probes:
        raise ValueError("No non-universal image tag passed the Crop Tool threshold. Check crop-audit.json.")
    rare = []
    for _, _, tag, caption, filename in sorted(probes):
        if any(p["tag"] == tag or p["caption"] == caption for p in rare):
            continue
        rare.append(dict(tag=tag, caption=caption, source=filename, seed=plan["seed"]+701+len(rare)))
        if len(rare) == 2:
            break
    if len(rare) == 1:
        rare.append(dict(rare[0], seed=rare[0]["seed"]+1))
    for i, probe in enumerate(rare):
        prompts[dest / f"rare-{i}.safetensors"] = probe["caption"]
    vae = driver.load_vae(cfg["models"]["krea2_vae"], "cuda")
    torch.manual_seed(plan["seed"])
    for row in rows:
        item = plan["sources"][row["image"]]
        key = str(item["index"])
        image = Image.open(source / "cache" / key / "native.png").convert("RGB")
        mask = Image.open(source / row["mask"]).convert("L") if item["mask"] else None
        for scale in (50, 25):
            view = f"cropRare{scale}"
            box = audit["sources"][key]["views"][view]["box"]
            path = dest / key / f"{view}.safetensors"
            if box == audit["sources"][key]["views"]["detail" if scale == 25 else "crop50"]["box"]:
                base = source / "cache" / key / "detail.safetensors" if scale == 25 else dest / key / "crop50.safetensors"
                shutil.copyfile(base, path)
            else:
                save_file(encode(driver, vae, image.crop(box), mask.crop(box) if mask else None), str(path))
            info["offsets"][key][view] = [v//8 for v in box[:2]]
            info["files"][path.relative_to(dest).as_posix()] = checksum(path)
    del vae
    gc.collect()
    torch.cuda.empty_cache()
    encoder_path = cfg["models"]["krea2_text_encoder"]
    if checksum(Path(encoder_path)) != plan["encoder"]:
        raise ValueError("Pilot text encoder changed")
    encoder = driver.load_text_encoder(encoder_path, "cuda")
    try:
        for path, text in prompts.items():
            cond, = driver.encode_text(encoder, [text])
            if not torch.isfinite(cond["hidden_states"]).all():
                raise ValueError("Nonfinite crop embedding")
            save_file({k: v.contiguous() for k, v in cond.items()}, str(path))
            info["files"][path.relative_to(dest).as_posix()] = checksum(path)
    finally:
        driver.unload_text_encoder(encoder)
    info["rare"] = rare
    info["prepare_seconds"] += perf_counter()-start
    save(root / "stages.json", info)
