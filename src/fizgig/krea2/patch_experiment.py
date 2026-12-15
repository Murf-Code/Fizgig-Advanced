"""Shared preparation, matched previews and blind outputs for the web queue."""
import hashlib
import json
from pathlib import Path
import random
import secrets
import shutil
import statistics
from time import perf_counter, strftime
from zipfile import ZipFile

from PIL import Image, ImageOps
from safetensors.torch import load_file, save_file
import torch

from fizgig.krea2.patch_tags import image_tags, without_style_trigger
from fizgig.dataset.image_dataset import BucketSelector
from fizgig.dataset.masks import mask_for
from fizgig.krea2.patch_sampling import seed_for


def read(path):
    return path.read_text(encoding="utf8")


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def make_sources(root, cfg):
    """Choose distinct images once, normalize to a common field per pair and preserve originals."""
    folder = Path(cfg["folder"])
    paths = list(cfg["images"])
    random.Random(42).shuffle(paths)
    selected, seen, skipped = [], set(), []
    schedule = cfg.get("progressive")
    side = round(32 * schedule["peak"]**.5)*32 if schedule else 1024
    buckets = BucketSelector((side, side), reso_steps=32)
    dest = root / "inputs"
    dest.mkdir()
    for name in paths:
        if not schedule and len(selected) == 24:
            break
        path = folder / name
        sidecar = path.with_suffix(cfg["ext"])
        caption = without_style_trigger(cfg["trigger"]) or image_tags(sidecar)
        if not caption:
            skipped.append([name, "missing caption or trigger"])
            continue
        with Image.open(path) as im:
            picture = ImageOps.exif_transpose(im).convert("RGB")
        size = tuple(map(int, buckets.get_bucket_resolution(picture.size)))
        if not schedule and (any(a < b // 2 for a, b in zip(picture.size, size)) or max(picture.size) > 4 * min(picture.size)):
            skipped.append([name, "insufficient source detail or extreme aspect ratio"])
            continue
        frame = ImageOps.fit(picture, size, method=Image.Resampling.LANCZOS)
        key = hashlib.sha256(frame.tobytes()).hexdigest()
        if key in seen:
            skipped.append([name, "duplicate"])
            continue
        seen.add(key)
        i = len(selected)
        row = dict(image=f"inputs/{i}.png", caption=caption, source=name, size=size,
                   original=picture.size, upscaled=any(a < b for a, b in zip(picture.size, size)))
        mask_path = mask_for(path) if cfg["masked"] else None
        mask = None
        if mask_path:
            with Image.open(mask_path) as im:
                mask = ImageOps.exif_transpose(im).convert("L")
            if mask.size != picture.size:
                raise ValueError(f"Mask dimensions differ for {name}")
            mask = ImageOps.fit(mask, size, method=Image.Resampling.BILINEAR)
            row["mask"] = f"inputs/{i}-mask.png"
            mask.save(root / row["mask"])
        if not schedule:
            rng = random.Random(seed_for(42, name, "detail"))
            w, h = size
            # Limit background-only crops without using a texture score.
            for _ in range(32):
                x, y = [16 * rng.randint(0, n // 32) for n in size]
                if mask is None or mask.crop((x, y, x+w//2, y+h//2)).getbbox():
                    break
            else:
                raise ValueError(f"No valid masked crop for {name}")
            row["origin"] = [x, y]
        frame.save(root / row["image"])
        selected.append(row)
    if not selected:
        raise ValueError("No usable sources. Check the image sizes, captions and trigger word.")
    save(root / "sources.json", selected)
    save(root / "selection.json", dict(skipped=skipped, unused=paths[len(selected)+len(skipped):]))
    epochs = schedule["epochs"] if schedule else 8
    print(f"FaPS selected {len(selected)} images. {sum(s['upscaled'] for s in selected)} upscaled. "
          f"{len(skipped)} skipped. {len(selected)*epochs} updates per arm.", flush=True)


def dataset_prompts(source, cfg, destination, seeds):
    """Read current sidecars for this pilot's actual selected images, even for trigger-only training."""
    folder = Path(cfg["folder"])
    trigger = cfg["trigger"].strip().casefold()
    candidates = []
    for row in json.loads(read(source / "sources.json")):
        name = row["source"]
        if Path(name).name != name or name not in cfg["images"]:
            raise ValueError("Unexpected FaPS source filename")
        sidecar = (folder / name).with_suffix(cfg["ext"])
        if not sidecar.is_file():
            continue
        text = image_tags(sidecar)
        tags = frozenset(t.strip().casefold() for t in text.split(",")) - {"", trigger}
        if tags:
            candidates.append((tags, text, name))
    if not candidates:
        raise ValueError(f"No descriptive image tags found in {folder}. Check the selected images' "
                         f"{cfg['ext']} caption files. Empty and trigger-only captions are skipped.")
    # Source order is the pilot's seeded shuffle. Prefer a different tag set for the second prompt.
    first = candidates[0][0]
    other = min(candidates, key=lambda x: len(first & x[0]) / len(first | x[0]))
    chosen = [candidates[0]] + ([other] if other[0] != first else [])
    records = [dict(source=name, caption=text, seed=seed)
               for (_, text, name), seed in zip(chosen, seeds)]
    save(destination / "prompt-sources.json", records)
    for i, record in enumerate(records, 1):
        print(f"FaPS preview {i} uses tags from {record['source']}", flush=True)
    return [[r["caption"], r["seed"]] for r in records]


def encode_prompts(driver, encoder, cache, prompts):
    for i, caption in enumerate([""] + [p for p, _ in prompts]):
        cond, = driver.encode_text(encoder, [caption])
        if not torch.isfinite(cond["hidden_states"]).all():
            raise ValueError("Nonfinite preview caption embedding")
        save_file({k: t.contiguous() for k, t in cond.items()}, str(cache / f"prompt-{i}.safetensors"))


@torch.no_grad()
def render(driver, model, net, args, limit, plan):
    """Reload the exported adapter and render before releasing the DiT. Decode in a fresh process."""
    start = perf_counter()
    out = args.output.parent
    path = out / (args.queue_name + ".safetensors")
    shutil.copyfile(args.output / f"step-{limit}.safetensors", path)
    if net.load_trainable(str(path)) != len(net.parameters()) // 2:
        raise ValueError("Export reload missed trainable LoRA modules")
    model.eval()
    if args.swap:
        driver.block_swap_mode(model, True)
    negative = load_file(str(args.cache / "prompt-0.safetensors"))
    for group in (["base", args.arm] if args.arm == "A" else [args.arm]):
        net.set_trainable_multiplier(0. if group == "base" else 1.)
        for i, (prompt, seed) in enumerate(plan["prompts"], 1):
            cond = load_file(str(args.cache / f"prompt-{i}.safetensors"))
            print(f"Rendering {group} preview {i} at 1 MP, seed {seed}", flush=True)
            z = driver.generate(model, cond, 1024, 1024, steps=28, seed=seed, cfg=4.5, neg_cond=negative)
            if not torch.isfinite(z).all():
                raise ValueError("Nonfinite preview")
            save_file({"z": z.cpu().contiguous()}, str(args.output / f"{group}-{i}.safetensors"))
    save(args.output / "render.json", {"seconds": perf_counter()-start})


def report(root, arm, name, driver):
    start = perf_counter()
    out = root / arm
    work = out / "work"
    ratio = arm in ("C25", "C75", "C100")
    source = root.parent if ratio else root
    cfg = json.loads(read(source / "experiment.json"))
    plan = json.loads(read(source / "cache" / "ready.json"))
    if ratio:
        from fizgig.krea2.patch_ratios import bundle_ratios, load_ratio
        data = load_ratio(root, json.loads(read(work / "config.json"))["plan"])
        plan["prompts"] = [pair[1:] for pair in data["pairs"]]
    vae = driver.load_vae(cfg["models"]["krea2_vae"], "cuda")
    samples = out / "sample"
    samples.mkdir()
    stamp = strftime("%Y%m%d%H%M%S")
    save(samples / f".prompts_{name}.json", {"8": [text for text, _ in plan["prompts"]]})
    for group in (["base", arm] if arm == "A" else [arm]):
        for i in range(1, len(plan["prompts"])+1):
            z = load_file(str(work / f"{group}-{i}.safetensors"))["z"]
            img = driver.decode(vae, z, 1024, 1024)
            target = (root / f"base-{i}.png" if group == "base" else
                      samples / f"{name}_e000008_{i-1:02d}_{stamp}_{plan['prompts'][i-1][1]}.png")
            img.save(target)
    steps = [json.loads(line) for line in read(work / "steps.jsonl").splitlines()]
    if len(steps) != len(plan["visits"]):
        raise ValueError("Incomplete pilot log")
    result = dict(arm=arm, updates=len(steps), elapsed=steps[-1]["elapsed"],
                  training_elapsed=steps[-1]["training_elapsed"],
                  peak_allocated=max(s["allocated"] for s in steps), peak_reserved=max(s["reserved"] for s in steps),
                  render_seconds=json.loads(read(work / "render.json"))["seconds"],
                  decode_seconds=perf_counter()-start,
                  medians={k: statistics.median(s[k] for s in steps)
                           for k in ("seconds", "forward_ms", "backward_ms", "optimizer_ms")})
    if ratio:
        result["detail_updates"] = sum(s["view"] == "detail" for s in steps)
        if result["detail_updates"] * 100 != int(arm[1:]) * len(steps):
            raise ValueError("Unexpected static crop count")
    save(out / "result.json", result)
    if ratio:
        bundle_ratios(root, data)
    else:
        bundle(root, plan)


def bundle(root, plan):
    results = {a: json.loads(read(root / a / "result.json")) for a in "ABMCD"
               if (root / a / "result.json").is_file()}
    save(root / "comparison.json", dict(shared_cache_seconds=plan["prepare_seconds"], arms=results,
                                       prompts=plan["prompts"], steps=28, cfg=4.5))
    if len(results) < 5:
        return
    key = {}
    with ZipFile(root / "images.tmp", "w") as archive:
        for i, (text, seed) in enumerate(plan["prompts"], 1):
            groups = ["base", *results]
            secrets.SystemRandom().shuffle(groups)
            for j, group in enumerate(groups, 1):
                filename = f"prompt-{i}/image-{j}.png"
                image = (root / f"base-{i}.png" if group == "base" else
                         next((root / group / "sample").glob(f"*_e000008_{i-1:02d}_*.png")))
                archive.writestr(filename, image.read_bytes())
                key[filename] = group
        archive.writestr("prompts.json", json.dumps(plan["prompts"]))
    save(root / "unblind-key.json", key)
    (root / "images.tmp").replace(root / "images.zip")
    print(f"FaPS comparison complete. Results in {root}", flush=True)


@torch.no_grad()
def review_report(root, driver):
    """Decode separately from the DiT, keeping the blind package free of model labels."""
    cfg = json.loads(read(root.parent / "experiment.json"))
    review = json.loads(read(root / "review.json"))
    vae = driver.load_vae(cfg["models"]["krea2_vae"], "cuda")

    def decode(group, n):
        z = load_file(str(root / f"{group}-{n}.safetensors"))["z"]
        return driver.decode(vae, z, 1024, 1024)

    blind_archive(root, review["pairs"], ["base", *review["exports"]], decode)


def blind_archive(root, pairs, arms, get_image):
    import io

    key, prompts = {}, {}
    scores = ["image,style,detail,composition,prompt_adherence,artifacts_or_notes"]
    with ZipFile(root / "images.tmp", "x") as archive:
        for n, (_, text, seed) in enumerate(pairs, 1):
            folder = f"pair-{n:02d}"
            prompts[folder] = dict(prompt=text, seed=seed)
            groups = list(arms)
            secrets.SystemRandom().shuffle(groups)
            for j, group in enumerate(groups, 1):
                image = get_image(group, n).convert("RGB")
                image.info.clear()
                data = io.BytesIO()
                image.save(data, format="PNG")
                name = f"{folder}/image-{j}.png"
                archive.writestr(name, data.getvalue())
                key[name] = group
                scores.append(name + ",,,,,")
        archive.writestr("prompts.json", json.dumps(prompts, indent=2))
        archive.writestr("scores.csv", "\n".join(scores) + "\n")
        archive.writestr("README.txt", "Compare within each folder. Score each axis from 0 (poor) to 4 "
                         "(excellent). Ties are fine. Use the same style references throughout. "
                         "Record artifacts in notes. Finish scoring before opening the separate key.")
    save(root / "unblind-key.json", key)
    (root / "images.tmp").replace(root / "images.zip")
    print(f"FaPS review complete. Results in {root}", flush=True)
