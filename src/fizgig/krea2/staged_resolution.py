"""Fork the completed eight-epoch full-resolution pilot and measure retention."""
import gc
import hashlib
import json
import random
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
from safetensors.torch import load_file, save_file
import torch

from fizgig.dataset.image_dataset import BucketSelector
from fizgig.krea2.patch_experiment import blind_archive, read, save
from fizgig.krea2.patch_ratios import checksum, load_ratio, prepare_ratios
from fizgig.krea2.patch_sampling import seed_for
from fizgig.krea2.patch_tags import image_tags

ARMS = ("Full", "Descending", "Crops", "Reinforced")
COMBINED = ("Full", "StageA", "StageB", "StageC", "StageD", "StageE")
EPOCHS = (10, 12, 16)
PAIRS = (1, 4)


def combined_views(arm, visits, seed):
    """Matched bursts at stage boundaries, exact C50 among remaining visits."""
    if arm == "Full":
        return ["native"] * len(visits)
    grids = {"StageA": (75, 50, 25), "StageB": (50, 50, 25), "StageC": (25, 25, 25),
             "StageD": (50, 50, 25), "StageE": (25, 25, 25)}[arm]
    result = []
    for start, end, grid in zip((8, 10, 12), EPOCHS, grids):
        rows = [v for v in visits if start <= v.epoch < end]
        burst = 2 * (round(len(visits)*.05* (end-8)/8) - round(len(visits)*.05* (start-8)/8))
        groups = {}
        for i, visit in enumerate(rows[:len(rows)-burst]):
            groups.setdefault(visit.source, []).append(i)
        rng = random.Random(seed_for(seed, start, "combined"))
        odd = [key for key, slots in groups.items() if len(slots) % 2]
        extra = set(rng.sample(odd, len(odd)//2))
        crops = {i for key, slots in groups.items() for i in rng.sample(slots, len(slots)//2 + (key in extra))}
        crop = "detail" if grid == 25 else f"crop{grid}"
        if arm in ("StageD", "StageE"):
            crop = f"cropRare{grid}"
        whole = "small" if grid == 25 else f"whole{grid}"
        result.extend(crop if i in crops else whole for i in range(len(rows)-burst))
        result.extend(["native"] * burst)
    return result


def view_grid(view):
    if view == "native":
        return "100"
    return "25" if view in ("detail", "small") else view[-2:]


def stage_view(arm, visit, position, seed):
    if arm == "Full" or (arm == "Reinforced" and position % 10 == 5):
        return "native"
    start, length, scale = ((8, 2, 75) if visit.epoch < 10 else
                            (10, 2, 50) if visit.epoch < 12 else (12, 4, 25))
    rng = random.Random(seed_for(seed, visit.source, start, "staged"))
    crop = arm != "Descending" and visit.epoch in rng.sample(range(start, start + length), length // 2)
    if scale == 25:
        return "detail" if crop else "small"
    return f"crop{scale}" if crop else f"whole{scale}"


def encode(driver, vae, image, mask=None):
    latent, = driver.encode_images(vae, [np.array(image)])
    if not torch.isfinite(latent).all():
        raise ValueError("Nonfinite staged latent")
    tensors = {"latent": latent.contiguous()}
    if mask is not None:
        weight = mask.resize(latent.shape[-2:][::-1], Image.Resampling.BOX)
        if not weight.getbbox():
            raise ValueError("Empty staged crop mask")
        tensors["mask"] = torch.from_numpy(np.array(weight)).float()[None, None] / 255
    return tensors


@torch.no_grad()
def prepare(root, review, driver):
    start = perf_counter()
    source = root.parent
    prepare_ratios(root, review)
    cfg = json.loads(read(source / "experiment.json"))
    cache = source / "cache"
    plan = json.loads(read(cache / "ready.json"))
    path = cfg["models"]["krea2_vae"]
    if checksum(Path(path)) != plan["vae"]:
        raise ValueError("Pilot VAE changed")
    info = dict(resume=checksum(source / "A/work/resume.pt"), offsets={}, validation=[])
    from fizgig.krea2.swap_calibration import profile_for
    config = json.loads(read(source / "A/work/config.json"))
    info["swap_profile"] = profile_for(source, config, info["resume"])
    if info["swap_profile"] and not info["swap_profile"].get("repeat_deltas"):
        print(f"Using calibrated block swap {info['swap_profile']['swaps']}", flush=True)
    vae = driver.load_vae(path, "cuda")
    torch.manual_seed(plan["seed"])
    dest = root / "views"
    dest.mkdir()
    for row in json.loads(read(source / "sources.json")):
        item = plan["sources"][row["image"]]
        index = item["index"]
        image = Image.open(cache / str(index) / "native.png").convert("RGB")
        if hashlib.sha256(image.tobytes()).hexdigest() != item["pixels"]:
            raise ValueError("Changed native image")
        mask = None
        if item["mask"]:
            if checksum(source / row["mask"]) != item["mask"]:
                raise ValueError("Changed source mask")
            mask = Image.open(source / row["mask"]).convert("L")
        folder = dest / str(index)
        folder.mkdir()
        offsets = info["offsets"][str(index)] = {}
        for scale in (75, 50):
            size = tuple(max(16, round(n * (scale / 100)**.5 / 16) * 16) for n in image.size)
            # Anchor each larger crop around the fixed quarter-area detail box.
            x, y = [min(n - w, max(0, round((a + n/4 - w/2) / 16) * 16))
                    for n, w, a in zip(image.size, size, item["origin"])]
            box = x, y, x + size[0], y + size[1]
            for crop in (False, True):
                view = f"crop{scale}" if crop else f"whole{scale}"
                pixels = image.crop(box) if crop else image.resize(size, Image.Resampling.LANCZOS)
                weight = mask.crop(box) if crop and mask is not None else mask
                save_file(encode(driver, vae, pixels, weight), str(folder / f"{view}.safetensors"))
                offsets[view] = [x//8, y//8] if crop else [0, 0]
        print(f"Prepared staged views {index+1}/{len(plan['sources'])}", flush=True)

    validation_tags = validation_views(source, cfg, plan, dest, info, driver, vae)
    if validation_tags:
        del vae
        gc.collect()
        torch.cuda.empty_cache()
        encoder_path = cfg["models"]["krea2_text_encoder"]
        if checksum(Path(encoder_path)) != plan["encoder"]:
            raise ValueError("Pilot text encoder changed")
        encoder = driver.load_text_encoder(encoder_path, "cuda")
        try:
            for i, text in enumerate(validation_tags):
                encode_condition(driver, encoder, text, dest / f"validation-{i}-cond.safetensors")
        finally:
            driver.unload_text_encoder(encoder)
        info["validation_tags"] = validation_tags
    info["files"] = {p.relative_to(dest).as_posix(): checksum(p) for p in dest.rglob("*.safetensors")}
    info["prepare_seconds"] = perf_counter() - start
    save(root / "stages.json", info)


def continuation(root, config, resume):
    data = load_ratio(root, config["plan"])
    info = json.loads(read(root / "stages.json"))
    if data["base"] != config["base"] or checksum(resume) != info["resume"]:
        raise ValueError("Pilot base or epoch 8 resume checkpoint changed")
    for name, signature in info["files"].items():
        if checksum(root / "views" / name) != signature:
            raise ValueError(f"Changed staged view {name}")
    return info, data


def step_loss(driver, model, visit, latent, cond, mask):
    # Every stage uses the original visit sigma and a unit-variance draw for its actual grid.
    noise = torch.randn(latent.shape, generator=torch.Generator().manual_seed(visit.noise_seed))
    loss_fn = driver._block_local_training_loss if driver.global_replay else driver.loss_at
    return loss_fn(model, latent, noise, torch.tensor([visit.sigma]), cond, loss_mask=mask)


@torch.no_grad()
def evaluate(driver, model, net, args, count, info, data, device):
    root = args.output.parent.parent
    model.eval()
    if args.swap:
        driver.block_swap_mode(model, True)
    sweep = info.get("reinforcement", False)
    if sweep:
        root = args.cache.parent
    conditioning = args.cache if sweep else root / "conditioning"
    negative = load_file(str(conditioning / "prompt-0.safetensors"))
    metrics = {}
    epochs = ((10, 16) if args.arm == "Full16" else (16,)) if sweep else (8, *EPOCHS)
    for epoch in epochs:
        if epoch == 8 and args.arm != "Full":
            continue
        path = (args.cache.parent / "A/work" if epoch == 8 else args.output) / f"step-{epoch*count}.safetensors"
        if net.load_trainable(str(path)) != len(net.parameters()) // 2:
            raise ValueError("Incomplete staged export")
        print(f"Validating {args.arm} epoch {epoch} on {len(info['validation'])} holdouts", flush=True)
        losses = {}
        for i, name in enumerate(info["validation"]):
            print(f"[FaPS] Validating {args.arm} epoch {epoch} · holdout {i+1}/{len(info['validation'])}", flush=True)
            z = load_file(str(root / "views" / f"validation-{i}.safetensors"))["latent"].unsqueeze(0).to(device)
            path_cond = (root / "views" / f"validation-{i}-cond.safetensors" if info.get("validation_tags")
                         else args.cache / "0/cond.safetensors")
            cond = load_file(str(path_cond))
            noise = torch.randn(z.shape, generator=torch.Generator().manual_seed(1234+i))
            losses[name] = float(driver.loss_at(model, z, noise, torch.tensor([.5]), cond))
        metrics[epoch] = losses
        if epoch in (8, 16):
            for i, probe in enumerate(info.get("rare", [])):
                print(f"Rendering {args.arm} epoch {epoch} · rare tag {probe['tag']} · seed {probe['seed']}", flush=True)
                cond = load_file(str(root / "views" / f"rare-{i}.safetensors"))
                z = driver.generate(model, cond, 1024, 1024, steps=28, seed=probe["seed"], cfg=4.5, neg_cond=negative)
                if not torch.isfinite(z).all():
                    raise ValueError("Nonfinite rare tag preview")
                save_file({"z": z.cpu().contiguous()}, str(args.output / f"{epoch}-rare-{i}.safetensors"))
        if epoch == 8 or info.get("retention"):
            continue
        for n in (range(1, len(data["pairs"])+1) if sweep else PAIRS):
            seed = data["pairs"][n-1][2]
            cond = load_file(str(conditioning / f"prompt-{n}.safetensors"))
            print(f"Rendering {args.arm} epoch {epoch}, seed {seed}", flush=True)
            z = driver.generate(model, cond, 1024, 1024, steps=28, seed=seed, cfg=4.5, neg_cond=negative)
            if not torch.isfinite(z).all():
                raise ValueError("Nonfinite staged preview")
            save_file({"z": z.cpu().contiguous()}, str(args.output / f"{epoch}-{n}.safetensors"))
    print(f"[FaPS] Saving validation results and final adapter for {args.arm}", flush=True)
    save(args.output / "validation.json", metrics)
    shutil.copyfile(path, args.output.parent / (args.queue_name + ".safetensors"))


def report(out, driver):
    root, arm = out.parent, out.name
    work = out / "work"
    data = json.loads(read(root / "references.json"))
    info = json.loads(read(root / "stages.json"))
    cfg = json.loads(read(root.parent / "experiment.json"))
    vae = driver.load_vae(cfg["models"]["krea2_vae"], "cuda")
    steps = [json.loads(line) for line in read(work / "steps.jsonl").splitlines()]
    if len(steps) != data["updates"]:
        raise ValueError("Incomplete continuation")
    samples = out / "sample"
    samples.mkdir()
    print(f"Decoding {arm} previews and writing results to {out}", flush=True)
    arms = COMBINED if info.get("rare") else ARMS
    for epoch in ((8, 16) if arm == "Full" else (16,)):
        for i in range(len(info.get("rare", []))):
            z = load_file(str(work / f"{epoch}-rare-{i}.safetensors"))["z"]
            driver.decode(vae, z, 1024, 1024).save(samples / f"{epoch}-rare-{i}.png")
    times = {}
    previous = 0
    for epoch in EPOCHS:
        rows = [r for r in steps if previous < r["epoch"] <= epoch]
        times[epoch] = dict(seconds=sum(r["seconds"] + r["switch_seconds"] for r in rows), updates=len(rows),
                            swap=rows[0]["swap"], swaps=sorted({r["swap"] for r in rows}), switch_seconds=sum(r["switch_seconds"] for r in rows),
                            crops=sum(r["view"].startswith(("detail", "crop")) for r in rows),
                            full=sum(r["view"] == "native" for r in rows))
        previous = epoch
        for n in PAIRS:
            z = load_file(str(work / f"{epoch}-{n}.safetensors"))["z"]
            driver.decode(vae, z, 1024, 1024).save(samples / f"{epoch}-{n}.png")
    elapsed = steps[-1]["training_elapsed"]
    if (work / "restore.json").exists():
        elapsed += json.loads(read(work / "restore.json"))["seconds"]
    shared = data["arms"]["A"]["training_elapsed"]
    save(out / "result.json", dict(stages=times, continuation_seconds=elapsed, total_seconds=shared+elapsed,
         peak_allocated=max(r["allocated"] for r in steps), peak_reserved=max(r["reserved"] for r in steps),
         validation=json.loads(read(work / "validation.json")), export=checksum(work / f"step-{2*len(steps)}.safetensors")))
    results = {a: json.loads(read(root / a / "result.json")) for a in arms if (root / a / "result.json").exists()}
    for result in results.values():
        for field in ("continuation", "total"):
            result[field+"_savings_pct"] = 100*(1-result[field+"_seconds"]/results["Full"][field+"_seconds"])
    save(root / "comparison.json", dict(source=data["source"], checkpoint=info["resume"], shared_seconds=shared,
         prepare_seconds=info["prepare_seconds"], validation_images=info["validation"], swap_profile=info.get("swap_profile"), arms=results,
         rare=info.get("rare", []), pairs=[data["pairs"][n-1] for n in PAIRS]))
    if len(results) < len(arms):
        return

    def image(label, i):
        n = PAIRS[i-1]
        if label == "Epoch8":
            path = root / "conditioning" / f"A-{n}.png"
        else:
            group, epoch = label.split("-")
            path = root / group / "sample" / f"{epoch}-{n}.png"
        with Image.open(path) as im:
            return im.copy()

    labels = ["Epoch8"] + [f"{a}-{e}" for a in arms for e in EPOCHS]
    blind_archive(root, [data["pairs"][n-1] for n in PAIRS], labels, image)
    if info.get("rare"):
        def rare_image(label, i):
            group, epoch = ("Full", 8) if label == "Epoch8" else (label, 16)
            with Image.open(root / group / "sample" / f"{epoch}-rare-{i-1}.png") as im:
                return im.copy()

        rare = root / "rare"
        rare.mkdir()
        pairs = [(i, p["caption"], p["seed"]) for i, p in enumerate(info["rare"], 1)]
        blind_archive(rare, pairs, ["Epoch8", *arms], rare_image)


def encode_condition(driver, encoder, text, path):
    cond, = driver.encode_text(encoder, [text])
    if not torch.isfinite(cond["hidden_states"]).all():
        raise ValueError("Nonfinite caption embedding")
    save_file({k: t.contiguous() for k, t in cond.items()}, str(path))


def validation_views(source, cfg, plan, dest, info, driver, vae):
    # Use the shared trigger only for pilots trained with one.
    seen = {s["pixels"] for s in plan["sources"].values()}
    buckets = BucketSelector((1024, 1024), reso_steps=32)
    validation_tags = []
    for name in json.loads(read(source / "selection.json"))["unused"]:
        path = Path(cfg["folder"]) / name
        if not path.is_file():
            continue
        if not cfg["trigger"]:
            text = image_tags(path.with_suffix(cfg["ext"]))
            if not text:
                continue
        with Image.open(path) as im:
            pic = ImageOps.exif_transpose(im).convert("RGB")
        size = tuple(map(int, buckets.get_bucket_resolution(pic.size)))
        frame = ImageOps.fit(pic, size, method=Image.Resampling.LANCZOS)
        key = hashlib.sha256(frame.tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        idx = len(info["validation"])
        save_file(encode(driver, vae, frame), str(dest / f"validation-{idx}.safetensors"))
        info["validation"].append(name)
        if not cfg["trigger"]:
            validation_tags.append(text)
        if idx == 3:
            break
    return validation_tags
