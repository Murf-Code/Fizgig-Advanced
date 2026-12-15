"""Prepare just the scheduled views, using a shared field of view and fixed crop boxes."""
from collections import Counter, defaultdict
import gc
import json
import random
from time import perf_counter, strftime

from PIL import Image
from safetensors.torch import load_file, save_file
import torch

from fizgig.krea2 import progressive
from fizgig.krea2.patch_experiment import dataset_prompts, encode_prompts, make_sources, read, save
from fizgig.krea2.patch_ratios import checksum
from fizgig.krea2.patch_sampling import schedule, seed_for, shuffle_epoch
from fizgig.krea2.staged_resolution import encode, encode_condition


# Shared evaluation probe for both optimizer variants of the three-stage study.
WOLF_PROMPT = (
    "Ferwildir, solo, anthro, portrait, male, smiling, looking at viewer, vibrant colors, male focus, smile, "
    "detailed fur, expressive eyes, white fur, wolf, cute, blue eyes, purple background, canine, side view, "
    "fluffy, blue fur, purple fur, blue hair, spiky hair, upper body, watermark, confident expression, purple eyes"
)


def visits_for(plan):
    sources, seed, settings = plan["sources"], plan["seed"], plan["progressive"]
    epochs = settings["epochs"]
    visits = list(schedule(sources, seed, (epochs+7)//8, plan["tokens"]))[:epochs*len(sources)]
    steps = progressive.assignments(settings, len(sources), seed)
    return visits, steps


def region(pic, mask, size, seed):
    rng = random.Random(seed)
    w, h = size
    for _ in range(32):
        x, y = (16*rng.randint(0, (a-b)//16) for a, b in zip(pic.size, size))
        box = x, y, x+w, y+h
        if mask is None or mask.crop(box).getbbox():
            return box
    # For tiny masks, center the crop on an actual foreground pixel.
    bounds = mask.getbbox()
    if not bounds:
        raise ValueError("Empty training mask")
    y = bounds[1]
    x = mask.crop((0, y, pic.width, y+1)).getbbox()[0]
    x = min(pic.width-w, max(0, (x-w//2)//16*16))
    y = min(pic.height-h, max(0, (y-h//2)//16*16))
    return x, y, x+w, y+h


@torch.no_grad()
def prepare(root, driver):
    start = perf_counter()
    cfg = json.loads(read(root / "experiment.json"))
    settings = progressive.normalize(cfg["progressive"])
    models, seed = cfg["models"], cfg["sample_seed"]
    make_sources(root, cfg)
    rows = json.loads(read(root / "sources.json"))
    prompts = dataset_prompts(root, cfg, root, [seed, seed+1])
    if [stage["mp"] for stage in settings["stages"]] == [1, .5, .25]:
        probe_seed = 1236
        prompts.append([WOLF_PROMPT, probe_seed])
        path = root / "prompt-sources.json"
        records = json.loads(read(path))
        records.append(dict(source="User-supplied wolf prompt", caption=WOLF_PROMPT, seed=probe_seed))
        save(path, records)
        print(f"[FaPS] Added wolf comparison preview · seed {probe_seed}", flush=True)
    cache = root / "cache"
    cache.mkdir()
    sources = {r["image"]: dict(index=i, name=r["source"], caption=r["caption"], views={})
               for i, r in enumerate(rows)}
    plan = dict(version=1, seed=42, progressive=settings, sources=sources, prompts=prompts,
                tokens={r["image"]: r["size"][0]*r["size"][1]//256 for r in rows})
    steps = iter(progressive.assignments(settings, len(sources), plan["seed"]))
    required = defaultdict(set)
    ordered = sorted(sources)
    for epoch in range(settings["epochs"]):
        batch = ordered.copy()
        shuffle_epoch(batch, plan["seed"], epoch)
        for key in batch:
            required[key].add(next(steps)[1])
    crops = []
    torch.manual_seed(plan["seed"])
    vae = driver.load_vae(models["krea2_vae"], "cuda")
    for i, row in enumerate(rows):
        folder = cache / str(i)
        folder.mkdir()
        key = row["image"]
        image = Image.open(root / key).convert("RGB")
        mask = Image.open(root / row["mask"]).convert("L") if row.get("mask") else None
        for view in sorted(required[key]):
            detail = view.startswith("detail")
            mp = int(view[6:] if detail else view[5:])/100
            size = progressive.size_for(image.size, mp, settings["peak"])
            box = None
            if detail:
                box = region(image, mask, size, seed_for(42, row["source"], view))
                pixels = image.crop(box)
                weight = mask.crop(box) if mask is not None else None
                pixels.save(folder / f"{view}.png")
                crops.append((i, view))
            else:
                pixels = image.resize(size, Image.Resampling.LANCZOS)
                weight = mask
            save_file(encode(driver, vae, pixels, weight), str(folder / f"{view}.safetensors"))
            sources[key]["views"][view] = dict(size=size, box=box)
        print(f"[cache] images {i+1}/{len(rows)}", flush=True)
    del vae
    gc.collect()
    torch.cuda.empty_cache()
    if crops:
        from fizgig.krea2 import combined_crops as cc
        from fizgig.dataset.tag_variants import split_tags
        name, module, path = cc.taggers.research_tagger()
        tagger = module.Tagger(path)
        plan.update(tagger=name, threshold=module.KEEP_SCORE)
        counts = Counter(cc.wd.norm(t) for r in rows for t in set(split_tags(r["caption"]) or []))
        try:
            for n, (i, view) in enumerate(crops, 1):
                row = rows[i]
                with Image.open(cache / str(i) / f"{view}.png") as pic:
                    audit = cc.judge(tagger, module.KEEP_SCORE, row["caption"], pic, counts, len(rows))
                sources[row["image"]]["views"][view].update(audit)
                print(f"[cache] crops {n}/{len(crops)}", flush=True)
        finally:
            tagger.close()
        del tagger
        gc.collect()
        torch.cuda.empty_cache()
    encoder = driver.load_text_encoder(models["krea2_text_encoder"], "cuda")
    try:
        for i, item in enumerate(sources.values()):
            folder = cache / str(i)
            encode_condition(driver, encoder, item["caption"], folder / "cond.safetensors")
            for view, data in item["views"].items():
                if view.startswith("detail"):
                    encode_condition(driver, encoder, data["caption"], folder / f"{view}-cond.safetensors")
            print(f"[cache] captions {i+1}/{len(rows)}", flush=True)
        encode_prompts(driver, encoder, cache, prompts)
    finally:
        driver.unload_text_encoder(encoder)
    plan["files"] = {p.relative_to(cache).as_posix(): checksum(p) for p in cache.rglob("*.safetensors")}
    plan["prepare_seconds"] = perf_counter()-start
    save(cache / "ready.json", plan)


def report(root, name, driver):
    cfg = json.loads(read(root / "experiment.json"))
    plan = json.loads(read(root / "cache/ready.json"))
    out = root / "Progressive"
    work = out / "work"
    steps = progressive.assignments(plan["progressive"], len(plan["sources"]), plan["seed"])
    records = [json.loads(line) for line in read(work / "steps.jsonl").splitlines()]
    if [(r["stage"], r["view"]) for r in records] != steps:
        raise ValueError("Incomplete progressive schedule")
    epochs = plan["progressive"]["epochs"]
    samples = out / "sample"
    samples.mkdir()
    stamp = strftime("%Y%m%d%H%M%S")
    save(samples / f".prompts_{name}.json", {str(epochs): [p[0] for p in plan["prompts"]]})
    vae = driver.load_vae(cfg["models"]["krea2_vae"], "cuda")
    for i, (_, seed) in enumerate(plan["prompts"], 1):
        z = load_file(str(work / f"Progressive-{i}.safetensors"))["z"]
        driver.decode(vae, z, 1024, 1024).save(samples / f"{name}_e{epochs:06d}_{i-1:02d}_{stamp}_{seed}.png")
    stages = []
    groups = defaultdict(list)
    for record in records:
        groups[record["stage"]].append(record)
    for i, spec in enumerate(plan["progressive"]["stages"], 1):
        rows = groups[i]
        stages.append(dict(**spec, updates=len(rows), optimizer=rows[0].get("optimizer", "Muon-ME"),
                           lr=rows[0].get("lr", .00045), peak_reserved=max(r["reserved"] for r in rows),
                           swaps=sorted({r["swap"] for r in rows}), seconds=sum(r["seconds"]+r["switch_seconds"] for r in rows),
                           crops=sum(r["view"].startswith("detail") for r in rows),
                           corrections=sum(r["mp"] != spec["mp"] for r in rows)))
    save(root / "result.json", dict(stages=stages, updates=len(steps), training_seconds=records[-1]["training_elapsed"],
         prepare_seconds=plan["prepare_seconds"], export=checksum(out / f"{name}.safetensors")))
    print(f"Progressive training finished · {len(records)} updates · {out}", flush=True)
    from fizgig.krea2.faps_review import bundle
    bundle(root, previous=cfg.get("reinforcement_run"))
