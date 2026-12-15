"""Cache, validate and compare matched continuations from a single epoch-10 fork."""
import json
from time import perf_counter, strftime

from PIL import Image
from safetensors.torch import load_file
import torch

from fizgig.krea2 import staged_resolution as staged
from fizgig.krea2.patch_experiment import blind_archive, read, save
from fizgig.krea2.patch_ratios import checksum
from fizgig.krea2.reinforcement import END, FORK, RATES, views


@torch.no_grad()
def prepare(root, driver):
    from fizgig.krea2 import combined_crops as crops
    start = perf_counter()
    cfg = json.loads(read(root / "experiment.json"))
    plan = json.loads(read(root / "cache/ready.json"))
    rows = json.loads(read(root / "sources.json"))
    dest = root / "views"
    dest.mkdir()
    texts, counts = crops.captions(root, cfg, rows)
    name, module, folder = crops.taggers.research_tagger()
    tagger = module.Tagger(folder)
    audit = {}
    try:
        for row in rows:
            item = plan["sources"][row["image"]]
            index = str(item["index"])
            source = row["source"]
            with Image.open(root / "cache" / index / "detail.png") as image:
                audit[index] = dict(source=source, **crops.judge(
                    tagger, module.KEEP_SCORE, texts[source], image.convert("RGB"), counts, len(rows)))
            print(f"Checked detail crop {len(audit)}/{len(rows)} · {source}", flush=True)
    finally:
        tagger.close()
    del tagger
    save(root / "crop-audit.json", dict(tagger=name, threshold=module.KEEP_SCORE, sources=audit))
    info = dict(validation=[])
    vae = driver.load_vae(cfg["models"]["krea2_vae"], "cuda")
    tags = staged.validation_views(root, cfg, plan, dest, info, driver, vae)
    del vae
    torch.cuda.empty_cache()
    if not tags:
        print("No unused tagged holdouts. Compare matched previews only.", flush=True)
    encoder = driver.load_text_encoder(cfg["models"]["krea2_text_encoder"], "cuda")
    try:
        for index, row in audit.items():
            staged.encode_condition(driver, encoder, row["caption"], dest / f"detail-{index}.safetensors")
        for i, text in enumerate(tags):
            staged.encode_condition(driver, encoder, text, dest / f"validation-{i}-cond.safetensors")
    finally:
        driver.unload_text_encoder(encoder)
    info.update(validation_tags=tags, prepare_seconds=perf_counter()-start + plan["prepare_seconds"],
                files={p.name: checksum(p) for p in dest.glob("*.safetensors")})
    save(root / "stages.json", info)


def report(out, driver):
    root, arm = out.parent, out.name
    work = out / "work"
    plan = json.loads(read(root / "cache/ready.json"))
    cfg = json.loads(read(root / "experiment.json"))
    info = json.loads(read(root / "stages.json"))
    count = len(plan["sources"])
    steps = [json.loads(line) for line in read(work / "steps.jsonl").splitlines()]
    expected = views(arm, count, plan["seed"])
    if ([row["view"] for row in steps] != expected or
            [row["step"] for row in steps] != list(range(END*count-len(expected)+1, END*count+1))):
        raise ValueError("Incomplete or mismatched reinforcement run")
    samples = out / "sample"
    samples.mkdir()
    vae = driver.load_vae(cfg["models"]["krea2_vae"], "cuda")
    name = f"{root.name}-{arm}"
    stamp = strftime("%Y%m%d%H%M%S")
    epochs = (FORK, END) if arm == "Full16" else (END,)
    save(samples / f".prompts_{name}.json", {str(e): [p[0] for p in plan["prompts"]] for e in epochs})
    filenames = {}
    for epoch in epochs:
        for n in range(1, len(plan["prompts"])+1):
            print(f"Decoding {arm} epoch {epoch} preview {n}", flush=True)
            z = load_file(str(work / f"{epoch}-{n}.safetensors"))["z"]
            filename = f"{name}_e{epoch:06d}_{n-1:02d}_{stamp}_{plan['prompts'][n-1][1]}.png"
            driver.decode(vae, z, 1024, 1024).save(samples / filename)
            filenames[f"{epoch}-{n}"] = filename
    if arm == "Full16":
        shared = steps[FORK*count-1]["training_elapsed"]
        fork = checksum(work / "epoch10.pt")
        steps = steps[FORK*count:]
        elapsed = steps[-1]["training_elapsed"] - shared
    else:
        baseline = json.loads(read(root / "Full16/result.json"))
        shared, fork = baseline["shared_seconds"], baseline["checkpoint"]
        elapsed = steps[-1]["training_elapsed"]
    native = sum(s["view"] == "native" for s in steps)
    save(out / "result.json", dict(arm=arm, samples=filenames, checkpoint=fork, shared_seconds=shared,
         continuation_seconds=elapsed, total_seconds=shared+elapsed, target_pct=RATES[arm],
         actual_pct=100*native/len(steps), native=native, updates=len(steps),
         crops=sum(s["view"] == "detail" for s in steps), whole=sum(s["view"] == "small" for s in steps),
         peak_reserved=max(s["reserved"] for s in steps), peak_allocated=max(s["allocated"] for s in steps),
         validation=json.loads(read(work / "validation.json")), export=checksum(work / f"step-{END*count}.safetensors")))
    results = {a: json.loads(read(root / a / "result.json")) for a in RATES if (root / a / "result.json").exists()}
    for result in results.values():
        for field in ("continuation", "total"):
            key = field + "_seconds"
            result[field+"_savings_pct"] = 100*(1-result[key]/results["Full16"][key])
    save(root / "comparison.json", dict(arms=results, validation_images=info["validation"],
         prepare_seconds=info["prepare_seconds"], prompts=plan["prompts"], fork_epoch=FORK))
    print(f"Completed {arm} · {len(results)}/{len(RATES)} · {native}/{len(steps)} native steps · {root}", flush=True)
    if len(results) == len(RATES):
        def image(label, i):
            group, epoch = ("Full16", FORK) if label == "Epoch10" else (label, END)
            with Image.open(root / group / "sample" / results[group]["samples"][f"{epoch}-{i}"]) as im:
                return im.copy()
        pairs = [(i, *p) for i, p in enumerate(plan["prompts"], 1)]
        blind_archive(root, pairs, ["Epoch10", *RATES], image)
        if not cfg.get("defer_review_zip"):
            from fizgig.krea2.faps_review import bundle
            bundle(root, comparison=True)
