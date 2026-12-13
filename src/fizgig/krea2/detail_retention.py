"""Matched detail study on the frozen inputs of a completed reinforcement sweep."""
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image, ImageOps
from safetensors.torch import load_file

from fizgig.krea2.patch_experiment import blind_archive, read, save
from fizgig.krea2.patch_ratios import checksum
from fizgig.krea2.patch_sampling import seed_for
from fizgig.krea2.reinforcement import END, FORK, views

GROUPS = {"Epoch10": "Full16", "Full16": "Full16", "A": "Whole0", "B": "Whole10",
          "C": "R00", "D": "R10", "E": "Detail10"}
REUSED = {"Epoch10", "Full16", "C", "D"}


def load(path):
    return json.loads(read(path))


def clean(text):
    return ", ".join(t.strip() for t in text.split(",")
                     if t.strip().casefold().replace("_", " ") not in {"", "bara", "character name", "ferwildir"})


def check(root):
    source = root.parent
    models = load(source / "experiment.json")["models"]
    ready = source / "cache/ready.json"
    plan = load(ready)
    count = len(plan["sources"])
    cfg = load(source / "Full16/work/config.json")
    print("[FaPS] Checking the shared epoch 10 checkpoint", flush=True)
    fork = checksum(source / "Full16/work/epoch10.pt")
    print("[FaPS] Checking base model, text encoder and VAE fingerprints", flush=True)
    if (cfg["plan"] != checksum(ready) or cfg["stages"] != checksum(source / "stages.json")
            or cfg["base"] != checksum(Path(models["krea2_raw_dit"]))
            or plan["encoder"] != checksum(Path(models["krea2_text_encoder"]))
            or plan["vae"] != checksum(Path(models["krea2_vae"]))):
        raise ValueError("The reinforcement cache, models or stage settings changed.")
    exports = {}
    for label, arm in GROUPS.items():
        if label not in REUSED:
            continue
        work = source / arm / "work"
        result = load(work.parent / "result.json")
        epoch = FORK if label == "Epoch10" else END
        print(f"[FaPS] Verifying saved control {label}", flush=True)
        digest = checksum(work / f"step-{epoch*count}.safetensors")
        if (load(work / "config.json") != {**cfg, "arm": arm} or result["checkpoint"] != fork
                or (epoch == END and digest != result["export"])):
            raise ValueError(f"Changed reinforcement control {arm}")
        exports[label] = digest
    rows = {row["source"]: row["image"] for row in load(source / "sources.json")}
    probes = load(source / "prompt-sources.json")
    if [[p["caption"], p["seed"]] for p in probes] != plan["prompts"]:
        raise ValueError("The original evaluation prompts changed.")
    pairs = []
    for i, probe in enumerate(probes, 1):
        text = clean(probe["caption"])
        if not text:
            raise ValueError("An evaluation prompt has no remaining tags.")
        key = rows[probe["source"]]
        if key not in plan["sources"] or key != f"inputs/{plan['sources'][key]['index']}.png":
            raise ValueError("Unexpected reference image")
        with Image.open(source / key) as pic:
            if hashlib.sha256(pic.convert("RGB").tobytes()).hexdigest() != plan["sources"][key]["pixels"]:
                raise ValueError("Changed reference pixels")
        probe.update(caption=text, reference=key)
        seed = probe["seed"]
        for value in (seed, seed_for("retention", seed, 1) % 2**31, seed_for("retention", seed, 2) % 2**31):
            pairs.append([i, text, value])
    save(root / "study.json", dict(source=source.name, checkpoint=fork, config=cfg, count=count,
         probes=probes, pairs=pairs, exports=exports, groups=GROUPS))
    print(f"Verified controls and epoch {FORK} checkpoint · {len(pairs)} matched prompt/seed pairs", flush=True)


def render(root, driver, render_review):
    study = load(root / "study.json")
    source = root.parent
    cfg, count = study["config"], study["count"]
    models = load(source / "experiment.json")["models"]
    results, exports = {}, {}
    for label, arm in GROUPS.items():
        out = (source if label in REUSED else root) / arm
        work = out / "work"
        epoch = FORK if label == "Epoch10" else END
        path = work / f"step-{epoch*count}.safetensors"
        print(f"[FaPS] Checking review export {label} · {arm}", flush=True)
        digest = checksum(path)
        if load(work / "config.json") != {**cfg, "arm": arm} or study["exports"].get(label, digest) != digest:
            raise ValueError(f"Incompatible export for {label}")
        exports[label] = path
        if label == "Epoch10":
            continue
        steps = [json.loads(line) for line in read(work / "steps.jsonl").splitlines()]
        if [s["view"] for s in steps] != views(arm, count, 42):
            raise ValueError(f"Unexpected view schedule for {label}")
        steps = steps[-(END-FORK)*count:]
        visits = [(s["step"], s["source"], s["sigma"]) for s in steps]
        if label == "Full16":
            reference = visits
        if visits != reference:
            raise ValueError(f"Unmatched steps for {label}")
        if label in REUSED:
            result = load(out / "result.json")
        else:
            shared = results["Full16"]["shared_seconds"]
            elapsed = steps[-1]["training_elapsed"]
            result = dict(arm=arm, shared_seconds=shared, continuation_seconds=elapsed, total_seconds=shared+elapsed,
                          validation=load(work / "validation.json"), updates=len(steps), export=digest,
                          native=sum(s["view"] == "native" for s in steps),
                          crops=sum(s["view"] == "detail" for s in steps),
                          whole=sum(s["view"] == "small" for s in steps),
                          peak_reserved=max(s["reserved"] for s in steps), checkpoint=study["checkpoint"])
            save(out / "result.json", result)
        results[label] = result
    prompts = [(p["caption"], p["seed"]) for p in study["probes"]]
    save(root / "comparison.json", dict(**study, arms=results))
    render_review(root, driver, models, cfg, prompts, study["pairs"], exports, list(exports))


def report(root, driver):
    study = load(root / "comparison.json")
    models = load(root.parent / "experiment.json")["models"]
    print("[FaPS] Loading VAE for preview decoding", flush=True)
    vae = driver.load_vae(models["krea2_vae"], "cuda")

    def decode(label, n):
        print(f"[FaPS] Decoding pair {n}/{len(study['pairs'])} · {label}", flush=True)
        z = load_file(str(root / f"{label}-{n}.safetensors"))["z"]
        return driver.decode(vae, z, 1024, 1024)

    blind_archive(root, study["pairs"], list(GROUPS), decode)
    target = root.parent.parent / f"FaPS-review-{root.name}.zip"
    tmp = target.with_suffix(".tmp")
    print(f"[FaPS] Packaging samples, enlarged crops and logs · {target.name}", flush=True)
    with ZipFile(tmp, "x", compression=ZIP_DEFLATED) as out, ZipFile(root / "images.zip") as blind:
        for name in ("comparison.json", "unblind-key.json"):
            out.write(root / name, name)
        for name in ("crop-audit.json", "sources.json", "stages.json"):
            out.write(root.parent / name, name)
        for label, arm in GROUPS.items():
            if label != "Epoch10":
                folder = root.parent if label in REUSED else root
                out.write(folder / arm / "work/steps.jsonl", f"{label}/steps.jsonl")
        for i, probe in enumerate(study["probes"], 1):
            with Image.open(root.parent / probe["reference"]) as image:
                buf = io.BytesIO()
                ImageOps.contain(image, (640, 640)).save(buf, "PNG")
                out.writestr(f"references/source-{i}.png", buf.getvalue())
        for name in blind.namelist():
            data = blind.read(name)
            out.writestr(name, data)
            if name.endswith(".png"):
                with Image.open(io.BytesIO(data)) as image:
                    # Same central portrait region for every model, independent of the blind key.
                    w, h = image.size
                    crop = image.crop((w//4, h//4, w*3//4, h*3//4))
                    buf = io.BytesIO()
                    crop.resize((w, h), Image.Resampling.NEAREST).save(buf, "PNG")
                    out.writestr("details/" + name, buf.getvalue())
    print("[FaPS] Verifying ZIP integrity", flush=True)
    with ZipFile(tmp) as archive:
        if archive.testzip():
            raise ValueError("Damaged retention ZIP")
    tmp.replace(target)
    print(f"Detail retention review ready · {target}", flush=True)
