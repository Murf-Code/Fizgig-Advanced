"""One-click Krea 2 research batch. Keep Torch and image work out of the web process."""
import json
from pathlib import Path
import sys
import time
import uuid

from fizgig.dataset.masks import is_mask_file
from fizgig.dataset.picture_formats import training_extensions
from fizgig.families.launch import LaunchPlan, Stage
from fizgig.families.sample_prompts import prompt_entries

ARMS = {"A": "Full", "B": "Small", "M": "Mixed", "C": "Static", "D": "Dynamic"}


def batch(folder, output, models, values, trigger):
    if not folder or not Path(folder).is_dir():
        raise ValueError("Choose the character training folder first.")
    extensions = training_extensions()
    images = sorted(p.name for p in Path(folder).iterdir() if p.is_file()
                    and p.suffix.lower() in extensions and not is_mask_file(p)
                    and not p.name.startswith("."))
    if not images:
        raise ValueError("No training images in the selected folder. Select the folder containing the images.")
    for key in ("krea2_raw_dit", "krea2_vae", "krea2_text_encoder"):
        if not models.get(key) or not Path(models[key]).is_file():
            raise ValueError(f"Set the local {key} file in Preferences first.")
    prompts = prompt_entries(values.get("SAMPLE_PROMPT"), legacy_flags=True)[:2]
    if not prompts or prompts == [("A high quality photo", None)]:
        if not trigger:
            raise ValueError("Set the character trigger word or enter a character prompt in Samples.")
        prompts = [(trigger + ", portrait, natural light", None), (trigger + ", full body, walking outside", None)]
    seed = int(values.get("SAMPLE_SEED") or 1234) or 1234
    if not 0 <= seed < 2**63 - 1:
        raise ValueError("Choose a valid sample seed.")
    ext = str(values.get("DATASET_CAPTION_EXT") or ".txt").strip()
    if not ext.startswith(".") or "/" in ext or "\\" in ext:
        raise ValueError("Invalid caption extension.")
    tag = time.strftime("FaPS-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    root = Path(output).resolve() / tag
    config = dict(folder=str(Path(folder).resolve()), images=images, trigger=trigger, ext=ext,
                  models={k: str(Path(p).resolve()) for k, p in models.items()},
                  prompts=[[text, fixed if fixed is not None else seed+i] for i, (text, fixed) in enumerate(prompts)],
                  masked=str(values.get("MASKED_TRAINING", "")).lower() in ("true", "1", "yes"))
    jobs = []
    for arm, label in ARMS.items():
        name = f"{tag}-{arm}-{label}"
        out = str(root / arm)
        settings = dict(LORA_NAME=name, LORA_OUTPUT_DIR=out, MAX_TRAIN_EPOCHS=8, NETWORK_DIM=32,
                        NETWORK_ALPHA=32, LEARNING_RATE=.00045, BLOCKS_SWAP=26, SEED=42,
                        OPTIMIZER_TYPE="muon_me", BATCH_SIZE=1, KREA2_TRAINING_METHOD="Global replay",
                        FAMILY_PRECISION="INT8", MASKED_TRAINING=config["masked"], FAMILY_EMA="Off",
                        SAMPLE_WIDTH=1024, SAMPLE_HEIGHT=1024, SAMPLE_STEPS=28,
                        SAMPLE_PROMPT="\n".join(p for p, _ in prompts), SAMPLE_SEED=seed)
        jobs.append(dict(id=uuid.uuid4().hex[:10], family="krea2", lora=name, output_dir=out,
                         image_folder=config["folder"], values=settings, queued_at=time.strftime("%Y-%m-%d %H:%M"),
                         pilot=dict(arm=arm, root=str(root), config=config)))
    return jobs


def launch_plan(item, repo):
    pilot = item["pilot"]
    if pilot.get("experiment") == "patch-review":
        root = Path(pilot["root"])
        if str(root) != item["output_dir"] or not root.name.startswith("Review-") or root.exists():
            raise ValueError("Invalid or already used FaPS comparison destination.")
        base = [sys.executable, "-u", str(Path(repo) / "scripts" / "krea2_patch_pilot.py")]
        plan = LaunchPlan(dirs=[str(root)])
        plan.stages.extend([Stage("FaPS matched previews", base + ["review", str(root)]),
                            Stage("FaPS blind report", base + ["review-report", str(root)])])
        plan.console.append(f"FaPS · {root.parent.name} · three new seeds per prompt · no training · {root}")
        return None, item["values"], plan
    if pilot.get("experiment"):
        raise ValueError("This queue entry belongs to another research branch.")
    root, arm, cfg = Path(pilot["root"]), pilot["arm"], pilot["config"]
    out = root / arm
    script = str(Path(repo) / "scripts" / "krea2_patch_pilot.py")
    if arm not in ARMS or str(out) != item["output_dir"] or not Path(script).is_file():
        raise ValueError("Invalid patch pilot job or missing runner.")
    plan = LaunchPlan(dirs=[str(out)])
    base = [sys.executable, "-u", script]
    manifest = root / "experiment.json"
    if arm == "A":
        plan.files.append((str(manifest), json.dumps(cfg, indent=2)))
        plan.stages.append(Stage("FaPS shared cache", base + ["queue-prepare", str(root)]))
    elif not (root / "A" / "result.json").is_file():
        raise ValueError("The FaPS baseline did not finish. Clear the remaining pilot jobs and restart the test.")
    elif json.loads(manifest.read_text(encoding="utf8")) != cfg:
        raise ValueError("The FaPS experiment settings changed after the baseline.")
    plan.stages.extend([
        Stage("FaPS training", base + ["train", str(root / "cache"), cfg["models"]["krea2_raw_dit"],
                                       arm, str(out / "work"), "--queue-name", item["lora"]]),
        Stage("FaPS samples and report", base + ["queue-report", str(root), arm, item["lora"]])])
    plan.console.append(f"FaPS {arm} · {ARMS[arm]} · 8 epochs · INT8 · Global Replay · Muon-ME · {root}")
    return None, item["values"], plan


def comparison(folder, output):
    """Pin the latest completed pilot for this dataset, or an explicitly selected pilot directory."""
    parent = Path(output).resolve()
    if not folder or not parent.is_dir():
        raise ValueError("Select the original dataset and the output folder containing the FaPS run.")
    candidates = ([parent] if (parent / "experiment.json").is_file()
                  else sorted(parent.glob("FaPS-20*"), reverse=True))
    for source in candidates:
        if not (source / "images.zip").is_file() or not (source / "experiment.json").is_file():
            continue
        cfg = json.loads((source / "experiment.json").read_text(encoding="utf8"))
        if Path(cfg["folder"]).resolve() != Path(folder).resolve():
            continue
        results = json.loads((source / "comparison.json").read_text(encoding="utf8"))
        if set(results["arms"]) != set(ARMS):
            continue
        if not (source / "cache/ready.json").is_file() or any(
                not (source / a / "work" / f"step-{results['arms'][a]['updates']}.safetensors").is_file()
                for a in "ABCD"):
            raise ValueError(f"Missing cache or final checkpoint in {source}. Select an intact FaPS run.")
        name = "Review-" + time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        root = source / name
        settings = dict(LORA_NAME=name, LORA_OUTPUT_DIR=str(root), FAMILY_PRECISION="INT8",
                        SAMPLE_WIDTH=1024, SAMPLE_HEIGHT=1024, SAMPLE_STEPS=28,
                        SAMPLE_PROMPT="\n".join(p for p, _ in cfg["prompts"]))
        return [dict(id=uuid.uuid4().hex[:10], family="krea2", lora=name, output_dir=str(root),
                     image_folder=folder, values=settings, queued_at=time.strftime("%Y-%m-%d %H:%M"),
                     pilot=dict(experiment="patch-review", root=str(root)))]
    raise ValueError("No completed FaPS pilot for this dataset. Select its original FaPS output directory.")
