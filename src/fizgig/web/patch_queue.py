"""One-click Krea 2 research batch. Keep Torch and image work out of the web process."""
import json
from pathlib import Path
import sys
import time
import uuid

from fizgig.dataset.masks import is_mask_file
from fizgig.dataset.picture_formats import training_extensions
from fizgig.families.launch import LaunchPlan, Stage
from fizgig.krea2.patch_tags import without_style_trigger

ARMS = {"A": "Full", "B": "Small", "M": "Mixed", "C": "Static", "D": "Dynamic"}


def batch(folder, output, models, values, trigger, *, reinforcement=False):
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
    seed = int(values.get("SAMPLE_SEED") or 1234) or 1234
    if not 0 <= seed < 2**63 - 1:
        raise ValueError("Choose a valid sample seed.")
    ext = str(values.get("DATASET_CAPTION_EXT") or ".txt").strip()
    if not ext.startswith(".") or "/" in ext or "\\" in ext:
        raise ValueError("Invalid caption extension.")
    from fizgig.krea2.reinforcement import END, RATES
    prefix = "Reinforcement-" if reinforcement else "FaPS-"
    tag = prefix + time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    root = Path(output).resolve() / tag
    config = dict(folder=str(Path(folder).resolve()), images=images, trigger=without_style_trigger(trigger), ext=ext,
                  models={k: str(Path(p).resolve()) for k, p in models.items()},
                  sample_seed=seed,
                  masked=str(values.get("MASKED_TRAINING", "")).lower() in ("true", "1", "yes"))
    jobs = []
    for arm in (RATES if reinforcement else ARMS):
        name = f"{tag}-{arm}" if reinforcement else f"{tag}-{arm}-{ARMS[arm]}"
        out = str(root / arm)
        settings = dict(LORA_NAME=name, LORA_OUTPUT_DIR=out, MAX_TRAIN_EPOCHS=END if reinforcement else 8, NETWORK_DIM=32,
                        NETWORK_ALPHA=32, LEARNING_RATE=.00045, BLOCKS_SWAP=26, SEED=42,
                        OPTIMIZER_TYPE="muon_me", BATCH_SIZE=1, KREA2_TRAINING_METHOD="Global replay",
                        FAMILY_PRECISION="INT8", MASKED_TRAINING=config["masked"], FAMILY_EMA="Off",
                        SAMPLE_WIDTH=1024, SAMPLE_HEIGHT=1024, SAMPLE_STEPS=28,
                        SAMPLE_SEED=seed)
        jobs.append(dict(id=uuid.uuid4().hex[:10], family="krea2", lora=name, output_dir=out,
                         image_folder=config["folder"], values=settings, queued_at=time.strftime("%Y-%m-%d %H:%M"),
                         pilot=dict(arm=arm, root=str(root), config=config)))
        if reinforcement:
            jobs[-1]["pilot"]["experiment"] = "reinforcement"
    return jobs


def launch_plan(item, repo):
    pilot = item["pilot"]
    if pilot.get("experiment") == "retention":
        return retention_plan(item, repo)
    if pilot.get("experiment") == "progressive":
        return progressive_plan(item, repo)
    if pilot.get("experiment") == "reinforcement":
        return reinforcement_plan(item, repo)
    if pilot.get("experiment") == "swap-benchmark":
        return swap_plan(item, repo)
    if pilot.get("experiment") == "staged":
        return staged_plan(item, repo)
    if pilot.get("experiment") == "patch-ratios":
        return ratio_plan(item, repo)
    if pilot.get("experiment") == "patch-review":
        root = Path(pilot["root"])
        if str(root) != item["output_dir"] or not root.name.startswith("Review-") or root.exists():
            raise ValueError("Invalid or already used FaPS comparison destination.")
        base = [sys.executable, "-u", str(Path(repo) / "scripts" / "krea2_patch_pilot.py")]
        plan = LaunchPlan(dirs=[str(root)])
        plan.stages.extend([Stage("FaPS matched previews", base + ["review", str(root)]),
                            Stage("FaPS blind report", base + ["review-report", str(root)])])
        plan.console.append(f"FaPS · {root.parent.name} · three seeds per dataset caption · no training · {root}")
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


def _completed_pilot(folder, output, arms):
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
                for a in arms):
            raise ValueError(f"Missing cache or final checkpoint in {source}. Select an intact FaPS run.")
        return source, cfg
    raise ValueError("No completed FaPS pilot for this dataset. Select its original FaPS output directory.")


def comparison(folder, output):
    source, _ = _completed_pilot(folder, output, "ABCD")
    name = "Review-" + time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    root = source / name
    settings = dict(LORA_NAME=name, LORA_OUTPUT_DIR=str(root), FAMILY_PRECISION="INT8",
                    SAMPLE_WIDTH=1024, SAMPLE_HEIGHT=1024, SAMPLE_STEPS=28)
    return [dict(id=uuid.uuid4().hex[:10], family="krea2", lora=name, output_dir=str(root),
                 image_folder=folder, values=settings, queued_at=time.strftime("%Y-%m-%d %H:%M"),
                 pilot=dict(experiment="patch-review", root=str(root)))]


def ratio_batch(folder, output):
    source, cfg = _completed_pilot(folder, output, "ABC")
    review = tagged_review(source)
    tag = time.strftime("Ratios-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    root = source / tag
    jobs = []
    for arm in ("C25", "C75", "C100"):
        name = f"{tag}-{arm}"
        out = str(root / arm)
        values = dict(LORA_NAME=name, LORA_OUTPUT_DIR=out, MAX_TRAIN_EPOCHS=8, FAMILY_PRECISION="INT8",
                      SAMPLE_WIDTH=1024, SAMPLE_HEIGHT=1024, SAMPLE_STEPS=28,
                      NETWORK_DIM=32, NETWORK_ALPHA=32, LEARNING_RATE=.00045, BLOCKS_SWAP=26,
                      SEED=42, OPTIMIZER_TYPE="muon_me", BATCH_SIZE=1, KREA2_TRAINING_METHOD="Global replay",
                      MASKED_TRAINING=cfg["masked"], FAMILY_EMA="Off")
        jobs.append(dict(id=uuid.uuid4().hex[:10], family="krea2", lora=name, output_dir=out, values=values,
                         image_folder=folder, queued_at=time.strftime("%Y-%m-%d %H:%M"),
                         pilot=dict(experiment="patch-ratios", arm=arm, root=str(root), review=review.name)))
    return jobs


def ratio_plan(item, repo):
    pilot = item["pilot"]
    root, arm = Path(pilot["root"]), pilot["arm"]
    source, out = root.parent, root / arm
    if arm not in ("C25", "C75", "C100") or str(out) != item["output_dir"] or out.exists():
        raise ValueError("Invalid or already used FaPS ratio destination.")
    base = [sys.executable, "-u", str(Path(repo) / "scripts" / "krea2_patch_pilot.py")]
    plan = LaunchPlan(dirs=[str(out)])
    if arm == "C25":
        plan.stages.append(Stage("Check FaPS references", base + ["ratio-prepare", str(root), pilot["review"]]))
    else:
        previous = "C25" if arm == "C75" else "C75"
        if not (root / previous / "result.json").is_file():
            raise ValueError(f"Missing {previous} results. Restart the ratio comparison with an empty queue.")
    cfg = json.loads((source / "experiment.json").read_text(encoding="utf8"))
    plan.stages.extend([
        Stage("FaPS training", base + ["train", str(source / "cache"), cfg["models"]["krea2_raw_dit"],
                                       arm, str(out / "work"), "--queue-name", item["lora"]]),
        Stage("FaPS ratio report", base + ["queue-report", str(root), arm, item["lora"]])])
    plan.console.append(f"FaPS {arm} · fixed crops · 8 epochs · using {pilot['review']} · {root}")
    return None, item["values"], plan


STAGED = ("Full", "Descending", "Crops", "Reinforced")
COMBINED = ("Full", "StageA", "StageB", "StageC", "StageD", "StageE")


def staged_batch(folder, output, combined=False):
    source, cfg = _completed_pilot(folder, output, "ABC")
    review = tagged_review(source)
    if not (source / "A/work/resume.pt").is_file():
        raise ValueError("Select the original pilot with its epoch 8 A/work/resume.pt optimizer checkpoint.")
    if combined:
        from fizgig.dataset.taggers import research_tagger
        research_tagger()
    tag = time.strftime(("Combined-" if combined else "Stages-") + "%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    jobs = []
    for arm in (COMBINED if combined else STAGED):
        name = f"{tag}-{arm}"
        out = str(source / tag / arm)
        values = dict(LORA_NAME=name, LORA_OUTPUT_DIR=out, MAX_TRAIN_EPOCHS=16, FAMILY_PRECISION="INT8",
                      NETWORK_DIM=32, NETWORK_ALPHA=32, LEARNING_RATE=.00045, BLOCKS_SWAP=26,
                      SEED=42, OPTIMIZER_TYPE="muon_me", BATCH_SIZE=1, KREA2_TRAINING_METHOD="Global replay",
                      MASKED_TRAINING=cfg["masked"], FAMILY_EMA="Off", SAMPLE_WIDTH=1024, SAMPLE_HEIGHT=1024,
                      SAMPLE_STEPS=28)
        jobs.append(dict(id=uuid.uuid4().hex[:10], family="krea2", lora=name, output_dir=out, values=values,
                         image_folder=folder, queued_at=time.strftime("%Y-%m-%d %H:%M"),
                         pilot=dict(experiment="staged", combined=combined, arm=arm, root=str(source / tag), review=review.name)))
    return jobs


def staged_plan(item, repo):
    pilot = item["pilot"]
    root, arm = Path(pilot["root"]), pilot["arm"]
    source, out = root.parent, root / arm
    combined = pilot.get("combined", False)
    if arm not in (COMBINED if combined else STAGED) or str(out) != item["output_dir"] or out.exists():
        raise ValueError("Invalid or already used continuation destination.")
    base = [sys.executable, "-u", str(Path(repo) / "scripts" / "krea2_patch_pilot.py")]
    plan = LaunchPlan(dirs=[str(out)])
    if arm == "Full":
        if combined:
            swap = source / root.name.replace("Combined-", "Swap-", 1)
            plan.dirs.append(str(swap))
            add_calibration(plan, base, swap, reuse=True)
        plan.stages.append(Stage("Prepare resolution stages", base + ["stage-prepare", str(root), pilot["review"]]))
        if combined:
            plan.stages.append(Stage("Verify rare crop tags", base + ["combined-crops", str(root)]))
    elif not (root / "Full/result.json").is_file():
        raise ValueError("The full-resolution continuation must finish first.")
    cfg = json.loads((source / "experiment.json").read_text(encoding="utf8"))
    plan.stages.extend([
        Stage("FaPS training", base + ["train", str(source / "cache"), cfg["models"]["krea2_raw_dit"],
                                       arm, str(out / "work"), "--resume", str(source / "A/work/resume.pt"),
                                       "--queue-name", item["lora"]]),
        Stage("Retention report", base + ["stage-report", str(out)])])
    plan.console.append(f"Epochs 9–16 · {arm} · from A epoch 8 · {root}")
    return None, item["values"], plan


def tagged_review(source):
    rows = json.loads((source / "sources.json").read_text(encoding="utf8"))
    if any(without_style_trigger(row["caption"]) != row["caption"].strip() for row in rows):
        raise ValueError("This pilot cached Ferwildir conditioning. Run Start FaPS test and then "
                         "Compare FaPS exports to build a fresh baseline using only image tags.")
    review = next((p for p in sorted(source.glob("Review-*"), reverse=True)
                   if all((p / f).is_file() for f in ("prompt-sources.json", "images.zip",
                                                       "review.json", "unblind-key.json"))), None)
    if review is None:
        raise ValueError("Run Compare FaPS exports with dataset tags first. Keep its complete Review folder.")
    prompts = json.loads((review / "prompt-sources.json").read_text(encoding="utf8"))
    if any(without_style_trigger(p["caption"]) != p["caption"].strip() for p in prompts):
        raise ValueError("Run Compare FaPS exports again to refresh the cached prompts without Ferwildir.")
    return review


def swap_batch(folder, output):
    source, _ = _completed_pilot(folder, output, "A")
    if not (source / "A/work/resume.pt").is_file():
        raise ValueError("Choose a pilot with its epoch 8 A/work/resume.pt checkpoint.")
    name = time.strftime("Swap-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    out = str(source / name)
    return [dict(id=uuid.uuid4().hex[:10], family="krea2", lora=name, output_dir=out,
                 image_folder=folder, queued_at=time.strftime("%Y-%m-%d %H:%M"),
                 values=dict(LORA_NAME=name, LORA_OUTPUT_DIR=out, FAMILY_PRECISION="INT8",
                             KREA2_TRAINING_METHOD="Global replay", OPTIMIZER_TYPE="muon_me", BATCH_SIZE=1),
                 pilot=dict(experiment="swap-benchmark", root=out))]


def swap_plan(item, repo):
    root = Path(item["pilot"]["root"])
    if str(root) != item["output_dir"] or root.exists() or not root.name.startswith("Swap-"):
        raise ValueError("Invalid or already used swap benchmark folder.")
    base = [sys.executable, "-u", str(Path(repo) / "scripts/krea2_patch_pilot.py")]
    plan = LaunchPlan(dirs=[str(root)])
    add_calibration(plan, base, root)
    plan.console.append(f"Krea 2 swap calibration · four resolutions · disposable updates · {root}")
    return None, item["values"], plan


def add_calibration(plan, base, root, reuse=False):
    flags = ["--reuse"] if reuse else []
    plan.stages.append(Stage("FaPS swap calibration", base + ["swap-prepare", str(root)] + flags))
    for count in range(26, 13, -2):
        cmd = base + ["swap-test", str(root), str(count)] + flags
        plan.stages.append(Stage(f"Benchmark {count} swapped blocks", cmd))
    plan.stages.append(Stage("Verify adaptive swapping", base + ["swap-test", str(root), "verify"] + flags))


def reinforcement_batch(folder, output, models, values):
    from fizgig.dataset.taggers import research_tagger
    jobs = batch(folder, output, models, values, "", reinforcement=True)
    research_tagger()
    return jobs


def reinforcement_plan(item, repo):
    from fizgig.krea2.reinforcement import RATES

    pilot = item["pilot"]
    root, arm, cfg = Path(pilot["root"]), pilot["arm"], pilot["config"]
    out = root / arm
    if arm not in RATES or str(out) != item["output_dir"] or out.exists() or cfg["trigger"]:
        raise ValueError("Invalid or already used reinforcement destination.")
    base = [sys.executable, "-u", str(Path(repo) / "scripts/krea2_patch_pilot.py")]
    plan = LaunchPlan(dirs=[str(out)])
    manifest = root / "experiment.json"
    train = base + ["train", str(root / "cache"), cfg["models"]["krea2_raw_dit"],
                    arm, str(out / "work"), "--queue-name", item["lora"]]
    if arm == "Full16":
        plan.files.append((str(manifest), json.dumps(cfg, indent=2)))
        plan.stages.append(Stage("FaPS tags, crops and holdouts", base + ["reinforcement-prepare", str(root)]))
        label = "1 MP control · saving shared epoch 10"
    else:
        if not (root / "Full16/result.json").is_file() or json.loads(manifest.read_text(encoding="utf8")) != cfg:
            raise ValueError("Missing control or changed reinforcement settings.")
        train += ["--resume", str(root / "Full16/work/epoch10.pt")]
        label = f"Epochs 11–16 · 0.25 MP C50 · {RATES[arm]}% 1 MP reinforcement"
    plan.stages.extend([Stage("FaPS training", train),
                        Stage("Reinforcement report", base + ["reinforcement-report", str(out)])])
    plan.console.append(f"{arm} · {label} · {root}")
    return None, item["values"], plan


def progressive_batch(folder, output, models, values, raw):
    from fizgig.krea2.progressive import normalize
    settings = normalize(raw)
    job = batch(folder, output, models, values, "")[0]
    if settings["crops"] and any(s["mp"] < settings["peak"] and s["rate"] < 100 for s in settings["stages"]):
        from fizgig.dataset.taggers import research_tagger
        research_tagger()
    pilot = job["pilot"]
    parent = Path(pilot["root"])
    root = parent.with_name(parent.name.replace("FaPS-", "Progressive-", 1))
    out = str(root / "Progressive")
    pilot["config"]["progressive"] = settings
    pilot.update(root=str(root), experiment="progressive", arm="Progressive")
    job.update(lora=root.name, output_dir=out)
    job["values"].update(LORA_NAME=root.name, LORA_OUTPUT_DIR=out, MAX_TRAIN_EPOCHS=settings["epochs"],
                         DATASET_MEGAPIXELS=settings["peak"], FAPS_PROGRESSIVE=True)
    if settings["polaris_first"]:
        job["values"].update(OPTIMIZER_TYPE="polaris_me", LEARNING_RATE=.02)
    return [job]


def progressive_plan(item, repo):
    from fizgig.krea2.progressive import normalize
    pilot = item["pilot"]
    root, cfg = Path(pilot["root"]), pilot["config"]
    out = root / "Progressive"
    if str(out) != item["output_dir"] or root.exists() or cfg["trigger"] or root.name != item["lora"]:
        raise ValueError("Invalid or already used progressive output directory.")
    settings = normalize(cfg["progressive"])
    base = [sys.executable, "-u", str(Path(repo) / "scripts" / "krea2_patch_pilot.py")]
    plan = LaunchPlan(dirs=[str(out)], files=[(str(root / "experiment.json"), json.dumps(cfg, indent=2))])
    plan.stages.extend([
        Stage("Prepare progressive views", base + ["progressive-prepare", str(root)]),
        Stage("FaPS training", base + ["train", str(root / "cache"), cfg["models"]["krea2_raw_dit"],
                                      "Progressive", str(out / "work"), "--queue-name", root.name]),
        Stage("Progressive report", base + ["progressive-report", str(root), root.name])])
    if settings["polaris_first"]:
        plan.console.append("Stage 1 · Polaris-ME (0.02) → remaining stages · Muon-ME (0.00045)")
    plan.console.append(" → ".join(f"{s['epochs']} epochs at {s['mp']} MP" for s in settings["stages"]))
    plan.console.append(str(root))
    return None, item["values"], plan


def retention_batch(folder, output):
    """Pin the latest completed reinforcement run for this dataset or an explicit root."""
    parent = Path(output).resolve()
    candidates = [parent] if (parent / "experiment.json").exists() else sorted(parent.glob("Reinforcement-*"), reverse=True)
    for source in candidates:
        if not (source / "comparison.json").is_file() or not (source / "images.zip").is_file():
            continue
        cfg = json.loads((source / "experiment.json").read_text(encoding="utf8"))
        if Path(cfg["folder"]).resolve() != Path(folder).resolve():
            continue
        if all((source / name).is_file() for name in ("Full16/work/epoch10.pt", "cache/ready.json", "stages.json")):
            break
    else:
        raise ValueError("Choose the original dataset and the completed Reinforcement-* folder with its cache and epoch 10 checkpoint.")
    root = source / (time.strftime("Retention-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6])
    jobs = []
    for arm in ("Whole0", "Whole10", "Detail10"):
        out = str(root / arm)
        name = f"{root.name}-{arm}"
        values = dict(LORA_NAME=name, LORA_OUTPUT_DIR=out, MAX_TRAIN_EPOCHS=16, NETWORK_DIM=32,
                      NETWORK_ALPHA=32, LEARNING_RATE=.00045, BLOCKS_SWAP=26, SEED=42, OPTIMIZER_TYPE="muon_me",
                      BATCH_SIZE=1, KREA2_TRAINING_METHOD="Global replay", FAMILY_PRECISION="INT8",
                      MASKED_TRAINING=cfg["masked"], FAMILY_EMA="Off", SAMPLE_WIDTH=1024, SAMPLE_HEIGHT=1024,
                      SAMPLE_STEPS=28, SAMPLE_SEED=cfg["sample_seed"])
        jobs.append(dict(id=uuid.uuid4().hex[:10], family="krea2", lora=name, output_dir=out, values=values,
                         image_folder=folder, queued_at=time.strftime("%Y-%m-%d %H:%M"),
                         pilot=dict(experiment="retention", arm=arm, root=str(root))))
    return jobs


def retention_plan(item, repo):
    pilot = item["pilot"]
    root, arm = Path(pilot["root"]), pilot["arm"]
    source, out = root.parent, root / arm
    if arm not in ("Whole0", "Whole10", "Detail10") or str(out) != item["output_dir"] or out.exists():
        raise ValueError("Invalid detail retention destination.")
    models = json.loads((source / "experiment.json").read_text(encoding="utf8"))["models"]
    base = [sys.executable, "-u", str(Path(repo) / "scripts/krea2_patch_pilot.py")]
    plan = LaunchPlan(dirs=[str(out)])
    if arm == "Whole0":
        plan.stages.append(Stage("Verify retention controls", base + ["retention-check", str(root)]))
    plan.stages.append(Stage("FaPS training", base + ["train", str(source / "cache"), models["krea2_raw_dit"],
                            arm, str(out / "work"), "--resume", str(source / "Full16/work/epoch10.pt"),
                            "--queue-name", item["lora"]]))
    if arm == "Detail10":
        plan.stages.extend([Stage("FaPS matched previews", base + ["retention-render", str(root)]),
                            Stage("Detail retention ZIP", base + ["retention-report", str(root)])])
    plan.console.append(f"Detail retention · {arm} · epochs 11–16 · {root}")
    return None, item["values"], plan
