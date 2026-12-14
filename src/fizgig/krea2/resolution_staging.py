"""Normal LoRA run schedule. Keep planning free of torch and model imports."""
import math


def schedule(values):
    base = float(values.get("megapixels") or values.get("DATASET_MEGAPIXELS") or 0)
    epochs = int(values["MAX_TRAIN_EPOCHS"])
    if not math.isfinite(base) or base <= 0 or epochs < 1:
        raise ValueError("Set a positive first resolution and epoch count.")
    stages = [dict(mp=base, epochs=epochs, optimizer="Inherit")]
    if values.get("RESOLUTION_STAGING"):
        three = values.get("RESOLUTION_STAGES") == "3"
        for i, ratio in enumerate((.5, .25) if three else (.25,), 2):
            mp = float(values.get(f"STAGE{i}_MP") or max(.25, round(base * ratio, 4)))
            length = int(values.get(f"STAGE{i}_EPOCHS") or max(1, round(epochs * (.3 if three else .6))))
            opt = values.get(f"STAGE{i}_OPTIMIZER") or "Inherit"
            if not .25 <= mp <= base or length < 1 or opt not in ("Inherit", "Muon-ME", "Polaris-ME"):
                raise ValueError(f"Stage {i} needs 0.25–{base:g} MP, positive epochs and a valid optimizer.")
            stages.append(dict(mp=mp, epochs=length, optimizer=opt))
    return stages


def total_epochs(values):
    if values.get("RESOLUTION_STAGING"):
        from fizgig.families import form
        from fizgig.families.krea2 import KREA2
        if form._kind(KREA2, values) != "standard":
            return values.get("MAX_TRAIN_EPOCHS", "")
        try:
            return sum(s["epochs"] for s in schedule(values))
        except (KeyError, ValueError, TypeError):
            pass  # let the form handle incomplete input
    return values.get("MAX_TRAIN_EPOCHS", "")


def compatible(previous, current):
    """Allow extending the last stage, keeping all past boundaries and options."""
    if previous == current:
        return True
    last = previous["stages"][-1]
    extended = current["stages"][-1]["epochs"]
    return extended > last["epochs"] and current == dict(previous, stages=[
        *previous["stages"][:-1], dict(last, epochs=extended)])


def at_epoch(stages, epoch):
    for i, stage in enumerate(stages):
        epoch -= stage["epochs"]
        if epoch < 0:
            return i, stage
    raise ValueError("Epoch exceeds the resolution schedule")


def plan_views(desc, inputs, plan, train):
    import json
    import os
    import re
    from fizgig.families import launch as run

    if (str(inputs.get("BATCH_SIZE") or "1") != "1" or run.stage_mp(desc, inputs)
            or not (run.caches(desc, inputs) or inputs.get("RESUME_TRAINING") or inputs.get("resuming"))):
        raise ValueError("Use batch 1 with caching and turn off Start at a smaller size.")
    if any(inputs.get(k) for k in ("FAMILY_EDIT", "FAMILY_SLIDER", "FAMILY_FT", "SMART_BUCKETING",
                                   "BALANCE_BUCKETS", "KREA2_AUTO_RECAPTION", "smart_bucketing", "balance_buckets")):
        raise ValueError("Use standard LoRA with ordinary buckets and fixed source captions.")
    stages = schedule(inputs)
    if any(s["optimizer"] != "Inherit" for s in stages):
        if inputs.get("LR_SCHEDULER", "constant") != "constant":
            raise ValueError("Choose the constant scheduler for optimizer switching.")
        if str(inputs.get("OPTIMIZER_TYPE")).lower() not in ("muon_me", "polaris_me") or inputs.get("ADAPTIVE_LR"):
            raise ValueError("Optimizer switches require Muon-ME or Polaris-ME in Stage 1 with Adaptive LR off.")
    if run.multi_person_on(desc, inputs) or run.detail_crops_on(desc, inputs):
        raise ValueError("Turn off LoRA Isolation and Image Prep's separate crop dataset for this run.")
    crops = bool(inputs.get("DETAIL_CROPPING"))
    percent = float(inputs.get("DETAIL_PERCENT", 50)) if crops else 0
    reinforce = float(inputs.get("STAGE_REINFORCE") or 0) if len(stages) > 1 else 0
    if not 0 <= reinforce <= 100 or not 0 <= percent <= 100 or (crops and not percent):
        raise ValueError("Use 1–100% detail crops and 0–100% reinforcement.")
    if crops and (inputs.get("RARE_TARGETING", True) or inputs.get("VERIFY_CROPS", True)):
        from fizgig.dataset.taggers import research_tagger
        try:
            research_tagger()
        except ValueError as exc:
            raise ValueError("Install JTP-3 or WD EVA02 in Crop Tool, or disable both crop tag options.") from exc
    root = os.path.splitext(inputs["DATASET_CONFIG"])[0]
    cfg = dict(stages=stages, percent=percent, reinforce=reinforce, rare=bool(inputs.get("RARE_TARGETING", True)),
               verify=bool(inputs.get("VERIFY_CROPS", True)), sources=[], views={})
    total = sum(s["epochs"] for s in stages)
    train[train.index("--max_train_epochs")+1] = str(total)
    path = root + "_views.json"
    train.extend(["--resolution_plan", path])
    if crops:
        script = os.path.join(inputs["repo_dir"], "src", "fizgig", "krea2", "detail_crops.py")
        plan.stages.append(run.Stage("Prepare detail crops", [inputs["python"], script, path]))
    for mp in dict.fromkeys(s["mp"] for s in stages):
        for detail in ([False, True] if crops else [False]):
            if not detail and mp == stages[0]["mp"]:
                continue
            key = ("crop" if detail else "whole") + f"-{mp:g}"
            file = root + "_" + key + ".toml"
            body = run.dataset_toml(desc, {**inputs, "megapixels": mp}, "-" + key)
            if "cache_directory =" not in body:
                raise ValueError("Choose a cache directory for alternate resolutions.")
            if detail:
                def replace(match):
                    target = root + "_crops/" + key + "/" + str(len(cfg["sources"]))
                    cfg["sources"].append(dict(folder=match[1], target=target, mp=mp,
                                               ext=inputs.get("caption_ext") or ".txt"))
                    return 'image_directory = "' + target.replace(chr(92), "/") + '"'
                body = re.sub(r'^image_directory = "(.+)"$', replace, body, flags=re.M)
            cfg["views"][key] = file
            plan.files.append((file, body))
            for kind in ("latents", "text"):
                plan.stages.append(run.Stage(f"Cache {key} · {kind}", run.cache_command(desc, inputs, kind, file)))
    plan.files.append((path, json.dumps(cfg, indent=2)))
    plan.console.append(f"[resolution] {total} epochs · " + " → ".join(
        f"{s['epochs']} × {s['mp']:g} MP" for s in stages))


def index_view(group):
    index = {}
    for ds in group.datasets:
        manager = ds.batch_manager
        for idx, (bucket, offset) in enumerate(manager.bucket_batch_indices):
            key = manager.buckets[bucket][offset].item_key
            index[key] = manager, idx
    return index


def select_view(cfg, stage, epoch, step, seed):
    import random
    rng = random.Random(f"{seed}:{epoch}:{step}")
    if stage["mp"] < cfg["stages"][0]["mp"] and rng.random()*100 < cfg["reinforce"]:
        return None
    if rng.random()*100 < cfg["percent"]:
        return f"crop-{stage['mp']:g}"
    if stage["mp"] != cfg["stages"][0]["mp"]:
        return f"whole-{stage['mp']:g}"
