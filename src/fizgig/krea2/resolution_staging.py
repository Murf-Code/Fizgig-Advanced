"""Normal LoRA run schedule. Keep planning free of torch and model imports."""
import math


PLAN_KEY = "RESOLUTION_STAGE_PLAN"
MAX_STAGES = 64


def _enabled(value):
    return value is True or str(value).strip().lower() in ("1", "true", "on", "yes")


def optimizer_recipe(row):
    """Requested recipe, not the mutable runtime LR."""
    return [row["optimizer"], float(row["lr"]), row["args"],
            bool(row["adaptive"]), float(row["clip"])]


def optimizer_at(stages, index, initial):
    recipe = list(initial)
    for stage in stages[:index+1]:
        if stage["optimizer"] != "Inherit":
            name = {"Muon-ME": "muon_me", "Polaris-ME": "polaris_me"}.get(
                stage["optimizer"], stage["optimizer"])
            recipe[:3] = [name, float(stage.get("lr", .02 if name == "polaris_me" else .00045)),
                          stage.get("args", "")]
        if "adaptive" in stage:
            recipe[3] = bool(stage["adaptive"])
        if "clip" in stage:
            recipe[4] = float(stage["clip"])
    return recipe


def _special_optimizer(row):
    from fizgig.training.optimizer_metadata import parse_optimizer_args
    name = row["optimizer"].lower()
    return name in ("adamw_me", "lion_me", "ademamix_me") or (
        name == "lora_tsd" and parse_optimizer_args(row["args"]).get("research_r13") == "compact")


def validate_optimizer_stages(values, stages, *, on_demand=True):
    if PLAN_KEY not in values or not values.get("RESOLUTION_STAGING", True):
        return
    rows = explicit_rows(values)
    for i, (previous, row) in enumerate(zip(rows, rows[1:]), 2):
        if optimizer_recipe(previous) == optimizer_recipe(row):
            continue
        if not on_demand:
            raise ValueError(f"Stage {i}: optimizer recipe changes require the staged web runner.")
        if values.get("LR_SCHEDULER", "constant") != "constant":
            raise ValueError(f"Stage {i}: use constant or Adaptive LR for optimizer recipe changes.")


def explicit_rows(values):
    """Validate the normal Setup snapshots; never silently reinterpret a draft."""
    rows = values.get(PLAN_KEY)
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_STAGES:
        raise ValueError("Set valid initial training settings and optional additional stages (maximum 64 total).")
    from fizgig.krea2.stage_runtime import ema_recipe, rank_recipe, batch_recipe
    out = []
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"Invalid Stage {i}.")
        try:
            mp = float(row['mp'])
            length = float(row['epochs'])
            lr = float(row['lr'])
            opt = str(row['optimizer']).strip()
            args = row.get('args', '')
            if (not math.isfinite(mp) or mp <= 0 or mp > 16 or
                    not math.isfinite(length) or length < 1 or not length.is_integer() or
                    not math.isfinite(lr) or lr <= 0 or not opt or not isinstance(args, str)):
                raise ValueError()
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Check Stage {i}: MP, epochs, optimizer and learning rate.") from exc
        if i > 1 and not .25 <= mp <= out[0]['mp']:
            raise ValueError(f"Stage {i} needs 0.25–{out[0]['mp']:g} MP.")
        # Built-in names are case-insensitive; custom optimizer module paths are not.
        if "." not in opt:
            opt = opt.lower()
        ema = ema_recipe(row.get("ema", values.get("FAMILY_EMA", "0.98")),
                         row.get("ema_cpu", values.get("FAMILY_EMA_CPU", False)))
        rank = rank_recipe(row.get("rank", values.get("NETWORK_DIM") or 32),
                           row.get("alpha", values.get("NETWORK_ALPHA") or 32))
        batch = batch_recipe(row.get("batch", values.get("BATCH_SIZE") or 1))
        from fizgig.training.optimizer_metadata import lora_optimizer_problem
        problem = lora_optimizer_problem(opt, args)
        if problem:
            raise ValueError(f"Stage {i}: {problem}")
        adaptive = _enabled(row.get("adaptive", values.get("ADAPTIVE_LR", False)))
        try:
            clip = float(row.get("clip", values.get("MAX_GRAD_NORM", 1.0) or 0))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Stage {i}: invalid gradient clipping.") from exc
        if not math.isfinite(clip) or clip < 0:
            raise ValueError(f"Stage {i}: invalid gradient clipping.")
        if opt in ("automagic3", "automagic4", "prodigy", "prodigyplus"):
            adaptive = False
        if opt in ("prodigy", "prodigyplus"):
            lr = 1.0
        if opt == "prodigyplus":
            ema, clip = ["Off", False], 0.0
        out.append(dict(mp=mp, epochs=int(length), optimizer=opt, lr=lr, args=args.strip(),
                        ema=ema, rank=rank, batch=batch, adaptive=adaptive, clip=clip))
    if sum(s['epochs'] for s in out) > 10000:
        raise ValueError("Choose at most 10000 total epochs.")
    return out


def first_stage_values(values):
    """The launch, not the last-open editor, owns the Stage 1 settings."""
    if not values.get('RESOLUTION_STAGING') or PLAN_KEY not in values:
        return values
    first = explicit_rows(values)[0]
    result = dict(values, DATASET_MEGAPIXELS=str(first['mp']), MAX_TRAIN_EPOCHS=str(first['epochs']),
                  OPTIMIZER_TYPE=first['optimizer'], LEARNING_RATE=str(first['lr']), OPTIMIZER_ARGS=first['args'],
                  ADAPTIVE_LR=first["adaptive"], MAX_GRAD_NORM=str(first["clip"]))
    from fizgig.krea2.stage_runtime import EMA_LABELS
    result.update(FAMILY_EMA=EMA_LABELS[first["ema"][0]], FAMILY_EMA_CPU=first["ema"][1],
                  NETWORK_DIM=str(first["rank"][0]), NETWORK_ALPHA=f"{first['rank'][1]:g}", BATCH_SIZE=str(first["batch"]))
    if 'megapixels' in result:
        result['megapixels'] = first['mp']
    return result


def explicit_schedule(values):
    rows = explicit_rows(values)
    result = [dict(mp=rows[0]['mp'], epochs=rows[0]['epochs'], optimizer='Inherit')]
    previous = rows[0]
    for i, row in enumerate(rows[1:], 2):
        stage = dict(mp=row['mp'], epochs=row['epochs'], optimizer='Inherit')
        recipe = ('optimizer', 'lr', 'args')
        if any(previous[k] != row[k] for k in recipe):
            names = {'muon_me': 'Muon-ME', 'polaris_me': 'Polaris-ME'}
            stage.update(optimizer=names.get(row['optimizer'], row['optimizer']), lr=row['lr'], args=row['args'])
        for key in ("adaptive", "clip", "ema"):
            if row[key] != previous[key]:
                stage[key] = row[key]
        if row["rank"] != previous["rank"]:
            stage["rank"] = row["rank"]
        if row["batch"] != previous["batch"]:
            stage["batch"] = row["batch"]
        result.append(stage)
        previous = row
    return result


def schedule(values):
    if values.get('RESOLUTION_STAGING') and PLAN_KEY in values:
        return explicit_schedule(values)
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


def _canonical_recipe(recipe):
    """Older switch records used implicit defaults; preserve their resume contract."""
    if not isinstance(recipe, dict) or not isinstance(recipe.get("stages"), list):
        return recipe
    stages = []
    for row in recipe["stages"]:
        stage = dict(row)
        if stage.get("optimizer") in ("Muon-ME", "Polaris-ME"):
            stage.setdefault("lr", .02 if stage["optimizer"] == "Polaris-ME" else .00045)
            stage.setdefault("args", "")
        stages.append(stage)
    return dict(recipe, stages=stages)


def compatible(previous, current):
    """Allow extending the last stage, keeping all past boundaries and options."""
    previous, current = _canonical_recipe(previous), _canonical_recipe(current)
    if previous == current:
        return True
    if not isinstance(previous, dict) or not isinstance(current, dict):
        return False
    if not previous.get("stages") or not current.get("stages"):
        return False
    last = previous["stages"][-1]
    extended = current["stages"][-1]["epochs"]
    return extended > last["epochs"] and current == dict(previous, stages=[
        *previous["stages"][:-1], dict(last, epochs=extended)])


def recover_stage_values(values, header, *, explicit_override=False):
    """Use a sealed checkpoint's stage rows if history has lost them.

    A valid future-only edit is preserved. A caller-supplied incompatible
    override is rejected rather than silently discarded. Legacy schedules
    without explicit snapshots can still resume if their recipe matches.
    """
    from fizgig.krea2.stage_runtime import validate_future
    saved = header.get("resolution_recipe") or {}
    old = saved.get("stages") or []
    if len(old) < 2:
        return values
    completed = int(header["epoch"])
    mid = bool(header.get("mid_epoch"))
    def valid(candidate):
        if not candidate.get("RESOLUTION_STAGING"):
            return False
        try:
            new = schedule(candidate)
            if PLAN_KEY in candidate:
                initial = explicit_rows(candidate)[0]
                if header.get("stage_initial_optimizer") is not None and optimizer_recipe(initial) != header["stage_initial_optimizer"]:
                    return False
                if header.get("stage_setup_rows"):
                    original = explicit_rows({**candidate, PLAN_KEY: header["stage_setup_rows"]})[0]
                    if initial != original:
                        return False
            if compatible({"stages": old}, {"stages": new}):
                return True
            validate_future(old, new, completed=completed, mid_epoch=mid, available=None)
            return True
        except (KeyError, TypeError, ValueError, OverflowError):
            return False
    if valid(values):
        return first_stage_values(values)
    if explicit_override:
        raise ValueError("Edited stage settings differ from the saved training state.")
    rows = header.get("stage_setup_rows")
    if rows:
        recovered = dict(values, RESOLUTION_STAGING=True, RESOLUTION_STAGE_EDIT=-1)
        recovered[PLAN_KEY] = rows
        if valid(recovered):
            return first_stage_values(recovered)
    raise ValueError("The saved checkpoint's original stage settings are missing or incompatible.")


def at_epoch(stages, epoch):
    for i, stage in enumerate(stages):
        epoch -= stage["epochs"]
        if epoch < 0:
            return i, stage
    raise ValueError("Epoch exceeds the resolution schedule")


def validate_rank_changes(inputs, stages):
    if not any("rank" in stage for stage in stages):
        return
    method = str(inputs.get("KREA2_TRAINING_METHOD") or
                 (inputs.get("FAMILY_OPTIONS") or {}).get("training_method") or "Standard").lower()
    if (str(inputs.get("NETWORK_TYPE", "LoRA")).lower().startswith("lokr") or
            inputs.get("LR_SCHEDULER", "constant") != "constant" or
            "vesper" in str(inputs.get("OPTIMIZER_TYPE", "")).lower() or
            (PLAN_KEY in inputs and any(_special_optimizer(row) for row in explicit_rows(inputs))) or
            "replay" in method):
        raise ValueError("Rank changes require Standard LoRA, constant or Adaptive LR, and an optimizer with ordinary checkpoint state.")


def crop_settings(inputs):
    """Independent additive crop toggles; the obsolete percentage is not a runtime input."""
    return _enabled(inputs.get("DETAIL_CROPPING")), _enabled(inputs.get("RARE_TARGETING", False))


def additive_crops(cfg):
    return cfg.get("rare_crop_policy") in ("additive-v1", "additive-v2")


def has_crops(cfg):
    return bool(cfg.get("percent") or additive_crops(cfg))


def validate_batch_changes(desc, inputs, stages):
    from fizgig.families import launch as run
    from fizgig.krea2.stage_runtime import batch_recipe
    from fizgig.krea2.stage_runtime import batch_at
    initial = batch_recipe(inputs.get("BATCH_SIZE") or 1)
    batched = [(i + 1, batch_at(stages, i, initial)) for i in range(len(stages))]
    batched = [(i, batch) for i, batch in batched if batch > 1]
    if not batched:
        return
    method = str(inputs.get("KREA2_TRAINING_METHOD") or
                 (inputs.get("FAMILY_OPTIONS") or {}).get("training_method") or "Standard").lower()
    # Do not hide incompatible features or relax runtime requirements. Report
    # only the conflicts actually enabled in this recipe, including future stages.
    conflicts = []
    detail, rare = crop_settings(inputs)
    if detail or rare:
        per, have, _ = run.lora_reg_budget(desc, inputs)
        if 0 < per < have:
            conflicts.append("Capped regularisation with batched crops")
    if float(inputs.get("STAGE_REINFORCE") or 0):
        conflicts.append("High-res rehearsal")
    if "replay" in method:
        conflicts.append("Global Replay")
    if run.precision_key(desc, inputs.get("FAMILY_PRECISION")) not in ("bf16", "int8"):
        conflicts.append("Base precision (select explicit BF16 or INT8)")
    if inputs.get("LR_SCHEDULER", "constant") != "constant":
        conflicts.append("Non-constant LR scheduler")
    validation = []
    # Held-out validation runs a separate one-image forward on its fixed
    # initial-resolution cache; it is independent of the training batch.
    if not inputs.get("_holdout_file") and (inputs.get("VALIDATION_LOSS") or
            inputs.get("BEST_CHECKPOINT_MODE") == "Fixed validation loss"):
        validation.append("fixed training-image loss")
    if inputs.get("VALIDATION_EARLY_STOP"):
        validation.append("early stopping")
    if validation:
        conflicts.append("Image Validation (" + ", ".join(validation) + ")")
    if "vesper" in str(inputs.get("OPTIMIZER_TYPE", "")).lower():
        conflicts.append("Vesper")
    if str(inputs.get("LR_WARMUP_STEPS") or "0") not in ("0", "0.0"):
        conflicts.append("LR warmup")
    if run.batch_size(desc, {**inputs, "BATCH_SIZE": "2"}) != 2:
        conflicts.append("Training mode or single-image-only feature")
    if conflicts:
        labels = ", ".join(f"Stage {i} (batch {batch})" for i, batch in batched)
        raise ValueError(f"{labels} cannot use: " + "; ".join(conflicts) +
                         ". Set the listed stages to batch 1, or disable the listed conflicting options.")


def plan_views(desc, inputs, plan, train):
    import json
    import os
    import re
    from fizgig.families import launch as run

    detail, rare_enabled = crop_settings(inputs)
    percent = 0.
    # A paused run owns its old sampler contract, including the old percentage.
    # New runs never replace whole-image visits, even if a stale preset contains it.
    old_recipe = None
    if inputs.get("RESUME_TRAINING"):
        try:
            with open(os.path.join(str(inputs["RESUME_TRAINING"]), "training_state.json"), encoding="utf-8") as handle:
                old_recipe = json.load(handle).get("resolution_recipe")
        except (OSError, ValueError, TypeError):
            pass
    legacy = isinstance(old_recipe, dict) and old_recipe.get("rare_crop_policy") != "additive-v2"
    if legacy:
        percent = float(old_recipe.get("percent", 0))
        detail = bool(percent)
        rare_enabled = bool(old_recipe.get("rare_crop_policy") == "additive-v1" or
                            (percent and old_recipe.get("rare")))
    crops = bool(detail or rare_enabled)
    if not crops and not inputs.get("RESOLUTION_STAGING"):
        return  # a genuine no-op: no tagger, alternate cache or stage restrictions
    if (run.stage_mp(desc, inputs)
            or not (run.caches(desc, inputs) or inputs.get("RESUME_TRAINING") or inputs.get("resuming"))):
        raise ValueError("Use caching and turn off Start at a smaller size.")
    if any(inputs.get(k) for k in ("FAMILY_EDIT", "FAMILY_SLIDER", "FAMILY_FT", "SMART_BUCKETING",
                                   "BALANCE_BUCKETS", "KREA2_AUTO_RECAPTION", "smart_bucketing", "balance_buckets")):
        raise ValueError("Use standard LoRA with ordinary buckets and fixed source captions.")
    stages = schedule(inputs)
    if PLAN_KEY not in inputs and any(s["optimizer"] != "Inherit" for s in stages):
        if inputs.get("LR_SCHEDULER", "constant") != "constant" or inputs.get("ADAPTIVE_LR"):
            raise ValueError("Legacy stage recipes require fixed LR. Recreate the schedule in Training stages to use Adaptive LR.")
    if run.multi_person_on(desc, inputs) or run.detail_crops_on(desc, inputs):
        raise ValueError("Turn off LoRA Isolation and Image Prep's separate crop dataset for this run.")
    reinforce = float(inputs.get("STAGE_REINFORCE") or 0) if len(stages) > 1 else 0
    if not 0 <= reinforce <= 100:
        raise ValueError("Use 0–100% reinforcement.")
    from fizgig.dataset import prepared_crops
    # A resume (including an on-demand stage handoff) owns its original
    # prepared revision, even if Image Prep has since published another one.
    reviewed = (old_recipe.get("prepared_crops") if isinstance(old_recipe, dict)
                else prepared_crops.read(inputs.get("image_folder"))) if crops and not legacy else None
    prepared_detail, prepared_rare = prepared_crops.covered(reviewed, detail, rare_enabled)
    # A simple fully prepared dataset needs no tagger during training. Subfolder
    # sources and newly enabled crop types can still use the automatic path.
    fully_reviewed = bool(reviewed and (not detail or prepared_detail) and
                          (not rare_enabled or prepared_rare) and
                          not run.run_subfolders(desc, inputs) and not inputs.get("extra_folders"))
    if crops and not fully_reviewed and (rare_enabled or _enabled(inputs.get("VERIFY_CROPS", True))):
        from fizgig.dataset.taggers import research_tagger
        try:
            research_tagger()
        except ValueError as exc:
            raise ValueError("Install JTP-3 or WD EVA02 in Crop Tool, or disable both crop tag options.") from exc
    root = os.path.splitext(inputs["DATASET_CONFIG"])[0]
    cfg = dict(stages=stages, percent=percent, reinforce=reinforce, rare=rare_enabled,
               verify=_enabled(inputs.get("VERIFY_CROPS", True)), sources=[], views={})
    if legacy:
        # Preserve implicit legacy defaults as well as the explicit v1 policy.
        cfg["rare"] = old_recipe.get("rare", cfg["rare"])
        cfg["verify"] = old_recipe.get("verify", cfg["verify"])
        for key in ("rare_crop_level", "rare_crop_policy"):
            if key in old_recipe:
                cfg[key] = old_recipe[key]
    elif crops:
        cfg.update(detail=detail, rare_crop_policy="additive-v2")
    if crops:
        cfg["crop_audit"] = os.path.join(str(inputs["image_folder"]), "fizgig_crop_audit.json")
    if reviewed:
        # Freeze the selected revision in the plan. Do not follow a later
        # Image Prep regeneration while the current plan is being cached.
        cfg["prepared_crops"] = reviewed
        plan.console.append("[detail] Using Image Prep crops for prepared crop types.")
    if crops and not legacy:
        # Do not add crop settings to the UI; use the Captions tab selection.
        from fizgig.dataset.crop_recaption import select_model
        selected = inputs.get("recaption_with")
        model = select_model(selected, inputs.get("captioner") or run._model(inputs, desc, "text_encoder"))
        cfg["crop_recaption"] = {"model": model}
        if selected and model and selected.get("captioner") != model.get("captioner"):
            plan.console.append("[detail] Tag-only captioner selected; using configured Qwen for prose crops.")
    cfg["concept_loss"] = bool(crops and (cfg["rare"] or cfg["verify"]) and inputs.get("CONCEPT_LOSS"))
    if inputs.get("_holdout_file"):
        cfg["holdout_file"] = inputs["_holdout_file"]
        # The ordinary initial-resolution TOML is always written by Start,
        # and its own cache pass includes the held-out images. Never use the
        # newly active training resolution to rebuild the validation set.
        cfg["validation_dataset"] = inputs["DATASET_CONFIG"]
    if crops and cfg["rare"] and not legacy:
        level = int(inputs.get("RARE_CROP_LEVEL") or 1)
        if not 1 <= level <= 4:
            raise ValueError("Rare crops per image must be between 1 and 4.")
        cfg["rare_crop_level"] = level
    total = sum(s["epochs"] for s in stages)
    # Only the web process runner understands a staged cache handoff. Existing
    # direct/desktop launches keep their eager-cache behavior.
    on_demand = bool(inputs.get("_resolution_on_demand") and inputs.get("RESOLUTION_STAGING"))
    completed = 0
    if on_demand and inputs.get("RESUME_TRAINING"):
        state_path = os.path.join(str(inputs["RESUME_TRAINING"]), "training_state.json")
        try:
            with open(state_path, encoding="utf-8") as handle:
                completed = int(json.load(handle)["epoch"])
        except (OSError, KeyError, ValueError, TypeError):
            on_demand = False  # legacy/unrecognized resume: don't invent its epoch
    if on_demand and not 0 <= completed < total:
        on_demand = False  # ordinary completed-run validation owns this case
    cfg["on_demand"] = on_demand
    if inputs.get("RESOLUTION_STAGING"):
        validate_optimizer_stages(inputs, stages, on_demand=on_demand)
    if PLAN_KEY in inputs and on_demand:
        cfg["initial_optimizer"] = optimizer_recipe(explicit_rows(inputs)[0])
        cfg["setup_rows"] = [dict(row) for row in inputs[PLAN_KEY]]
    if any("ema" in stage or "rank" in stage for stage in stages) and not on_demand:
        raise ValueError("Per-stage EMA and rank changes require the staged web runner.")
    validate_rank_changes(inputs, stages)
    validate_batch_changes(desc, inputs, stages)
    if not on_demand and len(stages) > 1 and (str(inputs.get("BATCH_SIZE") or "1") != "1" or any("batch" in s for s in stages)):
        raise ValueError("Per-stage batching requires the staged web runner.")
    if not on_demand and len(stages) == 1:
        from fizgig.krea2.stage_runtime import batch_recipe
        batch = batch_recipe(inputs.get("BATCH_SIZE") or 1)
        if batch > 1:
            cfg.update(initial_batch=batch, active_batch=batch, primary_mp=stages[0]["mp"])
    if on_demand:
        from fizgig.krea2.stage_runtime import ema_recipe, ema_at, rank_recipe, rank_at, batch_recipe, batch_at
        cfg["initial_ema"] = ema_recipe(inputs.get("FAMILY_EMA", "0.98"), inputs.get("FAMILY_EMA_CPU"))
        cfg["initial_rank"] = rank_recipe(inputs.get("NETWORK_DIM") or 32, inputs.get("NETWORK_ALPHA") or 32)
        active = at_epoch(stages, completed)[0]
        cfg["initial_batch"] = batch_recipe(inputs.get("BATCH_SIZE") or 1)
        batch = batch_at(stages, active, cfg["initial_batch"])
        cfg["active_batch"] = batch
        if batch > 1:
            mp = stages[active]["mp"]
            cfg["primary_mp"] = mp
            suffix = "" if mp == stages[0]["mp"] else f"-whole-{mp:g}"
            file = root + f"_batch{batch}_{mp:g}.toml"
            active_inputs = {**inputs, "megapixels": mp, "BATCH_SIZE": str(batch)}
            plan.files.append((file, run.dataset_toml(desc, active_inputs, suffix)))
            train[train.index("--dataset_config")+1] = file
            for kind in ("latents", "text"):
                plan.stages.append(run.Stage(f"Cache active {mp:g} MP · {kind}", run.cache_command(desc, active_inputs, kind, file)))
        elif cfg["initial_batch"] > 1:
            # Mixed-resolution alternate views are indexed per image. A return
            # to batch 1 must rebuild the primary sampler, not reuse Stage 1's
            # batched TOML. Keep its original geometry/cache identity.
            file = root + "_batch1_primary.toml"
            single_inputs = {**inputs, "megapixels": stages[0]["mp"], "BATCH_SIZE": "1"}
            plan.files.append((file, run.dataset_toml(desc, single_inputs)))
            train[train.index("--dataset_config")+1] = file
            for kind in ("latents", "text"):
                plan.stages.append(run.Stage(f"Cache primary batch 1 · {kind}", run.cache_command(desc, single_inputs, kind, file)))
        rank, alpha = rank_at(stages, active, cfg["initial_rank"])
        for flag, value in (("--network_dim", str(rank)), ("--network_alpha", str(alpha))):
            if flag in train:
                train[train.index(flag)+1] = value
            else:
                train.extend([flag, value])
        decay, cpu = ema_at(stages, active, cfg["initial_ema"])
        # The continuation's trainer and memory planner see the active stage's
        # EMA, rather than allocating the shadow from the first stage.
        for flag in ("--ema_decay", "--ema_device"):
            if flag in train:
                idx = train.index(flag)
                del train[idx:idx+2]
        active_optimizer = (optimizer_at(stages, active, cfg["initial_optimizer"])[0]
                            if "initial_optimizer" in cfg else str(inputs.get("OPTIMIZER_TYPE")).lower())
        if decay != "Off" and active_optimizer != "prodigyplus":
            train.extend(["--ema_decay", decay, "--ema_device", "cpu" if cpu else "gpu"])
    grids = ([at_epoch(stages, completed)[1]["mp"]]
             if on_demand else list(dict.fromkeys(s["mp"] for s in stages)))
    if cfg.get("primary_mp") is not None and not crops:
        grids = []
    train[train.index("--max_train_epochs")+1] = str(total)
    path = root + "_views.json"
    train.extend(["--resolution_plan", path])
    if crops:
        script = os.path.join(inputs["repo_dir"], "src", "fizgig", "krea2", "detail_crops.py")
        plan.stages.append(run.Stage("Prepare detail crops", [inputs["python"], script, path]))
    for mp in grids:
        for detail in ([False, True] if crops else [False]):
            if not detail and (mp == stages[0]["mp"] or cfg.get("primary_mp") is not None):
                continue
            key = ("crop" if detail else "whole") + f"-{mp:g}"
            file = root + "_" + key + ".toml"
            view_inputs = {**inputs, "megapixels": mp, "BATCH_SIZE": "1"}
            suffix = "-" + key + ("-additive-v2" if detail and cfg.get("rare_crop_policy") == "additive-v2" else "")
            body = run.dataset_toml(desc, view_inputs, suffix)
            if "cache_directory =" not in body:
                raise ValueError("Choose a cache directory for alternate resolutions.")
            if detail:
                import toml
                if cfg.get("rare_crop_policy") == "additive-v2":
                    parsed = toml.loads(body)
                    parsed["datasets"] = [d for d in parsed["datasets"] if not d.get("is_reg")]
                    body = toml.dumps(parsed)
                blocks = iter(d for d in toml.loads(body)["datasets"] if "image_directory" in d)
                def replace(match):
                    block = next(blocks)
                    # Stable per-view source slot: adding/removing an earlier stage
                    # must not move this stage's crops to another cache identity.
                    slot = sum(1 for source in cfg["sources"] if source["mp"] == mp)
                    directory = "_crops_additive_v2/" if cfg.get("rare_crop_policy") == "additive-v2" else "_crops/"
                    # Keep the original run-local crop cache layout. The source
                    # dataset receives only an audit report, not generated images.
                    target = root + directory + key + "/" + str(slot)
                    cfg["sources"].append(dict(folder=block["image_directory"], target=target, mp=mp,
                                               item_prefix=block.get("item_prefix", ""),
                                               ext=inputs.get("caption_ext") or ".txt",
                                               trigger=(inputs.get("recaption_triggers") or {}).get(
                                                   block.get("item_prefix", ""), inputs.get("caption_trigger") or "")))
                    return 'image_directory = "' + target.replace(chr(92), "/") + '"'
                body = re.sub(r'^image_directory = "(.+)"$', replace, body, flags=re.M)
            cfg["views"][key] = file
            plan.files.append((file, body))
            for kind in ("latents", "text"):
                plan.stages.append(run.Stage(f"Cache {key} · {kind}", run.cache_command(desc, view_inputs, kind, file)))
    plan.files.append((path, json.dumps(cfg, indent=2)))
    plan.console.append(f"[resolution] {total} epochs · " + " → ".join(
        f"{s['epochs']} × {s['mp']:g} MP" for s in stages))


def index_view(group):
    index = {}
    for ds in group.datasets:
        manager = ds.batch_manager
        for idx, (bucket, offset) in enumerate(manager.bucket_batch_indices):
            item = manager.buckets[bucket][offset]
            key = item.item_key
            if key.startswith("reg:"):
                continue  # regularization steps always retain the original batch
            if key in index:
                old_manager, old_idx = index[key]
                old_bucket, old_offset = old_manager.bucket_batch_indices[old_idx]
                old_item = old_manager.buckets[old_bucket][old_offset]
                if (old_manager is not manager or
                        getattr(old_item, "latent_cache_path", None) != getattr(item, "latent_cache_path", None)):
                    raise ValueError(f"Ambiguous resolution cache key {key!r}. Use unique image stems across datasets.")
                continue  # repeated visits to the same cached image are valid
            index[key] = manager, idx
    return index


def training_source_keys(group):
    """All original source identities, including every item of a native batch."""
    return {str(it.item_key) for ds in group.datasets
            for items in ds.batch_manager.buckets.values() for it in items
            if not str(it.item_key).startswith("reg:")}


def plan_batched_crop_epoch(group, crop_index, extras, percent, mp, batch_size, epoch, seed):
    """Plan exposures from cache metadata, then pack by original loader and bucket.

    Original repetitions are preserved. Ordinary non-rare visits can be
    replaced, whereas rare sources retain every whole-image visit plus each
    accepted crop once. Separate loaders preserve masks, caption variants,
    folder weights and cache provenance. No padding or dropped short batches.
    """
    import random
    from copy import copy

    rng = random.Random(f"{seed}:batched-crops-v1:{epoch}")
    protected = {source for source, _ in extras}
    groups = {}

    def add(manager, bucket, item, source, crop_key=None):
        pool = groups.setdefault((id(manager), bucket), (manager, [], []))
        pool[1].append(item)
        pool[2].append((str(source), crop_key))

    def crop(source, key):
        if key not in crop_index:
            raise ValueError(f"Missing crop cache for {key!r}. Rebuild the crop cache.")
        manager, idx = crop_index[key]
        bucket, offset = manager.bucket_batch_indices[idx]
        if manager.bucket_batch(bucket) != 1:
            raise ValueError("Crop index must use single-item cache views.")
        add(manager, bucket, manager.buckets[bucket][offset], source, key)

    for ds in group.datasets:
        manager = ds.batch_manager
        if manager.quota is not None or manager.live_pools or manager.balance_buckets:
            raise ValueError("Batched crops require uncapped, fixed ordinary buckets.")
        for bucket in sorted(manager.buckets, key=str):
            items = sorted(manager.buckets[bucket], key=lambda item: (
                str(item.item_key), str(getattr(item, "latent_cache_path", ""))))
            for item in items:
                key = str(item.item_key)
                if not key.startswith("reg:") and key not in protected and rng.random()*100 < percent:
                    crop(key, key)
                else:
                    add(manager, bucket, item, key)
    for source, key in sorted(extras):
        crop(source, key)

    plan = []
    for (_, bucket), (original, items, identities) in groups.items():
        order = list(range(len(items)))
        rng.shuffle(order)
        # A shallow manager copy reuses its proven cache reader and caption
        # picker, but owns only this epoch's selected inventory and indices.
        manager = copy(original)
        manager.buckets = {bucket: [items[i] for i in order]}
        manager.batch_size = batch_size
        manager.quota = None
        manager.balance_buckets = False
        manager.live_pools = {}
        manager.live_capacity = {}
        manager.timestep_pool = None
        manager.epoch = epoch + 1
        manager.reindex()
        width = manager.bucket_batch(bucket)
        identities = [identities[i] for i in order]
        for idx in range(len(manager)):
            plan.append((manager, idx, identities[idx*width:(idx+1)*width]))
    rng.shuffle(plan)
    return plan


def read_batched_crop(entry, mp):
    manager, idx, identities = entry
    batch = dict(manager[idx])
    expected = [crop or source for source, crop in identities]
    if list(map(str, batch["item_keys"])) != expected:
        raise RuntimeError("Batched crop cache identity mismatch.")
    batch["item_keys"] = [source for source, _ in identities]
    views = [(source, "whole" if crop is None else
              "crop" if crop == source else "crop:" + crop, float(mp))
             for source, crop in identities]
    batch["_concept_views"] = views
    if len(views) == 1:
        batch["_concept_view"] = views[0]
    if any(crop is not None for _, crop in identities):
        batch["_resolution_crop_keys"] = expected
    return batch


def crop_variant_index(records, view_indices):
    """Join audited variants to their original source and actual cached view."""
    from pathlib import Path
    result = {}
    for row in records:
        view = f"crop-{float(row['mp']):g}"
        original = row.get("source_key") or Path(row["source"]).stem
        index = view_indices.get(view, {})
        if original not in index:
            continue  # e.g. a held-out source never enters the training sampler
        keys = [original] + [v["key"] for v in row.get("variants", [])]
        if len(keys) != len(set(keys)) or any(k not in index for k in keys):
            raise ValueError(f"Missing or ambiguous rare crop cache for {original!r}. Rebuild the crop cache.")
        if (view, original) in result:
            raise ValueError(f"Ambiguous rare crop source {original!r}. Use unique stems.")
        result[view, original] = keys
    return result


def rare_crop_exposures(records, view_indices, source_keys):
    """All verified rare crops, once per epoch, restricted to training sources."""
    from pathlib import Path
    variants = crop_variant_index(records, view_indices)
    source_keys = set(source_keys)
    out = {}
    for row in records:
        view = f"crop-{float(row['mp']):g}"
        source = row.get("source_key") or Path(row["source"]).stem
        if source not in source_keys or row.get("fallback"):
            continue
        limit = max(1, int(row["source_count"] * .25))
        eligible = any(1 <= row.get("tag_counts", {}).get(tag, 0) <= limit
                       for tag in row.get("visible", {}))
        if not (eligible or row.get("variants")):
            continue
        if (view, source) not in variants:
            if view in view_indices:
                raise ValueError(f"Missing rare crop cache for {source!r}. Rebuild the crop cache.")
            continue
        out.setdefault(view, []).extend((source, key) for key in variants[view, source])
    return {view: sorted(entries) for view, entries in out.items()}


def additive_crop_exposures(records, view_indices, source_keys):
    """Join explicit detail/rare audit entries to caches. No unaudited derivative can train."""
    from pathlib import Path
    source_keys = set(source_keys)
    out, seen = {}, set()
    for row in records:
        view = f"crop-{float(row['mp']):g}"
        source = row.get("source_key") or Path(row["source"]).stem
        if source not in source_keys or view not in view_indices:
            continue
        for entry in row.get("exposures", []):
            key = entry["key"]
            if entry.get("kind") not in ("detail", "rare") or key not in view_indices[view]:
                raise ValueError(f"Missing or invalid additive crop {key!r}. Rebuild the crop cache.")
            identity = view, key
            if identity in seen:
                raise ValueError(f"Duplicate additive crop {key!r}.")
            seen.add(identity)
            out.setdefault(view, []).append((source, key))
    return {view: sorted(entries) for view, entries in out.items()}


def interleave_rare_crops(base_count, extras, epoch, seed):
    """Shuffle descriptors, not image tensors; preserve deterministic base order."""
    import random
    slots = [None] * base_count + list(extras)
    random.Random(f"{seed}:rare-additive:{epoch}").shuffle(slots)
    return slots


def exposure_budget(stages, base_count, counts, *, start=0, fallback=0, accumulation=1):
    """Remaining microbatches and optimizer updates; uncached MPs use a projection."""
    steps = updates = 0
    for stage in stages:
        epochs = max(0, int(stage["epochs"]) - start)
        start = max(0, start - int(stage["epochs"]))
        size = base_count + counts.get(float(stage["mp"]), fallback)
        steps += epochs * size
        updates += epochs * math.ceil(size / accumulation)
    return steps, updates


def rotated_crop_key(variants, view, source, epoch, seed):
    """Cycle variants without creating additional source visits or altering the crop share."""
    import random
    keys = variants.get((view, source), [source])
    if len(keys) == 1:
        return source
    offset = random.Random(f"{seed}:{view}:{source}").randrange(len(keys))
    return keys[(epoch + offset) % len(keys)]


def select_view(cfg, stage, epoch, step, seed):
    if cfg.get("primary_mp") is not None:
        return None  # the native bucket sampler is already at the active resolution and batch
    import random
    rng = random.Random(f"{seed}:{epoch}:{step}")
    if stage["mp"] < cfg["stages"][0]["mp"] and rng.random()*100 < cfg["reinforce"]:
        return None
    if rng.random()*100 < cfg["percent"]:
        return f"crop-{stage['mp']:g}"
    if stage["mp"] != cfg["stages"][0]["mp"]:
        return f"whole-{stage['mp']:g}"
