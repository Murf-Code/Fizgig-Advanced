"""The Batch size row's plan note: what Auto would pick on this card at Batch size 1 and at the batch asked, from the
same planner the trainer runs at Start (quant.plan over the family's measured training memory, the free VRAM now,
Target Megapixels x pictures a step; a family with its own planner, description.own_plan, is asked through its driver's
plan_pictures with the run's model file and adapter settings). The planner imports torch and reads the card, so it runs in a short subprocess
(`python -m fizgig.web.batch_plan ...`), never in the web server, as the fine-tune card's plan line does; answers are
kept a minute per setup, and line() says "working it out" until one is in."""
import hashlib
import json
import math
import os
import subprocess
import sys
import threading
import time

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
KEEP_S = 60                      # free VRAM moves (a game closes): a setup's answer is asked again after this
_lock = threading.Lock()
_cache = {}                      # key -> (time, answer | None | "running")
_preview_running = False          # at most one live estimate subprocess at once
_preview_changed = threading.Condition(_lock)
_preview_requests = {}           # bounded opaque polling tokens; no repeated form construction
_PREVIEW_REQUEST_LIMIT = 64
_CACHE_LIMIT = 256


def _file_revision(path):
    """Cheap file identity; a missing optional input is a distinct cache revision."""
    if not path:
        return None
    try:
        st = os.stat(path)
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    except OSError:
        return None


def _cache_key(prefix, desc, req, run, env, cache_epoch):
    gpu = tuple((k, env.get(k, "")) for k in (
        "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "FIZGIG_SIM_VRAM_GB",
        "FIZGIG_NO_FT_STREAM", "FIZGIG_NO_NF4_H2D", "FIZGIG_PIN_SWAP"))
    revisions = tuple(_file_revision(run.get(k)) for k in (
        "dit_path", "refined_archive", "training_adapter", "context_lora_path"))
    if revisions[0] is None:  # the required DiT vanished after run_for
        return None
    from fizgig.families import memory_calibration
    calibration = _file_revision(memory_calibration.directory()) if (run.get("finetune") or run.get("video_reference")
        or memory_calibration.still_lora(desc.key, run)) else None
    return (prefix, desc.key, *req, json.dumps(run, sort_keys=True), revisions, gpu, cache_epoch, calibration)


def _prune_cache():
    """Called under _lock. Never evict an active subprocess entry."""
    now = time.time()
    for key, (at, result) in list(_cache.items()):
        if result != "running" and now - at > KEEP_S:
            _cache.pop(key, None)
    excess = len(_cache) - _CACHE_LIMIT
    if excess > 0:
        finished = sorted(((at, key) for key, (at, result) in _cache.items() if result != "running"),
                          key=lambda pair: pair[0])
        for _, key in finished[:excess]:
            _cache.pop(key, None)


def request(desc, values, *, preview=False):
    """(precision, blocks_to_swap, megapixels, batch) as Start would hand them to the trainer, or None when Auto
    plans nothing here (both chosen by hand, a batch of 1, or a family that doesn't batch)."""
    from fizgig.families import launch
    batch = launch.batch_size(desc, values)
    if not preview and (batch <= 1 or not (desc.train_memory or desc.own_plan)):     # no figures: no batch note
        return None
    fine = launch.ft_on(desc, values)
    if fine and not preview:             # the existing batch note is unchanged
        return None
    precision = "finetune" if fine else launch.precision_key(desc, values.get("FAMILY_PRECISION")) if len(desc.precisions) > 1 else "bf16"
    swap = 0 if fine else launch.swap_blocks(values.get("BLOCKS_SWAP"))
    if not preview and precision != "auto" and swap >= 0:
        return None
    try:
        mp = float(str(values.get("DATASET_MEGAPIXELS") or "").split()[0])
    except (ValueError, IndexError):
        return None
    if not math.isfinite(mp) or mp <= 0:
        return None
    try:
        side = launch.train_side(mp)
        area = side * side / 1e6
    except (OverflowError, ValueError):
        return None
    if side <= 0 or not math.isfinite(area):
        return None
    return precision, swap, area, batch


def models(desc, lookup):
    """{pref key: path} of the family's model files and training adapter, from lookup(pref key)."""
    keys = [f.pref_key for f in desc.model_files] + ([desc.training_adapter] if desc.training_adapter else [])
    return {k: lookup(k) or "" for k in keys}


def video_folders(desc, values):
    from fizgig.families import launch
    return launch.form_dataset_folders(desc, values)


def _video_files(folders, *, with_errors=False):
    from fizgig.families.clips import is_video
    paths, errors = set(), set()
    for folder in folders:
        try:
            with os.scandir(folder) as entries:
                for e in entries:
                    if is_video(e.name) and e.is_file():
                        paths.add(e.path)
        except OSError:
            errors.add(folder)
    result = sorted(paths)
    return (result, sorted(errors)) if with_errors else result


def video_reference(desc, values):
    """Capture dataset revision without decoding or running ffmpeg in the server."""
    if getattr(desc, "key", "") not in ("minimax", "vimoo"):
        return None
    folders = video_folders(desc, values)
    files, errors = _video_files(folders, with_errors=True)
    if not files and not errors:
        return None
    raw = values.get("CLIP_MEGAPIXELS") or values.get("DATASET_MEGAPIXELS") or "0.25"
    try:
        mp = float(str(raw).split()[0])
        if not math.isfinite(mp) or mp <= 0:
            raise ValueError("invalid clip area")
    except (ValueError, IndexError, TypeError):
        return {"invalid": True}
    frames = int(desc.clip_spec.max_frames)
    latent = 2+5*((frames-5)//17) if desc.key == "minimax" else 1+(frames-1)//4
    revisions = [(p, _file_revision(p)) for p in files]
    complete = not errors and all(rev is not None for _, rev in revisions)
    revision = hashlib.sha256(repr((revisions, errors)).encode()).hexdigest()
    return dict(pixel_frames=frames, latent_frames=latent, spatial_mp=mp, folders=folders,
                clip_count=len(files), dataset_revision=revision, inventory_complete=complete,
                duration_source="maximum fallback" if complete else "maximum fallback (incomplete inventory)")


def resolve_video_reference(desc, video):
    """Probe durations in the planner subprocess, not the GUI. Unknown or
    unprobed clips retain the supported-maximum reference, never a short guess."""
    if not video or video.get("invalid") or not video.get("folders"):
        return video
    from fizgig.families import clips
    if video.get("inventory_complete") is False:
        return video
    files, errors = _video_files(video["folders"], with_errors=True)
    grid = clips.grid_frames(desc.clip_spec)
    revisions = [(p, _file_revision(p)) for p in files]
    if errors or not files or any(rev is None for _, rev in revisions):
        return {**video, "duration_source": "maximum fallback (incomplete inventory)"}
    revision = hashlib.sha256(repr((revisions, errors)).encode()).hexdigest()
    if revision != video.get("dataset_revision"):
        return video
    from fizgig.families.clip_metadata import read_many
    facts = read_many(files, _file_revision, clips.probe)
    if len(facts) != len(files):
        return {**video, "duration_source": f"maximum fallback ({len(facts)}/{len(files)} metadata records)"}
    counts = []
    for path in files:
        try:
            info = facts[path]
            duration, fps = info.get("duration"), info.get("fps")
            if not duration or not fps or abs(fps-desc.clip_spec.fps) > .01:
                return video
            raw = duration * fps
            if not math.isfinite(raw) or raw <= 0 or raw > grid[-1]+.5:
                return video
            frames = next((n for n in grid if n >= raw-.5), grid[-1])
            counts.append(frames)
        except Exception:
            return video
    frames = max(counts)
    latent = 2+5*((frames-5)//17) if desc.key == "minimax" else 1+(frames-1)//4
    return {**video, "pixel_frames":frames, "latent_frames":latent,
            "duration_source":"container duration estimate"}


def ft_run_for(desc, values, dit, margin_gb):
    from fizgig.families import launch
    from fizgig.web import ft_plan
    return dict(dit_path=dit, network_type="finetune", finetune=True,
                family_options=ft_plan._options(desc, values),
                ft_optimizer=launch.ft_optimizer(values),
                ft_max_parts=launch.ft_max_parts(values),
                ft_held_grads=not bool(values.get("FAMILY_FT_FUSED", True)) or bool(launch.dop_on(desc, values)),
                ft_fused=bool(values.get("FAMILY_FT_FUSED", True)),
                gradient_checkpointing=True if values.get("keep_checkpointing") else "auto",
                gradient_accumulation_steps=1 if values.get("FAMILY_FT_FUSED", True) else max(1, int(str(values.get("GRADIENT_ACCUMULATION") or 1))) if str(values.get("GRADIENT_ACCUMULATION") or 1).isdigit() else 1,
                compile_blocks="off",
                margin_gb=margin_gb, video_reference=video_reference(desc, values))


def run_for(desc, values, files, *, margin_gb=None):
    """What an own_plan family's planner weighs (train.py's `run` for plan_run): the DiT file and the adapter's size
    settings as Start would send them; None for a family the shared figures plan, or when the DiT file isn't here."""
    from fizgig.families import launch
    dit = desc.model_path("dit", (files or {}).get)
    if not dit or not os.path.isfile(dit):
        return None
    if getattr(desc, "finetune", False) and launch.ft_on(desc, values):
        return ft_run_for(desc, values, dit, margin_gb)
    ema = str(values.get("FAMILY_EMA", "") or desc.ema_default).split(" ")[0] if desc.ema_default else "Off"
    try:
        ema = 0.0 if ema in ("", "Off") else 0.98 if ema.lower().startswith("short") else float(ema)
    except ValueError:
        ema = 0.0
    if str(values.get("OPTIMIZER_TYPE") or "").strip().lower() == "prodigyplus":
        ema = 0.0
    lokr = ("lokr" in desc.network_types and str(values.get("NETWORK_TYPE", "")).startswith("LoKR")
            and not launch.slider_on(desc, values))
    adapter = desc.training_adapter and values.get("FAMILY_TRAINING_ADAPTER", True)
    try:
        rank = int(values.get("NETWORK_DIM", 16) if values.get("NETWORK_DIM") not in (None, "") else 16)
        factor = int(values.get("LOKR_FACTOR", 8) if values.get("LOKR_FACTOR") not in (None, "") else 8)
        if rank <= 0 or factor <= 0 or any(
                isinstance(values.get(k), (float, bool)) and (isinstance(values[k], bool) or values[k] != n)
                for k, n in (("NETWORK_DIM", rank), ("LOKR_FACTOR", factor))):
            return None
    except (ValueError, TypeError, OverflowError):
        return None  # a partially typed number is not a valid run
    # Mirror the launcher's training block selection.
    blocks = []
    if desc.identity_blocks and values.get("FAMILY_FAST_ID") and not (launch.slider_on(desc, values) or launch.edit_on(desc, values)):
        blocks = list(desc.identity_blocks)
    elif desc.train_areas and not launch.slider_on(desc, values):
        blocks = launch.area_blocks(desc, values)
    if launch.slider_on(desc, values) and desc.slider_ultra_blocks and values.get("FAMILY_SLIDER_ULTRA"):
        blocks = list(desc.slider_ultra_blocks)
    from fizgig.families import form
    tokens, _ = launch.option_tokens(desc, {**values, "models": files or {},
        "FAMILY_OPTIONS": {**(values.get("FAMILY_OPTIONS") or {}), **form._option_values(desc, values)}})
    options = dict(tok.split("=", 1) for j,tok in enumerate(tokens)
                   if j and tokens[j-1]=="--family_option" and "=" in tok)
    # The web estimate uses the same candidate eligibility as the trainer.
    # Preferences are supplied by the server; absent preferences fail closed.
    from fizgig.krea2.refined_int4_archive import auto_recipe
    refined_auto = desc.key == "krea2" and auto_recipe(
        global_replay=options.get("training_method") == "global_replay",
        selective=str(options.get("selective_block_check", "")).lower() in ("1", "true", "on", "yes"),
        optimizer=values.get("OPTIMIZER_TYPE"), rank=rank, alpha=values.get("NETWORK_ALPHA"),
        auto_batch=launch.batch_auto(desc, values), auto_reclaim=launch.reclaim_on(values.get("vram_reclaim")),
        ordinary=(not lokr and form._kind(desc, values) == "standard" and not adapter
                  and not values.get("CONTEXT_LORA_PATH") and not values.get("KREA2_AUTO_RECAPTION")
                  and not values.get("INT8_ROTATED_BACKWARD")
                  and str(values.get("STAGE_MP") or "Off") == "Off"
                  and not values.get("FAMILY_DOP")))
    try:
        preview_mp = float(values.get("SAMPLE_WIDTH") or desc.preview_width) * float(values.get("SAMPLE_HEIGHT") or desc.preview_height) / 1e6
    except (TypeError, ValueError):
        preview_mp = 1.
    try:
        accumulation = max(1, int(float(values.get("GRADIENT_ACCUMULATION") or 1)))
    except (ValueError, TypeError, OverflowError):
        accumulation = 1
    from fizgig.execution_preferences import PIN_KEY, normalize_execution_precision
    requested_execution = normalize_execution_precision(values.get(PIN_KEY, values.get("execution_precision")))
    return {"dit_path": dit, "network_type": "lokr" if lokr else "lora",
            "execution_precision": "fp16" if requested_execution == "fp16" else "bf16",
            "network_alpha": values.get("NETWORK_ALPHA"),
            "portable_reference_ordinary": (desc.key in ("anima", "sdxl") and not lokr
                and form._kind(desc, values) == "standard" and not launch.dop_on(desc, values)
                and not launch.multi_person_on(desc, values) and not values.get("MASKED_TRAINING")
                and str(values.get("STAGE_MP") or "Off").lower() == "off"),
            "gradient_accumulation_steps": accumulation,
            "gradient_checkpointing": True if values.get("keep_checkpointing") else "auto",
            "compile_blocks": str(values.get("COMPILE_BLOCKS") or "auto").lower() if desc.compiles else "auto",
            "preview_mp": preview_mp,
            "video_reference": video_reference(desc, values),
            "refined_auto": refined_auto, "refined_archive": (files or {}).get("krea2_refined_int4", ""),
            "selective_global_replay": str(options.get("selective_block_check", "")).lower() in ("1", "true", "on", "yes"),
            "auto_batch": launch.batch_auto(desc, values),
            "auto_reclaim": launch.reclaim_on(values.get("vram_reclaim")),
            "train_blocks": blocks, "family_options": options,
            "global_replay": desc.key=="krea2" and options.get("training_method")=="global_replay",
            "network_dim": rank, "lokr_factor": factor,
            "optimizer_type": str(values.get("OPTIMIZER_TYPE") or "adamw").strip(),
            "optimizer_args": str(values.get("OPTIMIZER_ARGS") or "").strip(),
            "margin_gb": margin_gb,
            "previews": bool(values.get("SAMPLE_ENABLED") and str(values.get("SAMPLE_PROMPT") or "").strip()),
            "training_adapter": (files or {}).get(desc.training_adapter, "") if adapter else "",
            "context_lora_path": str(values.get("CONTEXT_LORA_PATH") or "").strip(), "ema_decay": ema,
            "ema_on_cpu": bool(ema and not launch.slider_on(desc, values)
                and str(values.get("FAMILY_EMA_CPU") or "").lower() in ("1", "true", "on", "yes"))}


def note(desc, one, many, batch):
    """The row's note from the two plans ((precision, swap, free GB) at batch 1 and at the batch)."""
    labels = {"bf16": "bf16", "int8": "int8", "nf4": "4-bit NF4", "hqq": "4-bit HQQ", "fp8": "fp8"}
    (p1, s1, free), (pn, sn, _) = one[:3], many[:3]
    if len(many) > 3 and many[3] is False:
        return "This batch is not a verified fit; inspect the VRAM estimate or choose a smaller batch."
    where = f"On this card ({free:.0f} GB free)"
    if (p1, s1) == (pn, sn):
        return f"{where} batch {batch} fits as batch 1 does: {labels.get(p1, p1)}" + \
            (f", {s1} blocks swapped." if s1 else ", no block swap.")
    parts = []
    if pn != p1:
        parts.append(f"the base drops to {labels.get(pn, pn)} (batch 1: {labels.get(p1, p1)})")
    if sn != s1:
        parts.append(f"{sn} blocks are swapped (batch 1: {s1 or 'none'})")
    text = f"{where} batch {batch} needs more memory: " + " and ".join(parts) + "."
    if sn > s1:
        # a step's swap serves every picture in it: blocks swapped per picture is what sets the pace (A40, 5 Nov
        # 2026: Qwen batch 3 at 16 blocks 3.5 s a picture against batch 1 at 8 blocks 5.0 s, at none 1.2 s)
        per = sn / batch
        if per < s1 * 0.85:
            text += " Each swap serves every picture in the batch, so it should still be quicker per picture."
        elif per <= s1 * 1.15:
            text += " About as quick per picture as batch 1: the batch's extra swapping cancels its gain."
        else:
            text += " Batch 1 is likely faster here: the extra swapping costs more than batching saves."
    return text


def _run(key, family, req, env, run=None, preview=False):
    global _preview_running
    precision, swap, mp, batch = req
    try:
        r = subprocess.run([sys.executable, "-m", "fizgig.web.batch_plan"] + (["preview"] if preview else []) + [family, precision, str(swap), str(mp),
                            str(batch)] + ([json.dumps(run)] if run else []), capture_output=True, text=True, timeout=120, cwd=BASE_DIR, env=env,
                           **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}))
        got = json.loads((r.stdout.strip().splitlines() or ["null"])[-1])
        if preview and r.returncode:
            got = {"unavailable": True, "reason": "Memory planner exited with an error. Check the Fizgig server console for details."}
            print("[memory planner] " + (r.stderr or r.stdout or "No subprocess output")[-4000:], file=sys.stderr, flush=True)
        elif preview and isinstance(got, dict) and r.stderr and (got.get("unavailable") or got.get("optimizer_reason")):
            print("[memory planner] " + r.stderr[-4000:], file=sys.stderr, flush=True)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        got = {"unavailable": True, "reason": "Memory planner timed out or could not run. Check the Fizgig server console."} if preview else None
        if preview:
            print(f"[memory planner] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    with _preview_changed:
        _cache[key] = (time.time(), got)
        _prune_cache()
        if preview:
            _preview_running = False
            _preview_changed.notify_all()


def execution_preview_problem(values, desc=None):
    """Do not advertise BF16-calibrated VRAM numbers as FP16 measurements."""
    from fizgig.execution_preferences import PIN_KEY, normalize_execution_precision
    value = normalize_execution_precision(values.get(PIN_KEY, values.get("execution_precision")))
    if value == "fp16" and getattr(desc, "key", None) != "krea2":
        return "FP16 memory figures are not yet calibrated for this model."
    return ""


def line(desc, values, env, busy=False, files=None, margin_gb=None, cache_epoch=None):
    """(note or "", pending) for the Batch size row. busy: a run is training on this card now, so its free memory
    says nothing about an empty card's - no note. files: models(desc, ...), for an own_plan family."""
    problem = execution_preview_problem(values, desc)
    if problem:
        return problem, False
    req = None if busy else request(desc, values)
    run = run_for(desc, values, files, margin_gb=margin_gb) if req else None
    if req is None or run is None:
        return "", False
    key = _cache_key("batch", desc, req, run, env, cache_epoch)
    if key is None:
        return "", False
    with _lock:
        _prune_cache()
        at, got = _cache.get(key, (0, "new"))
        if got == "new" or (got != "running" and time.time() - at > KEEP_S):
            _cache[key] = (time.time(), "running")
            threading.Thread(target=_run, args=(key, desc.key, req, env, run), daemon=True).start()
            if got == "new":
                got = "running"
    if got == "running":
        return "Working out what this batch needs on this card…", True
    if not got:
        return "", False
    message = note(desc, tuple(got[0]), tuple(got[1]), req[3])
    if run.get("execution_precision") == "fp16":
        message = "FP16 reference estimate (not calibrated). " + message.replace(" fits as ", " is estimated to fit as ")
    return message, False


def preview_display(desc, req, got, *, auto_batch=False):
    """Expose requested Auto modes alongside the planner's actual resolved candidate."""
    precision, swap, mp, batch = req
    mode = dict(precision_auto=precision == "auto", swap_auto=swap == -1,
                batch_auto=bool(auto_batch), pictures=int(batch))
    from fizgig.families import launch
    # Trainer guarantees batch one on smaller cards or if the measured optimum is one.
    # Otherwise this candidate is conditional on batch one, not a final Auto batch fit.
    card = got.get("card_gb")
    batch_unresolved = (auto_batch and desc.auto_batch(mp) > 1
                        and (card is None or card <= 0 or card >= launch.BATCH_AUTO_MIN_CARD_GB))
    display = {**{k: v for k, v in got.items() if k not in ("target_inventory", "history_keys", "corrections")}, **mode}
    if batch_unresolved:
        # Keep the useful batch-one reference visible without claiming Auto is resolved.
        display.update(conditional_batch_preview=True, fits=None, auto_no_fit=False,
                       manual_vram_advisory=False)
    return display


def optimizer_preview(desc, driver, run):
    """Header-only tensor estimates independent of GPU budget or archive availability."""
    from fizgig.families import vram_plan
    inventory = vram_plan.target_inventory(driver, run.get("dit_path"),
        blocks=run.get("train_blocks"), global_replay=run.get("global_replay"))
    exact = inventory is not None
    if inventory is None:
        own_inventory = getattr(driver, "optimizer_target_inventory", None)
        if callable(own_inventory):
            inventory = own_inventory(run.get("dit_path")) or None
            blocks = set(run.get("train_blocks") or ())
            if inventory is not None and blocks:
                inventory = [(name, shape) for name, shape in inventory if driver.block_of(name) in blocks]
    # The family-specific legacy header census can be broader than the actual
    # loader target map; only a fully matched static census is called exact.
    shapes = [shape for _, shape in inventory] if inventory is not None else vram_plan.linear_shapes(run.get("dit_path"))
    return dict(optimizer_components=vram_plan.optimizer_components(
        desc, shapes, run.get("network_dim", 16), run.get("optimizer_type"),
        optimizer_args=run.get("optimizer_args", ""), exact=exact))


def finetune_preview(desc, driver, run, mp, batch, free, card_gb):
    """Read the same rotation formulas as the trainer, without loading weights.

    All FT planner internals use decimal GB; the graph expects GiB.
    These are reference budgets, never claims of a successful launch.
    """
    import dataclasses
    from fizgig.families import ft, quant, vram_plan
    from fizgig.training.optimizers import FT_OPTIMIZERS
    video = run.get("video_reference")
    if video and video.get("invalid"):
        return {"unavailable": True, "reason": "Enter a valid clip target megapixel setting."}
    if free is None or not math.isfinite(free) or free < 0:
        return {"unavailable": True, "reason": "GPU free memory is unavailable."}
    source_check = getattr(driver, "ft_source_unfit", None)
    if callable(source_check):
        issue = source_check(run["dit_path"])
        if issue:
            return {"unavailable": True, "reason": str(issue)}
    scale = 1e9 / 2**30
    free_decimal = free / scale
    extra = quant.batch_extra(desc, mp, batch)
    requested_opt = run.get("ft_optimizer", "adafactor")
    opt = requested_opt
    state_factor = FT_OPTIMIZERS.get(opt, 0.)
    detail = {}
    act = frag = 0.
    if desc.key == "minimax":
        from fizgig.minimax.common import parse_block_spec
        from fizgig.minimax.rotation_ft import ft_clip_activation_gb, plan_h3_ft_windows
        if video:
            act, frag = ft_clip_activation_gb(video["latent_frames"], video["spatial_mp"])
        block_spec = str(run.get("family_options", {}).get("ft_blocks") or "").strip()
        subset = sorted(parse_block_spec(block_spec, desc.n_blocks)) if block_spec and block_spec.lower() != "all" else None
        if subset == []:
            return {"unavailable": True, "reason": "Fine-tune block selection is empty."}
        # H3's independent backend uses its own calibrated stills budget.
        # Do not claim that an unmeasured optimizer or held gradients fit it.
        windows, stream, _ = plan_h3_ft_windows(
            free_decimal - 2.6 - extra - act - frag, subset=subset,
            n_blocks=desc.n_blocks, max_parts=run.get("ft_max_parts", 0),
            allow_stream=os.environ.get("FIZGIG_NO_FT_STREAM") != "1", details=detail,
            held_grads=bool(run.get("ft_held_grads")), state_factor=state_factor)
        overhead, margin = 2.6, 1.5
        window_factor = (2.0 if run.get("ft_held_grads") else 1.0) + state_factor
    else:
        spec = driver.ft_spec(None)
        if spec is None:
            return {"unavailable": True, "reason": "No header-based rotation specification for this fine-tune."}
        base_factor = max(spec.window_factor, 2.0) if run.get("ft_held_grads") else spec.window_factor
        spec = dataclasses.replace(spec, window_factor=base_factor+state_factor,
                                   streams=spec.streams and os.environ.get("FIZGIG_NO_FT_STREAM") != "1")
        if video and desc.key == "vimoo":
            mp = max(mp, video["latent_frames"]*video["spatial_mp"])
        old_margin = ft.MARGIN_GB
        ft.MARGIN_GB = vram_plan.margin(run.get("margin_gb"))
        try:
            plan = ft.plan_from_file(run["dit_path"], spec, free_decimal-extra,
                                     mp=mp, max_parts=run.get("ft_max_parts", 0), details=detail)
        finally:
            ft.MARGIN_GB = old_margin
        if plan is None:
            return {"unavailable": True, "reason": "Could not match the fine-tune model header to its rotation specification."}
        windows, stream, _ = plan
        overhead, margin, window_factor = detail["idle_overhead_gb"], detail["margin_gb"], detail["window_factor"]
    peak = max(0., (detail["window_peak_gb"] + overhead + extra + act - margin)*scale)
    safety = (margin+frag)*scale
    window = detail["window_cost_gb"] / window_factor * scale
    reason = ("Reference budget for the selected rotation layout; actual windows, allocator peaks and previews resolve at Start."
              if windows else "Minimum one-block reference budget; no rotation layout fits this reference on the selected card.")
    if desc.key == "minimax":
        reason += " H3 uses historical still-image calibration plus modeled optimizer and held-gradient costs; GPU peaks are unverified."
    if video:
        reason += f" Clip {video.get('duration_source', 'scenario')}: {video['pixel_frames']} pixel frames ({video['latent_frames']} latent) at {video['spatial_mp']:g} MP; actual cached shapes may differ."
        if batch > 1:
            reason += " Clip batch memory is not calibrated."
    rows = [["Other estimated training memory", max(0., peak-window-act*scale)],
            ["Active window BF16 weights", window]]
    if act:
        rows.append(["Clip activation estimate", act*scale])
    # Guard against unusual synthetic model geometries where a partition
    # would exceed the modeled combined peak.
    if abs(sum(v for _,v in rows)-peak) > 1e-6:
        rows = [["Estimated rotation peak (combined)", peak]]
    rows.append(["Safety margin", safety])
    return dict(finetune=True, pictures=batch, reference_only=True,
                reference_reason=reason, provisional=True, fits=None, census=True,
                exact_targets=False, card_gb=card_gb, free_gb=free,
                total_gb=peak+safety, peak_gb=peak, margin_gb=safety, breakdown=rows,
                ft_window_count=len(windows or ()), ft_streamed=bool(stream),
                ft_windows=windows or [], ft_requested_optimizer=requested_opt,
                ft_window_weights_gib=window, ft_optimizer=opt,
                ft_state_gib=window*state_factor if state_factor else None,
                ft_clip_activation_gib=act*scale if video else None,
                video_reference=video, batch_memory_calibrated=not video or batch == 1)


def preview_plan_result(desc, driver, run, req, shared, *, free, card_gb):
    """Keep independent optimizer and total estimates available if either fails.

    Preview failures remain explicit and logged; this does not catch training
    or launch-planner failures or authorize an otherwise unsupported launch.
    """
    import traceback
    from fizgig.families.quant import BasePrecisionCompatibilityError

    precision, swap, mp, batch = req
    try:
        if run is None:
            return {"unavailable": True, "reason": "The model file is unavailable."}
        if run.get("finetune"):
            return finetune_preview(desc, driver, run, float(mp), int(batch), free, card_gb)
        if desc.own_plan:
            video = run.get("video_reference")
            if video and video.get("invalid"):
                result = {"unavailable": True, "reason": "Enter a valid clip target megapixel setting."}
            elif video and desc.key == "minimax":
                effective_mp = max(float(mp), video["latent_frames"]*video["spatial_mp"])
                result = driver._plan(precision, int(swap), run, effective_mp, float(mp),
                                      int(batch), quiet=True, preview=True)
                result.update(reference_only=True, fits=None, provisional=True,
                              video_reference=video,
                              batch_memory_calibrated=int(batch)==1,
                              reference_reason=(result.get("reference_reason") or "") + f" H3 clip {video.get('duration_source', 'scenario')}: {video['pixel_frames']} pixel frames ({video['latent_frames']} latent) at {video['spatial_mp']:g} MP; actual cached shapes, clip previews and peak memory are unverified.")
            else:
                result = driver.memory_preview(precision, int(swap), megapixels=float(mp),
                                               pictures=int(batch), run=run)
        elif not desc.train_memory:
            result = {"unavailable": True,
                      "reason": "No calibrated total training-memory table for this family; optimizer memory is estimated separately.",
                      "card_gb": card_gb, "free_gb": free}
        else:
            video = run.get("video_reference")
            if video and video.get("invalid"):
                result = {"unavailable": True, "reason": "Enter a valid clip target megapixel setting."}
            else:
                result = shared(int(batch))
                if video and desc.key == "vimoo":
                    result.update(reference_only=True, fits=None, auto_no_fit=False,
                                  manual_vram_advisory=False, provisional=True,
                                  video_reference=video, batch_memory_calibrated=int(batch)==1,
                                  reference_reason=f"Vimoo clip {video.get('duration_source', 'scenario')}: {video['pixel_frames']} pixel frames ({video['latent_frames']} latent) at {video['spatial_mp']:g} MP. Token-load extrapolation; actual cached shapes, preview peaks and fit are unverified.")
            if run.get("reference_only"):
                result.update(reference_only=True, fits=None, auto_no_fit=False, manual_vram_advisory=False,
                              reference_reason=(str(result.get("reference_reason") or "") + " Reference LoRA memory only; LoKR-specific runtime and optimizer memory are not calibrated.").strip())
            if result.get("total_gb") is None:
                result.update(unavailable=True, reason="No calibrated memory figure for the resolved precision and configuration.")
        if not isinstance(result, dict):
            raise TypeError("Memory planner did not return a dictionary")
    except BasePrecisionCompatibilityError as exc:
        result = {"unavailable": True, "reason": exc.public_reason, "card_gb": card_gb, "free_gb": free}
    except Exception:
        traceback.print_exc()
        result = {"unavailable": True, "reason": "Total memory estimate failed. Check the Fizgig server console.",
                  "card_gb": card_gb, "free_gb": free}
    # H3 video uses its own legacy planner; attach the same advisory transfer
    # census as the shared planner without changing its calibrated total.
    if (getattr(desc, "key", None) in ("minimax", "minimax_image")
            and not result.get("unavailable") and not result.get("swap_memory")):
        try:
            from fizgig.families.swap_memory import header_swap_estimate, read_swap_header
            n, p = result.get("swap"), result.get("precision")
            path = run.get("dit_path")
            if path and isinstance(n, int) and n > 0:
                storage = header_swap_estimate(desc, driver, read_swap_header(path), p, n, previews=True)
                if storage is not None:
                    result["swap_memory"] = storage
                    result["host_components"] = dict(result.get("host_components") or {})
                    result["host_components"].update(
                        swap_host_payload_gib=storage["host_max_gib"], swap_staging_gib=storage["staging_gib"])
        except Exception:
            pass  # missing or unsupported headers must remain unknown
    if run.get("network_type") == "lora" and not result.get("optimizer_components"):
        try:
            result.update(optimizer_preview(desc, driver, run))
        except Exception:
            traceback.print_exc()
            # Do not discard a valid total just because its independent
            # optimizer inventory could not be estimated.
            result["optimizer_reason"] = "Optimizer estimate failed. Check the Fizgig server console."
    return result


def refined_preview_issue(desc, values, req, run):
    """Explain unsupported packed settings before drawing a misleading budget."""
    from fizgig.families import launch
    from fizgig.krea2.refined_int4_archive import available_archive
    precision, swap, _, batch = req
    if (desc.key == "krea2" and run.get("global_replay") and batch > 1
            and precision not in ("auto", "int8", "refined_int4")):
        return dict(precision=precision, swap=swap, swap_auto=swap == -1, unavailable=True,
                    reason="Batched Krea 2 replay requires Native INT8 or Refined INT4.")
    if precision != "refined_int4":
        return None
    def issue(reason, action=None):
        return dict(precision=precision, swap=swap, swap_auto=swap == -1,
                    unavailable=True, reason="Refined INT4: " + reason,
                    archive_download_required=not available_archive(run.get("refined_archive")),
                    **({"action": action} if action else {}))
    if launch.batch_auto(desc, values):
        return issue("requires an explicitly selected fixed batch size.",
                     {"label":"Use batch 1", "values":{"BATCH_SIZE":"1"}})
    if not -1 <= swap <= 26:
        return issue("block swap must be Auto or 0–26.")
    # The RAW tensor header and locked archive format determine the estimate.
    # Archive availability is a separate launch prerequisite, not a memory input.
    return None


def preview(desc, values, env, busy=False, files=None, margin_gb=None, cache_epoch=None):
    """Cached shared-planner estimate, also for batch one and manual swap."""
    global _preview_running
    problem = execution_preview_problem(values, desc)
    if problem:
        return {"unavailable": True, "reason": problem, "execution_precision": "fp16"}, False
    if busy:
        return {"unavailable": True, "busy": True,
                "reason": "Memory estimate paused during training. It will refresh when the run ends."}, False
    from fizgig.families import launch
    if desc.key == "krea2" and not (getattr(desc, "finetune", False) and launch.ft_on(desc, values)):
        problem = launch.krea2_swap_problem(values.get("BLOCKS_SWAP"))
        if problem:
            return {"unavailable": True, "reason": problem}, False
    if desc.key == "krea2":
        from fizgig.families import form
        options = {**(values.get("FAMILY_OPTIONS") or {}), **form._option_values(desc, values)}
        problem = launch.background_thinning_problem(desc, {**values, "FAMILY_OPTIONS": options})
        if problem:
            return {"unavailable": True, "reason": problem}, False
    req = request(desc, values, preview=True)
    if req is None:
        return {"unavailable": True, "reason": "Memory estimate requires a valid target megapixel setting and a supported training mode."}, False
    from fizgig.training.optimizer_metadata import OptimizerConfigError

    auto_batch = launch.batch_auto(desc, values)
    try:
        run = run_for(desc, values, files, margin_gb=margin_gb)
    except OptimizerConfigError as exc:
        return {"unavailable": True, "reason": str(exc)}, False
    if run is None:
        dit = desc.model_path("dit", (files or {}).get)
        reason = ("Set the training model file in Preferences; the planner needs its tensor header."
                  if not dit or not os.path.isfile(dit) else
                  "Enter a valid positive network rank and adapter factor.")
        return {"unavailable": True, "reason": reason}, False
    issue = None if run.get("finetune") else refined_preview_issue(desc, values, req, run)
    if desc.key == "krea2":
        from fizgig.krea2.refined_int4_archive import PIN_KEY
        pin = values.get(PIN_KEY)
        on_demand = (pin.get("allow_download") is True if isinstance(pin, dict) else
                     not bool(values.get("RESUME_TRAINING") or values.get("__continue")))
        run = {**run, "estimate_without_archive": req[0] == "refined_int4" or on_demand,
               "retire_krea_nf4": on_demand}
    conditional = None
    if issue and not conditional:
        # A base-compatibility problem must not hide the independent LoRA
        # optimizer estimate. Compute only its tensor inventory in this case.
        run = {**run, "optimizer_preview_only": True}
    if run["network_type"] != "lora" and not run.get("finetune") and not desc.own_plan:
        # Shared peak tables are LoRA references, not measured LoKR peaks.
        run = {**run, "reference_only": True}
    # A changed GPU selection or replaced model invalidates cached results.
    key = _cache_key("preview", desc, req, run, env, cache_epoch)
    if key is None:
        return {"unavailable": True, "reason": "The planner cannot access the training model file. Check Preferences."}, False
    token = hashlib.sha256(repr(key).encode()).hexdigest()
    with _lock:
        _prune_cache()
        _preview_requests.pop(token, None)
        _preview_requests[token] = (key, desc, req, env, run, auto_batch, issue, conditional)
        while len(_preview_requests) > _PREVIEW_REQUEST_LIMIT:
            _preview_requests.pop(next(iter(_preview_requests)))
    return _preview_result(token)


def poll_preview(token):
    """Wait briefly for just the requested memory estimate, not the entire form."""
    result, pending = _preview_result(token, wait=True)
    return result


def _preview_result(token, *, wait=False):
    global _preview_running
    deadline = time.monotonic() + (1.0 if wait else 0.0)
    with _preview_changed:
        while True:
            context = _preview_requests.get(token)
            if context is None:
                return {"expired": True}, False
            key, desc, req, env, run, auto_batch, issue, conditional = context
            at, got = _cache.get(key, (0, "new"))
            if got == "new" or (got != "running" and time.time() - at > KEEP_S):
                if not _preview_running:
                    _preview_running = True
                    _cache[key] = (time.time(), "running")
                    threading.Thread(target=_run, args=(key, desc.key, req, env, run, True), daemon=True).start()
                # Never return an expired estimate just because a different job owns the worker.
                got = "running"
            if got != "running":
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return {"pending": True, "preview_token": token}, True
            _preview_changed.wait(remaining)
    if not isinstance(got, dict):
        return {"unavailable": True, "reason": "Memory planner did not return a result. Check the selected GPU and model."}, False
    if issue and not conditional:
        return {**issue, "optimizer_components": got.get("optimizer_components")}, False
    if got.get("unavailable"):
        return got, False
    if not got.get("census"):
        if isinstance(got.get("total_gb"), (int, float)) and math.isfinite(got["total_gb"]) and got["total_gb"] >= 0:
            # The family baseline is useful even if the target inventory is unavailable.
            # Do not assert launch fitness or present a reference as a measured total.
            return {**preview_display(desc, req, got, auto_batch=auto_batch), "reference_only": True,
                    "fits": None, "auto_no_fit": False, "manual_vram_advisory": False,
                    "reference_reason": got.get("reference_reason") or "Reference memory estimate; adapter target inventory is unverified."}, False
        return {**preview_display(desc, req, got, auto_batch=False), "unavailable": True,
                "reason": got.get("reason") or "Could not read the model's adapter target inventory."}, False
    display = preview_display(desc, req, got, auto_batch=auto_batch)
    if conditional:
        display.update(conditional_preview=True, compatibility_reason=conditional["reason"],
                       action=conditional["action"])
    return display, False


def fit(desc, values, env, files=None):
    """The largest Batch size this card trains the run at with no more block swap than batch 1 and the same
    precision (a run moved to a pod that batches: worked out there, on its own card), 1 when none does or Auto
    plans nothing here. files: models(desc, ...), for an own_plan family. Blocks up to two minutes (the
    subprocess)."""
    from fizgig.families import launch
    if launch.batch_size(desc, {**values, "BATCH_SIZE": launch.BATCH_SIZES[-1]}) <= 1:
        return 1
    if desc.key == "krea2":
        from fizgig.families import form
        choices = {**(values.get("FAMILY_OPTIONS") or {}), **form._option_values(desc, values)}
        if launch.background_thinning_problem(desc, {**values, "BATCH_SIZE": "2", "FAMILY_OPTIONS": choices}):
            return 1
    if launch.ft_on(desc, values):
        return _ft_fit(desc, values, env, files)
    if not (desc.train_memory or desc.own_plan):     # no figures to fit a batch by
        return 1
    req = request(desc, {**values, "BATCH_SIZE": "2", "BLOCKS_SWAP": "Auto"})
    if req is None:
        return 1
    precision, swap, mp, _ = req
    run = run_for(desc, values, files)
    if run is None:
        return 1
    try:
        r = subprocess.run([sys.executable, "-m", "fizgig.web.batch_plan", "fit", desc.key, precision, str(swap),
                            str(mp)] + ([json.dumps(run)] if run else []), capture_output=True, text=True,
                           timeout=120, cwd=BASE_DIR, env=env,
                           **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}))
        return max(1, int(json.loads((r.stdout.strip().splitlines() or ["1"])[-1]) or 1))
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        return 1


def _ft_fit(desc, values, env, files):
    """A fine-tune moved to a pod: the largest Batch size whose window plan on this card is batch 1's (the same
    windows, nothing newly streamed), each picture past the first planned off the free memory as the trainer does."""
    from fizgig.families import launch
    from fizgig.web import ft_plan
    dit = desc.model_path("dit", (files or {}).get)
    if not dit or not os.path.isfile(dit):
        return 1
    try:
        mp = float(str(values.get("DATASET_MEGAPIXELS") or "").split()[0])
    except (ValueError, IndexError):
        mp = 0.25
    run = ft_run_for(desc, values, dit, values.get("margin_gb"))
    try:
        r = subprocess.run([sys.executable, "-m", "fizgig.web.batch_plan", "ftfit", desc.key, str(mp),
                            json.dumps(run)], capture_output=True, text=True,
                           timeout=180, cwd=BASE_DIR, env=env,
                           **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}))
        return max(1, int(json.loads((r.stdout.strip().splitlines() or ["1"])[-1]) or 1))
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        return 1


if __name__ == "__main__" and sys.argv[1] == "ftfit":
    from fizgig.families import launch, quant
    from fizgig.families.registry import get
    fam, mp, raw = sys.argv[2:5]
    run = json.loads(raw)
    desc = get(fam)
    driver, free = desc.load_driver(), quant.free_vram_gb()
    driver.set_options(run.get("family_options") or {})
    run["video_reference"] = resolve_video_reference(desc, run.get("video_reference"))

    def ft_plan_at(n):
        result = finetune_preview(desc, driver, run, float(mp), n, free, quant.card_gb())
        return (result.get("ft_windows"), result.get("ft_streamed")) if result.get("ft_window_count") else None
    one, best = ft_plan_at(1), 1
    for n in (int(b) for b in launch.BATCH_SIZES[1:]):
        if one is not None and ft_plan_at(n) == one:
            best = n
    print(json.dumps(best))
    raise SystemExit


if __name__ == "__main__":        # the subprocess: [family, precision, blocks_to_swap, megapixels, batch, run?]
    import torch                  # or ["fit", family, precision, blocks_to_swap, megapixels, run?]: the largest batch
    from fizgig.families import launch, quant
    from fizgig.families.registry import get
    fitting = sys.argv[1] == "fit"
    previewing = sys.argv[1] == "preview"
    argv = sys.argv[2:] if previewing or fitting else sys.argv[1:]
    fam, precision, swap, mp, batch = (argv[:4] + ["1"]) if fitting else argv[:5]
    run_at = 4 if fitting else 5
    run = json.loads(argv[run_at]) if len(argv) > run_at else None      # an own_plan family's run_for()
    desc = get(fam)
    driver = desc.load_driver()
    if run is not None:
        driver.set_options(run.get("family_options") or {})
        if run.get("video_reference"):
            run["video_reference"] = resolve_video_reference(desc, run["video_reference"])
    if previewing and run and run.get("optimizer_preview_only"):
        print(json.dumps(optimizer_preview(desc, driver, run)))
        raise SystemExit
    if not torch.cuda.is_available():
        if previewing:
            result = {"unavailable": True, "reason": "No CUDA GPU is visible to the memory planner. Check the GPU selection and PyTorch installation."}
            if run and run.get("network_type") == "lora":
                result.update(optimizer_preview(desc, driver, run))
            print(json.dumps(result))
        else:
            print("null")
        raise SystemExit
    free = quant.free_vram_gb()

    from fizgig.families import vram_plan
    def shared(n):
        area = float(mp)
        video = (run or {}).get("video_reference")
        if desc.key == "vimoo" and video and not video.get("invalid"):
            area = max(area, video["latent_frames"]*video["spatial_mp"])
        return vram_plan.shared_plan(desc, driver, precision, int(swap), run=run,
                                     megapixels=area, pictures=n, free_gb=free,
                                     margin_gb=run.get("margin_gb"), gpu=torch.cuda.get_device_name(0),
                                     previews=run.get("previews", False))

    def plan(n):
        if run is not None and desc.own_plan:
            video = run.get("video_reference")
            if desc.key == "minimax" and video and not video.get("invalid"):
                area = max(float(mp), video["latent_frames"] * video["spatial_mp"])
                return tuple(driver._plan(precision, int(swap), run, area, float(mp), n, quiet=True)[:2])
            return tuple(driver.plan_pictures(precision, int(swap), megapixels=float(mp), pictures=n, run=run))
        if run is not None:
            result = shared(n)
            return result["precision"], result["swap"]
        return tuple(quant.plan(desc, driver, precision, int(swap), free_gb=free, megapixels=float(mp),
                                pictures=n)[:2])

    if previewing:
        result = preview_plan_result(desc, driver, run, (precision, swap, mp, batch),
                                     shared, free=free, card_gb=quant.card_gb())
        if run and not result.get("unavailable"):
            try:
                from fizgig.families import memory_calibration as mc
                if run.get("execution_precision") != "fp16" and (run.get("finetune") or run.get("video_reference") or mc.still_lora(desc.key, run)):
                    mc.annotate(result, mc.profile(desc.key, run, result, float(mp), int(batch), mc.hardware()))
            except Exception:
                pass  # local observations never block the planner
        print(json.dumps(result))
        raise SystemExit

    if fitting:
        p1, s1 = plan(1)
        best = 1
        for n in (int(b) for b in launch.BATCH_SIZES[1:]):
            pn, sn = plan(n)
            video = (run or {}).get("video_reference")
            if desc.key == "minimax" and video and not video.get("invalid"):
                area = max(float(mp), video["latent_frames"] * video["spatial_mp"])
                ref = driver._plan(pn, sn, run, area, float(mp), n, quiet=True, preview=True)
                fits = ref["total_gb"] <= free
            else:
                fits = shared(n)["fits"] if run is not None and not desc.own_plan else quant.fits(desc, pn, sn, free, float(mp), n)
            if pn == p1 and sn <= s1 and fits:
                best = n
        print(json.dumps(best))
        raise SystemExit
    if run is not None and not desc.own_plan:
        plans = [shared(n) for n in (1, int(batch))]
        print(json.dumps([[p["precision"], p["swap"], free, p["fits"]] for p in plans]))
    else:
        plans = [plan(n) for n in (1, int(batch))]
        print(json.dumps([[*plans[0], free], [*plans[1], free]]))
