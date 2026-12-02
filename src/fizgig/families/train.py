"""Standard-layer LoRA trainer for any described family (fizgig.families), driven through the family's driver.

    python src/fizgig/families/train.py --family qwen_image21 --dit ... --dataset_config ... --output_dir ...

The loop is family-agnostic: Fizgig dataset + bucketing (batch 1), frozen adapters (the family's training adapter,
off for previews; a context LoRA, on for previews; neither in saves), Adaptive LR or a step scheduler, gradient
clipping, optional EMA, per-epoch checkpoints in the family's LoRA key format with SAI metadata, resumable state
dirs and the GUI's pause contract. Everything model-specific (loading, noise/target/timesteps, forward, sampling,
decoding, which Linears a LoRA wraps) comes from the driver.

Why training adapters exist: on Qwen Image 2.1 a plain LoRA collapsed at lr 5e-4 and wobbled at 1e-4; with the same
Adaptive LR a no-adapter run fell to 37 likeness at step 2000 while Fizgig's adapter held 74-77 (26 Sep 2026).
"""
import argparse
import dataclasses
import datetime
import gc
import glob
import json
import logging
import math
import os
import random
import re
import shutil
import sys
import time
import tempfile
import uuid
from multiprocessing import Value
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from fizgig.dataset.config import (BlueprintGenerator, ConfigSanitizer,  # noqa: E402
                                   generate_dataset_group_by_blueprint, load_user_config)
from fizgig.families import quant  # noqa: E402
from fizgig.families.lora import FamilyLoRA  # noqa: E402
from fizgig.families.registry import get as get_family  # noqa: E402
from fizgig.training.adaptive_lr import AdaptiveLR  # noqa: E402
from fizgig.training.resume_lr import resume_lr  # noqa: E402
from fizgig.training.numerical_safety import NumericalError, require_finite_tensors, tensor_leaves
from fizgig.training.epoch_safety import RestorationError, guarded_transition, restore_all, TransactionalEMA
from fizgig.training.metadata import (build_metadata, training_metadata, bucket_resolutions, latest_sample_image, refresh_checkpoint_thumbnail,  # noqa: E402
                                      resolve_title, sample_for_epoch, thumbnail_data_uri)
from fizgig.training.train_utils import LossRecorder, prune_state_dirs, validate_output_name  # noqa: E402
from fizgig.training.step_log import StepLog, take_request  # noqa: E402
from fizgig.training import vram_reclaim  # noqa: E402
from fizgig.training.console_notes import say  # noqa: E402
from fizgig.utils.image import flatten
from fizgig.utils.upright import open_upright

logger = logging.getLogger(__name__)

ADAPTER = "training_adapter"
CONTEXT = "context"
SPEED = "speed_lora"
LOOK = "preview_look"         # a LoRA for previews only (MOSS-Image's SFT look LoRA), on CPU between previews
TRAINABLE_PREVIEW = "epoch_lora"         # the epoch's LoRA, frozen on a preview checkpoint


CALIBRATION = "krea2_text_fusion_calibration"


def _direction_option_on(value):
    return str(value or "").strip().lower() in ("1", "true", "on", "yes")


def _prepare_krea2_direction_edit(desc, family_options, network_type, slider, finetune, share_worker,
                                  group, val_held, dit_path, te_path, output_dir, output_name, seed, device,
                                  resume_state_dir=None):
    """Prepare a new calibration, or restore the exact one belonging to a saved run."""
    if desc.key != "krea2":
        return None
    enabled = _direction_option_on((family_options or {}).get("direction_edit"))
    if resume_state_dir:
        state_file = os.path.join(resume_state_dir, "training_state.json")
        try:
            with open(state_file, encoding="utf-8") as f:
                prior = json.load(f)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"[calibration] cannot inspect resume state {state_file}: {exc}") from exc
        saved = os.path.join(resume_state_dir, "calibration.safetensors")
        if prior.get("calibration_active"):
            if not os.path.isfile(saved):
                raise RuntimeError("[calibration] resume state requires an accepted calibration, but "
                                   f"{saved} is missing; refusing to change training conditioning")
            logger.info("[calibration] restoring accepted Text-fusion calibration from resume state")
            return {"lora": saved, "resume": True}
        if enabled:
            logger.warning("[calibration] skipped on resume: state has no accepted calibration; "
                           "new scans only run before a fresh training run")
        return None
    if not enabled:
        return None
    if str(network_type or "lora").lower() != "lora" or slider or finetune or share_worker is not None:
        logger.warning("[calibration] skipped: requires a normal LoRA run (no slider, fine-tune or helper)")
        return None
    if not val_held:
        logger.warning("[calibration] skipped: Image Validation hold-out is required")
        return None
    if not te_path:
        logger.warning("[calibration] skipped: missing text encoder path")
        return None
    logger.info("[calibration] scanning Text-fusion concepts before ordinary training")

    temp_dir = None
    try:
        from fizgig.krea2 import direction_edit_v2 as direction_edit
        training_records = direction_edit.captions_from_group(group)
        verification_records = direction_edit.captions_from_held(val_held)
        if len(training_records) < 8 or not verification_records:
            logger.warning("[calibration] skipped: requires 8+ training captions and held-out captions "
                           "(got %d training, %d held out)", len(training_records), len(verification_records))
            return None

        manual = str((family_options or {}).get("direction_edit_target_tags") or "").strip()
        de_options = {"direction_edit_scan": "1"}
        if manual:
            de_options["direction_edit_target_tags"] = manual
        cfg = direction_edit.make_config(de_options, default_caption_folder="Fizgig training dataset")
        cfg["caption_records"] = training_records
        cfg["verification_records"] = verification_records
        cfg["caption_mode"] = True
        cfg["scan"] = True
        cfg["verify_count"] = 0
        cfg["caption_seed"] = int(seed)
        cfg["scan_min_count"] = 8
        cfg["scan_per_tag"] = 6
        cfg["scan_max_tags"] = 500
        # Automatic targets are ADDITIONAL to manual targets: 4% of training
        # images, rounded up (156 images -> 7 distinct automatic slots).
        cfg["scan_targets"] = max(1, math.ceil(len(training_records) * 0.04))
        # Automatic discovery considers the highest-frequency quarter of tags,
        # while uncommon concepts can still be manually requested.
        cfg["scan_auto_top_fraction"] = 0.25
        # Frequency selects candidates only. The direct text/control probe
        # determines suppression and fills the additional 4% auto allowance.
        cfg["scan_direct_auto"] = True
        cfg["scan_controls"] = 12
        cfg["scan_z"] = 1.0
        cfg["scan_stage"] = "rf_1"
        cfg["score_stage"] = "txtmlp"

        temp_dir = tempfile.mkdtemp(prefix="fizgig-krea2-calibration-")
        result = direction_edit.run_direction_edit(
            cfg, dit_path=dit_path, te_path=te_path, output_dir=temp_dir,
            output_name="candidate", device=device)
        candidate = result.get("lora")
        verify = result.get("verify") or {}
        if (result.get("status") == "skipped" or not candidate
                or not verify.get("held_out") or not verify.get("beats_random")):
            logger.info("[calibration] candidate rejected during scan: status=%s, candidate=%s, "
                        "held_out=%s, beats_random=%s", result.get("status", "unknown"),
                        bool(candidate), bool(verify.get("held_out")), bool(verify.get("beats_random")))
            shutil.rmtree(temp_dir, ignore_errors=True)
            return None
        logger.info("[calibration] candidate passed scan; checking held-out image loss")
        return {"lora": candidate, "_temporary_dir": temp_dir}
    except Exception:
        logger.exception("[calibration] scan failed; training continues without calibration")
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)
        return None


def folder_weight_map(group):
    """item_key -> folder loss_weight for every picture whose folder is not at 1.0."""
    out = {}
    for ds in getattr(group, "datasets", []) or []:
        try:
            w = float(getattr(ds, "loss_weight", 1.0) or 1.0)
        except (TypeError, ValueError):
            w = 1.0
        if w == 1.0 or not getattr(ds, "batch_manager", None):
            continue
        for bucket in ds.batch_manager.buckets.values():
            for it in bucket:
                out[str(it.item_key)] = w
    return out


def folder_loss_mult(item_keys, weights):
    """The folder loss_weight for this step (1.0 if none). A batch is always one folder."""
    if not weights or not item_keys:
        return 1.0
    key = item_keys[0] if isinstance(item_keys, (list, tuple)) else item_keys
    try:
        return float(weights.get(str(key), 1.0))
    except (TypeError, ValueError):
        return 1.0


class _Collator:
    def __init__(self, shared_epoch, dataset):
        self.shared_epoch = shared_epoch
        self.dataset = dataset

    def __call__(self, examples):
        wi = torch.utils.data.get_worker_info()
        ds = wi.dataset if wi is not None else self.dataset
        ds.set_current_epoch(self.shared_epoch.value)
        return examples[0]


def _step_scheduler(optimizer, kind, warmup, total, cycles=1, power=1.0):
    def f(s):
        if warmup and s < warmup:
            return (s + 1) / warmup
        if kind in ("constant", "constant_with_warmup"):
            return 1.0
        prog = min(1.0, (s - warmup) / max(1, total - warmup))
        if kind == "cosine":
            return 0.5 * (1 + math.cos(math.pi * prog))
        if kind == "cosine_with_restarts":
            return 0.5 * (1 + math.cos(math.pi * ((prog * cycles) % 1.0)))
        if kind == "linear":
            return 1.0 - prog
        if kind == "polynomial":
            return (1.0 - prog) ** power
        return 1.0
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def _batch_key(batch, i):
    """A batch's identity for a Save & stop restore point: its images' keys (an epoch's batches are the same ones on a
    resume, in another order); a batch without keys (a prompt slider's) goes by its place in the epoch."""
    keys = batch.get("item_keys") if isinstance(batch, dict) else None
    return tuple(str(k) for k in keys) if keys else ("#", str(i))


def _save_state(output_dir, output_name, net, optimizer, *, epoch, global_step, arch_id, extra=None, ema=None,
                folder_epoch=None, calibration_path=None, training_generator=None, vesper_payload=None):
    """folder_epoch: the number in the folder's name when it isn't `epoch` - a Save & stop restore point mid-epoch is
    named after the epoch in progress (so it is the newest), while its training_state.json says the epochs done."""
    state_dir = os.path.join(output_dir, f"{output_name}-{epoch if folder_epoch is None else folder_epoch:06d}-state")
    # Validate before touching an existing restore point or its completion marker.
    require_finite_tensors(enumerate(net.parameters()), "resume adapter")
    opt_state = optimizer.state_dict()
    require_finite_tensors(tensor_leaves(opt_state), "resume optimizer")
    ema_state = ema.state_dict() if ema is not None else None
    require_finite_tensors(tensor_leaves(ema_state), "resume EMA")
    from fizgig.training.state_safety import staged_state, parameter_identity, capture_global_rng, optimizer_implementation
    identity = parameter_identity(net, optimizer)
    implementation = optimizer_implementation(optimizer)
    with staged_state(state_dir) as stage:
        net.save(os.path.join(stage, "lora.safetensors"), dtype=torch.float32)
        if calibration_path:
            if not os.path.isfile(calibration_path):
                raise RuntimeError(f"[calibration] accepted calibration missing at state save: {calibration_path}")
            shutil.copyfile(calibration_path, os.path.join(stage, "calibration.safetensors"))
        torch.save(opt_state, os.path.join(stage, "optimizer.pt"))
        if ema is not None:
            torch.save(ema_state, os.path.join(stage, "ema.pt"))
        rng = capture_global_rng()
        if training_generator is not None:
            rng["training_generator"] = training_generator.get_state()
        torch.save(rng, os.path.join(stage, "rng.pt"))
        if vesper_payload is not None:
            from fizgig.training.vesper_checkpoint import NAME
            torch.save(vesper_payload, os.path.join(stage, NAME))
        with open(os.path.join(stage, "training_state.json"), "w", encoding="utf-8") as f:
            json.dump({"epoch": epoch, "global_step": global_step, "architecture": arch_id,
                       "optimizer": optimizer.__class__.__name__,
                       "calibration_active": bool(calibration_path), **(extra or {}),
                       "parameter_identity": identity,
                       **({"optimizer_implementation": implementation} if implementation is not None else {}),
                       **({"vesper_checkpoint": True, "vesper_case": vesper_payload["case"],
                           "vesper_profile": vesper_payload["profile"]} if vesper_payload is not None else {})}, f)
    logger.info(f"[state] saved -> {state_dir}")
    return state_dir


def _optimizer_family_groups(desc, net, lr):
    """The LoRA's trainable parameters split by the description's optimizer_families (first match on the dotted
    module name; the rest are "other"), as optimizer param groups - or None when the family declares none or
    everything lands in one group."""
    if not desc.optimizer_families:
        return None
    from fizgig.families.lora import TRAINABLE
    buckets, counts = {}, {}
    for full, w in net.wrapped.items():
        if TRAINABLE not in w.adapters:
            continue
        fam = next((name for name, needles in desc.optimizer_families if any(n in full for n in needles)), "other")
        ps = [p for p in w.adapters[TRAINABLE].parameters() if p.requires_grad]
        if ps:
            buckets.setdefault(fam, []).extend(ps)
            counts[fam] = counts.get(fam, 0) + 1
    if len(buckets) < 2:
        return None
    order = [n for n, _ in desc.optimizer_families] + ["other"]
    return [{"params": buckets[f], "lr": float(lr), "family": f, "modules": counts[f]} for f in order if f in buckets]


def _legacy_perm(driver, net):
    """{old parameter index: family LoRA parameter index} for an older trainer's state (driver.legacy_state_order), or
    None when the orders already agree. Only modules that train here count, in the old order, down then up."""
    order = driver.legacy_state_order(net.dit)
    if order is None:
        return None
    from fizgig.families.lora import TRAINABLE
    here, i = {}, 0
    for full, w in net.wrapped.items():
        if TRAINABLE in w.adapters:
            for part, _p in enumerate(w.adapters[TRAINABLE].parameters()):
                here[(full, part)] = i
                i += 1
    old = [(m, part) for m in order if (m, 0) in here for part in range(2) if (m, part) in here]
    if len(old) != len(here):
        raise RuntimeError(f"[resume] the old state's layout ({len(old)} tensors) does not match this LoRA "
                           f"({len(here)}) - different rank, blocks or network type?")
    return {k: here[key] for k, key in enumerate(old)}


def _load_state(state_dir, net, optimizer, device, arch, untagged_own=False, driver=None, vesper_case=None):
    """(epoch, global step, training_state.json) of a saved state, its LoRA weights and RNG restored. The optimizer
    (and, by the caller, the EMA) is restored only from a state this family wrote: another trainer's (the original
    Krea 2's) orders its parameters differently, so its moments would land on the wrong tensors - that state goes on
    from its weights with a fresh optimizer.
    A pause saved by an accelerate trainer (the old Klein trainer: model.safetensors holding the LoRA, the epoch in the
    folder name, adaptive_lr_state.json beside it) goes on the same way; its global step is None (the caller counts
    it from the epoch)."""
    from fizgig.training.state_safety import (parameter_identity, validate_optimizer_scalars,
                                              validate_optimizer_layout, restore_global_rng, validate_resume_implementation)
    legacy = os.path.join(state_dir, "model.safetensors")
    if not os.path.isfile(os.path.join(state_dir, "training_state.json")) and os.path.isfile(legacy):
        validate_resume_implementation({}, optimizer, vesper_case=vesper_case)
        m = re.search(r"-(\d{6})-state$", os.path.basename(os.path.normpath(state_dir)))
        if not m:
            raise RuntimeError(f"[resume] {state_dir}: no epoch in the folder name ('<lora name>-000012-state')")
        if net.load_trainable(legacy) == 0:
            raise RuntimeError(f"[resume] {state_dir} matched none of this LoRA's modules - different rank or "
                               f"target modules?")
        require_finite_tensors(enumerate(net.parameters()), "loaded legacy adapter")
        meta = {"epoch": int(m.group(1)), "own_state": False}
        side = os.path.join(state_dir, "adaptive_lr_state.json")
        if os.path.isfile(side):
            with open(side, encoding="utf-8") as f:
                meta["adaptive_lr_state"] = json.load(f)
        logger.info("[resume] this pause was saved by the old trainer: continuing from its LoRA weights and epoch"
                    + (" (and its adaptive LR state)" if "adaptive_lr_state" in meta else "")
                    + ", with a fresh optimizer")
        return meta["epoch"], None, meta
    for need in ("lora.safetensors", "optimizer.pt", "training_state.json"):
        if not os.path.isfile(os.path.join(state_dir, need)):
            raise RuntimeError(f"[resume] {state_dir} is not a saved training state (missing {need}). Pick the "
                               f"folder named like '<lora name>-000012-state'.")
    with open(os.path.join(state_dir, "training_state.json"), encoding="utf-8") as f:
        meta = json.load(f)
    validate_resume_implementation(meta, optimizer, vesper_case=vesper_case)
    meta["own_state"] = meta.get("architecture") == arch or (untagged_own and "architecture" not in meta)
    saved_identity = meta.get("parameter_identity")
    current_identity = parameter_identity(net, optimizer) if optimizer is not None else None
    if getattr(optimizer, "_adam_research_recipe", None) is not None:
        # Matched research arms require exact optimizer continuation, not the
        # ordinary trainer's intentional weights-only fallback.
        if (not meta["own_state"] or saved_identity is None or current_identity is None
                or saved_identity != current_identity
                or meta.get("optimizer") != optimizer.__class__.__name__):
            raise RuntimeError("[resume] Adam research requires matching architecture, optimizer and parameter identity")
    if saved_identity is not None and current_identity is not None and meta["own_state"]:
        if saved_identity["adapter"] != current_identity["adapter"]:
            raise RuntimeError("[resume] adapter parameter layout differs; start a new run from LoRA weights instead")
    elif meta["own_state"]:
        logger.warning("[resume] legacy state lacks ordered parameter identity; exact compatibility cannot be verified")
    if saved_identity is not None and meta["own_state"] and isinstance(net, FamilyLoRA):
        loaded = net.load_trainable(os.path.join(state_dir, "lora.safetensors"), strict=True)
    else:
        loaded = net.load_trainable(os.path.join(state_dir, "lora.safetensors"))
    if loaded == 0:
        raise RuntimeError(f"[resume] {state_dir} matched none of this LoRA's modules - different rank or "
                           f"target modules?")
    require_finite_tensors(enumerate(net.parameters()), "loaded resume adapter")
    if meta["own_state"]:
        sd = torch.load(os.path.join(state_dir, "optimizer.pt"), map_location="cpu", weights_only=True)
        require_finite_tensors(tensor_leaves(sd), "loaded resume optimizer")
        validate_optimizer_scalars(sd)
        perm = _legacy_perm(driver, net) if (driver is not None and "architecture" not in meta) else None
        if perm is not None:            # an older trainer's order: each moment back onto its own tensor
            sd["state"] = {perm[int(k)]: v for k, v in sd["state"].items()}
            meta["legacy_perm"] = perm
            logger.info("[resume] an older trainer's state: optimizer moments remapped into this LoRA's order")
        # another Optimizer Type than the run trained with (#246): its saved moments don't fit this one, so the LoRA's
        # weights carry on with a fresh optimizer (a state from before the type was saved: as its groups tell)
        was, now = meta.get("optimizer"), optimizer.__class__.__name__
        if was and was != now and "CompressedMuonME" in (was, now):
            raise ValueError("resume compressed Muon-ME with the original momentum storage format")
        if was and was != now:
            why = f"it trained with {was}, and this resume uses {now}"
        elif saved_identity is not None and current_identity is not None and saved_identity["groups"] != current_identity["groups"]:
            why = "saved optimizer parameter order differs"
        elif len(sd.get("param_groups") or []) != len(optimizer.param_groups):
            why = "it trained with another Optimizer Type than this resume uses"
        else:
            why = ""
        if why:
            if getattr(optimizer, "_adam_research_recipe", None) is not None:
                raise RuntimeError("[resume] Adam research cannot resume with fresh optimizer: " + why)
            meta["fresh_optimizer"] = True
            logger.info(f"[resume] {why}: continuing from the state's LoRA weights and epoch, with a fresh "
                        f"optimizer (it settles within a few steps). To carry the optimizer on too, resume with "
                        f"{was or 'the run' + chr(39) + 's own'} Optimizer Type.")
        else:
            if saved_identity is not None:
                validate_optimizer_layout(optimizer, sd)
            optimizer.load_state_dict(sd)
    else:
        logger.info("[resume] this state was saved by another trainer: continuing from its LoRA weights, with a "
                    "fresh optimizer and weight average (they settle within a few steps)")
    rng_path = os.path.join(state_dir, "rng.pt")
    if os.path.exists(rng_path):
        rng = torch.load(rng_path, map_location="cpu")
        if meta["own_state"] and "training_generator" in rng:
            meta["_training_generator_state"] = rng["training_generator"]
        restore_global_rng(rng)
        if meta["own_state"]:
            meta["_global_rng_state"] = rng
    saved_step = meta.get("global_step")
    return int(meta.get("epoch", 0)), int(saved_step) if saved_step is not None else None, meta


PREVIEW_PEAK_GB = [0.0]     # the largest reserved peak a preview reached this run (the Auto plan learns from it)


def _preview_vram(tag, reset_peak=False):
    """One line of VRAM state at a preview waypoint (the same lines Krea 2 logs, #123); keeps PREVIEW_PEAK_GB."""
    try:
        if not torch.cuda.is_available():
            return
        from fizgig.training.memory_telemetry import active_probe
        probe = active_probe()
        if reset_peak:
            if probe is not None and probe.active == "preview":
                probe.preview_reset()
            else:
                torch.cuda.reset_peak_memory_stats()
        a = torch.cuda.memory_allocated() / 1024 ** 3
        r = torch.cuda.memory_reserved() / 1024 ** 3
        pk = (probe.preview_peaks()[1] if probe is not None and probe.active == "preview" else torch.cuda.max_memory_reserved()) / 1024 ** 3
        PREVIEW_PEAK_GB[0] = max(PREVIEW_PEAK_GB[0], pk)
        f = torch.cuda.mem_get_info()[0] / 1024 ** 3
        logger.info(f"[preview-vram] {tag}: allocated {a:.2f} GB, reserved {r:.2f} GB (peak {pk:.2f} GB), "
                    f"free {f:.2f} GB")
    except Exception:
        pass


def _small_card_previews():
    """Cards under 20 GB get the low-memory preview treatment (Krea 2's rule): the training DiT parks on CPU for
    the VAE decode and the preview canvas caps at 768 px. FIZGIG_PREVIEW_LOWMEM=1/0 forces it; FIZGIG_SIM_VRAM_GB
    simulates a smaller card."""
    ov = os.environ.get("FIZGIG_PREVIEW_LOWMEM", "").strip()
    if ov in ("0", "1"):
        return ov == "1"
    try:
        if not torch.cuda.is_available():
            return False
        sim = os.environ.get("FIZGIG_SIM_VRAM_GB", "").strip()
        total = float(sim) if sim else torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 1e9
        return total < 20.0
    except Exception:
        return False


def _record_prompts(sample_dir, output_name, epoch, prompts):
    """The prompts an epoch's previews used (<sample_dir>/.prompts_<name>.json, by epoch), so the gallery shows each
    preview's own prompt after a mid-run change, not the run's first ones."""
    path = os.path.join(sample_dir, f".prompts_{output_name}.json")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        data = {}
    data[str(epoch)] = [str(p) for p in prompts]
    try:
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(path + ".tmp", path)
    except OSError as e:
        logger.warning(f"[sample] could not record the preview prompts ({e})")


def _record_round(sample_dir, output_name, epoch, prompts):
    """A preview round's prompts, written BEFORE it renders (the same .prompts_<name>.json, under "rounds":
    [[epoch, start "YYYYmmddHHMMSS", [prompt, ...]], ...]): each picture's name carries its round's start time, so the
    gallery shows the prompts that picture was made with - a Sample now and the epoch's own previews share an epoch
    number, and the per-epoch record is only written after the pictures appear."""
    path = os.path.join(sample_dir, f".prompts_{output_name}.json")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            data = {}
    except (OSError, ValueError):
        data = {}
    rounds = data.get("rounds") if isinstance(data.get("rounds"), list) else []
    rounds.append([int(epoch), datetime.datetime.now().strftime("%Y%m%d%H%M%S"), [str(p) for p in prompts]])
    data["rounds"] = rounds[-500:]
    try:
        os.makedirs(sample_dir, exist_ok=True)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(path + ".tmp", path)
    except OSError as e:
        logger.warning(f"[sample] could not record the preview prompts ({e})")


def _read_sample_override(output_dir):
    """The live sample override (<output_dir>/.sample_override.json, written by the desktop's status-bar panel or the
    web UI's Samples tab): {prompts, prompt (the first), seed, width, height, steps, cfg, turbo, every, until, after}
    while a prompt is set, else None (every / until / after: the preview cadence, see preview_due). A "prompts" list (the web's, every line of its box) or a single "prompt"; the reference image field
    is ignored. steps / cfg / turbo (the Turbo LoRA's strength) are None when the override doesn't set them."""
    path = os.path.join(output_dir, ".sample_override.json")
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        prompts = d.get("prompts") if isinstance(d.get("prompts"), list) else [d.get("prompt", "")]
        prompts = [str(p).strip() for p in prompts if str(p or "").strip() and not str(p).strip().startswith("#")]
        if prompts:
            def num(k, kind):            # one bad value drops only itself, never the prompts
                try:
                    return kind(float(d[k])) if d.get(k) not in (None, "") else None
                except (TypeError, ValueError):
                    return None
            steps, cfg, turbo = num("steps", int), num("cfg", float), num("turbo", float)
            look = d.get("look") if isinstance(d.get("look"), str) else None   # the look LoRA's path, "" = off
            # the preview-model tick (Qwen's Turbo, Klein's Distilled): its file's path when ticked, "" = the training
            # model, None = not sent (the run keeps what it started with)
            ck = d.get("checkpoint") if isinstance(d.get("checkpoint"), str) else None
            return {"prompts": prompts, "prompt": prompts[0], "seed": int(d.get("seed", 1234)), "checkpoint": ck,
                    "width": int(d.get("width", 1024)), "height": int(d.get("height", 1024)),
                    "steps": steps if steps and steps > 0 else None, "cfg": cfg if cfg and cfg > 0 else None,
                    "turbo": turbo if turbo is not None and turbo >= 0 else None,
                    "look": look, "look_strength": num("look_strength", float),
                    **{k: (lambda v: v if v is not None and v >= 0 else None)(num(k, int))
                       for k in ("every", "until", "after")}}
    except (OSError, ValueError, TypeError):
        pass
    return None


HELPER_PREVIEWS = ".helper_previews.json"   # written by the web UI while a helper renders this run's previews
HELPER_PREVIEWS_OFF = ".helper_previews_off.json"   # the trainer's: what keeps this run's previews on this GPU
HELPER_ROUNDS = ".helper_rounds"             # <output_dir>/.helper_rounds/<epoch>/: a round handed to the helper


HELPER_SHARE = ".helper_share.json"   # written by the web UI while a helper trains a share of each epoch's images
SHARE_DIR = ".helper_share"           # <output_dir>/.helper_share/: setup.json, <epoch>/start, job, theirs, lead


def _helper_share(output_dir, output_name=""):
    """The helper that trains a share of each epoch ({name, frac}), while the web UI says it's there for this run
    (a note left by the run before, in the same folder, names that run)."""
    try:
        with open(os.path.join(output_dir, HELPER_SHARE), encoding="utf-8") as f:
            d = json.load(f)
        ok = (d.get("on") and time.time() - float(d.get("at", 0)) < 60 and 0 < float(d.get("frac", 0)) < 1
              and (not output_name or d.get("run") == output_name))
        return d if ok else None
    except (OSError, ValueError, TypeError):
        return None


HELPER_SHARE_WAIT = ".helper_share_wait.json"   # the web UI's: this launch's helper is getting ready


def _share_wait_note(output_dir, output_name, launch):
    """The web UI's hold on this launch's first epoch while its helper gets ready ({name, text}), while it keeps it
    fresh, else None."""
    try:
        with open(os.path.join(output_dir, HELPER_SHARE_WAIT), encoding="utf-8") as f:
            d = json.load(f)
        ok = (d.get("run") == output_name and d.get("launch") == launch and time.time() - float(d.get("at", 0)) < 20)
        return d if ok else None
    except (OSError, ValueError, TypeError):
        return None


def _share_split(seed, epoch, keys, frac):
    """The helper's images this epoch: ordered by a hash of the seed, the epoch and each file's name (the same on
    both sides, so nothing is listed or sent), and drawn separately from the face crops (any file with "face" in
    its name) and the rest - each GPU gets its share of each, and with two or more face crops neither gets them
    all. Over the run every image trains on both GPUs."""
    import hashlib
    name = lambda k: os.path.basename(str(k))
    out = set()
    for part in ([k for k in keys if "face" in name(k).lower()], [k for k in keys if "face" not in name(k).lower()]):
        order = sorted(part, key=lambda k: hashlib.md5(f"{seed}:{epoch}:{name(k)}".encode()).hexdigest())
        n = round(len(order) * float(frac))
        if len(order) >= 2:
            n = min(max(n, 1), len(order) - 1)
        out.update(order[:n])
    return out


def _write_json(path, data):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f)
    for n in range(20):          # Windows refuses the replace while the web UI has the file open for a moment
        try:
            os.replace(path + ".tmp", path)
            return
        except PermissionError:
            if n == 19:
                raise
            time.sleep(0.05)


class _Compare(Exception):
    """The round handed to the helper also renders here (Check picture)."""


def _helper_previews(output_dir):
    """The helper that renders this run's previews ({name, ...}), while the web UI says it's there (its note is
    refreshed every few seconds; an old one means the helper or the web UI went away and this GPU renders)."""
    try:
        with open(os.path.join(output_dir, HELPER_PREVIEWS), encoding="utf-8") as f:
            d = json.load(f)
        return d if d.get("on") and time.time() - float(d.get("at", 0)) < 60 else None
    except (OSError, ValueError, TypeError):
        return None


def preview_due(done, every, until=0, after=0):
    """Whether epoch `done` previews (or saves): every `every` epochs, or with `until` and `after` both set (How often
    to preview / save, switched on: "then from epoch `until`"), every `every` before epoch `until`, then from it on
    whole multiples of `after`."""
    if until > 0 and after > 0 and done >= until:
        return done % after == 0
    return every > 0 and done % every == 0


SLIDER_LIVE = ".slider_prompts.json"            # written by the web UI while a prompt slider trains
SLIDER_LIVE_APPLIED = ".slider_prompts_applied.json"   # what the trainer took, and at which epoch (the UI reads it)


def _read_slider_live(output_dir):
    """A prompt slider's new prompts, set while it trains: {base, pos, neg, guidance, anchors} or None - the form's own
    three (what the picture is, what each end adds), all needed, as at launch; anchors may be empty."""
    try:
        with open(os.path.join(output_dir, SLIDER_LIVE), encoding="utf-8") as f:
            d = json.load(f)
        out = {"base": str(d.get("base") or "").strip(), "pos": str(d.get("pos") or "").strip(),
               "neg": str(d.get("neg") or "").strip(), "guidance": float(d.get("guidance")),
               "anchors": _anchor_lines(d.get("anchors"))}
        return out if out["base"] and out["pos"] and out["neg"] and out["guidance"] > 0 else None
    except (OSError, ValueError, TypeError):
        return None


def _anchor_lines(raw):
    """A prompt slider's anchor prompts from a list or one prompt per line, blanks dropped."""
    if isinstance(raw, str):
        raw = raw.splitlines()
    return [str(x).strip() for x in (raw or []) if str(x).strip()]


def _prompt_texts(prompts):
    """--slider_prompts as typed: without the space the launch puts before one that starts with "-" (so argparse takes
    it as a value, launch._slider_value)."""
    return [str(x).strip() for x in prompts] if prompts else prompts


def _encode_override(driver, te_path, prompts, dit, device, parkable=True, references=None, image=None):
    """Encode the override's prompts mid-run. The text encoder loads beside the training DiT when it fits; otherwise the
    DiT waits on CPU for the encode (a block-swapped DiT is small enough to stay, and the driver picks a smaller
    encoder when VRAM is short)."""
    from fizgig.families import quant
    te_gb = os.path.getsize(te_path) / 1024 ** 3 if te_path and os.path.exists(te_path) else 0.0
    tok = guarded_transition("override text encoder park", lambda: driver.park_for(dit, device, te_gb + 2.0, "the override prompt's text encoder"))
    park = tok is None and parkable and quant.free_vram_gb() < te_gb + 2.0
    if park:
        guarded_transition("override DiT CPU park", lambda: quant.move(dit, "cpu"))
    try:
        if park:
            torch.cuda.empty_cache()
        if references:
            te = driver.load_reference_text_encoder(te_path, device)
        else:
            te = driver.load_text_encoder(te_path, device)
        try:
            if references:
                return driver.encode_text_with_references(te, list(prompts), [references] * len(prompts))
            if image is not None:      # previews that see a picture (Krea 2's sample image): the new prompts too
                return driver.encode_text_with_image(te, list(prompts), image)
            return driver.encode_text(te, list(prompts))
        finally:
            driver.unload_text_encoder(te)
            del te
            torch.cuda.empty_cache()
    finally:
        actions = []
        if tok is not None:
            actions.append(("override decode unpark", lambda: driver.unpark(dit, device, tok)))
        if park:
            actions.append(("override DiT restore", lambda: quant.move(dit, device)))
        restore_all(actions)


def _cap_canvas(width, height, cap=768):
    long = max(width, height)
    if long <= cap:
        return width, height
    s = cap / long
    return max(64, int(width * s) // 32 * 32), max(64, int(height * s) // 32 * 32)


@torch.no_grad()
def _reference_size(w, h, area):
    """An edit preview's canvas: the reference's aspect at `area` pixels, in multiples of 64 (a training bucket's
    step, so the reference's vision tokens and latents line up as they do in training)."""
    r = w / h
    return max(64, round((area * r) ** 0.5 / 64) * 64), max(64, round((area / r) ** 0.5 / 64) * 64)


def _as_trained(im, rgba=False):
    """A picture as training takes it: RGBA when it has transparency and the family's VAE takes alpha (description
    rgba), else RGB with a see-through picture laid on white."""
    from fizgig.utils.image import flatten
    if rgba and (im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info):
        return im.convert("RGBA")
    return flatten(im)


def _load_references(paths, width, height, rgba=False):
    """uint8 (H, W, 3) arrays of the preview's reference images and the preview's (width, height): the first (the
    photo the edit is made to) sets the preview's shape at its area; extra pictures (a multi-picture edit's photo_1,
    photo_2 ...) keep their own shape at that area, as they are sized in training."""
    import numpy as np
    from PIL import Image, ImageOps
    from fizgig.utils.upright import open_upright
    imgs = [_as_trained(open_upright(p), rgba) for p in paths]       # as training takes them
    size = _reference_size(*imgs[0].size, width * height)
    return [np.array(ImageOps.fit(im, size if i == 0 else _reference_size(*im.size, width * height), Image.LANCZOS))
            for i, im in enumerate(imgs)], size


class _SliderBank(torch.utils.data.Dataset):
    """Prompt-pair sliders train on no dataset: the base model renders a bank of practice latents from the neutral
    prompt, and each step noises one of them."""

    def __init__(self, latents):
        self.latents = latents
        self.datasets = []
        self.num_train_items = len(latents)

    def set_current_epoch(self, epoch):
        pass

    def __len__(self):
        return len(self.latents)

    def __getitem__(self, i):
        return {"latents": self.latents[i]}


# The dial is the point, so a slider preview shows it moving: one prompt, one seed, these strengths side by side.
SLIDER_PREVIEW_MULTIPLIERS = (-1.0, 0.0, 1.0)


def _slider_strip(frames, multipliers):
    from PIL import Image, ImageDraw, ImageFont
    w, h = frames[0].size
    gap = 8
    try:
        font = ImageFont.load_default(size=max(14, w // 40))
    except Exception:
        font = ImageFont.load_default()
    labels = ["strength 0 (slider off)" if m == 0 else f"strength {m:+g}" for m in multipliers]
    # the band fits the text (the font grows with the picture): its full height, descenders too, padded evenly
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    top, bottom = min(probe.textbbox((0, 0), t, font=font)[1] for t in labels),         max(probe.textbbox((0, 0), t, font=font)[3] for t in labels)
    pad = max(6, (bottom - top) // 3)
    band = (bottom - top) + 2 * pad
    strip = Image.new("RGB", (w * len(frames) + gap * (len(frames) - 1), h + band), (16, 16, 16))
    draw = ImageDraw.Draw(strip)
    for k, (im, label) in enumerate(zip(frames, labels)):
        x = k * (w + gap)
        strip.paste(flatten(im), (x, band))
        draw.text((x + 8, pad - top), label, fill=(236, 236, 236), font=font)
    return strip


def _pair_slider_caption(user_config):
    """The caption an image-pair slider's photos share (the most common one if they were edited apart)."""
    from collections import Counter
    general = user_config.get("general", {})
    counts = Counter()
    for d in user_config.get("datasets", []):
        folder = d.get("image_directory")
        ext = d.get("caption_extension") or general.get("caption_extension") or ".txt"
        if not folder or not os.path.isdir(folder):
            continue
        for f in os.listdir(folder):
            if f.endswith(ext):
                with open(os.path.join(folder, f), encoding="utf-8", errors="replace") as fh:
                    text = fh.read().strip()
                if text:
                    counts[text] += 1
    return counts.most_common(1)[0][0] if counts else None


def _prompt_slider_step(driver, dit, net, latents, enc, gen, *, guidance, min_t, max_t, anchor=None,
                        anchor_weight=1.0):
    """Concept Sliders, textual form, on flow matching. With the adapter at 0 the frozen model predicts the
    neutral, positive and negative prompts at one noised practice latent; the adapter then trains at +1 toward
    v_neutral + guidance * (v_pos - v_neg) and at -1 toward the mirror. Each pole is backpropagated before the
    flip (checkpointed blocks recompute at the strength of the moment).

    An anchor (#252, a prompt the slider must leave alone, e.g. "a photo of a man" for a hair-length dial meant for
    women): the frozen model's prediction for it at the same latent is a target at +1 and -1 too, weighted by
    anchor_weight, so the dial learns its change without carrying it onto the anchor. Returns (the detached mean
    slider loss, t, the anchor's mean loss or None)."""
    state = driver.noise_latents(latents, gen, min_t=min_t, max_t=max_t)
    n_c, p_c, g_c = enc
    a_total = None
    try:
        net.set_trainable_multiplier(0.0)
        with torch.no_grad():
            v_n = driver.predict(dit, state, n_c).float()
            delta = float(guidance) * (driver.predict(dit, state, p_c).float() - driver.predict(dit, state, g_c).float())
            v_a = driver.predict(dit, state, anchor).float() if anchor is not None else None
        total = 0.0
        for m in (1.0, -1.0):
            net.set_trainable_multiplier(m)
            loss = F.mse_loss(driver.predict(dit, state, n_c).float(), v_n + m * delta)
            (0.5 * loss).backward()
            total += 0.5 * loss.item()
            if v_a is not None:          # its own forward and backward, so the peak is one prediction's, as before
                a_loss = F.mse_loss(driver.predict(dit, state, anchor).float(), v_a)
                (0.5 * float(anchor_weight) * a_loss).backward()
                a_total = (a_total or 0.0) + 0.5 * a_loss.item()
    finally:
        net.set_trainable_multiplier(1.0)
    return total, state["t"], a_total


def _apply_auto_batch(desc, driver, user_config, precision, blocks_to_swap, run):
    """Batch size Auto: on a 40 GB+ card, the family's measured sweet spot for the run's size (batch_auto) when
    nothing in the run reads one picture a step and the base still plans with no block swap at that batch; else 1.
    Written into the dataset config before the dataset is built (its buckets batch at that size)."""
    res = user_config.get("general", {}).get("resolution") or [1024, 1024]
    mp = (res[0] * res[1] if isinstance(res, (list, tuple)) else res * res) / 1e6
    n, why = quant.auto_batch(desc, mp), ""
    blockers = [k for k in ("slider", "finetune", "dop", "share", "stage", "mask_prior", "paired", "accumulation")
                if run.get(k)] + ([] if run.get("lora") else ["not a standard LoRA"])
    if not desc.batch_training or n <= 1:
        n, why = 1, f"{desc.display_name} trains fastest a picture at a time at {mp:.2f} MP"
    elif quant.card_gb() < quant.NOGC_MIN_CARD_GB:
        n, why = 1, f"a {quant.card_gb():.0f} GB card (Auto batches on {quant.NOGC_MIN_CARD_GB + 2:.0f} GB+ cards)"
    elif blockers:
        n, why = 1, f"this run reads one picture a step ({', '.join(blockers)})"
    elif not desc.own_plan:
        p, swap, _w = quant.plan(desc, driver, precision, blocks_to_swap, megapixels=mp, pictures=n,
                                 dit_path=run.get("dit"))
        if swap > 0:
            n, why = 1, f"{n} pictures a step would need block swap on this card"
    if n > 1:
        why = f"{n} pictures a step - the fastest per picture measured for {desc.display_name} at {mp:.2f} MP"
        for d in user_config.get("datasets", []):
            d["batch_size"] = n
        user_config.setdefault("general", {})["batch_size"] = n
    logger.info(f"[batch] Auto: {why}")
    return n


def _dop_pairs(triggers, classes):
    """--dop_trigger "zwxem, qrtpl" + --dop_class "woman, man" -> [(trigger, class), ...]: one class for every
    trigger when only one is given, nothing (the trigger dropped) when none."""
    trig = [t.strip() for t in str(triggers or "").split(",") if t.strip()]
    cls = [c.strip() for c in str(classes or "").split(",")]
    if len(cls) == 1:
        cls = cls * len(trig)
    if len(cls) != len(trig):
        raise RuntimeError(f"[dop] {len(trig)} trigger(s) ({', '.join(trig)}) but {len(cls)} replacement(s) - give "
                           "one replacement for each trigger, in the same order, or one for them all")
    return list(zip(trig, cls))


def _dop_caption(caption, pairs):
    """DOP's caption (multi_person.dop_caption, which the Subjects card's preview shows)."""
    from fizgig.families.multi_person import dop_caption
    return dop_caption(caption, pairs)


def _dop_captions(group):
    """item_key -> (the caption its text cache was written from - every family's text cache keeps it as caption1 -,
    that cache file's path)."""
    from safetensors import safe_open
    out = {}
    for ds in group.datasets:
        bm = getattr(ds, "batch_manager", None)
        for bucket in (bm.buckets.values() if bm is not None else ()):
            for it in bucket:
                path = getattr(it, "text_encoder_output_cache_path", None)
                k = str(path or "")            # an item's own (two folders' same-named files share an item_key)
                if k in out or not path:
                    continue
                try:
                    with safe_open(path, framework="pt") as f:
                        out[k] = ((f.metadata() or {}).get("caption1"), path)
                except Exception:
                    out[k] = (None, path)
    return out


def _dop_path(te_path):
    """Where an item's trigger-free text encoding is kept: beside its own text cache."""
    root, ext = os.path.splitext(te_path)
    return root + "_dop" + (ext or ".safetensors")


def _load_dop_cond(path):
    """A DOP text encoding from its file, batched as the loader batches the cache."""
    from fizgig.dataset import compact_text
    return {k[len("cond__"):]: v[None] for k, v in compact_text.load(path).items() if k.startswith("cond__")}


POLORA_FACTOR_EVERY = 25           # PoLoRA: its factor sizes go to the graph and the log every this many steps

# Faster block swap (send-only) switches itself off for a run where it won't help - easy to tune here:
SEND_ONLY_LOW_RAM_GB = 33.0   # system RAM at or under this (a "32 GB" PC reports about 31.8): too little room to spare
SEND_ONLY_MIN_BLOCKS = 6      # fewer blocks swapped than this: little copying to save
SEND_ONLY_MAX_MP = 1.0        # pictures bigger than this (megapixels): each step's work hides the copying anyway
SEND_ONLY_FORCE_TIP = ("To use it anyway, tick \"Even when it won't help\" under Preferences > Training memory.")


def _system_ram_gb():
    try:
        import psutil
        return psutil.virtual_memory().total / 1024 ** 3
    except Exception:
        return None


def send_only_wont_help(blocks_to_swap, megapixels, ram_gb=None):
    """Why faster block swap (send-only) won't help this run - "" when it will (or it can't tell). ram_gb: the
    system's RAM (None: read it). The thresholds are the SEND_ONLY_* constants above."""
    ram = _system_ram_gb() if ram_gb is None else ram_gb
    if ram is not None and ram <= SEND_ONLY_LOW_RAM_GB:
        return f"this PC has {ram:.0f} GB of system RAM (it helps above {SEND_ONLY_LOW_RAM_GB:g} GB)"
    try:
        n = int(blocks_to_swap)
    except (TypeError, ValueError):
        n = 0
    if 0 < n < SEND_ONLY_MIN_BLOCKS:
        return f"only {n} block{'s' if n != 1 else ''} swapped (it helps from {SEND_ONLY_MIN_BLOCKS})"
    try:
        mp = float(megapixels or 0)
    except (TypeError, ValueError):
        mp = 0.0
    if mp > SEND_ONLY_MAX_MP:
        return f"pictures of {mp:.2f} MP (it helps up to {SEND_ONLY_MAX_MP:g} MP)"
    return ""


def send_only_plan(wanted, blocks_to_swap, precision, gradient_checkpointing, gc_off_blocks, finetune, wont_help=""):
    """Whether this run's block swap may go send-only (host -> device only, nothing copied back). Only where it is
    exactly the classic swap's maths: a LoRA run (a fine-tune trains the base, and streams its own way), every block
    checkpointed (send-only refills a GPU ring in place, so a block must re-read its weights at the backward's
    recompute - an un-checkpointed block would keep the ring's next tenant), and swap actually on (NF4 never swaps).
    The driver must also offer it (quant.load_base), and the offloader checks the blocks themselves."""
    if not wanted or finetune or not blocks_to_swap or int(blocks_to_swap) <= 0 or precision == "nf4":
        return False
    if not gradient_checkpointing:
        logger.info("[block swap] send-only off: gradient checkpointing is off this run - classic swap")
        return False
    if gc_off_blocks:
        logger.info(f"[block swap] send-only off: {gc_off_blocks} block(s) run un-checkpointed - classic swap")
        return False
    if wont_help:                     # send_only_wont_help's reason (Preferences' "Even when it won't help": none)
        say(logger, f"[block swap] Faster block swap is off for this run: {wont_help}, so it won't help. "
                    f"{SEND_ONLY_FORCE_TIP}")
        return False
    return True


def _dop_step(driver, dit, net, latents, cond, gen, *, weight, min_t, max_t, accum, swapped=False):
    """Differential Output Preservation (AI-Toolkit's DOP, by Ostris): the same picture, freshly noised, with the
    trigger swapped for the class word. The target is the model's own prediction there with the adapter at 0, so
    without the trigger the LoRA learns to change nothing. Backpropagated here; returns the detached loss."""
    state = driver.noise_latents(latents, gen, min_t=min_t, max_t=max_t)
    try:
        net.set_trainable_multiplier(0.0)
        if swapped:     # a forward with no backward: block swap must stream it as inference, as previews do, or a
            driver.block_swap_mode(dit, inference=True)     # block is left on the CPU for the next pass
        with torch.no_grad():
            target = driver.predict(dit, state, cond).float()
    finally:
        net.set_trainable_multiplier(1.0)
        if swapped:
            driver.block_swap_mode(dit, inference=False)
    loss = F.mse_loss(driver.predict(dit, state, cond).float(), target)
    (loss * weight / accum).backward()
    return loss.item()


class _MaskPrior:
    """Masked prior preservation (OneTrainer's masked_prior_preservation_weight, AI-Toolkit's inverted_mask_prior):
    outside a picture's mask the target is the model's own prediction with the LoRA at 0, so the LoRA learns to
    leave the rest of the picture as the base model draws it instead of only learning it less. The driver calls
    base() with its forward at the step's noised input, before the training forward (families/driver.py
    prior_base / with_prior)."""

    def __init__(self, driver, dit, net, weight, swapped):
        self.driver, self.dit, self.net, self.weight, self.swapped = driver, dit, net, float(weight), bool(swapped)

    def base(self, forward):
        try:
            self.net.set_trainable_multiplier(0.0)
            if self.swapped:     # a forward with no backward: streamed as inference, as DOP's is
                self.driver.block_swap_mode(self.dit, inference=True)
            with torch.no_grad():
                return forward().detach().float()
        finally:
            self.net.set_trainable_multiplier(1.0)
            if self.swapped:
                self.driver.block_swap_mode(self.dit, inference=False)


def _dop_ft_targets(driver, dit, loader, dop_cond, cond_for, device, *, samples, seed, min_t, max_t):
    """A fine-tune's DOP targets, made before its first step while the model is still the original: for each image,
    `samples` noised inputs (the family's own timestep rule) and the original model's prediction there for the
    trigger-free caption. A fine-tune has no adapter to switch off, so these stand in for the base model. Kept on
    the CPU in bf16: item key -> [(state, prediction), ...]."""
    gen = torch.Generator().manual_seed(int(seed) + 7919)
    out = {}
    with torch.no_grad():
        for batch in tqdm(loader, desc="[dop] the original model's predictions"):
            keys = [str(k) for k in batch.get("item_te_paths") or []]
            dc = cond_for(batch, driver.batch_cond(batch, device))
            if dc is None or keys[0] in out:
                continue
            latents = batch["latents"].to(device)
            rows = []
            for _ in range(int(samples)):
                state = driver.noise_latents(latents, gen, min_t=min_t, max_t=max_t)
                pred = driver.predict(dit, state, dc)
                rows.append(({k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in state.items()},
                             pred.detach().to("cpu", torch.bfloat16)))
            out[keys[0]] = rows
    return out


def _dop_ft_loss(driver, dit, rows, cond, device):
    """One saved input of this image: the model's prediction now against the original's there."""
    state, target = rows[random.randrange(len(rows))]
    state = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in state.items()}
    return F.mse_loss(driver.predict(dit, state, cond).float(), target.to(device).float())


def _render_previews(driver, dit, net, vae, encoded, out_dir, epoch, *, output_name, steps, cfg, neg, width,
                     height, seed, ema=None, speed=None, lowmem=False, swapped=False, refs=None, slider=False,
                     strengths=(), look=False, boundary=None, park_vae=False):
    """Previews on the RESIDENT training model: training adapter OFF (the deployment setup), the family's speed
    LoRA ON if one is loaded (it lives on CPU between previews). On small cards the DiT parks on CPU for the
    decode. File names match the other trainers so the GUI gallery reads them:
    <name>_e<epoch>_<idx>_<timestamp>_<seed>.png. `speed` is the speed LoRA's SamplingSettings or None; `refs` the edit previews' reference latents; `slider`
    renders each prompt at -1 / 0 / +1 on one seed and saves them as one strip. `strengths`: each prompt again at
    these LoRA strengths, same seed, saved beside it as <...>_s<strength x100>.png (_s050 = 0.5)."""
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    device = next(iter(dit.parameters())).device
    if torch.cuda.is_available():
        # the step's activations are freed but still cached (a batch with checkpointing off leaves ~18 GB reserved on
        # SDXL x 8): handed back first, the preview peaks at the larger of training and itself, not their sum
        torch.cuda.empty_cache()
    _preview_vram("preview start", reset_peak=True)
    paths = []
    was_training = dit.training
    done = set()           # what this preview has changed, so the finally undoes exactly that, wherever it failed
    ring = getattr(dit,"offloader",None)
    ring_strict = getattr(ring,"strict_epoch_safety",None)
    if swapped and ring_strict is not None:
        # Mark partially written H2D slots invalid during previews as well as
        # research epochs. Restore the old policy only after safe cleanup.
        ring.strict_epoch_safety = True
    try:
        done.add("adapter")
        net.set_enabled(ADAPTER, False)
        if speed is not None:
            done.add("speed")              # before the move: a move that runs out of memory still gets put back
            net.move_adapter(SPEED, device)
            net.set_enabled(SPEED, True)
        if look:
            done.add("look")
            net.move_adapter(LOOK, device)
            net.set_enabled(LOOK, True)
        if ema is not None:
            ema.swap_in()
            done.add("ema")
        dit.eval()
        if swapped:
            done.add("swap")
            driver.block_swap_mode(dit, inference=True)
        ref_kw = {"refs": [r.to(device) for r in refs]} if refs else {}
        lats = []
        extra = () if slider else tuple(strengths or ())
        mults = SLIDER_PREVIEW_MULTIPLIERS if slider else (None,) + extra
        # previews run the blocks uncompiled (Compile Blocks): eval mode, the preview size and the speed LoRA are each a
        # new graph, and building them took ~5 minutes of Triton/MSVC work on the first preview after every start or
        # resume - a handful of eager steps costs seconds. Training keeps its compiled graphs
        _eager = torch.compiler.set_stance("force_eager")
        _eager.__enter__()
        done.add("eager")
        if getattr(driver, "preview_int8_attention", False):   # the checkpoint asks for INT8 attention, so the
            from fizgig.modules import int8_attention as _i8a   # previews match ComfyUI's render (MiniMax H3 Image)
            _i8 = _i8a.renders(True)
            _i8.__enter__()
            done.add("i8a")
        for i, cond in enumerate(encoded):
            for m in mults:
                if m is not None or extra:
                    net.set_trainable_multiplier(1.0 if m is None else m)
                if speed is not None:
                    # the speed LoRA's own CFG, unless the Samples tab asks for more (then the negative applies too)
                    _cfg = cfg if cfg and cfg > 1.0 else speed.cfg
                    lats.append(driver.generate(dit, cond, width, height, steps=steps, seed=seed + i, cfg=_cfg,
                                                neg_cond=neg if _cfg > 1.0 else None,
                                                sigmas=speed.sigmas, options=speed.options, **ref_kw))
                else:
                    lats.append(driver.generate(dit, cond, width, height, steps=steps, seed=seed + i, cfg=cfg,
                                                neg_cond=neg, **ref_kw))
        tok = guarded_transition("preview decode park", lambda: driver.park_for(dit, device, None, "decode"))   # None = the shared rule below
        if tok is not None:
            done.add("decode_park")
        park = lowmem and not swapped and tok is None   # a swapped DiT is already mostly on CPU
        if park:                            # #123: never hold the training DiT and the VAE decode together
            done.add("lowmem_park")
            _preview_vram("before decode")
            quant.move(dit, "cpu")
            torch.cuda.empty_cache()
            _preview_vram("DiT parked for the decode")
        if boundary is not None:
            boundary("before-decode", epoch)
        if boundary is not None or park_vae:
            done.add("vae")
            if park_vae:
                vae.to(device)
        per = len(mults)
        for i in range(len(lats) // per):
            p = os.path.join(out_dir, f"{output_name}_e{epoch:06d}_{i:02d}_{ts}_{seed + i}.png")
            if slider:
                frames = [driver.decode(vae, lat, width, height) for lat in lats[i * per:(i + 1) * per]]
                strip = driver.slider_preview(frames, SLIDER_PREVIEW_MULTIPLIERS)
                paths += driver.save_preview(_slider_strip(frames, SLIDER_PREVIEW_MULTIPLIERS) if strip is None
                                             else strip, p)
                continue
            for m, lat in zip(mults, lats[i * per:(i + 1) * per]):      # decoded one at a time: a song is big
                q = p if m is None else f"{p[:-4]}_s{int(round(m * 100)):03d}.png"
                paths += driver.save_preview(driver.decode(vae, lat, width, height), q)
        if boundary is not None:
            boundary("after-decode", epoch)
    finally:
        if boundary is not None or (swapped and ring_strict is not None):
            # Fence before any cleanup that mutates device weights. If it
            # fails, do not attempt unsafe recovery; strict caller aborts.
            guarded_transition("preview ring fence", dit.offloader.fence_epoch_ring)
        actions = []
        if "eager" in done:
            actions.append(("eager", lambda: _eager.__exit__(None, None, None)))
        if "i8a" in done:
            actions.append(("attention", lambda: _i8.__exit__(None, None, None)))
        if slider or strengths:
            actions.append(("multiplier", lambda: net.set_trainable_multiplier(1.0)))
        if "vae" in done:
            actions.append(("VAE feature cache", vae.clear_cache))
            if park_vae:
                actions.append(("VAE CPU park", lambda: vae.to("cpu")))
        if "decode_park" in done:
            actions.append(("decode park", lambda: driver.unpark(dit, device, tok)))
        if "lowmem_park" in done:
            actions.append(("DiT device", lambda: quant.move(dit, device)))
        if "swap" in done:
            actions.append(("H2D training mode", lambda: driver.block_swap_mode(dit, inference=False)))
        if "ema" in done:
            actions.append(("raw EMA", ema.swap_out))
        if "speed" in done:
            actions.extend([("speed disable", lambda: net.set_enabled(SPEED, False)),
                            ("speed CPU park", lambda: net.move_adapter(SPEED, "cpu"))])
        if "look" in done:
            actions.extend([("look disable", lambda: net.set_enabled(LOOK, False)),
                            ("look CPU park", lambda: net.move_adapter(LOOK, "cpu"))])
        if "adapter" in done:
            actions.append(("training adapter", lambda: net.set_enabled(ADAPTER, True)))
        actions.extend([("training mode", lambda: dit.train(was_training)),
                        ("allocator cache", torch.cuda.empty_cache)])
        restore_all(actions)
        if swapped and ring_strict is not None:
            ring.strict_epoch_safety = ring_strict
        _preview_vram("after preview cleanup")
    logger.info(f"[sample] epoch {epoch}: {len(paths)} preview(s) -> {out_dir}")
    return paths


class _CheckpointPreviews:
    """Training previews on the family's preview checkpoint (train_preview_checkpoint: Klein's Distilled), with the
    old Klein trainer's memory handoff: the driver parks the training model, loads the checkpoint (its own swap by
    card, optionally INT8), the epoch's LoRA - the live adapter, EMA weights if EMA is on - and the context LoRA ride
    on it as frozen adapters, and the training model is put back exactly. Between epochs the checkpoint stays in
    system RAM when it isn't block-swapped and the cache mode allows (auto: decided once per run, free RAM >= 18 GB,
    so caching never flip-flops); any failure to reuse it falls back to a fresh load."""

    def __init__(self, driver, path, device, cache_mode="auto", int8=False, context=None, speed=None):
        self.driver, self.path, self.device = driver, path, torch.device(device)
        self.cache_mode, self.int8, self.context = str(cache_mode or "auto").lower(), bool(int8), context
        self.speed = speed                 # (path, strength): the speed LoRA, on a checkpoint that takes it (Kromoss)
        self.cached = None                 # (model, FamilyLoRA, swapped) on the CPU between epochs
        self._auto = None
        self._lora_file = os.path.join(os.environ.get("TEMP") or os.environ.get("TMPDIR") or "/tmp",
                                       f"fizgig_preview_lora_{os.getpid()}.safetensors")

    def _cache_on(self, swapped):
        if self.cache_mode == "off" or swapped:
            return False
        if self.cache_mode == "on":
            return True
        if self._auto is None:
            try:
                import psutil
                self._auto = psutil.virtual_memory().available / 1e9 >= 18.0
            except Exception:
                self._auto = False
        return self._auto

    def render(self, dit, net, ema, render):
        """Park, put the checkpoint up with this epoch's LoRA, call render(model, adapters), restore."""
        if ema is not None:
            ema.swap_in()
        try:
            net.save(self._lora_file, dtype=torch.bfloat16)
        finally:
            if ema is not None:
                ema.swap_out()
        rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        token = guarded_transition("preview checkpoint park", lambda: self.driver.park_for_preview(dit, self.device))
        m = fl = None
        swapped = 0
        try:
            gc.collect()
            torch.cuda.empty_cache()
            if self.cached is not None:
                try:
                    m, fl, swapped = self.cached
                    self.cached = None
                    quant.move(m, self.device)
                    fl.swap_file(TRAINABLE_PREVIEW, self._lora_file)
                    logger.info("[sample] preview checkpoint reused from RAM (no disk reload)")
                except Exception:
                    logger.warning("[sample] preview checkpoint reuse failed - reloading from disk", exc_info=True)
                    m = fl = None
            if m is None:
                m, swapped = self.driver.load_preview_checkpoint(self.path, self.device, int8=self.int8)
                fl = FamilyLoRA(m, self.driver, device=self.device)
                fl.add_file(self._lora_file, TRAINABLE_PREVIEW)
                if self.context:
                    fl.add_file(self.context[0], CONTEXT, self.context[1])
                logger.info(f"[sample] previews on {os.path.basename(self.path)}"
                            + (f" ({swapped} blocks streamed)" if swapped else ""))
            return render(m, fl, swapped)
        finally:
            keep = m is not None and self._cache_on(swapped)
            if keep:
                try:
                    quant.move(m, "cpu")
                    self.cached = (m, fl, swapped)
                except Exception:
                    logger.warning("[sample] could not keep the preview checkpoint in RAM", exc_info=True)
                    self.cached = None
            del m, fl
            actions = [("checkpoint GC", gc.collect), ("checkpoint allocator cache", torch.cuda.empty_cache),
                       ("checkpoint unpark", lambda: self.driver.unpark_after_preview(dit, self.device, token)),
                       ("checkpoint CPU RNG", lambda: torch.set_rng_state(rng))]
            if cuda_rng is not None:
                actions.append(("checkpoint CUDA RNG", lambda: torch.cuda.set_rng_state_all(cuda_rng)))
            restore_all(actions)
            try:
                os.remove(self._lora_file)
            except OSError:
                pass


def _largest_bucket_mp(group):
    """Megapixels of the run's largest actual bucket (what sets activation memory), or None."""
    try:
        return max(k[-2] * k[-1] / 1e6 for ds in group.datasets for k in ds.batch_manager.bucket_resos)
    except Exception:
        return None


class _FineTune:
    """The fine-tune's side of the training loop: the rotator and its master, the window plan for this card, the
    whole-rotation length and cadence, a fresh optimizer per window, and the full-checkpoint save."""

    def __init__(self, driver, desc, dit, net, dit_path, device, *, max_train_epochs, rotations, save_every_rotations,
                 rotate_every, start_window, epochs_done, fused, lr, master_dir, mp=None, group=None, max_parts=0,
                 held_grads=False, batch_gb=0.0, optimizer_type="adafactor"):
        from fizgig.families import ft
        from fizgig.training.optimizers import FT_OPTIMIZERS, ft_optimizer
        from fizgig.utils.device import plannable_free_vram
        self.ft, self.driver, self.desc, self.dit, self.src, self.lr = ft, driver, desc, dit, dit_path, lr
        self.be = driver.ft_backend(dit, device, dit_path, group) or ft.SharedBackend(driver, dit, device, dit_path,
                                                                                         group)
        where = os.environ.get("FIZGIG_FT_MASTER", "auto")
        self.scratch = os.path.join(master_dir, ".fizgig_ft_master")
        gb, where = self.be.build_master(where, self.scratch)
        n_always = self.be.start_always()
        logger.info(f"[finetune] bf16 master: {len(list(self.be.master.keys()))} weights, {gb:.1f} GB "
                    + ("in system RAM" if where == "ram" else f"ON DISK (system memory can't comfortably hold it; "
                       f"untouched weights read from the model file, trained ones spill there)")
                    + f"; {n_always} always-on Linears ({self.be.always_label}) train all run")
        if where == "ram":
            try:
                import psutil
                avail = psutil.virtual_memory().available / 1e9
                if avail < 10:
                    logger.warning(f"[finetune] system RAM is tight after the master ({avail:.0f} GB left) - "
                                   f"FIZGIG_FT_MASTER=disk keeps the master on disk instead")
            except Exception:
                pass
        n_blocks = self.be.cycle_len()
        logger.info(f"[finetune] planning with {torch.cuda.memory_allocated() / 1e9:.2f} GB allocated, "
                    f"{plannable_free_vram():.2f} GB free")
        if batch_gb:                   # Batch size: the pictures past the first, planned off the free memory
            logger.info(f"[finetune] {batch_gb:.1f} GB kept for the batch's pictures past the first")
        # the optimizer (#312): one a fine-tune can use (incl. CMuon), else Adafactor; a backend that
        # plans its own windows (MiniMax H3's calibration) keeps Adafactor, the state its plan is measured with
        import inspect
        opt = ft_optimizer(optimizer_type)
        if opt != str(optimizer_type or "").strip().lower() and str(optimizer_type or "").strip().lower() != "cmuon":
            logger.warning(f"[finetune] {optimizer_type} is a LoRA optimizer - a fine-tune can't use it, so this one "
                           f"trains with Adafactor")
        can_plan = getattr(self.be, "plans_optimizer_state", False)
        if not can_plan:
            params = inspect.signature(self.be.plan).parameters
            can_plan = "state_factor" in params or "opt_state" in params
        if opt != "adafactor" and not can_plan:
            logger.warning(f"[finetune] {desc.display_name}'s fine-tune plans its memory for Adafactor - training "
                           f"with Adafactor, not {opt}")
            opt = "adafactor"
        if opt != "adafactor":
            try:                               # built once here, so a missing package says so before the first step
                ft.make_optimizer([torch.zeros(8, device=device, requires_grad=True)], lr, opt)
            except Exception as e:
                logger.warning(f"[finetune] {opt} could not be built ({type(e).__name__}: {e}) - training with "
                               f"Adafactor")
                opt = "adafactor"
        self.opt = self.opt_kind = opt
        if FT_OPTIMIZERS[opt]:
            logger.info(f"[finetune] {opt}: windows planned with its optimizer state (+{FT_OPTIMIZERS[opt]:g} GB per "
                        f"GB of trained weights)")
        windows, stream, why, usable = self.be.plan(
            plannable_free_vram() - batch_gb, allow_stream=os.environ.get("FIZGIG_NO_FT_STREAM") != "1", mp=mp,
            max_parts=max_parts, held_grads=held_grads, state_factor=FT_OPTIMIZERS[opt])
        for line in why:
            logger.info(f"[finetune] {line}")
        if windows is None:
            raise RuntimeError(f"[finetune] ~{usable:.1f} GB of usable VRAM is below what the fine-tune needs even "
                               f"with depth-split windows and streamed blocks. Close other GPU apps, or train a LoRA.")
        self.sched = ft.schedule(windows, n_blocks, rotate_every=max(1, int(rotate_every)),
                                 start_window=int(start_window))
        self.cycle = self.sched.cycle_epochs
        self.epochs = max(1, int(rotations)) * self.cycle
        self.save_every = max(1, int(save_every_rotations)) * self.cycle
        self.epochs_done = int(epochs_done)
        self.streamer = getattr(self.be, "streamer", None) or (True if stream else None)
        driver.ft_cycle(self.cycle, self.epochs_done, self.epochs)
        self.fused = ft.FusedSteps(lr, opt) if fused else None
        self.opt_label = ("per-parameter " if fused else "") + (
            opt if opt != "adafactor" else ft.make_optimizer([torch.zeros(1)], lr)[1]) + " (fine-tune)"
        logger.info(f"[finetune] FULL FINE-TUNE - {self.sched.describe()}")
        logger.info(f"[finetune] {rotations} rotation(s) of {self.cycle} epoch(s) = {self.epochs} epochs; checkpoint"
                    f" + preview every {save_every_rotations} rotation(s) = every {self.save_every} epochs "
                    f"(epochs {', '.join(str(e + self.epochs_done) for e in range(self.save_every, self.epochs + 1, self.save_every)[:6])}"
                    f"{' ...' if self.epochs // self.save_every > 6 else ''}); never mid-rotation")
        self._pause_noted = False

    def rotation_done(self, done):
        return done % self.cycle == 0

    def note_pause(self, done):
        if not self._pause_noted:
            nxt = (done // self.cycle + 1) * self.cycle
            logger.info(f"[pause] requested - finishing this rotation first (a checkpoint is only ever a whole "
                        f"rotation): pausing after epoch {nxt + self.epochs_done}")
            self._pause_noted = True

    def needs_window(self, epoch):
        """A new window this epoch - or the same one after a save parked it."""
        return list(self.sched.active_at(epoch)) != list(self.be.active)

    def enter(self, epoch):
        """The epoch's window trainable, with a fresh optimizer (the old one's state belonged to the outgoing
        weights; the caller has dropped it). Returns (params, optimizer); the optimizer is None under
        free-each-gradient."""
        want = self.sched.active_at(epoch)
        if self.fused is not None:
            self.fused.detach()
        gc.collect()
        torch.cuda.empty_cache()
        n = self.be.rotate(want)
        torch.cuda.reset_peak_memory_stats()
        params = self.be.trainable_params()
        logger.info(f"[finetune] epoch {epoch + 1 + self.epochs_done}: window {self.sched.window_at(epoch) + 1}/"
                    f"{self.sched.n_windows} {want} - "
                    f"{n} Linears trainable, "
                    f"{sum(p.numel() for p in params) / 1e9:.2f}B parameters")
        chunks = None
        if self.opt_kind == "cmuon":       # the fused weights (QKV, gate+up, AdaLN) step part by part
            from fizgig.training.cmuon import chunk_plan
            named = self.be.trainable_named()
            by_name = chunk_plan(named)
            chunks = {w: by_name[k] for k, w in named if k in by_name}
            logger.info(f"[finetune] CMuon: {len(chunks)} of {len(named)} weights fused - each part steps on its own"
                        + (f" (e.g. {next(iter(by_name))} in {next(iter(by_name.values()))})" if by_name else ""))
        if self.fused is not None:
            self.fused.attach(params, chunks)
            return params, None
        return params, self.ft.make_optimizer(params, self.lr, self.opt, chunks)[0]

    def park(self):
        """Everything back to NF4 with the master complete - before a save, a preview, or the end."""
        if self.fused is not None:
            self.fused.detach()
        gc.collect()
        self.be.park()
        gc.collect()
        torch.cuda.empty_cache()

    def save(self, path, epoch):
        n_ep = epoch + self.epochs_done
        meta = {"fizgig_finetune": f"{self.desc.key}-rotation", "fizgig_source_base": os.path.basename(self.src),
                "fizgig_next_start_window": str(self.sched.window_at(epoch)), "fizgig_ft_n_windows":
                str(self.sched.n_windows), "fizgig_ft_epochs_done": str(n_ep), "modelspec.architecture":
                self.desc.modelspec_arch if hasattr(self.desc, "modelspec_arch") else self.desc.key}
        logger.info(f"[finetune] saving the full checkpoint at epoch {n_ep} -> {os.path.basename(path)} "
                    f"(~{os.path.getsize(self.src) / 1e9:.0f} GB; training waits for it)")
        replaced, total = self.be.save(path, meta)
        logger.info(f"[save] {path} ({replaced}{'/' + str(total) if total else ''} tensors trained)")


def _check_timestep_spread(desc, driver):
    """--timestep_spread (the timestep_spread family option): a preset this family offers, else stop before any model
    loads; a non-Default one says so in one line (fizgig.training.timestep_spread)."""
    raw = driver.options.get("timestep_spread")
    if not raw:
        return
    from fizgig.training import timestep_spread as TS
    try:
        k = TS.key(raw)
    except ValueError as e:
        raise RuntimeError(f"Timestep focus: {e}") from None
    offered = tuple(desc.timestep_spread or ()) or ("default",)
    if k not in offered:
        raise RuntimeError(f"{desc.display_name} has no Timestep focus '{TS.LABELS[k]}'"
                           + (f" (it offers {', '.join(TS.LABELS[x] for x in offered)})" if len(offered) > 1 else
                              " - drop --timestep_spread") + ".")
    driver.options["timestep_spread"] = k
    if k != "default":
        logger.info(f"Timestep focus: {TS.LABELS[k]}")


def _groups_text(validator):
    """The log's "groups [g1 0.1234, g2 0.1301]  " for a check with 2 or 3 validation groups, else nothing."""
    gs = getattr(validator, "last_groups", None) or []
    return ("groups [" + ", ".join(f"g{i + 1} {x:.4f}" if x is not None else f"g{i + 1} -" for i, x in enumerate(gs))
            + "]  ") if gs else ""


def _baseline(validator, adaptive, datasets, steplog, step, epoch, run):
    """The step-0 validation baseline (see train_family): -> True when it ran. run() -> (result, failed) as
    val_loss.run_or_skip. A failed check is never fatal: the run goes on, the per-epoch checks as before."""
    if not validator.prefill(datasets):
        logger.info("[validation] baseline skipped: not every validation image could be read from the cache yet")
        return False
    r, failed = run()
    if failed or r is None:
        return False
    v, per_t, sec = r
    steplog.add_validation(step, epoch, v, per_t, sec, seg=validator.seg, groups=getattr(validator, "last_groups", None))
    logger.info(f"[validation] step {step} (baseline): loss {v:.5f}  "
                f"[{', '.join(f't{t:.2f} {x:.4f}' for t, x in zip(validator.ts, per_t))}]  "
                f"{_groups_text(validator)}{len(validator.batches)} image(s), {sec:.1f}s")
    if adaptive is not None:
        adaptive.set_baseline(v)
    return True


def train_family(family, dit_path, dataset_config, *args, **kwargs):
    """Train (_train_family). However the run ends - finished, Save & stop, an error - the pictures the validation
    hold-out set aside go back to the dataset (its list emptied: training/holdout.py). Nothing was moved or copied,
    so they never left their folder; a run killed outright leaves the list, which the next Start writes afresh."""
    try:
        return _train_family(family, dit_path, dataset_config, *args, **kwargs)
    finally:
        from fizgig.training import perf_watch as _perf_watch
        _perf_watch.finish()                 # the readout's summary: the log and the run card
        _give_back_holdout(dataset_config)
        from fizgig.modules.int8_train import set_rotated_backward
        set_rotated_backward(False)          # this run's own (an in-process run after it starts exact again)


def _give_back_holdout(dataset_config):
    try:
        import toml
        hfile = ((toml.load(dataset_config).get("general") or {}).get("holdout_file")
                 if dataset_config and os.path.isfile(dataset_config) else None)
        if hfile:
            from fizgig.training import holdout as _holdout
            names = _holdout.give_back(hfile)
            if names:
                logger.info(f"[validation] hold-out: the {len(names)} set-aside picture(s) are back in the dataset")
    except Exception:                    # never in the way of the run's own result
        logger.debug("[validation] could not empty the hold-out list", exc_info=True)


def _test_vram_cap(device):
    """(GB, from step) for FIZGIG_TEST_VRAM_CAP_GB / FIZGIG_TEST_VRAM_CAP_AT_STEP (the out-of-memory recovery's
    tests), else None. A cap from step 0 applies at once."""
    raw = os.environ.get("FIZGIG_TEST_VRAM_CAP_GB", "").strip()
    if not raw or torch.device(device).type != "cuda" or not torch.cuda.is_available():
        return None
    try:
        gb, at = float(raw), int(os.environ.get("FIZGIG_TEST_VRAM_CAP_AT_STEP", "0") or 0)
    except ValueError:
        return None
    if at <= 0:
        _apply_test_vram_cap(gb, 0)
        return None
    return gb, at


def _apply_test_vram_cap(gb, at):
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    torch.cuda.empty_cache()                 # the cached blocks go, so the cap bites on the next allocations
    torch.cuda.set_per_process_memory_fraction(max(0.01, min(1.0, gb * 1024 ** 3 / total)))
    logger.warning(f"[test] VRAM capped at {gb:g} GB from step {at} (FIZGIG_TEST_VRAM_CAP_GB) - a test setting")


def _reg_limit(group, per_epoch, say=False):
    """A LoRA's regularisation set (dataset blocks marked is_reg): at most per_epoch of its pictures an epoch, a
    different handful each epoch (BucketBatchManager.limit). 0 = every one, as a fine-tune's set trains. The group's
    length follows, so the steps an epoch (and the run card's totals) count only what trains."""
    if not per_epoch:
        return
    for ds in getattr(group, "datasets", None) or []:
        if getattr(ds, "is_reg", False) and getattr(ds, "batch_manager", None) is not None:
            have = ds.batch_manager.limit(int(per_epoch))
            if say:
                logger.info(f"[reg] {have} regularisation picture(s); each epoch uses "
                            f"{min(int(per_epoch), have)} of them, a different handful each epoch")
    group.cumulative_sizes = group.cumsum(group.datasets)


def _train_family(family, dit_path, dataset_config, output_dir, output_name, *, network_dim=32, network_alpha=32,
                 preview_small_card_cap=0,
                 learning_rate=1e-4, max_train_epochs=16, save_every_n_epochs=1, save_until_epoch=0,
                 save_every_n_epochs_after=0, save_state=False,
                 save_state_on_train_end=False, keep_last_n_states=2, seed=42, precision="bf16",
                 training_adapter=None, training_adapter_strength=1.0,
                 context_lora_path=None, context_lora_strength=1.0, min_timestep=0.0, max_timestep=1.0,
                 speed_lora=None, speed_lora_strength=None, preview_lora=None, preview_lora_strength=1.0,
                 vae_path=None, te_path=None, sample_prompts=None, sample_every_n_epochs=0, sample_until_epoch=0,
                 sample_every_n_epochs_after=0, sample_width=None,
                 sample_height=None, sample_steps=None, sample_cfg_scale=None, sample_negative=None,
                 sample_at_first=False, sample_seed=42, sample_reference=None, sample_image=None,
                 sample_strengths=(), slider_pairs=False, slider_diff_weight=1.0, slider_prompts=None, slider_guidance=3.0,
                 slider_anchors=(), slider_anchor_weight=1.0,
                 train_blocks=None,
                 slider_bank=16, slider_bank_res=768,
                 metadata_title=None, metadata_author=None, metadata_description=None, metadata_license=None,
                 metadata_tags=None, metadata_trigger_phrase=None, metadata_thumbnail=None,
                 resume_state_dir=None, adaptive_lr=False, adaptive_lr_min=1e-4, adaptive_lr_max=2e-4,
                 adaptive_lr_on_val=True,
                 max_grad_norm=1.0, ema_decay=0.0, optimizer_type=None, optimizer_args="",
                 lr_scheduler="constant", lr_warmup_steps=0, lr_scheduler_num_cycles=1, lr_scheduler_power=1.0,
                 gradient_accumulation_steps=1, compile_blocks="auto", gradient_checkpointing="auto", blocks_to_swap=0, network_type="lora", lokr_factor=8,
                 log_per_image_loss=False, per_image_lr=False, auto_recaption=False, warmup_look_outliers=False,
                 validation_loss=False, validation_images=4, validation_timesteps=4, validation_seed=42,
                 validation_every_steps=0, validation_picked=None, validation_holdout=False, validation_groups=1,
                 int8_rotated_backward=False,
                 validation_early_stop=False, validation_patience=3, validation_min_delta=0.001,
                 best_checkpoint_mode="off", best_checkpoint_window=32, best_checkpoint_cooldown=100,
                 best_checkpoint_min_delta=0.005,
                 auto_reclaim_vram=True, reclaim_slowdown=1.5, reclaim_slow_steps=20, reclaim_warmup_steps=50,
                 reclaim_min_free_gb=vram_reclaim.RECLAIM_FREE_GB, reclaim_cooldown=200, reclaim_max_tries=3,
                 send_only_swap=True, send_only_force=False, background_loading=True,
                 training_maps=False, training_maps_images=3,
                 trigger_word=None, trigger_position="start", recaption_triggers=None, recaption_instruction=None,
                 recaption_instruction_detailed=None, recaption_task=None, recaption_task_detailed=None,
                 captioner=None, recaption_with=None, finetune=False, ft_rotations=10, ft_save_every_rotations=1, ft_rotate_every=1, ft_max_parts=0,
                 ft_start_window=0,
                 ft_epochs_done=0, ft_fused_backward=False, ft_optimizer="adafactor", reg_lr_multiplier=0.2, reg_per_epoch=0,
                 preview_checkpoint=None,
                 preview_checkpoint_cache="auto", preview_int8=False, family_options=None,
                 dop=False, dop_trigger=None, dop_class="", dop_weight=1.0, dop_every=1, dop_ft_samples=8,
                 lr_boost=None, vram_margin_gb=1.5, share_worker=None, masked_training=False, mask_floor=0.1, mask_prior=0.0, face_weight=1.0, face_area="face", face_cycle="1:0", face_until="0:0",
                 caption_dropout=0.0, stage_dataset_config=None, stage_until=0.3, stage_blend=0.1,
                 batch_size_auto=False):
    from fizgig.training.best_checkpoint import MODES as BEST_MODES
    best_checkpoint_mode = str(best_checkpoint_mode or "off").strip().lower()
    if best_checkpoint_mode not in BEST_MODES:
        raise ValueError(f"Unknown best checkpoint mode {best_checkpoint_mode!r}")
    if best_checkpoint_mode == "validation":
        validation_loss = True  # validation-based best can work without the early-stop checkbox
    desc = get_family(family)
    if desc is None or not desc.training_ready:
        raise RuntimeError(f"unknown or untrainable family {family!r}")
    _adam_research = str(optimizer_type or "").strip().lower() in (
        "research_lion32", "research_lion_me", "research_ademamix32", "research_ademamix_me")
    adam_final = (family_options or {}).get("geometry_adam_final")
    if adam_final:
        from fizgig.web.geometry_benchmark import ADAM_CASES
        recipe = ADAM_CASES.get(adam_final)
        if (not _adam_research or not recipe or recipe[0]!=int(network_dim)
                or recipe[1]!=str(optimizer_type).lower() or float(recipe[2])!=float(learning_rate)
                or int(network_alpha)!=int(network_dim) or int(max_train_epochs)!=3
                or precision!="int8" or int(blocks_to_swap)!=26 or float(ema_decay)!=.98
                or int(gradient_accumulation_steps)!=1 or float(max_grad_norm)!=1.
                or not validation_loss or not validation_holdout or not sample_prompts
                or adaptive_lr or per_image_lr or resume_state_dir or lr_scheduler!="constant"
                or str(optimizer_args).strip()!="weight_decay=0.01"
                or str((family_options or {}).get("geometry_park_vae"))!="1"
                or str((family_options or {}).get("geometry_optimizer_timing"))!="1"):
            raise ValueError("Adam validation requires exact fixed queue recipe")
        from pathlib import Path as AdamPath
        from fizgig.web.adam_contract import freeze,digest,update_batch_digest,effective_recipe,validation_digest
        import toml as adam_toml
        contract_path=AdamPath(output_dir).parent/"adam-input-contract.json"
        with contract_path.open(encoding="utf8") as stream:
            frozen_adam=json.load(stream)
        actual_recipe=effective_recipe(locals())
        if actual_recipe!=frozen_adam.get("recipe"):
            raise RuntimeError("Adam frozen effective validation or preview recipe changed; requeue comparison")
        cfg=adam_toml.load(dataset_config)
        if any(not ds.get("image_directory") or AdamPath(ds["image_directory"]).resolve()!=AdamPath(frozen_adam["folder"]).resolve() for ds in cfg.get("datasets",[])) or not cfg.get("datasets"):
            raise RuntimeError("Adam research dataset path changed")
        from fizgig.training.holdout import read as read_holdout
        held=read_holdout(cfg.get("general",{}).get("holdout_file"))["paths"]
        models=dict(dit=dit_path,vae=vae_path,text_encoder=te_path,training_adapter=training_adapter,
                    speed_lora=speed_lora,preview_lora=preview_lora,context_lora_path=context_lora_path,
                    preview_checkpoint=preview_checkpoint)
        if freeze(frozen_adam["folder"],models,held,recipe=actual_recipe)!=frozen_adam:
            raise RuntimeError("Adam frozen dataset, caption, model or holdout changed; requeue comparison")
        adam_contract_digest=digest(frozen_adam)
    if _adam_research:
        # Initial trainer experiment: fixed placement and explicit memory settings.
        # Shared slabs must never be relocated or rebound during training.
        if (desc.key != "krea2" or finetune or str(network_type).lower() != "lora"
                or train_blocks or slider_pairs or slider_prompts or dop or share_worker is not None
                or batch_size_auto or precision not in ("bf16", "int8")
                or blocks_to_swap < 0 or compile_blocks != "off" or auto_reclaim_vram
                or int8_rotated_backward or str((family_options or {}).get("training_method") or "").strip().lower() not in ("", "standard")):
            raise ValueError("Adam research needs plain Krea 2 LoRA, fixed BF16/INT8 placement and swap, "
                             "compile off, auto batch/reclaim off, standard training only")
    _meta_t0 = time.time()                     # the saved LoRA's training time (training_metadata)
    _meta_best = [None, None]                  # best validation loss and its epoch, with or without early stop
    validate_output_name(output_name)          # before any model loads, not at the first save an epoch in (#70)
    # none given: a LoRA trains with AdamW, a fine-tune with Adafactor (#312). Fine-tune > Optimizer
    # (--ft_optimizer, including CMuon) wins when it is a real fine-tune optimizer other than the
    # default; otherwise --optimizer_type is used when a fine-tune can run it (AdamW8bit, …).
    # A leftover LoRA name (PoLoRA, Muon, Prodigy, Automagic) maps to Adafactor.
    if finetune:
        from fizgig.training.optimizers import FT_OPTIMIZERS, ft_optimizer as _ft_name
        fo = str(ft_optimizer or "").strip().lower() or "adafactor"
        ot = str(optimizer_type or "").strip().lower()
        if fo in FT_OPTIMIZERS and fo != "adafactor":
            ft_optimizer_type = fo
        elif ot in FT_OPTIMIZERS:
            ft_optimizer_type = ot
        else:
            ft_optimizer_type = _ft_name(ot or fo)
        optimizer_type = optimizer_type or "adamw"
    else:
        ft_optimizer_type, optimizer_type = "adafactor", optimizer_type or "adamw"
    if context_lora_path and finetune:
        raise RuntimeError("A Context LoRA trains a LoRA on top of another one; a fine-tune trains the base model "
                           "itself, so the two don't combine. Drop --context_lora_path.")
    vesper_case = (family_options or {}).get("vesper_case")
    vesper_profile = (family_options or {}).get("vesper_profile", "full")
    vesper_trace = vesper_profile == "trace"
    vesper_block27 = vesper_profile == "block27"
    vesper_short = vesper_profile in ("short","trace","block27")
    vesper_initial, vesper_previous = None, set(range(28))
    vesper_resume = None
    if vesper_case:
        from fizgig.training import vesper, vesper_checkpoint as vc
        from fizgig.web import optimizer_match as vm
        from fizgig.training.optimizers import parse_optimizer_args
        vesper.verify_sources()
        expected = vesper.COMPACT_ARGS if vesper_case in vesper.COMPACT_CASES else "magnitude_scale=3 research_r13=legacy"
        if (vesper_case not in vesper.CASES or vesper_profile not in ("short", "full", "trace", "block27")
                or (vesper_block27 and (vesper_case != vesper.FULL or precision != "int8" or int8_rotated_backward or int(blocks_to_swap) != 22))
                or (vesper_short and vesper_case not in vesper.COMPACT_CASES) or desc.key != "krea2" or finetune
                or (resume_state_dir and (vesper_case not in vesper.COMPACT_CASES or vesper_trace or vesper_block27))
                or int(network_dim) != 32 or int(network_alpha) != 32 or int(seed) != 42
                or int(max_train_epochs) != 6 or float(learning_rate) != .005 or float(ema_decay) != .98
                or int(gradient_accumulation_steps) != 1 or adaptive_lr or per_image_lr or validation_early_stop
                or not validation_loss or lr_scheduler != "constant" or str(optimizer_type).lower() != "lora_tsd"
                or parse_optimizer_args(optimizer_args or "") != parse_optimizer_args(expected)
                or float(max_grad_norm) != (0. if vesper_case in vesper.COMPACT_CASES else 1.)):
            raise RuntimeError("Vesper requires the exact research recipe")
        if resume_state_dir:
            vesper_resume = vc.read(resume_state_dir,output_dir,vesper_case,vesper_profile)
        if vesper_case == vesper.FAST and not vesper_trace:
            vesper_reference = vesper.require_fast_gate(output_dir)
        vesper_rows, vesper_val = [], []
        vesper_initial, vesper_previous = None, set(range(28))
    geometry_fit_steps = int((family_options or {}).get("geometry_feasibility_steps", 0) or 0)
    geometry_timing = str((family_options or {}).get("geometry_optimizer_timing", "")) == "1"
    soap_final = str((family_options or {}).get("geometry_soap_final", "") or "")
    if soap_final:
        from fizgig.web.geometry_benchmark import SOAP_CASES
        recipe = next((r for r in SOAP_CASES if r[0] == soap_final), None)
        if (recipe is None or desc.key != "krea2" or finetune or share_worker or resume_state_dir
                or str(optimizer_type).lower() != "soap" or float(learning_rate) != float(recipe[2])
                or sorted((optimizer_args or "").split()) != sorted(recipe[3].split())
                or int(network_dim) != 32 or int(network_alpha) != 32 or int(max_train_epochs) != 5
                or int(blocks_to_swap) != 22 or int(gradient_accumulation_steps) != 1
                or precision != "int8" or float(ema_decay) != .98 or not geometry_timing
                or adaptive_lr or per_image_lr or auto_recaption or validation_early_stop):
            raise ValueError("Invalid fixed SOAP final comparison recipe")
    geometry_updates = 0
    memory_mode = str((family_options or {}).get("geometry_memory_phase", "off")).lower()
    activation_mib = int((family_options or {}).get("geometry_activation_mib", 0) or 0)
    host_floor_mib = int((family_options or {}).get("geometry_host_floor_mib", 6144) or 6144)
    activation_mode = str((family_options or {}).get("geometry_activation_mode", "sync"))
    if activation_mode not in ("sync", "async") or (activation_mode == "async" and not activation_mib):
        raise ValueError("invalid activation transfer mode")
    memory_h2d = str((family_options or {}).get("geometry_memory_require_h2d", "0")) == "1"
    pair_case = str((family_options or {}).get("geometry_memory_pair", "") or "")
    fixed_case = str((family_options or {}).get("geometry_fixed_probe", "") or "")
    if memory_mode not in ("off", "passive", "peaks") or not 0 <= activation_mib <= 4096 or host_floor_mib < 1024:
        raise ValueError("invalid geometry memory options")
    memory_research = memory_mode != "off" or activation_mib > 0 or memory_h2d
    memory_fit = memory_research and geometry_fit_steps == 20 and str(optimizer_type).lower() == "muon_me"
    if geometry_fit_steps and ((not memory_fit and (geometry_fit_steps != 50 or str(optimizer_type).lower() not in ("polora", "lora_tsd"))) or desc.key != "krea2" or finetune
                               or share_worker
                               or int(network_dim) not in (16, 32, 64) or int(network_alpha) != int(network_dim)
                               or int(max_train_epochs) != 1
                               or int(gradient_accumulation_steps) != 1 or resume_state_dir):
        raise ValueError("Geometry feasibility requires fresh rank 16/32/64 Krea 2 PoLoRA or LoRA-TSD, alpha=rank, one epoch, accumulation 1.")
    from fizgig.training.backward_suite import (UPDATE_CASES, QUALITY_CASES, EARLY_CLEAR_CASES,
        FULL_QUALITY_CASES, choose_updates, choose_full_quality, forward_gradient_inventory)
    full_quality_case = str((family_options or {}).get("geometry_full_quality", "") or "")
    full_quality = bool(full_quality_case)
    quality_memory = pair_case in QUALITY_CASES
    from fizgig.web.memory_benchmark import HIGHRES_CASES, CLOSEOUT_CASES, highres_bucket_ok, quality_recipe, quality_state_ok, quality_combined
    highres = HIGHRES_CASES.get(full_quality_case)
    me_recipe = quality_recipe(full_quality_case)
    expected_quality_optimizer = me_recipe[0] if me_recipe else 'muon_me'
    expected_quality_class = me_recipe[3] if me_recipe else 'MuonME'
    if me_recipe and (float(learning_rate) != float(me_recipe[1])
                      or sorted((optimizer_args or '').split()) != sorted(me_recipe[2].split())):
        raise ValueError("ME research requires the exact queued optimizer recipe")
    park_option = str((family_options or {}).get("geometry_park_vae", ""))
    if highres and park_option not in ("0", "1"):
        raise ValueError("Requeue 1 MP epoch safety v3 with an explicit VAE residency setting")
    park_vae = bool((highres or adam_final) and park_option == "1")
    quality_rank, quality_swap, quality_arm = highres or (64, 21, "combined" if full_quality_case == "r9q-combined21" else "control")
    quality_epochs = 2 if quality_arm == "preflight" else 5
    closeout = full_quality_case in CLOSEOUT_CASES
    early_gradient_clear = pair_case in EARLY_CLEAR_CASES or (full_quality and quality_combined(full_quality_case))
    if full_quality and (full_quality_case not in FULL_QUALITY_CASES or pair_case or fixed_case or memory_research
                         or geometry_fit_steps or geometry_timing or desc.key != "krea2" or precision != "int8"
                         or int8_rotated_backward or str(optimizer_type).lower() != expected_quality_optimizer
                         or int(network_dim) != quality_rank or int(network_alpha) != quality_rank or int(blocks_to_swap) != quality_swap
                         or int(max_train_epochs) != quality_epochs or resume_state_dir or finetune
                         or (highres and (str(ema_decay) != "0.98" or int(gradient_accumulation_steps) != 1))):
        raise ValueError("invalid full-quality FP32 research configuration")
    if pair_case and (not memory_fit or pair_case not in ("pair-fp32-control", "pair-fp32-repeat", "pair-bf16", "pair-int8-64", "pair-splitmax-64", "pair-activation-sync", "pair-activation-async", *UPDATE_CASES)):
        raise ValueError("paired correctness requires the fixed memory research queue")
    from fizgig.training.backward_suite import SUITE_NAMES
    if fixed_case and (pair_case or not memory_fit or fixed_case not in ("fixed-control", "fixed-repeat", "fixed-sync", "fixed-async", "profile-control", "profile-async", *SUITE_NAMES)
                       or activation_mib != (512 if fixed_case in ("fixed-sync", "fixed-async", "profile-async") else 0)):
        raise ValueError("invalid fixed-state backward diagnostic configuration")
    if (activation_mode == "async") != (pair_case == "pair-activation-async" or fixed_case in ("fixed-async", "profile-async")):
        raise ValueError("async activation is restricted to research arms")
    suite_features = ()
    if full_quality:
        suite_features = choose_full_quality(full_quality_case, output_dir, park_vae=park_vae if highres else None)
    if pair_case in UPDATE_CASES:
        if int8_rotated_backward or precision != "int8" or int(network_dim) != 64 or activation_mib:
            raise ValueError("Round 9 requires ordinary INT8, rank64 and no activation offload")
        suite_features = choose_updates(pair_case, output_dir, blocks_to_swap)
        logger.info("[geometry-suite] %s selected=%s", pair_case, list(suite_features))
    if fixed_case in SUITE_NAMES:
        if int8_rotated_backward or int(blocks_to_swap) != (15 if fixed_case == "suite-swap15" else 16 if fixed_case in ("suite-swap16", "suite-followup16") else 18):
            raise ValueError("Backward suite requires matched swap and ordinary INT8 backward")
        from fizgig.training.backward_suite import choose
        suite_features = choose(fixed_case, output_dir)
        logger.info("[geometry-suite] %s selected=%s", fixed_case, list(suite_features))
    driver = desc.load_driver()
    driver.set_options({k:v for k,v in (family_options or {}).items() if k not in ("geometry_feasibility_steps", "geometry_optimizer_timing", "geometry_memory_phase", "geometry_activation_mib", "geometry_host_floor_mib", "geometry_memory_require_h2d", "geometry_memory_pair", "geometry_activation_mode", "geometry_fixed_probe", "geometry_full_quality", "geometry_park_vae", "vesper_case", "vesper_profile", "geometry_soap_final", "geometry_adam_final")})      # before the data: an option may shape the dataset
    _method = str((family_options or {}).get("training_method", "") or "").strip()
    if desc.key == "krea2" and _method and not getattr(driver, "global_replay", False):
        # a method from the test build that was not kept (Blockwise flow, Residual-path hybrid): train Standard
        logger.warning(f"[selective-replay] training method {_method!r} is no longer offered; training with "
                       "Standard instead.")
        driver.options.pop("training_method", None)
    global_replay = bool(desc.key == "krea2" and getattr(driver, "global_replay", False))
    selective_global_replay = bool(global_replay and getattr(driver, "selective_global_replay", False))
    if vesper_case:
        if not global_replay or selective_global_replay != vm.selective_arm(vesper_case):
            raise RuntimeError("Vesper requires the scheduled Global Replay mode")
        driver._vesper_input_audit = True
        driver._vesper_trace_enabled = vesper_trace
        driver._vesper_block27_enabled = vesper_block27
    if (memory_research or full_quality) and (desc.key != "krea2" or global_replay or finetune or slider_pairs or slider_prompts or dop or share_worker is not None or str(network_type).lower() != "lora" or train_blocks or int(gradient_accumulation_steps) != 1):
        raise ValueError("memory research requires standard unrestricted Krea 2 LoRA, accumulation 1, no DOP or helper")
    if _adam_research and global_replay:
        raise ValueError("Adam research first trainer test excludes Global Replay")
    if global_replay:
        unsupported = []
        if str(network_type or "lora").lower() != "lora":
            unsupported.append("Network Type must be standard LoRA (not LoKR)")
        if finetune:
            unsupported.append("fine-tuning")
        if slider_pairs or slider_prompts:
            unsupported.append("slider training")
        if dop:
            unsupported.append("DOP")
        if int8_rotated_backward:
            unsupported.append("rotated INT8 backward")
        # Training Maps run separate no-grad inference forwards at epoch boundaries, not through the
        # block-local training backward. Their loss/effect/trigger-attention maps work with Global Replay.
        if share_worker is not None:
            unsupported.append("shared/helper training")
        if unsupported:
            raise RuntimeError("Krea 2 Global replay needs a plain batch-1 LoRA run; unsupported: "
                               + ", ".join(unsupported) + ".")
        if compile_blocks not in (None, "", "off", "Off"):
            logger.info("[global-replay] torch.compile is off: this method replays individual blocks.")
        if gradient_checkpointing not in (False, "off", "Off", "0"):
            logger.info("[global-replay] gradient checkpointing is off: block replay already bounds live "
                        "activations.")
    _check_timestep_spread(desc, driver)
    if train_blocks:
        train_blocks = driver.expand_train_blocks(train_blocks)
    arch = desc.arch_id
    state_arch = f"{arch}:selective-global-replay-v1" if global_replay else arch   # the test build's tag: its states resume
    speed_desc = desc.preview_speed() if speed_lora else None
    if speed_lora and speed_desc is None:
        logger.warning(f"[sample] {desc.display_name} declares no preview speed LoRA - ignoring --speed_lora")
        speed_lora = None
    # no strength given = the family's preview strength (launch.py leaves the flag out at that default: MOSS-Image 0.6,
    # Krea 2 0.7), not the speed LoRA's own (1.0) - which previews used to get
    if speed_desc is not None and speed_lora_strength is None:
        speed_lora_strength = (desc.preview_speed_defaults() or (0, 0))[1] or speed_desc.strength
    # strength 0: previews render without it, and it loads at the first preview a live change asks it for
    speed_idle = speed_desc is not None and speed_lora_strength is not None and speed_lora_strength <= 0
    if speed_idle:
        logger.info(f"[sample] {speed_desc.name} at strength 0 - previews render without it until a strength is "
                    "asked for")
    # --speed_lora on its own means the turbo's own recipe (strength, steps); the GUI passes its Samples-tab values
    asked_steps, asked_cfg = sample_steps, sample_cfg_scale   # a preview checkpoint takes these when given
    sample_steps = sample_steps or (speed_desc.settings.steps if speed_desc and not speed_idle else desc.preview_steps)
    sample_cfg_scale = desc.preview_cfg if sample_cfg_scale is None else sample_cfg_scale
    sample_width = sample_width or desc.preview_width
    sample_height = sample_height or desc.preview_height
    lowmem = _small_card_previews()
    # Krea 2 always (#123); another model only when its Faster, smaller previews tick asks (#309)
    canvas_cap = int(getattr(desc, "preview_small_card_cap", 0) or preview_small_card_cap or 0) if lowmem else 0
    small_from = None                 # the size asked for when the previews render smaller (the gallery says so)
    if canvas_cap and max(sample_width, sample_height) > canvas_cap:
        if not getattr(desc, "preview_small_card_cap", 0):    # the tick's choice (MOSS-Image), not Krea 2's own cap
            small_from = (sample_width, sample_height)
        sample_width, sample_height = _cap_canvas(sample_width, sample_height, canvas_cap)
        logger.info(f"[preview] card under 20 GB: preview canvas capped to {sample_width}x{sample_height} and the "
                    f"DiT parks on CPU for the decode (#123). FIZGIG_PREVIEW_LOWMEM=0 turns this off.")
    elif lowmem:
        logger.info("[preview] card under 20 GB: the DiT parks on CPU for the decode. FIZGIG_PREVIEW_LOWMEM=0 turns "
                    "this off.")
    device = torch.device("cuda")
    quant.apply_vram_cap()          # FIZGIG_SIM_VRAM_GB: behave like a smaller card
    activation_preflight = None
    if activation_mode == "async":
        from fizgig.training.activation_async import cuda_preflight
        activation_preflight = cuda_preflight(device)
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        logger.info("[geometry-activation-preflight] %s", json.dumps(activation_preflight))
    if pair_case or fixed_case or full_quality or vesper_case:
        # Dataset blueprint draws its shuffle seed from Python random, not torch.
        import numpy as np
        random.seed(int(seed))
        np.random.seed(int(seed))
    torch.manual_seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    # ---- sliders: a signed dial, trained at +1 and -1 ------------------------------------------------
    slider_prompts = _prompt_texts(slider_prompts)     # as typed (the launch's space before a "-" goes)
    slider = bool(slider_pairs or slider_prompts)
    if slider:
        if not desc.slider_training:
            raise RuntimeError(f"{desc.display_name} does not offer slider training")
        if slider_pairs and slider_prompts:
            raise RuntimeError("[slider] image pairs and prompt pairs are two different sliders - pick one")
        if slider_prompts and (len(slider_prompts) != 3 or not all(str(x).strip() for x in slider_prompts[1:])):
            raise RuntimeError("[slider] prompt pairs need NEUTRAL POSITIVE NEGATIVE (the two poles non-empty)")
        if network_type != "lora":
            logger.info("[slider] network type %s -> LoRA: a slider is a plain LoRA whose strength is the dial",
                        network_type)
            network_type = "lora"
        if adaptive_lr or ema_decay or log_per_image_loss or per_image_lr or auto_recaption or warmup_look_outliers:
            logger.info("[slider] adaptive LR, weight averaging and the per-image loss watch are off: they assume "
                        "one target per image, and a slider step has two")
        adaptive_lr, ema_decay = False, 0.0
        log_per_image_loss = per_image_lr = auto_recaption = warmup_look_outliers = False
        if slider_pairs:
            logger.info("[slider] IMAGE-PAIR SLIDER: the adapter trains at +1 toward each image and at -1 toward "
                        "its pair (difference weight %g)", float(slider_diff_weight))
        else:
            logger.info("[slider] PROMPT-PAIR SLIDER: base '%s' | +1 -> '%s' | -1 -> '%s' (guidance %g)",
                        *slider_prompts, float(slider_guidance))
            slider_anchors = _anchor_lines(slider_anchors)
            if slider_anchors:
                logger.info("[slider] %d anchor prompt(s), one a step in turn, weight %g - the dial leaves them "
                            "as the model has them: %s", len(slider_anchors), float(slider_anchor_weight),
                            " | ".join(slider_anchors))
            if not (te_path and vae_path):
                raise RuntimeError("[slider] prompt pairs need the text encoder and VAE paths")
            if str(slider_prompts[0]).strip():     # the dial is shown on the picture it was trained on
                # and on the first anchor, whose strip should barely move
                sample_prompts = [str(slider_prompts[0]).strip()] + slider_anchors[:1]
    else:
        slider_anchors = []

    # ---- full fine-tune (families/ft.py): the base model itself trains, a component window at a time -------------
    if finetune:
        if not desc.finetune:
            raise RuntimeError(f"{desc.display_name} does not offer a full fine-tune")
        if slider:
            raise RuntimeError("[finetune] a slider is a LoRA - untick Fine-tune or the slider")
        if resume_state_dir:
            raise RuntimeError("[finetune] a fine-tune continues from its saved checkpoint (the Model / --dit), not a "
                               "state folder")
        _why = driver.ft_source_unfit(dit_path)
        if _why:
            raise RuntimeError(f"[finetune] {os.path.basename(dit_path)} {_why}")
        if precision != "nf4" or blocks_to_swap:
            logger.info(f"[finetune] frozen base: NF4 (asked {precision}, swap {blocks_to_swap}) - the fine-tune "
                        f"trunk is always 4-bit, and blocks outside the window stream only if the plan needs it")
        precision, blocks_to_swap = "nf4", 0
        _off = [n for n, on in (("EMA", ema_decay), ("Adaptive LR", adaptive_lr), ("auto-recaption", auto_recaption),
                                ("torch.compile", str(compile_blocks).lower() in ("on", "outside")))
                if on]
        if _off:
            logger.info(f"[finetune] off for a fine-tune: {', '.join(_off)}")
        ema_decay, adaptive_lr, auto_recaption, compile_blocks = 0.0, False, False, "off"
        if ft_fused_backward and int(gradient_accumulation_steps or 1) > 1:
            logger.info("[finetune] free-each-gradient steps every parameter as its gradient lands - accumulation off")
            gradient_accumulation_steps = 1
        if lr_scheduler != "constant":
            logger.info(f"[finetune] LR scheduler {lr_scheduler} -> constant (the optimizer is rebuilt every window)")
            lr_scheduler = "constant"
        if ft_fused_backward and max_grad_norm:
            logger.info("[finetune] free-each-gradient: gradient clipping is off (it needs every gradient at once)")
            max_grad_norm = 0.0

    # ---- data ------------------------------------------------------------------------------------
    shared_epoch = Value("i", 0)
    # the face's own loss weight (the face detector's oval): anything but 1 (0 = the face not at all); stills only
    face_phase = {"on": True, "epoch": 0, "ended": False}   # Boost the face's cycle: this epoch boosted? (per epoch)
    try:                                   # --face_until E:S - the boost ends after epoch E or step S, whichever is
        _face_end = tuple(max(0, int(x)) for x in (str(face_until or "0:0").split(":") + ["0"])[:2])   # sooner; 0 = none
    except ValueError:
        raise RuntimeError(f"--face_until {face_until!r}: give it as EPOCH:STEP, e.g. 12:600 (0 = no limit)") from None
    try:                                   # --face_cycle N:M - N boosted epochs, then M normal ones
        _face_cyc = tuple(max(0, int(x)) for x in str(face_cycle or "1:0").split(":")[:2])
        _face_cyc = (max(1, _face_cyc[0]), _face_cyc[1] if len(_face_cyc) > 1 else 0)
    except ValueError:
        raise RuntimeError(f"--face_cycle {face_cycle!r}: give it as N:M, e.g. 2:1") from None
    face_on = (face_weight is not None and float(face_weight) >= 0.0 and float(face_weight) != 1.0
               and not slider_prompts and desc.masked_training)
    if slider_prompts:
        user_config = {"general": {"resolution": [slider_bank_res, slider_bank_res]}}
        group = _SliderBank([None] * max(1, int(slider_bank)))    # filled once the DiT is loaded
    else:
        if not dataset_config:
            raise RuntimeError("--dataset_config is required (only a prompt-pair slider trains without a dataset)")
        user_config = load_user_config(dataset_config)
        if batch_size_auto:
            _apply_auto_batch(desc, driver, user_config, precision, blocks_to_swap, dict(
                dit=dit_path, slider=slider, finetune=finetune, dop=bool(dop), share=share_worker is not None,
                stage=bool(stage_dataset_config), mask_prior=bool(masked_training and mask_prior),
                lora=str(network_type).lower() == "lora", accumulation=int(gradient_accumulation_steps or 1) > 1,
                paired=any(d.get("control_directory") for d in user_config.get("datasets", []))))
        blueprint = BlueprintGenerator(ConfigSanitizer()).generate(user_config, argparse.Namespace(),
                                                                   architecture=arch)
        if masked_training:
            if not desc.masked_training:
                raise RuntimeError(f"{desc.display_name} has no masked training - drop --masked_training")
            from fizgig.dataset.image_dataset import ImageDataset
            ImageDataset.loss_masks = True      # each still with a photo-masklabel.png gets its mask (dataset/masks.py)
        from fizgig.dataset.image_dataset import ImageDataset as _ImageDataset
        # tag shuffle / caption dropout (dataset/tag_variants.py): picks seeded by the run's seed (resumes repeat them)
        _ImageDataset.variant_seed = int(seed)
        if face_on:
            from fizgig.dataset.image_dataset import ImageDataset
            ImageDataset.face_boost = float(face_weight)     # each still's largest face as an oval (Boost the face)
            from fizgig.dataset.masks import FACE_AREAS
            ImageDataset.face_area = face_area if face_area in FACE_AREAS else "face"
        group = generate_dataset_group_by_blueprint(blueprint.dataset_group, training=True,
                                                    num_timestep_buckets=None, shared_epoch=shared_epoch)
        from fizgig.dataset.tag_variants import summary as _tag_summary
        for _line in _tag_summary(group.datasets):
            logger.info(_line)
    if group.num_train_items == 0:
        raise RuntimeError("No training items - run the cache stages (families/cache.py) first.")
    # Validation hold-out (training/holdout.py): the pictures the run's list sets aside were left out of the dataset
    # before its cache was built, so they never train; their own cache (the cache folder's _fizgig_holdout/) is the
    # validation set, so validation measures pictures the LoRA has never seen
    val_keys, val_held, holdout_list = None, {}, None
    _hfile = (user_config.get("general") or {}).get("holdout_file") if not slider_prompts else None
    if _hfile:
        from fizgig.training import holdout as _holdout
        holdout_list = _holdout.read(_hfile)
        if not holdout_list.get("paths"):
            holdout_list = None
        elif slider or finetune:
            logger.info("[validation] hold-out is off: sliders and fine-tunes have no fixed validation loss")
            holdout_list = None
    if holdout_list:
        _hbp = BlueprintGenerator(ConfigSanitizer()).generate(user_config, argparse.Namespace(), architecture=arch,
                                                              holdout_only=True)
        _hgroup = generate_dataset_group_by_blueprint(_hbp.dataset_group, training=True, num_timestep_buckets=None,
                                                      shared_epoch=shared_epoch)
        for ds in _hgroup.datasets:
            for reso, items in ds.batch_manager.buckets.items():
                for it in items:
                    val_held.setdefault(str(it.item_key), (reso, it))
        names = holdout_list.get("names") or []
        if val_held:
            val_keys = sorted(val_held)
            validation_loss, validation_picked, validation_images = True, None, len(val_keys)
            logger.info(f"[validation] hold-out on: {len(val_held)} picture(s) set aside for the whole run, never "
                        f"trained - the validation loss measures pictures the LoRA hasn't seen: {', '.join(names)}")
        if len(val_held) < len(names):
            logger.warning(f"[validation] hold-out: {len(names) - len(val_held)} set-aside picture(s) have no "
                           "validation cache, so they are left out of training and validation alike")
    masked_images = 0
    if masked_training and slider_prompts:
        logger.info("[masks] a prompt-pair slider trains on pictures it makes itself: masked training is off")
        masked_training = False
    elif masked_training:
        masked_images = len({str(getattr(it, "mask_path", "")) for ds in group.datasets
                             for b in ds.batch_manager.buckets.values() for it in b if getattr(it, "mask_path", None)})
        logger.info(f"[masks] masked training: {masked_images} picture(s) with a mask, outside the mask counts "
                    f"x{float(mask_floor):g}")
    mask_prior = float(mask_prior or 0.0) if masked_training else 0.0
    if mask_prior and (slider or finetune):
        logger.info("[masks] keeping the model's own picture outside the mask needs a LoRA to switch off (not a "
                    "slider or a fine-tune): it's off for this run")
        mask_prior = 0.0
    elif mask_prior:
        logger.info(f"[masks] outside the mask, the LoRA is kept to the model's own picture at x{mask_prior:g} "
                    "(one extra forward a step, without the LoRA)")

    def _batch_loss(batch, latents):
        """Batch Size above 1: the step's pictures in one forward per caption shape. Each picture's caption dropout
        is drawn on its own; the loss is the pictures' mean, as their own steps would average."""
        n = latents.shape[0]
        if any(k.startswith("latents_control_") for k in batch):
            raise RuntimeError("Batch size above 1 trains plain pictures: an edit's before-images need batch 1")
        conds = []
        for i in range(n):
            one = {k: (v[i][None] if isinstance(v, list) and len(v) == n and torch.is_tensor(v[0]) else
                       v[i:i + 1] if torch.is_tensor(v) and v.dim() and v.shape[0] == n else
                       [v[i]] if isinstance(v, list) and len(v) == n else v) for k, v in batch.items()}
            c = driver.batch_cond(one, device)
            if uncond is not None and random.Random((global_step * 7919 + 17) * 31 + i).random() < caption_dropout:
                c = {**c, **{k: v.to(device) for k, v in uncond.items()}}
            conds.append(c)
        groups, whole = [], driver.stack_conds(conds)
        if whole is not None:
            groups = [(list(range(n)), whole)]
        else:
            shapes = {}
            for i, c in enumerate(conds):
                shapes.setdefault(tuple((k, tuple(v.shape)) for k, v in c.items() if torch.is_tensor(v)), []).append(i)
            groups = [(ix, driver.stack_conds([conds[i] for i in ix])) for ix in shapes.values()]
        lm = _loss_mask(batch)
        total, ts = 0.0, []
        per, raw, tpic = [None] * n, [None] * n, [None] * n      # each picture's own, in the batch's order
        for ix, cond in groups:
            sel = torch.tensor(ix, device=latents.device)
            l, info = driver.training_loss_batch(dit, latents.index_select(0, sel), cond, gen, min_t=min_timestep,
                                                 max_t=max_timestep,
                                                 loss_mask=None if lm is None else lm.index_select(0, sel.to(lm.device)))
            total = total + l * (len(ix) / n)
            ts.append(float(info.get("t", 0.5)))
            if info.get("per") is not None:
                for j, i in enumerate(ix):
                    per[i] = info["per"][j]
                    raw[i] = (info.get("per_raw") or [None] * len(ix))[j]
                    tpic[i] = (info.get("ts") or [info.get("t", 0.5)] * len(ix))[j]
        out = {"t": sum(ts) / len(ts)}
        if all(p is not None for p in per):
            out.update(per=torch.stack(per), ts=tpic,
                       **({"per_raw": raw} if all(r is not None for r in raw) else {}))
        return total, out

    def _loss_mask(batch):
        """The step's per-cell loss weights (masked training), or None: a picture without a mask trains as normal."""
        m = batch.get("loss_mask") if masked_training else None
        if face_on and any(_face_end) and _face_cyc[1] > 0 and not face_phase["ended"]:
            # with --face_until, the cycle runs in steps: the window (epoch E or step S, the sooner) splits into E
            # equal blocks (12 if no epoch is given) - an epoch each when they fit, so a big dataset whose S steps
            # are only a few epochs still gets its normal stretches between the boosted ones
            win = min(x for x in (_face_end[0] * steps_per_epoch, _face_end[1]) if x)
            unit = max(1, min(steps_per_epoch, win // (_face_end[0] or 12)))
            on = (global_step // unit) % (_face_cyc[0] + _face_cyc[1]) < _face_cyc[0]
            if on != face_phase.get("was"):
                face_phase["was"] = on
                face_phase.setdefault("said", []).append(   # said at the next epoch's start: mid-step it would land
                    f"[face boost] step {global_step} (epoch {face_phase['epoch'] + 1}): "     # on a progress-bar
                    + ("boosted" if on else "normal (no boost)")                                 # line, which the
                    + f" for {unit * (_face_cyc[0] if on else _face_cyc[1])} steps")            # app's log thins out
            face_phase["on"] = on
        f = batch.get("face_weight") if face_on and face_phase["on"] else None
        if f is not None and not face_phase["ended"] and ((_face_end[0] and face_phase["epoch"] >= _face_end[0])
                                                         or (_face_end[1] and global_step >= _face_end[1])):
            face_phase["ended"] = True       # its limit: from here on the run trains as if it were off
            face_phase.setdefault("said", []).append(f"[face boost] ends at step {global_step} (epoch "
                                                     f"{face_phase['epoch'] + 1}): the rest of the run trains without it")
        if face_phase["ended"]:
            f = None
        if m is None and f is None:
            return None
        from fizgig.dataset.masks import mask_weight
        w = mask_weight(m.to(device).float(), mask_floor) if m is not None else None
        if f is not None:                    # the face: x face_weight over its oval (0 = not at all), on top of the mask
            f = 1.0 + (float(face_weight) - 1.0) * f.to(device).float()
            w = f if w is None else w * f
        return w
    if slider_pairs:
        shared = _pair_slider_caption(user_config)
        if shared:                           # the dial is shown on what both ends of a pair have in common
            sample_prompts = [shared]
            logger.info("[slider] previews use the pairs' caption: '%s'", shared)
    if slider:
        driver.slider_setup(group)           # e.g. H3: still previews unless the pairs are clips
    bsz = max((int(getattr(ds, "batch_size", 1) or 1) for ds in group.datasets), default=1)   # a prompt slider has none
    if (memory_research or full_quality) and bsz != 1:
        raise ValueError("memory research requires batch 1")
    if global_replay and bsz != 1:
        raise RuntimeError("Krea 2 Global replay needs Batch Size = 1. Use gradient accumulation "
                           "for an effective batch instead.")
    if bsz != 1 and not desc.batch_training:
        raise RuntimeError("Fizgig trains one image at a time: set batch_size = 1 in the dataset config. For a "
                           "larger effective batch use --gradient_accumulation_steps (the same averaged "
                           "gradient, at the memory of batch 1).")
    if bsz != 1:
        # Batch Size above 1 (Other Options): what reads one picture a step stays at batch 1
        blockers = [name for on, name in (
            (slider, "a slider"), (bool(dop), "DOP"),
            (bool(mask_prior), "keeping the model's own picture outside the mask"),
            (bool(stage_dataset_config), "Start at a smaller size"), (share_worker is not None, "a helper's share"))
            if on]
        if blockers:
            raise RuntimeError(f"Batch size {bsz} can't run with {', '.join(blockers)}: set Batch size to 1, or turn "
                               "those off.")
        logger.info(f"[batch] {bsz} pictures a step, each from the same size bucket; a batch whose captions differ "
                    "in shape runs each shape's pictures as their own group")
    vesper_layout = vesper.canonicalize_dataset(group, seed) if vesper_case else None
    _reg_limit(group, reg_per_epoch, say=True)     # a LoRA's regularisation set: its share an epoch (--reg_per_epoch)
    loader = DataLoader(group, batch_size=1, shuffle=True, num_workers=0,
                        collate_fn=(lambda b: b[0]) if slider_prompts else _Collator(shared_epoch, group),
                        generator=torch.Generator().manual_seed(int(seed)+137) if vesper_case else None)
    # Background loading (training/prefetch.py): the next batches are read from the cache while the GPU trains -
    # the same batches in the same order. Its timing feeds the CPU / GPU / disk readout either way.
    from fizgig.training import prefetch as _prefetch
    _bg = _prefetch.wanted(background_loading) and not slider_prompts and not vesper_case
    if _bg and _prefetch.reads_draw_global_random(group):
        logger.info("[data] background loading: off for this run - its reference distillation picks a reference "
                    "as each picture is read, which has to happen in step with training")
        _bg = False
    elif not _prefetch.wanted(background_loading) and not slider_prompts:
        logger.info("[data] background loading: off (Preferences > Training memory or FIZGIG_BACKGROUND_LOADING=0)"
                    " - each step reads its pictures' cache as it starts")
    loader = _prefetch.Prefetch(loader, enabled=_bg)
    # Start at a smaller size: the first stage_until of the epochs draw from this dataset (its own cache folder),
    # blending into the full size over stage_blend of the run
    low_loader = None
    if stage_dataset_config and not slider and not finetune and share_worker is None:
        _lbp = BlueprintGenerator(ConfigSanitizer()).generate(load_user_config(stage_dataset_config),
                                                              argparse.Namespace(), architecture=arch)
        low_group = generate_dataset_group_by_blueprint(_lbp.dataset_group, training=True, num_timestep_buckets=None,
                                                        shared_epoch=shared_epoch)
        if low_group.num_train_items == 0:
            logger.warning("[stages] the smaller size has no cache - this run trains at the full size throughout")
        else:
            _reg_limit(low_group, reg_per_epoch)
            low_loader = DataLoader(low_group, batch_size=1, shuffle=True, num_workers=0,
                                    collate_fn=_Collator(shared_epoch, low_group))
            logger.info(f"[stages] the first {float(stage_until) * 100:.0f}% of the epochs at the smaller size "
                        f"({low_group.num_train_items} items), blending into the full size over "
                        f"{float(stage_blend) * 100:.0f}% of the run")
    low_iter = [None]

    def _low_share(epoch):
        """This epoch's share of steps at the smaller size: 1 before the blend, 0 after, a straight line between."""
        if low_loader is None:
            return 0.0
        x = (epoch + 0.5) / max(1, max_train_epochs)
        a, b = float(stage_until) - float(stage_blend) / 2, float(stage_until) + float(stage_blend) / 2
        return 1.0 if x <= a else 0.0 if x >= b else (b - x) / (b - a)

    def _low_batch():
        try:
            return next(low_iter[0])
        except (StopIteration, TypeError):
            low_iter[0] = iter(low_loader)
            return next(low_iter[0])
    steps_per_epoch = len(loader)
    if vesper_case:
        vesper_expected = vm.register_vesper_dataset(output_dir, vesper_case, holdout_list, val_held, steps_per_epoch, bsz,
                                                       short=vesper_short, layout=vesper_layout, trace=vesper_trace, block27=vesper_block27)
        vesper_input_control = vesper.require_input_control(output_dir, vesper_case)
        max_train_epochs = 1 if vesper_trace or vesper_block27 else vesper_expected // steps_per_epoch
        logger.info(f"[vesper] {vesper_profile}: verified {len(val_held)} held-out images, {steps_per_epoch} actual training batches/epoch, {max_train_epochs} epochs, {vesper_expected} updates")
    if adam_final:
        selected = (holdout_list or {}).get("paths") or []
        if bsz!=1 or not selected or len(val_held)!=len(selected) or not sample_prompts or steps_per_epoch<2:
            raise RuntimeError("Adam validation requires batch 1, complete holdout cache and at least two updates per epoch")
        actual_buckets = bucket_resolutions(group.datasets)
        if not group.datasets or any(not ds.enable_bucket or ds.bucket_no_upscale for ds in group.datasets) or not highres_bucket_ok(actual_buckets):
            raise RuntimeError("Adam validation requires actual 1 MP upscale buckets")
        import hashlib
        items = sorted((str(it.item_key), tuple(reso)) for ds in group.datasets
                       for reso, rows in ds.batch_manager.buckets.items() for it in rows)
        manifest = hashlib.sha256(json.dumps(items,ensure_ascii=False).encode("utf8")).hexdigest()
        logger.info("[adam-final-input] %s", json.dumps(dict(steps_per_epoch=steps_per_epoch,
                    training_item_manifest=manifest,frozen_contract=adam_contract_digest,holdout_paths=sorted(map(str,selected)),
                    holdout_keys=sorted(val_held), buckets=actual_buckets,
                    prompts=list(sample_prompts), sample_seed=int(sample_seed)), allow_nan=False))
    if soap_final:
        if bsz != 1 or not val_held or not sample_prompts or steps_per_epoch * 5 < 22:
            raise RuntimeError("SOAP comparison requires batch 1, validation, samples and at least two refreshes")
        logger.info("[soap-final-input] %s", json.dumps(dict(steps_per_epoch=steps_per_epoch,
                    holdout_keys=sorted(val_held), buckets=bucket_resolutions(group.datasets),
                    prompts=list(sample_prompts), sample_seed=int(sample_seed)), allow_nan=False))
    if full_quality:
        quality_extra = {}
        if highres:
            actual_buckets = bucket_resolutions(group.datasets)
            if not group.datasets or any(not ds.enable_bucket or ds.bucket_no_upscale for ds in group.datasets):
                raise RuntimeError("ROUND9Q GATE: 1 MP research requires bucketing with upscaling enabled")
            if not highres_bucket_ok(actual_buckets):
                raise RuntimeError("ROUND9Q GATE: actual training buckets below 0.8 MP or none reaches 0.9 MP: "+str(actual_buckets))
            selected = len((holdout_list or {}).get("paths") or [])
            if not selected or len(val_held) != selected:
                raise RuntimeError(f"ROUND9Q GATE: selected {selected} holdouts but loaded {len(val_held)}; complete validation caches required")
            quality_extra = dict(buckets=actual_buckets, bucket_no_upscale=False, ema_decay=float(ema_decay),
                                 holdout_selected_count=selected, epoch_safety=3, park_vae=park_vae)
        logger.info('[geometry-quality-input] %s', json.dumps(dict(steps_per_epoch=steps_per_epoch,
            holdout_keys=sorted(val_held), prompts=list(sample_prompts or []), sample_seed=int(sample_seed), **quality_extra),
            allow_nan=False, separators=(',', ':')))
    logger.info(f"{desc.display_name} training: {group.num_train_items} items, {max_train_epochs} epochs, "
                f"{steps_per_epoch} steps/epoch")
    _launch = uuid.uuid4().hex[:12]      # this launch: a re-run of the same name is a new training share
    # what keeps this run on one GPU (the share's half would train without it), for the Helpers tab to say so
    _share_off = ("a fine-tune" if finetune else
                  "a regularisation dataset" if any(getattr(ds, "is_reg", False) for ds in group.datasets) else
                  "Start at a smaller size" if low_loader is not None else
                  "Your subject and other people" if dop else
                  "Track how each image trains and the per-image options" if (
                      log_per_image_loss or per_image_lr or auto_recaption or warmup_look_outliers) else "")
    if share_worker is None and not slider_prompts:
        try:                     # for a helper's training share (web/helpers.py): this run's command and its cache
            os.makedirs(os.path.join(output_dir, SHARE_DIR), exist_ok=True)
            for _old in glob.glob(os.path.join(glob.escape(output_dir), SHARE_DIR, "[0-9]" * 6)):
                shutil.rmtree(_old, ignore_errors=True)     # an earlier run's rounds: never this run's to combine
            with open(dataset_config, encoding="utf-8") as f:
                _ds_text = f.read()
            _write_json(os.path.join(output_dir, SHARE_DIR, "setup.json"), {
                "launch": _launch, "off": _share_off,
                "family": desc.key, "args": sys.argv[1:], "dataset_config": _ds_text, "output_name": output_name,
                "cache_dirs": sorted({ds.cache_directory for ds in getattr(group, "datasets", [])
                                      if getattr(ds, "cache_directory", None)}), "max_train_epochs": max_train_epochs})
        except Exception as e:
            logger.info(f"[share] no training share for this run ({e})")
    # A regularisation set: a dataset block marked is_reg, each of its pictures' loss scaled by reg_lr_multiplier.
    # A fine-tune's tethers the model's prior (a full fine-tune has no rank bound on its drift); a LoRA's (the Subjects
    # card's Regularisation dataset, #332) holds the model's idea of the kind of thing the subject is in place, in
    # place of DOP / Fizgig LoRA Isolation. Its pictures are never watched, excluded, recaptioned or mapped
    # (loss_watch._folders and train_maps skip the block)
    reg_keys = set()
    reg_ds = [ds for ds in getattr(group, "datasets", []) if getattr(ds, "is_reg", False)]
    if reg_ds:
        for ds in reg_ds:
            for bucket in ds.batch_manager.buckets.values():
                reg_keys.update(str(it.item_key) for it in bucket)
        subject = group.num_train_items - len(reg_keys)
        logger.info(f"[reg] {len(reg_keys)} regularisation image(s) at x{reg_lr_multiplier:g} LR "
                    f"({subject} subject items)")
        if finetune and len(reg_keys) >= subject:
            logger.warning("[reg] regularisation images are at least half the training set - the multiplier only "
                           "reads as an LR cut while they are the minority (Adafactor normalises by a second moment "
                           "the majority dominates)")
        elif not finetune and (int(reg_per_epoch or 0) or len(reg_keys)) > subject:
            logger.warning("[reg] each epoch trains on more regularisation pictures than subject pictures: most of "
                           "what the LoRA sees is the regularisation set, so it learns your subject more slowly")
    folder_weights = folder_weight_map(group)
    if folder_weights:
        logger.info(f"[folders] {len(folder_weights)} training item(s) use a folder loss weight; it scales the "
                    f"backward step only, not the loss in the log or the validation check")

    # ---- Auto precision / swap: planned on an empty card (the description's figures include the preview VAE)
    auto_precision = precision == "auto"
    from fizgig.families import vram_plan
    _res = user_config.get("general", {}).get("resolution") or [1024, 1024]
    _vram_mp = (_res[0] * _res[1] if isinstance(_res, (list, tuple)) else _res * _res) / 1e6
    # this run's LoRA rank and optimizer past the figures' recipe, and what past runs measured (vram_plan); a
    # fine-tune trains no LoRA and plans its windows itself
    _vram_learn = not finetune and bool(getattr(desc, "train_memory", None))
    try:
        _ema_on = float(ema_decay or 0) > 0
    except (TypeError, ValueError):
        _ema_on = str(ema_decay).lower().startswith("short")
    # ... and beside them: the EMA shadow, the optimizer's step and compile, frozen LoRA files, a small card's reserve
    _vram_adapter, _vram_why = (vram_plan.extra_gb(desc, dit_path, network_type, network_dim, optimizer_type,
                                                   optimizer_args=optimizer_args, ema=_ema_on,
                                                   frozen_files=(context_lora_path, training_adapter),
                                                   card_gb=quant.card_gb(),
                                                   megapixels=_vram_mp, pictures=bsz)
                                if _vram_learn else (0.0, ""))
    # the small card's reserve stays on top of whatever past runs teach; previews: their peak is what the figures hold
    _vram_reserve = vram_plan.reserve_gb(desc, quant.card_gb()) if _vram_learn else 0.0
    _vram_previews = bool(sample_prompts and (sample_every_n_epochs or sample_at_first))
    _vram_corr = {}
    _dropped = set()
    try:
        _vram_gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    except Exception:
        _vram_gpu = ""
    PREVIEW_PEAK_GB[0] = 0.0
    vram_margin_gb = vram_plan.margin(vram_margin_gb)
    if finetune:
        from fizgig.families import ft as _ft_mod
        _ft_mod.MARGIN_GB = vram_margin_gb
    if precision == "auto" or blocks_to_swap < 0:
        req = (precision, blocks_to_swap)
        mp = _vram_mp
        run_plan = dict(
            dit_path=dit_path, network_type=network_type, network_dim=network_dim, lokr_factor=lokr_factor,
            optimizer_type=optimizer_type, training_adapter=training_adapter, context_lora_path=context_lora_path,
            ema_decay=0.98 if str(ema_decay).lower().startswith("short") else ema_decay)
        own = driver.plan_run(precision, blocks_to_swap, group=group, run=run_plan)
        if own is not None:
            precision, blocks_to_swap, why = own
        else:
            # a run measured on this card already holds what the small card's reserve stands in for: dropped then
            _lrn = {p: vram_plan.learned(vram_plan.key(desc.key, p, network_type, optimizer_type), desc=desc,
                                         previews=_vram_previews, card_gb=quant.card_gb(), gpu=_vram_gpu)
                    for p in desc.precisions} if _vram_learn else {}
            _corr = {p: (c - (_vram_reserve if here else 0.0), w) for p, (c, w, here) in _lrn.items()}
            _vram_corr = {p: c for p, (c, _w) in _corr.items()}
            _dropped = {p for p, (_c, _w, here) in _lrn.items() if here and _vram_reserve}
            precision, blocks_to_swap, why = quant.plan(
                desc, driver, precision, blocks_to_swap, megapixels=mp, pictures=bsz, margin_gb=vram_margin_gb,
                extra_gb={p: _vram_adapter + c for p, (c, _w) in _corr.items()} or _vram_adapter,
                dit_path=dit_path)
            for line in [_vram_why] + sorted({w for _c, w in _corr.values() if w}) + (
                    [f"safety margin {vram_margin_gb:g} GB"] if abs(vram_margin_gb - 1.5) > 1e-9 else []):
                if line:
                    say(logger, f"[vram] plan: {line}")
            if precision in _dropped:
                say(logger, f"[vram] plan: {quant.card_gb():.0f} GB card reserve ({_vram_reserve:.2f} GB) dropped - "
                            "a run on this card was measured, so its peak already counts it")
            _pp = quant.predicted_gb(desc, precision, max(0, blocks_to_swap) if precision != "nf4" else 0, mp, bsz)
            if _pp is not None and _vram_learn:
                say(logger, f"[vram] plan: predicted peak {_pp + _vram_adapter + _vram_corr.get(precision, 0.0):.2f} GB"
                            f" for {precision} with {max(0, blocks_to_swap)} blocks swapped, plus the {vram_margin_gb:g}"
                            " GB safety margin")
            from fizgig.utils.gpu_backend import is_rocm
            if precision == "nf4" and "closely" in why and os.name == "nt" and is_rocm():
                # Windows AMD has no expandable segments: a close fit runs short once pictures of many shapes train at
                # full size (1.8 GB in unusable pieces, #341, measured on ROCm); a Windows card then spills into system
                # memory and crawls. EMA off fitted the same run (15.5 GB peak of 15.8)
                logger.warning(
                    "[precision] tight fit: on an AMD card on Windows this run may run short once its full-size "
                    "pictures start. If steps slow down as the run goes, or it runs out of memory: turn Weight "
                    "averaging (EMA) off, lower Target Megapixels, or use a standard LoRA")
            why += f" at {mp:.2f} MP" + (f" x {bsz} pictures a step" if bsz > 1 else "")
            if share_worker is not None:
                # a helper's share trains at the lead's precision (the same base numbers): say so plainly, before the
                # model loads, when this card can't hold it even with the most blocks swapped (the lead trains on)
                short = quant.share_shortfall(desc, driver, precision, blocks_to_swap, mp)
                if short:
                    raise SystemExit(f"[share] This GPU can't train the lead's {desc.precision_labels.get(precision, precision)} "
                                     f"base: {short}. The lead trains every image itself. To share with this GPU, "
                                     "train on the lead with a smaller base (Auto, int8 or 4-bit).")
        logger.info(f"[precision] Auto plan: {precision}, block swap {blocks_to_swap} ({why}); asked {req}")

    # ---- torch.compile (Krea 2's rule), decided here on the empty card as the original does - the free VRAM its
    # checks read would be the loaded DiT's leftovers later - and applied last, after every LoRA has patched the
    # forwards and the slider bank has rendered. Auto weighs the warm-up against this run's length; On places the
    # checkpoint where it fits at the largest bucket.
    do_compile = False
    cb = str(compile_blocks or "off").lower()
    if desc.compiles and cb != "off" and not global_replay:
        try:
            mp_max = max(k[-2] * k[-1] / 1e6 for ds in group.datasets for k in ds.batch_manager.bucket_resos)
        except Exception:
            mp_max = 0.25
        do_compile, why = driver.compile_plan(cb, group.num_train_items * max_train_epochs, precision,
                                              max(0, blocks_to_swap) if precision != "nf4" else 0,
                                              mp=mp_max * bsz if bsz > 1 else mp_max)
        if cb == "auto":
            logger.info("[compile] auto: %s - %s", "ENABLED (checkpoint outside)" if do_compile == "outside"
                        else ("ENABLED" if do_compile else "off"), why)
        elif why:
            logger.info("[compile] %s", why)
    if auto_precision and not do_compile:
        alt = driver.auto_uncompiled_precision(dit_path, precision)
        if alt and alt != precision:
            logger.info(f"[precision] Auto: {desc.precision_labels.get(alt, alt)} instead of {precision} - this run "
                        "is not compiled, and uncompiled that is the faster base for this file")
            precision = alt

    # ---- gradient checkpointing: "auto" goes without it when the measured figure fits the empty card (LoRA only -
    # LoKR without checkpointing measured 3-16 GB over a LoRA at 1 MP, Qwen edit pairs ~26 GB; fine-tunes, sliders, edit pairs and
    # the mid-run captioner carry memory the figures don't cover)
    gc_off_blocks = 0
    if global_replay:
        gradient_checkpointing = False
    elif gradient_checkpointing == "auto":
        paired = any(d.get("control_directory") for d in user_config.get("datasets", []))
        if (quant.card_gb() < quant.NOGC_MIN_CARD_GB or finetune or slider or paired or auto_recaption
                or str(network_type).lower() != "lora"
                or gradient_accumulation_steps > 1):
            gradient_checkpointing = True
        else:
            kind, mp_ck = driver.nogc_load(group)
            # a batch: one picture's figure + the measured cost of each picture past it (batch_gb_nogc)
            gradient_checkpointing, why = quant.plan_checkpointing(
                desc, precision, max(0, blocks_to_swap) if precision != "nf4" else 0, mp_ck, compiled=bool(do_compile),
                kind=kind, rank=int(network_dim), pictures=bsz)
            logger.info(f"[checkpointing] gradient checkpointing {why}")
            if gradient_checkpointing and bsz == 1:     # the partial figures are one picture's
                gc_off_blocks, why = quant.plan_partial_checkpointing(
                    desc, precision, max(0, blocks_to_swap) if precision != "nf4" else 0, mp_ck,
                    compiled=bool(do_compile), kind=kind, rank=int(network_dim))
                if gc_off_blocks:
                    logger.info(f"[checkpointing] gradient checkpointing {why}")
                    if do_compile:          # the partial figures are compiled with the checkpoint outside the graph
                        do_compile = "outside"
    gradient_checkpointing = bool(gradient_checkpointing)
    if (memory_research or full_quality) and (do_compile or not gradient_checkpointing or gc_off_blocks):
        raise ValueError("memory research requires eager full gradient checkpointing")

    # ---- optional Krea 2 calibration: before the full DiT/VAE occupy VRAM -----------------------------
    calibration_info = _prepare_krea2_direction_edit(
        desc, family_options, network_type, slider, finetune, share_worker, group, val_held,
        dit_path, te_path, output_dir, output_name, seed, device, resume_state_dir=resume_state_dir)
    calibration_active = False
    calibration_file = None

    # Start sampled headroom monitoring before model/preview setup for this research queue.
    strict_epoch = bool(highres or adam_final)
    if strict_epoch:
        from fizgig.training.epoch_safety import optimizer_stamp, verify_boundary
    if highres:
        from fizgig.training import perf_watch as _perf_watch
        from fizgig.training.epoch_safety import TransactionalEMA, restore_all, optimizer_stamp, verify_boundary
        _perf_watch.start(output_dir, output_name, loader.stats, getattr(device, "index", None) or 0,
                          background_loading=loader.enabled, gpu=True)
    # ---- previews: encode prompts once, keep the VAE ---------------------------------------------
    encoded = neg = vae = ref_imgs = ref_latents = None
    slider_enc = slider_neg = None
    anchor_enc = []
    if slider_prompts:
        te = driver.load_text_encoder(te_path, device)
        _all = [{k: v[None] for k, v in c.items()}
                for c in driver.encode_text(te, [str(x) for x in slider_prompts] + list(slider_anchors))]
        slider_enc, anchor_enc = _all[:3], _all[3:]
        # a Turbo LoRA's own recipe can use CFG too (MOSS-Image's: CFG 2), and then it needs the negative as well
        if ((sample_cfg_scale > 1.0 or (speed_desc is not None and speed_desc.settings.cfg > 1.0))
                and desc.preview_negative is not None):
            # the practice pictures render as previews do: the Samples tab's negative (else the family's default)
            text = sample_negative if sample_negative is not None else desc.preview_negative
            slider_neg = {k: v[None] for k, v in driver.encode_text(te, [text])[0].items()}
        driver.unload_text_encoder(te)
        del te
        torch.cuda.empty_cache()
    # ---- DOP: each image's caption with the trigger swapped for the class word, encoded once ------------------
    dop_cond = {}
    if dop:
        trig = str(dop_trigger or trigger_word or metadata_trigger_phrase or "").strip()
        pairs = _dop_pairs(trig, dop_class) if trig else []
        why = ("a slider trains a dial, not a subject" if slider else
               "it needs the trigger word (--dop_trigger)" if not trig else
               "it needs the text encoder (--text_encoder)" if not te_path else "")
        if why:
            logger.warning(f"[dop] off: {why}")
        else:
            caps = _dop_captions(group)
            todo = {k: c2 for k, (c, _p) in caps.items() if (c2 := _dop_caption(c, pairs)) is not None}
            from fizgig.families import cache as _cache
            new = [k for k in sorted(todo) if not _cache.cond_file_matches(_dop_path(caps[k][1]), todo[k])]
            shown = ", ".join(f"'{t}' -> '{c}'" if c else f"'{t}' dropped" for t, c in pairs)
            if not todo:
                logger.warning(f"[dop] off: no caption contains {'any of ' if len(pairs) > 1 else ''}{shown}")
            else:
                keys = sorted(todo)
                if new:          # written beside each item's own text cache, so a re-run reads them back
                    te = driver.load_text_encoder(te_path, device)
                    try:
                        for i in tqdm(range(0, len(new), 4), desc="[dop] trigger-free captions"):
                            chunk = new[i:i + 4]
                            for k, c in zip(chunk, driver.encode_text(te, [todo[k] for k in chunk])):
                                _cache.save_cond_file(desc, _dop_path(caps[k][1]), todo[k], c, k)
                    finally:
                        driver.unload_text_encoder(te)
                        del te
                        torch.cuda.empty_cache()
                dop_cond.update({k: _dop_path(caps[k][1]) for k in keys})
                logger.info(f"[dop] trigger-free captions: {len(new)} encoded, {len(keys) - len(new)} already in "
                            "the cache")
                logger.info(f"[dop] Differential Output Preservation on {len(dop_cond)} of {len(caps)} images "
                            f"(x{dop_weight:g}, every {max(1, int(dop_every))} step(s)); {shown}: without the trigger the "
                            f"LoRA is held to the base model. e.g. '{todo[keys[0]][:120]}'")
                if len(pairs) > 1:
                    for t, _c in pairs:
                        n = sum(1 for k in todo if re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", caps[k][0], re.I))
                        logger.info(f"[dop]   '{t}': {n} image(s)")
                if len(dop_cond) < len(caps):
                    logger.info(f"[dop] {len(caps) - len(dop_cond)} image(s) have no trigger in the caption - "
                                "they train as usual, with no preservation step")
    # ---- caption dropout: the empty caption, encoded once, trains in place of the picture's on that share of steps
    uncond = None
    caption_dropout = float(caption_dropout or 0.0)
    if caption_dropout > 0:
        why = ("a slider trains a dial, not a caption" if slider else
               "it needs the text encoder (--text_encoder)" if not te_path else
               f"{desc.display_name} has its own" if not desc.caption_dropout else "")
        cache_dirs = [getattr(ds, "cache_directory", "") for ds in group.datasets if getattr(ds, "cache_directory", "")]
        if why or not cache_dirs:
            logger.warning(f"[caption dropout] off: {why or 'no text cache folder'}")
        else:
            from fizgig.families import cache as _cache
            up = os.path.join(cache_dirs[0], f"uncond_{desc.arch_id}_te.safetensors")
            if not _cache.cond_file_matches(up, ""):
                te = driver.load_text_encoder(te_path, device)
                try:
                    _cache.save_cond_file(desc, up, "", driver.encode_text(te, [""])[0], "uncond")
                finally:
                    driver.unload_text_encoder(te)
                    del te
                    torch.cuda.empty_cache()
            uncond = _load_dop_cond(up)
            logger.info(f"[caption dropout] {caption_dropout:g} of steps train with no caption")
    dop_every = max(1, int(dop_every or 1))
    if dop_cond:
        # each new shape compiles its own graph. The DOP pass's trigger-free captions bring text lengths the run's
        # own captions don't; with automatic dynamic shapes, the dynamic graph that follows failed to compile on
        # Krea 2 (inductor: KeyError 'unbacked_bindings', the step after the first DOP pass); off, the same run went
        # 30 steps clean. A run without DOP is left as it was
        import torch._dynamo as _dyn
        _dyn.config.automatic_dynamic_shapes = False
    dop_sum = [0.0, 0]
    sample_dir = os.path.join(output_dir, "sample")

    def dop_cond_for(batch, cond):
        """This item's conditioning with its trigger-free text, or None when the item has no DOP pass (no trigger,
        an edit pair, sound only)."""
        keys = [str(k) for k in batch.get("item_te_paths") or []]
        if (not dop_cond or len(keys) != 1 or keys[0] not in dop_cond or any(k.startswith("latents_control_")
                                                                             for k in batch)
                or bool(torch.as_tensor(batch.get("audio_only", False)).any())):
            return None
        dc = dict(cond)
        for n, v in _load_dop_cond(dop_cond[keys[0]]).items():
            if n not in dc:      # the cache keeps the text under other names: DOP can't swap it
                raise RuntimeError(f"[dop] {desc.display_name}'s encoded text has '{n}', which its cached "
                                   f"conditioning doesn't ({', '.join(sorted(cond))})")
            dc[n] = v.to(device) if torch.is_tensor(v) else v
        return dc
    dop_ft = None                  # a fine-tune's saved targets (made at the first window)
    dop_ft_file = os.path.join(output_dir, f"{output_name}_dop_targets.pt")
    if sample_reference and not driver.supports_references:
        logger.warning(f"[sample] {desc.display_name} has no edit previews - ignoring --sample_reference")
        sample_reference = None
    if sample_prompts and sample_every_n_epochs and te_path and vae_path:
        logger.info("[sample] encoding %d preview prompt(s) with %s", len(sample_prompts), desc.text_encoder_label)
        if sample_reference:
            ref_imgs, (sample_width, sample_height) = _load_references(sample_reference, sample_width, sample_height,
                                                                    desc.rgba)
            logger.info(f"[sample] edit previews from {len(ref_imgs)} reference image(s) at "
                        f"{sample_width}x{sample_height}")
            te = driver.load_reference_text_encoder(te_path, device)
            encoded = driver.encode_text_with_references(te, sample_prompts, [ref_imgs] * len(sample_prompts))
            if sample_cfg_scale > 1.0 or not desc.samples_cfg_free:
                neg = driver.encode_text_with_references(te, [sample_negative or ""], [ref_imgs])[0]
        elif sample_image and desc.preview_image:
            from PIL import Image
            logger.info(f"[sample] previews see {os.path.basename(sample_image)} through the text encoder's vision "
                        f"path")
            te = driver.load_text_encoder(te_path, device)
            encoded = driver.encode_text_with_image(te, sample_prompts, open_upright(sample_image))
            if sample_cfg_scale > 1.0 or not desc.samples_cfg_free:
                neg = driver.encode_text(te, [sample_negative or ""])[0]     # negatives stay text-only
        else:
            te = driver.load_text_encoder(te_path, device)
            encoded = driver.encode_text(te, sample_prompts)
            if sample_cfg_scale > 1.0 or not desc.samples_cfg_free:
                neg = driver.encode_text(te, [sample_negative or ""])[0]
        driver.unload_text_encoder(te)
        del te
        torch.cuda.empty_cache()
        if highres and ref_imgs:
            raise RuntimeError("1 MP boundary safety queue requires ordinary image previews")
        vae = driver.load_vae(vae_path, torch.device("cpu") if park_vae else device)
        if ref_imgs:
            # one at a time: extra pictures have their own shapes, and a driver may stack its batch (Klein)
            ref_latents = [driver.encode_images(vae, [im])[0][None].cpu() for im in ref_imgs]
    elif sample_prompts and sample_every_n_epochs:
        logger.warning("[sample] previews need the text encoder and VAE paths - previews are off for this run")

    # ---- model ----------------------------------------------------------------------------------
    logger.info(f"Loading {desc.display_name} DiT ({precision}) from {dit_path}")
    _res = user_config.get("general", {}).get("resolution") or [1024, 1024]
    _mp = (_res[0] * _res[1] if isinstance(_res, (list, tuple)) else _res * _res) / 1e6
    if global_replay:
        # the H2D-only block swap: each block is replayed and backpropagated before its ring slot is reused
        send_only = bool(blocks_to_swap)
        if blocks_to_swap:
            logger.info("[block-local] H2D-only block swap explicitly selected; the same manual global-loss replay "
                        "is retained. Each block is replayed and backpropagated before its ring slot can be reused.")
    else:
        send_only = send_only_plan(send_only_swap, blocks_to_swap, precision, gradient_checkpointing, gc_off_blocks,
                                   finetune, wont_help="" if send_only_force else send_only_wont_help(blocks_to_swap, _mp))
    dit, swapped = quant.load_base(driver, dit_path, device, precision, blocks_to_swap, send_only=send_only)
    if adam_final and type(getattr(dit,"offloader",None)).__name__!="LoRAStreamOffloader":
        raise RuntimeError("Adam validation requires H2D-only streaming; no silent swap fallback")
    if memory_research or full_quality:
        actual_offloader = type(getattr(dit, "offloader", None)).__name__
        logger.info("[geometry-memory-config] %s", json.dumps(dict(mode=memory_mode, activation_mib=activation_mib, activation_mode=activation_mode if activation_mib else "off", activation_preflight=activation_preflight, fixed_case=fixed_case, pair_case=pair_case, full_quality_case=full_quality_case, early_gradient_clear=early_gradient_clear, suite_features=list(suite_features), host_floor_mib=host_floor_mib, offloader=actual_offloader, swap=blocks_to_swap, checkpointing=gradient_checkpointing)))
        if (memory_h2d or full_quality) and actual_offloader != "LoRAStreamOffloader":
            raise RuntimeError("memory research requires actual H2D-only offloader; fallback would invalidate comparison")
    if strict_epoch:
        dit.offloader.strict_epoch_safety = True
        ring_backing = tuple((id(x), x.data_ptr()) for x in dit.offloader.ring_flat)
    if int8_rotated_backward:            # experimental, opt-in (modules/int8_train.py): an INT8 backward too
        from fizgig.modules import int8_train as _i8
        if precision == "int8" and not getattr(driver, "int8_weight_only", False):
            _i8.set_rotated_backward(True)
            say(logger, "[precision] Rotated INT8 backward on (experimental): the gradients are rounded to INT8 "
                        "after a Hadamard rotation - faster, a little less exact, and it may harm likeness. It keeps "
                        "a second INT8 copy of the block weights for it.")
        else:
            logger.info("[precision] Rotated INT8 backward: off - it needs INT8 (weights and activations), this run "
                        f"is {precision}" + (" weight-only" if precision == "int8" else ""))
    if gradient_checkpointing:
        driver.enable_gradient_checkpointing(dit, True)
        dit.gc_off_blocks = gc_off_blocks       # the compiled blocks / H3's loop leave the last ones un-checkpointed
    if activation_mib:
        dit.enable_activation_offload(activation_mib * 2**20, host_floor_mib * 2**20, mode=activation_mode)
    net = FamilyLoRA(dit, driver, device=device)
    driver.prepare_training(dit, group, net)
    if calibration_info and calibration_info.get("lora") and os.path.isfile(calibration_info["lora"]):
        try:
            calibration_active = bool(net.add_file(calibration_info["lora"], CALIBRATION, 1.0))
            if not calibration_active:
                net.remove(CALIBRATION)
        except Exception:
            logger.exception("[calibration] candidate LoRA could not be applied")
            calibration_active = False
            net.remove(CALIBRATION)
        if not calibration_active:
            logger.warning("[calibration] no matching calibration layers; disabled")
    if training_adapter:
        n = net.add_file(training_adapter, ADAPTER, training_adapter_strength)
        if n == 0:
            raise RuntimeError(f"Training adapter {training_adapter} matched no {desc.display_name} modules.")
        driver.frozen_file_added(dit, training_adapter, training_adapter_strength, "adapter")
        logger.info(f"[adapter] training adapter ON ({n} Linears, strength {training_adapter_strength:g}) - frozen, "
                    f"off in previews, not saved into the LoRA")
    elif desc.training_adapter:                 # the family has one and this run goes without it
        logger.warning("[adapter] no training adapter for this run")
    if context_lora_path:
        n = net.add_file(context_lora_path, CONTEXT, context_lora_strength)
        if n + driver.frozen_file_added(dit, context_lora_path, context_lora_strength, "context") == 0:
            raise RuntimeError(f"Context LoRA {os.path.basename(context_lora_path)} matched no {desc.display_name} "
                               f"layers: is it a {desc.display_name} LoRA?")
        logger.info(f"[context] {os.path.basename(context_lora_path)} frozen + active at {context_lora_strength:g} "
                    f"({n} Linears)")
    def _add_speed(strength):
        """The speed LoRA onto the training model, off and on CPU between previews; False when it matched nothing."""
        n = net.add_file(speed_lora, SPEED, strength)
        driver.frozen_file_added(dit, speed_lora, strength, "speed")
        if n == 0:
            net.remove(SPEED)
            logger.warning(f"[sample] {os.path.basename(speed_lora)} matched no {desc.display_name} layers "
                           f"(a turbo LoRA for another model?) - previews render without it")
            return False
        net.set_enabled(SPEED, False)
        net.move_adapter(SPEED, "cpu")
        logger.info(f"[sample] {speed_desc.name}: {n} Linears, on CPU between previews, on only while they render "
                    f"(strength {strength:g})")
        return True

    look_said = [False]

    def _look_ready(path=None, strength=None):
        """The preview look LoRA on the training model (added the first time its file is there: it may still be
        downloading), off and on CPU between previews. False = previews without it. path / strength: the live
        override's, when the Samples tab's tick turned it on after the run started."""
        path, strength = path or preview_lora, strength or preview_lora_strength
        if not path or look_said[0] == "bad":
            return False
        if net.has(LOOK):
            return True
        if not os.path.isfile(path):
            if not look_said[0]:
                logger.info(f"[sample] {os.path.basename(path)} isn't downloaded yet - previews render without "
                            "it until it is")
                look_said[0] = True
            return False
        n = net.add_file(path, LOOK, strength)
        driver.frozen_file_added(dit, path, strength, "speed")
        if n == 0:
            net.remove(LOOK)
            logger.warning(f"[sample] {os.path.basename(path)} matched no {desc.display_name} layers - "
                           "previews render without it")
            look_said[0] = "bad"
            return False
        net.set_enabled(LOOK, False)
        net.move_adapter(LOOK, "cpu")
        logger.info(f"[sample] {os.path.basename(path)}: {n} Linears at {strength:g}, on previews "
                    "only (on CPU between them)")
        return True

    if speed_lora and encoded is not None and not speed_idle:
        if not _add_speed(speed_desc.strength if speed_lora_strength is None else speed_lora_strength):
            speed_lora = None
            sample_steps = desc.preview_steps
    if network_type == "lokr" and "lokr" not in desc.network_types:
        raise RuntimeError(f"{desc.display_name} does not offer LoKR")
    ftr = None
    if finetune:
        ftr = _FineTune(driver, desc, dit, net, dit_path, device, max_train_epochs=None, rotations=ft_rotations,
                        save_every_rotations=ft_save_every_rotations, rotate_every=ft_rotate_every,
                        start_window=ft_start_window, epochs_done=ft_epochs_done, fused=ft_fused_backward,
                        lr=learning_rate, master_dir=output_dir, mp=driver.ft_load_mp(group), group=group,
                        max_parts=ft_max_parts, held_grads=bool(dop_cond), optimizer_type=ft_optimizer_type,
                        batch_gb=quant.batch_extra(desc, _largest_bucket_mp(group) or 0.25, bsz))
        max_train_epochs, save_every_n_epochs = ftr.epochs, ftr.save_every
        if ftr.streamer is not None:
            swapped = 1          # blocks stream: previews and caption re-encodes must not park + restore the whole DiT
    else:
        blocks = None
        if global_replay:
            main_blocks = {b.id for b in driver.block_map(dit)[0].blocks}
            if train_blocks and set(train_blocks) != main_blocks:
                raise RuntimeError("Krea 2 Global replay trains all 28 main transformer blocks; "
                                   "custom --train_blocks selections are not supported.")
            blocks = main_blocks
            logger.info("[global-replay] LoRA targets: all 28 main transformer blocks only; text-fusion and I/O "
                        "adapters remain frozen.")
        elif train_blocks:
            known = {b.id for g in driver.block_map(dit) for b in g.blocks}
            unknown = sorted(set(train_blocks) - known)
            if unknown:
                raise RuntimeError(f"--train_blocks: {', '.join(unknown)} are not {desc.display_name} blocks")
            blocks = set(train_blocks)
            logger.info(f"[blocks] the LoRA trains {len(blocks)} of {len(known)} blocks only: {', '.join(train_blocks)}")
        net.add_trainable(network_dim, network_alpha, blocks=blocks, kind=network_type, factor=lokr_factor)
        if selective_global_replay:
            driver.configure_selective_global_replay(dit, net, warmup_updates=8, reactivate_every=8, score_decay=0.5,
                                                     effective_score=bool(vesper_case))
            if vesper_case:
                driver._vesper_fast = vesper_case == vesper.FAST
                driver._vesper_same_state_gate = driver._vesper_fast and not vesper_trace
                driver._vesper_shadow = vesper_case == vesper.REFERENCE or driver._vesper_same_state_gate
                driver._vesper_shadow_limit = None if vesper_short or driver._vesper_same_state_gate else 24
            logger.info("[selective-replay] all blocks train for the first 8 optimizer updates; then each block's "
                        "displacement since its last probe is scored against the fresh global-loss gradient. Uphill "
                        "blocks skip LoRA-factor gradients; all blocks are reactivated for one probe update every 8 "
                        "steps. Block input gradients still propagate through every transformer block.")
        elif global_replay:
            logger.info("[global-replay] Selective block check off: all 28 blocks train on every update.")
    def render_bank():
        """The practice bank: the base model's own renders of the neutral prompt (adapter at 0, training adapter
        off, the speed LoRA on when it is loaded), decoded and re-encoded into training latents."""
        nonlocal vae
        if vae is None:
            vae = driver.load_vae(vae_path, device)
        n_c = {k: v[0].to(device) for k, v in slider_enc[0].items()}
        was_training = dit.training
        net.set_trainable_multiplier(0.0)
        net.set_enabled(ADAPTER, False)
        use_speed = speed_lora is not None and speed_desc is not None and net.has(SPEED)
        if use_speed:
            net.move_adapter(SPEED, device)
            net.set_enabled(SPEED, True)
        dit.eval()
        bank = []
        with torch.no_grad(), driver.still_renders():     # practice pictures are stills, whatever the previews are
            for i in tqdm(range(len(group)), desc="[slider] practice images"):
                if use_speed:
                    lat = driver.generate(dit, n_c, slider_bank_res, slider_bank_res, steps=speed_desc.settings.steps,
                                          seed=seed + 1000 + i, cfg=speed_desc.settings.cfg,
                                          sigmas=speed_desc.settings.sigmas, options=speed_desc.settings.options,
                                          **({"neg_cond": {k: v[0].to(device) for k, v in slider_neg.items()}}
                                             if slider_neg is not None and speed_desc.settings.cfg > 1.0 else {}))
                else:
                    lat = driver.generate(dit, n_c, slider_bank_res, slider_bank_res, steps=desc.preview_steps,
                                          seed=seed + 1000 + i, cfg=sample_cfg_scale,
                                          # on the GPU with the prompt: SDXL joins the two before moving them
                                          **({"neg_cond": {k: v[0].to(device) for k, v in slider_neg.items()}}
                                             if slider_neg is not None and sample_cfg_scale > 1.0 else {}))
                bank.append(driver.practice_latent(vae, lat, slider_bank_res))
        if use_speed:
            net.set_enabled(SPEED, False)
            net.move_adapter(SPEED, "cpu")
        net.set_enabled(ADAPTER, True)
        net.set_trainable_multiplier(1.0)
        if was_training:
            dit.train()
        group.latents = bank
        torch.cuda.empty_cache()
        logger.info("[slider] %d practice images rendered at %dx%d", len(bank), slider_bank_res, slider_bank_res)

    if slider_prompts:
        render_bank()
    if do_compile:                       # decided before the load (below the Auto plan), applied last
        driver.compile_blocks(dit, "outside" if do_compile == "outside" else "inside",
                              blocks_to_swap if swapped else 0)
    from fizgig.training.optimizers import (automagic4_detail, create_optimizer, group_rates, optimizer_lr, owns_its_rate,
                                            shown_lr)
    if ftr is not None:
        params, optimizer, opt_label = [], None, ftr.opt_label
    else:
        params = net.parameters()
        logger.info((f"LoKR factor {lokr_factor}" if network_type == "lokr" else
                     f"LoRA rank {network_dim} alpha {network_alpha:g}") +
                    f": {len(net.trainable_modules())} modules, {sum(p.numel() for p in params) / 1e6:.1f}M "
                    f"trainable params")
        if share_worker is None:         # a round's LoRA in bf16, for a training share's estimate before its first round
            try:
                with open(os.path.join(output_dir, SHARE_DIR, "setup.json"), encoding="utf-8") as f:
                    _s = json.load(f)
                _s["lora_bytes"] = 2 * sum(p.numel() for p in params)
                _s["precision"] = precision      # Auto's pick here: the helper trains on the same base numbers
                _write_json(os.path.join(output_dir, SHARE_DIR, "setup.json"), _s)
            except (OSError, ValueError):
                pass
        opt_params = params
        if str(optimizer_type or "").lower() in ("polora", "lora_tsd"):   # each LoRA's down/up pair together
            from fizgig.training.optimizers import polora_pairs
            opt_params = polora_pairs(net)
            logger.info(f"[optimizer] {'PoLoRA' if str(optimizer_type).lower() == 'polora' else 'LoRA-TSD'}: "
                        f"{len(opt_params)} down/up pairs")
        if str(optimizer_type or "").lower() in ("automagic3", "automagic4"):
            groups = _optimizer_family_groups(desc, net, learning_rate)
            if groups:                   # one rate per group: each family of modules finds its own
                opt_params = groups
                logger.info("[optimizer] per-family rates: " + ", ".join(
                    f"{g['family']} ({g['modules']} modules)" for g in groups) + " - each votes its own rate")
            if desc.automagic_sign_window and "polarity_history" not in (optimizer_args or ""):
                optimizer_args = f"{optimizer_args or ''} polarity_history={desc.automagic_sign_window}".strip()
                _v = "v4" if str(optimizer_type).lower() == "automagic4" else "v3"
                logger.info(f"[optimizer] Automagic {_v}: sign window {desc.automagic_sign_window} (this family's "
                            f"default; set polarity_history in Optimizer Args to override)")
        _oargs = optimizer_args or ""
        if (desc.optimizer_weight_decay is not None and "weight_decay" not in _oargs
                and "adam" in str(optimizer_type or "").lower()):
            _oargs = (_oargs + f" weight_decay={desc.optimizer_weight_decay:g}").strip()
        optimizer, opt_label = create_optimizer(optimizer_type, opt_params, learning_rate, _oargs,
                                                eps_floor_8bit=desc.optimizer_eps_floor_8bit)
    if adam_final:
        from fizgig.web.optimizer_match import snapshot, fingerprint
        from fizgig.families.vram_plan import adam_research_bytes, adam_header_payload
        recipe = getattr(optimizer,"_adam_research_recipe",{})
        if recipe.get("id") != optimizer_type:
            raise RuntimeError("Adam validation optimizer identity mismatch")
        logger.info("[adam-final-identity] %s",json.dumps(dict(case=adam_final,recipe=recipe,
                    optimizer_class=type(optimizer).__name__,initial_fingerprint=fingerprint(snapshot(net)),
                    payload=adam_research_bytes([p.numel() for p in params],optimizer_type),
                    header_estimate=adam_header_payload(dit_path,network_dim,optimizer_type)),allow_nan=False))
    if soap_final:
        from fizgig.training.soap import SOAP
        from fizgig.training.soap_memory import CompactSOAP
        from fizgig.web.optimizer_match import snapshot, fingerprint
        compact = soap_final == "supersoap32-final"
        if (type(optimizer) is not (CompactSOAP if compact else SOAP)
                or (compact and (optimizer.compact_rank != 32 or optimizer.variance_transport != "momentum"))
                or any(g["max_precond_dim"] != 512 or g["precondition_frequency"] != 10
                       for g in optimizer.param_groups)):
            raise RuntimeError("Wrong SOAP optimizer or silent fallback")
        logger.info("[soap-final-identity] %s", json.dumps(dict(case=soap_final,
                    optimizer_class=type(optimizer).__name__, variance_transport=getattr(optimizer,"variance_transport",None),
                    initial_fingerprint=fingerprint(snapshot(net)))))
    if full_quality and optimizer.__class__.__name__ != expected_quality_class:
        raise RuntimeError("full quality requires the exact FP32 research optimizer, not a fallback")
    if me_recipe:
        logger.info("[geometry-quality-optimizer] %s", json.dumps(
            dict(optimizer_class=optimizer.__class__.__name__, optimizer_type=str(optimizer_type).lower(),
                 research_r13=getattr(optimizer, "_research_r13", None))))
    if optimizer.__class__.__name__ == "CompressedMuonME":
        from fizgig.families.lora import TRAINABLE
        names = {id(p): f"{name}.{suffix}" for name, w in net.wrapped.items() if TRAINABLE in w.adapters
                 for suffix, p in w.adapters[TRAINABLE].named_parameters()}
        # Do not shadow the dataset group used by Watch and the training loop.
        for opt_group in optimizer.param_groups:
            opt_group["param_names"] = [names[id(p)] for p in opt_group["params"]]
        optimizer.validate_scratch_budget()
    if optimizer.__class__.__name__ == "LoRATSD" and getattr(optimizer, "_research_r13", None) != "legacy":
        from fizgig.families.lora import TRAINABLE
        scales = {id(w.adapters[TRAINABLE][0].weight): w.scales[TRAINABLE]
                  for w in net.wrapped.values() if TRAINABLE in w.adapters
                  and isinstance(w.adapters[TRAINABLE], torch.nn.Sequential)}
        optimizer.set_adapter_scales([scales[id(g["params"][0])] for g in optimizer.param_groups])
    if vesper_case:
        vm.checkpoint(output_dir, vesper_case, status="running", resolved_optimizer=vm.optimizer_manifest(optimizer, vesper_case),
                      **({"steps": []} if vesper_resume is None else {}))
        if vesper_case in vesper.COMPACT_CASES and not optimizer.clips_internally:
            raise RuntimeError("Vesper requires internal tangent clipping")
    closeout_probe = None
    if closeout:
        from fizgig.training.closeout_probe import CloseoutProbe
        mode = getattr(optimizer, '_research_r13', None)
        if mode in ('reference','compact') and (max_grad_norm or not optimizer.clips_internally):
            raise RuntimeError('Round 13 requires internal tangent clipping only.')
        if mode == 'legacy' and float(max_grad_norm) != 1.0:
            raise RuntimeError('Historical TSD requires external factor clipping at 1.0.')
        closeout_probe = CloseoutProbe(optimizer, device)
    _polora = optimizer.__class__.__name__ == "Polora"
    if _polora:
        # PoLoRA: Adaptive LR and per-image LR move its learning rate, as with every other optimizer (Min/Max are real
        # rates; magnitude_scale stays as set); the LR scheduler stands down. Its factor sizes go to the graph and,
        # at the same steps, to the log (the graph's "PoLoRA factor size" switch shows or hides both).
        optimizer.log_norms_every = optimizer.record_every = optimizer.log_norms_every or POLORA_FACTOR_EVERY
        optimizer.set_magnitude_factors(image=1.0, adaptive=1.0)
        if per_image_lr:
            logger.info("[per-image LR] on with PoLoRA: each image's factor scales the learning rate for its step")
        if adaptive_lr:
            logger.info("[adaptive_lr] on with PoLoRA: it moves the learning rate between Min and Max "
                        "(magnitude_scale stays as set)")
        if warmup_look_outliers:
            logger.info("[per-image LR] the look warm-up is off - PoLoRA sets its own step size")
        warmup_look_outliers = False
        logger.info(f"[optimizer] {opt_label} steps at {optimizer_lr(optimizer):.2e}"
                    + (" (Adaptive LR moves it)" if adaptive_lr else "") + "; the LR scheduler stands down")
    elif owns_its_rate(optimizer):        # Automagic v3 / Prodigy sets its own rate: the watcher and schedulers stand down
        # Prodigy keeps per-image LR: it weights that image's loss (loss * mult), it never writes the group rate
        _keeps_pilr = str(optimizer_type or "").strip().lower() == "prodigy"
        if adaptive_lr:
            logger.info(f"[adaptive_lr] off - {optimizer_type} sets its own learning rate (Prodigy/DAdapt/Automagic/PoLoRA "
                        "style); scaling its estimate would fight it, so the watcher stands down")
        if warmup_look_outliers or (per_image_lr and not _keeps_pilr):
            logger.info(("[per-image LR] the look warm-up is off" if _keeps_pilr else
                         "[per-image LR] per-image LR and the look warm-up are off") + " - the optimizer sets its own rate")
        if per_image_lr and _keeps_pilr:
            logger.info("[per-image LR] on with Prodigy, as a loss weight on each image")
        adaptive_lr = warmup_look_outliers = False
        if not _keeps_pilr:
            per_image_lr = False
        logger.info(f"[optimizer] {opt_label} owns the learning rate from here ({optimizer_lr(optimizer):.2e} is its start); "
                    f"the LR scheduler stands down")
    box_learning_rate = learning_rate   # the Learning Rate box, before adaptive LR's midpoint (saved for a resume)
    if adaptive_lr:                   # the watcher owns the rate: start at the geometric midpoint of Min/Max
        learning_rate = math.sqrt(adaptive_lr_min * adaptive_lr_max)
        for g in optimizer.param_groups:
            g["lr"] = learning_rate
        logger.info(f"[adaptive_lr] ENABLED - start_lr={learning_rate:.3e} min_lr={adaptive_lr_min:.3e} "
                    f"max_lr={adaptive_lr_max:.3e} (the Learning Rate box is ignored; optimizer {optimizer_type}; "
                    f"following {'validation loss when it runs' if adaptive_lr_on_val else 'smoothed training loss'})")
    adaptive = (AdaptiveLR(adaptive_lr_min, adaptive_lr_max, clip_signal=desc.adaptive_lr_clip_signal)
                if adaptive_lr else None)
    ema = None
    if str(ema_decay).lower().startswith("short"):
        # short-run mode (from H3): the normal ramp never reaches 0.98 on a short run, so the window is sized to the
        # run instead - decay 1 - 4/steps (about the last quarter), fast ramp
        _total = max(1, int(group.num_train_items) * max(1, int(max_train_epochs)))
        ema_decay = min(0.995, max(0.5, 1.0 - 4.0 / _total))
        ema = TransactionalEMA(net, ema_decay, ramp=2)
        logger.info(f"[ema] SHORT-RUN mode: {_total} steps -> decay {ema_decay:.3f} (window ~ a quarter of the run), "
                    f"fast ramp - checkpoints and previews use the average")
    elif ema_decay and float(ema_decay) > 0:
        ema = TransactionalEMA(net, float(ema_decay))
        logger.info(f"[ema] ON at decay {float(ema_decay):g} - checkpoints and previews use the running average")

    start_epoch = global_step = 0
    resume_mid = None                # a Save & stop restore point: where inside its epoch the run stopped
    resume_es = None                 # the early stop's count, from the resumed state
    es = None                        # early stopping on the validation loss (training/early_stop.py)
    if resume_state_dir:
        _fresh_lrs = [g["lr"] for g in optimizer.param_groups] if optimizer is not None else []
        start_epoch, global_step, meta = _load_state(resume_state_dir, net, optimizer, device, state_arch,
                                                     untagged_own=desc.resumes_untagged_states, driver=driver, vesper_case=vesper_case)
        if vesper_resume is not None:
            if (not meta.get("own_state") or meta.get("fresh_optimizer") or meta.get("mid_epoch") is not None
                    or ema is None or not os.path.isfile(os.path.join(resume_state_dir,"ema.pt"))
                    or not os.path.isfile(os.path.join(resume_state_dir,"rng.pt"))):
                raise RuntimeError("Vesper requires a complete same-optimizer epoch-boundary state with EMA and RNG")
        if isinstance(meta.get("mid_epoch"), dict) and meta["own_state"]:
            resume_mid = meta["mid_epoch"]
        saved_batch_size = int(meta.get("batch_size", 1))
        if global_step is None:
            # Old state files did not always record global_step. A Save & stop point also has already-trained batches
            # inside its epoch; include them so the live counter and loss-log cutoff stay on the same step.
            global_step = start_epoch * steps_per_epoch
            if resume_mid and saved_batch_size == bsz:
                global_step += int(resume_mid.get("steps") or 0)
        elif saved_batch_size != bsz:
            # It trained at another Batch size: count its completed epochs at this run's steps per epoch. A mid-epoch
            # batch set will not match the new batching, so those batches are trained again rather than counted here.
            logger.info(f"[resume] it trained {saved_batch_size} picture(s) a step and goes on at {bsz}: "
                        f"step {global_step} -> {start_epoch * steps_per_epoch}")
            global_step = start_epoch * steps_per_epoch
        resume_es = meta.get("early_stop")
        if adaptive:
            adaptive.load_state_dict(meta.get("adaptive_lr_state"))
        if _polora:                      # an older state's magnitude factors: the rate carries Adaptive LR now
            optimizer.set_magnitude_factors(image=1.0, adaptive=1.0)
        if (optimizer is not None and meta.get("own_state") and not meta.get("fresh_optimizer")
                and (not owns_its_rate(optimizer) or _polora)):
            resume_lr(optimizer, _fresh_lrs, meta, box_learning_rate, adaptive)
        if ema is not None and meta["own_state"] and os.path.exists(os.path.join(resume_state_dir, "ema.pt")):
            _esd = torch.load(os.path.join(resume_state_dir, "ema.pt"), map_location="cpu", weights_only=True)
            require_finite_tensors(tensor_leaves(_esd), "loaded resume EMA")
            if meta.get("legacy_perm"):     # an older trainer's order, as the optimizer's
                _sh = [None] * len(_esd["shadow"])
                for _i, _t in enumerate(_esd["shadow"]):
                    _sh[meta["legacy_perm"][_i]] = _t
                _esd["shadow"] = _sh
            ema.load_state_dict(_esd)
        logger.info(f"[resume] from {resume_state_dir}: continuing at epoch {start_epoch + 1}/{max_train_epochs}"
                    + (f", after the {len(resume_mid.get('batches') or [])} of its steps trained before Save & stop"
                       if resume_mid else ""))
        if selective_global_replay and meta.get("selective_global_replay") is None:
            logger.info("[selective-replay] the resume state has no block-check scores (the check was off): "
                        "starting the checks fresh.")
        elif selective_global_replay:
            driver.load_selective_state_dict(meta.get("selective_global_replay"))
            logger.info("[selective-replay] restored block activity and descent scores from the resume state: "
                        f"{len(driver.selective_active_blocks())}/{len(dit.blocks)} blocks active.")
    from fizgig.families.loss_watch import Watch
    watch = Watch(output_dir, group, user_config, driver, log=log_per_image_loss, per_image_lr=per_image_lr,
                  auto_recaption=auto_recaption, warmup_look=warmup_look_outliers,
                  resume=bool(resume_state_dir), start_epoch=start_epoch, te_path=te_path, vae_path=vae_path,
                  trigger_word=trigger_word, trigger_position=trigger_position,
                  recaption_triggers=json.loads(recaption_triggers) if recaption_triggers else None,
                  recaption_instruction=recaption_instruction,
                  recaption_instruction_detailed=recaption_instruction_detailed, captioner_path=captioner,
                  recaption_with=json.loads(recaption_with) if recaption_with else None,
                  recaption_task=recaption_task, recaption_task_detailed=recaption_task_detailed,
                  folder_weights=folder_weights)
    # Gradient accumulation (Krea 2's rule): N micro-batches average into one update - each loss is divided by N, the
    # optimizer steps every N and at every epoch end (a partial group is flushed), so updates per epoch are
    # ceil(steps / N) and the schedule runs in those updates. Sliders already backpropagate two poles per step: 1.
    accum = 1 if slider else max(1, int(gradient_accumulation_steps or 1))
    updates_per_epoch = math.ceil(steps_per_epoch / accum)
    if accum > 1:
        logger.info(f"[grad_accum] {accum} micro-batches per optimizer step (effective batch {accum}); "
                    f"{updates_per_epoch} updates/epoch")
    elif int(gradient_accumulation_steps or 1) > 1:
        logger.info("[grad_accum] off for sliders: each step already backpropagates both ends")
    scheduler = None
    scheduler_recipe = None
    if ftr is None and not adaptive and not owns_its_rate(optimizer):
        scheduler_recipe = [lr_scheduler, lr_warmup_steps, updates_per_epoch * max_train_epochs,
                            lr_scheduler_num_cycles, lr_scheduler_power]
        scheduler = _step_scheduler(optimizer, lr_scheduler, lr_warmup_steps, updates_per_epoch * max_train_epochs,
                                    lr_scheduler_num_cycles, lr_scheduler_power)
        import warnings
        with warnings.catch_warnings():
            # a resume moves the schedule to where the run paused before the first optimizer step, on purpose;
            # PyTorch's "lr_scheduler.step() before optimizer.step()" warning is for training loops, not this
            warnings.filterwarnings("ignore", message=r"Detected call of `lr_scheduler\.step\(\)` before")
            from fizgig.training.state_safety import resume_scheduler_steps
            _n = 0
            if resume_state_dir:
                if meta.get("scheduler_recipe") not in (None, scheduler_recipe):
                    logger.warning("[resume] scheduler configuration changed; continuing with the new schedule")
                if meta.get("gradient_accumulation_steps") not in (None, accum):
                    logger.warning("[resume] gradient accumulation changed; reconstructing schedule position")
                _n = resume_scheduler_steps(meta, start_epoch=start_epoch, global_step=global_step,
                                            updates_per_epoch=updates_per_epoch, accum=accum,
                                            mid=resume_mid, same_batch=saved_batch_size == bsz)
            for _ in range(_n):
                scheduler.step()

    last_prompt = [None]
    slider_history = []                     # [{epoch, prompts, guidance}] - each live change, for the saved metadata
    anchor_losses = []                      # this epoch's anchor losses (a prompt slider with anchors)

    def slider_live(done):
        """A prompt slider's new prompts (the web UI's Slider prompts panel), taken at an epoch boundary: the poles
        encoded again, and a new base renders a new practice bank and becomes the previews' prompt. Training goes on
        from where it is, toward the new ends."""
        nonlocal slider_prompts, slider_guidance, slider_enc, encoded, sample_prompts, slider_anchors, anchor_enc
        new = _read_slider_live(output_dir) if slider_prompts else None
        if new is None:
            return
        # each end is the base and its own words, as the launch builds them (families/launch.py)
        prompts = [new["base"], f"{new['base']} {new['pos']}", f"{new['base']} {new['neg']}"]
        if (prompts == [str(x) for x in slider_prompts] and new["guidance"] == float(slider_guidance)
                and new["anchors"] == list(slider_anchors)):
            return
        base_changed = prompts[0] != str(slider_prompts[0])
        logger.info("[slider] new prompts from epoch %d: base '%s' | +1 -> '%s' | -1 -> '%s' (guidance %g)%s",
                    done + 1, *prompts, new["guidance"],
                    f" | anchors: {' | '.join(new['anchors'])}" if new["anchors"] else " | no anchors")
        parked = []
        try:
            enc = _encode_override(driver, te_path, prompts + new["anchors"], dit, device, parkable=not swapped)
            _all = [{k: v[None] for k, v in c.items()} for c in enc]
            slider_enc, anchor_enc = _all[:3], _all[3:]
            if base_changed:
                if desc.preview_park_optimizer and optimizer is not None:     # room for the renders, as previews do
                    for st in optimizer.state.values():
                        for k, v in st.items():
                            if torch.is_tensor(v) and v.is_cuda:
                                st[k] = v.to("cpu")
                                parked.append((st, k))
                    torch.cuda.empty_cache()
                render_bank()
            # the previews followed the old base (and its first anchor): they follow the new ones
            if prompts[0] and sample_prompts == [str(slider_prompts[0])] + list(slider_anchors[:1]):
                sample_prompts = [prompts[0]] + new["anchors"][:1]
                if encoded is not None and not sample_reference and not (sample_image and desc.preview_image):
                    encoded = [enc[0]] + enc[3:4]           # text-only previews: the new prompts' own encodings
        except Exception as exc:
            logger.warning(f"[slider] could not take the new prompts ({type(exc).__name__}: {str(exc)[:200]}) - "
                           "training goes on with the ones it had", exc_info=True)
            return
        finally:
            for st, k in parked:
                st[k] = st[k].to(device)
        slider_prompts, slider_guidance, slider_anchors = prompts, new["guidance"], new["anchors"]
        slider_history.append({"epoch": done, "prompts": prompts, "guidance": new["guidance"],
                               "anchors": new["anchors"]})
        try:
            with open(os.path.join(output_dir, SLIDER_LIVE_APPLIED), "w", encoding="utf-8") as f:
                json.dump({"epoch": done, "base": new["base"], "pos": new["pos"], "neg": new["neg"],
                           "guidance": new["guidance"], "anchors": new["anchors"],
                           "practice_rerendered": base_changed, "at": time.time()}, f)
        except OSError:
            pass

    def metadata(epoch):
        md = build_metadata(None, arch, time.time(),
                            title=metadata_title if metadata_title is not None else resolve_title(output_name, None),
                            author=None, description=None, license=metadata_license, tags=None,
                            trigger_phrase=None, thumbnail=None)
        md.update({"ss_network_module": f"fizgig.families ({desc.key}, {network_type})",
                   "ss_network_dim": str(network_dim if network_type == "lora" else lokr_factor),
                   "ss_network_alpha": str(network_alpha if network_type == "lora" else 1.0),
                   **({"ss_lokr_factor": str(lokr_factor)} if network_type == "lokr" else {}),
                   "ss_architecture": arch, "ss_epoch": str(epoch),
                   "ss_optimizer": opt_label, "ss_learning_rate": f"{learning_rate:g}",
                   "ss_training_adapter_used": str(bool(training_adapter)).lower(),
                   "ss_training_adapter_strength": f"{float(training_adapter_strength):g}"})
        if context_lora_path:
            md.update({"ss_context_lora_used": "true",
                       "ss_context_lora_strength": str(context_lora_strength)})
        if reg_keys:                         # trained beside a regularisation set (a LoRA's, the Subjects card's)
            md.update({"ss_fizgig_reg_images": str(len(reg_keys)),
                       "ss_fizgig_reg_lr_multiplier": f"{float(reg_lr_multiplier):g}"})
        if slider:
            # Keep slider settings useful without embedding user-authored prompts or anchors.
            md.update({"ss_slider": "prompt_pairs" if slider_prompts else "image_pairs",
                       "ss_slider_guidance": f"{float(slider_guidance):g}" if slider_prompts else "0",
                       "ss_slider_anchor_count": str(len(slider_anchors)) if slider_prompts else "0",
                       "ss_slider_anchor_weight": f"{float(slider_anchor_weight):g}" if slider_prompts else "0",
                       "ss_slider_diff_weight": f"{float(slider_diff_weight):g}" if not slider_prompts else "0"})
        if train_blocks:
            md.update({"ss_train_blocks": ",".join(train_blocks)})
        if masked_training:
            md.update({"ss_masked_training": "True", "ss_mask_floor": f"{float(mask_floor):g}",
                       "ss_masked_images": str(masked_images)})
            if mask_prior:
                md["ss_mask_prior"] = f"{mask_prior:g}"
        if face_on:
            md["ss_face_weight"] = f"{float(face_weight):g}"
            md["ss_face_area"] = str(face_area or "face")
            md["ss_face_cycle"] = f"{_face_cyc[0]}:{_face_cyc[1]}"
            if any(_face_end):
                md["ss_face_until"] = f"{_face_end[0]}:{_face_end[1]}"
        md.update(driver.run_metadata())
        try:                                 # the training facts: names and numbers only, never captions or paths
            _fo = dict(family_options or {})
            _best = (es.best, es.best_epoch) if es is not None and es.best is not None else tuple(_meta_best)
            _lr = None
            try:
                _lr = float(optimizer.param_groups[0]["lr"]) if optimizer is not None else None
            except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                _lr = None
            try:
                _validator_enabled = validator is not None
                _vg = len(validator.groups) if _validator_enabled else None
            except (NameError, AttributeError, TypeError):    # before validation is set up
                _validator_enabled, _vg = False, None
            try:
                _steps = step_off + global_step
            except NameError:
                _steps = global_step
            _sched = ("adaptive" if adaptive else lr_scheduler if scheduler is not None else
                      "optimizer's own" if optimizer is not None else lr_scheduler)
            _buckets = bucket_resolutions(group.datasets)
            _family_spec = {
                str(k): v for k, v in _fo.items()
                if isinstance(v, (bool, int, float))
                and not any(x in str(k).lower() for x in
                            ("direction", "target", "tag", "caption", "prompt", "path", "file", "folder",
                             "user", "author", "trigger"))
            }
            _optimizer_arg_spec = {}
            # Parse only primitive numeric/bool optimizer arguments; never store the raw free-form string.
            for _match in re.finditer(r"([A-Za-z][A-Za-z0-9_]*)=([^\s]+)", str(optimizer_args or "")):
                _key, _value = _match.group(1).lower(), _match.group(2).strip("()")
                if not re.fullmatch(r"[a-z][a-z0-9_]{0,40}", _key):
                    continue
                if _value.lower() in ("true", "false"):
                    _optimizer_arg_spec[_key] = _value.lower() == "true"
                elif re.fullmatch(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", _value, re.IGNORECASE):
                    _optimizer_arg_spec[_key] = float(_value) if any(x in _value.lower() for x in (".", "e")) else int(_value)
                elif re.fullmatch(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?,-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", _value, re.IGNORECASE):
                    _optimizer_arg_spec[_key] = [float(x) for x in _value.split(",")]
            _training_spec = {
                "model": {"family": desc.key, "architecture": arch},
                "network": {
                    "type": network_type, "rank": int(network_dim) if network_type == "lora" else None,
                    "alpha": float(network_alpha) if network_type == "lora" else None,
                    "lokr_factor": int(lokr_factor) if network_type == "lokr" else None,
                    "ema_decay": float(ema_decay or 0),
                },
                "optimizer": {
                    "name": optimizer_type, "label": opt_label, "learning_rate": float(learning_rate),
                    "arguments": _optimizer_arg_spec, "adaptive_lr": bool(adaptive_lr),
                    "adaptive_lr_min": float(adaptive_lr_min) if adaptive_lr else None,
                    "adaptive_lr_max": float(adaptive_lr_max) if adaptive_lr else None,
                    "adaptive_lr_follows_validation": bool(adaptive_lr_on_val) if adaptive_lr else None,
                },
                "schedule": {
                    "name": _sched, "warmup_steps": int(lr_warmup_steps),
                    "cycles": int(lr_scheduler_num_cycles), "power": float(lr_scheduler_power),
                    "adaptive_lr": bool(adaptive_lr),
                },
                "execution": {
                    "batch_size": int(bsz), "gradient_accumulation_steps": int(accum),
                    "effective_batch_size": int(bsz * accum), "training_precision": "bf16",
                    "base_precision": precision, "gradient_checkpointing": bool(gradient_checkpointing),
                    "checkpointed_blocks_off": int(gc_off_blocks), "blocks_to_swap": int(blocks_to_swap),
                    "torch_compile": bool(do_compile), "compiled_checkpoint_outside": do_compile == "outside",
                    "max_grad_norm": float(max_grad_norm), "background_loading": bool(_bg),
                    "send_only_swap": bool(send_only_swap), "send_only_force": bool(send_only_force),
                    "caption_dropout": float(caption_dropout),
                },
                "data": {
                    "resolution": _res, "trained_resolutions": _buckets,
                    "training_images": int(group.num_train_items), "regularization_images": int(len(reg_keys)),
                    "regularization_lr_multiplier": float(reg_lr_multiplier) if reg_keys else None,
                    "minimum_timestep": float(min_timestep), "maximum_timestep": float(max_timestep),
                    "folder_weights_enabled": bool(folder_weights),
                    "staged_training": bool(low_loader is not None),
                    "stage_until": float(stage_until) if low_loader is not None else None,
                    "stage_blend": float(stage_blend) if low_loader is not None else None,
                },
                "validation": {
                    "enabled": bool(_validator_enabled), "holdout_images": int(len(val_held)),
                    "groups": int(_vg or 1), "images_per_check": int(validation_images),
                    "timesteps_per_check": int(validation_timesteps), "every_steps": int(validation_every_steps),
                    "early_stop": bool(validation_early_stop), "patience": int(validation_patience),
                    "minimum_delta": float(validation_min_delta), "best_epoch": _best[1],
                    "best_loss": _best[0],
                },
                "training_features": {
                    "training_method": _fo.get("training_method", "standard") if desc.key == "krea2" else "standard",
                    "selective_block_check": bool(selective_global_replay),
                    "masked_training": bool(masked_training),
                    "mask_floor": float(mask_floor) if masked_training else None,
                    "mask_prior": float(mask_prior) if masked_training else None,
                    "face_boost": bool(face_on), "face_weight": float(face_weight) if face_on else None,
                    "face_area": face_area if face_on else None,
                    "face_cycle": face_cycle if face_on else None,
                    "dop": bool(dop_cond), "dop_weight": float(dop_weight) if dop_cond else None,
                    "dop_every": int(dop_every) if dop_cond else None,
                    "training_maps": bool(training_maps), "family_options": _family_spec,
                },
                "runtime": {
                    "training_seconds": round(time.time() - _meta_t0, 1),
                    "peak_reserved_vram_gb": round(float(_train_peak[0]), 2),
                },
            }
            for k, v in training_metadata(
                    seed=seed, batch_size=bsz, grad_accum=accum, epochs=max_train_epochs, epoch=epoch,
                    steps=_steps, steps_per_epoch=steps_per_epoch,
                    max_steps=steps_per_epoch * max_train_epochs, num_images=group.num_train_items,
                    scheduler=_sched, warmup_steps=lr_warmup_steps, resolution=_res,
                    buckets=_buckets, mixed_precision="bf16", base_precision=precision,
                    base_model=dit_path, datasets=group.datasets,
                    training_method=(_fo.get("training_method") if desc.key == "krea2" else None),
                    selective_block_check=selective_global_replay,
                    folder_balance=None, validation_groups=_vg,
                    best_epoch=_best[1], best_val_loss=_best[0], current_lr=_lr,
                    training_spec=_training_spec, started_at=_meta_t0).items():
                md.setdefault(k, v)          # an existing key (a family's own) is never replaced
        except Exception:                    # never in the way of a save
            logger.debug("[save] training facts left out of the metadata", exc_info=True)
        return md

    def boundary(phase, epoch, *, check=False, training=None, stamp=None):
        if not strict_epoch:
            return
        if check:
            verify_boundary(dit, net, optimizer, ema, vae, device, dit.training if training is None else training,
                            park_vae=park_vae, ring_backing=ring_backing)
            if adam_final and hasattr(optimizer,"_validate_live"):
                optimizer._validate_live()
            if stamp is not None and optimizer_stamp(optimizer) != stamp:
                raise RuntimeError("boundary optimizer state changed during evaluation/export")
        stats = torch.cuda.memory_stats(device)
        free, total = torch.cuda.mem_get_info(device)
        record = dict(phase=phase, epoch=epoch, updates=geometry_updates, verified=check,
                      allocated_bytes=torch.cuda.memory_allocated(device),
                      reserved_bytes=torch.cuda.memory_reserved(device),
                      driver_free_bytes=free, driver_total_bytes=total,
                      alloc_retries=stats.get("num_alloc_retries", 0), oom=stats.get("num_ooms", 0),
                      gradient_bytes=sum(p.grad.numel()*p.grad.element_size() for p in net.parameters() if p.grad is not None))
        logger.info("[geometry-quality-boundary] %s", json.dumps(record, allow_nan=False, separators=(",", ":")))

    def save_lora(path, epoch):
        if strict_epoch:
            stamp, was_training = optimizer_stamp(optimizer), dit.training
            boundary("before-save", epoch)
        if ftr is not None:
            ftr.save(path, epoch)
            return
        if ema is not None:
            ema.swap_in()
        try:
            if calibration_active and net.has(CALIBRATION) and ftr is None:
                from safetensors.torch import save_file
                from fizgig.families.lora import TRAINABLE as _TRAINABLE
                baked, ranks = net.bake([_TRAINABLE, CALIBRATION], dtype=torch.bfloat16)
                if desc.lora.save_fused:
                    baked = driver.export_lora_state_dict(baked)
                md = metadata(epoch)
                merged_rank = max(ranks.values() or [int(network_dim)])
                md["ss_network_dim"] = str(merged_rank)
                md["ss_network_alpha"] = str(merged_rank)
                save_file(baked, path, metadata={k: str(v) for k, v in md.items()})
            else:
                net.save(path, metadata(epoch))
        finally:
            if ema is not None:
                ema.swap_out()
        if strict_epoch:
            boundary("after-save", epoch, check=True, training=was_training, stamp=stamp)
        logger.info(f"[save] {path}")

    previews_off = [False]

    _train_peak = [0.0]                      # training's own reserved peak over the epochs so far
    from contextlib import nullcontext
    from fizgig.training.memory_telemetry import PhaseTelemetry, CudaCounters, optimizer_inventory
    memory_probe = PhaseTelemetry(CudaCounters(device), memory_mode) if memory_mode != 'off' else None
    from fizgig.training.backward_suite import research_ops
    def _update_research_ops():
        return research_ops(suite_features) if (pair_case in UPDATE_CASES or full_quality) and suite_features else nullcontext()
    def _memory_phase(name, step):
        return memory_probe.phase(name, step) if memory_probe is not None else nullcontext()
    def _memory_training_peaks():
        if closeout_probe is not None:
            return closeout_probe.training_peaks()
        return memory_probe.training_peaks() if memory_probe is not None else (torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device))

    def _vram_record():
        """What the plan said against what this run held - training's peak and its previews' (vram_plan.record)."""
        if not (_vram_learn and not share_worker and torch.cuda.is_available() and _train_peak[0] > 0):
            return
        try:
            _swap = max(0, blocks_to_swap) if precision != "nf4" else 0
            _pred = quant.predicted_gb(desc, precision, _swap, _vram_mp, bsz)
            if _pred is not None:
                vram_plan.record(vram_plan.key(desc.key, precision, network_type, optimizer_type), output_name,
                                 _pred + _vram_adapter + _vram_corr.get(precision, 0.0), _train_peak[0],
                                 info={"rank": int(network_dim), "mp": round(_vram_mp, 3), "swap": _swap,
                                       "batch": bsz, "base": round(_pred, 3),
                                       "extra": round(_vram_adapter - _vram_reserve, 3),
                                       "previews": _vram_previews, "card": round(quant.card_gb(), 1),
                                       **({"gpu": _vram_gpu} if _vram_gpu else {}),
                                       **({"preview": round(PREVIEW_PEAK_GB[0], 3)} if PREVIEW_PEAK_GB[0] else {})})
        except Exception:
            logger.debug("[vram] couldn't record this run's peak", exc_info=True)

    def previews(epoch):
        """The epoch's previews. A preview that fails (out of memory, say) switches previews off for the rest of the
        run and training carries on, as the original Krea 2 trainer did: a picture is never worth the run."""
        if encoded is None or previews_off[0]:
            if strict_epoch:
                raise RuntimeError("1 MP boundary safety requires all scheduled previews")
            return
        if torch.cuda.is_available():         # training's peak so far, before the preview resets the counter
            _train_peak[0] = max(_train_peak[0], _memory_training_peaks()[1] / 1024 ** 3)
        with _memory_phase("preview", epoch):
            _run_memory_preview(epoch)

    def _run_memory_preview(epoch):
        if strict_epoch:
            stamp, was_training = optimizer_stamp(optimizer), dit.training
            cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state(device)
            py_rng = random.getstate()
            boundary("before-preview", epoch)
            try:
                try:
                    _previews(epoch)
                finally:
                    restore_all([("CPU RNG", lambda: torch.set_rng_state(cpu_rng)),
                                 ("CUDA RNG", lambda: torch.cuda.set_rng_state(cuda_rng, device)),
                                 ("Python RNG", lambda: random.setstate(py_rng))])
                boundary("after-preview", epoch, check=True, training=was_training, stamp=stamp)
            except Exception:
                try:
                    boundary("preview-failed", epoch)
                except Exception:
                    logger.exception("[boundary] could not capture preview failure memory")
                raise
            return
        parked = []
        try:
            if desc.preview_park_optimizer and optimizer is not None:
                for st in optimizer.state.values():
                    for k, v in st.items():
                        if torch.is_tensor(v) and v.is_cuda:
                            st[k] = v.to("cpu")
                            parked.append((st, k))
                if parked:
                    torch.cuda.empty_cache()
                    logger.info(f"[preview] {len(parked)} optimizer tensors parked on CPU for the preview")
            _previews(epoch)
        except RestorationError:
            raise
        except Exception as exc:
            previews_off[0] = True
            logger.warning(f"[previews] the epoch {epoch} preview failed ({type(exc).__name__}: {str(exc)[:200]}) - "
                           f"previews are off for the rest of this run; training continues", exc_info=True)
            gc.collect()
            torch.cuda.empty_cache()
        finally:
            def unpark_state(st,k):
                st[k] = st[k].to(device)
            restore_all([("preview optimizer state", lambda st=st,k=k: unpark_state(st,k)) for st,k in parked])
            if ema is not None:
                ema.assert_raw()

    ov_cache = [None, None]                  # the override's prompts and their encoding, kept while they don't change

    def _preview_due(done):
        """This epoch previews, by the launch cadence or the live override's (the Samples tab, changed mid-run)."""
        every, until, after = sample_every_n_epochs, sample_until_epoch, sample_every_n_epochs_after
        ov = _read_sample_override(output_dir)
        if strict_epoch and ov:
            raise RuntimeError("Matched research does not permit live preview overrides")
        if ov:
            every = ov["every"] if ov.get("every") else every
            until = ov["until"] if ov.get("until") is not None else until
            after = ov["after"] if ov.get("after") is not None else after
        return preview_due(done, every, until, after)
    speed_bad = [False]                      # the speed LoRA matched no layers: not tried again
    ck_tried = [None]                        # the preview checkpoint a live change last asked for
    compared = [0]                           # the helper's last Check picture request this run answered

    def _previews(epoch):
        conds, w, h, sd, prompts = encoded, sample_width, sample_height, sample_seed, sample_prompts
        steps_now, cfg_now, ask_steps, ask_cfg = sample_steps, sample_cfg_scale, asked_steps, asked_cfg
        speed_now = speed_desc.settings if (speed_lora and speed_desc) else None
        base_strength = (speed_desc.strength if speed_lora_strength is None else speed_lora_strength) \
            if speed_now is not None else 0
        strength_now = base_strength
        ov = _read_sample_override(output_dir)
        if strict_epoch and ov:
            raise RuntimeError("1 MP matched research previews do not permit live overrides")
        if ov and slider:       # a slider preview is its own prompt across strengths: an override never applies
            logger.info("[sample override] ignored - slider previews always show the slider's own prompt")
            ov = None
        if ov:
            logger.info(f"[sample override] active - {len(ov['prompts'])} prompt(s), '{ov['prompt'][:60]}' "
                        f"seed={ov['seed']} {ov['width']}x{ov['height']}")
            try:
                if ov_cache[0] != ov["prompts"]:     # encoded again only when the prompts changed
                    pic = open_upright(sample_image) if (sample_image and desc.preview_image and not ref_imgs) else None
                    ov_cache[:] = [list(ov["prompts"]), _encode_override(driver, te_path, ov["prompts"], dit, device,
                                                                         parkable=not swapped, references=ref_imgs,
                                                                         image=pic)]
                conds = ov_cache[1]
                sd, prompts = ov["seed"], list(ov["prompts"])
                if ov.get("steps"):
                    steps_now = ask_steps = ov["steps"]
                if ov.get("cfg") is not None:
                    cfg_now = ask_cfg = ov["cfg"]
                if ov.get("turbo") is not None:
                    if speed_now is None and ov["turbo"] > 0:
                        logger.info("[sample override] Turbo strength ignored - no Turbo LoRA file is set in "
                                    "Preferences for this run")
                    elif speed_now is not None:
                        strength_now = ov["turbo"]
                if not ref_imgs:        # an edit keeps the reference's canvas: its latents are already encoded
                    w, h = ov["width"], ov["height"]
                    if canvas_cap and max(w, h) > canvas_cap:
                        w, h = _cap_canvas(w, h, canvas_cap)
            except RestorationError:
                raise
            except Exception:
                logger.exception("[sample override] could not encode the override prompt - using the configured ones")
                conds = encoded
        if not sd:          # seed 0 = a fresh random seed every preview round, as on the other trainers
            sd = random.randint(1, 2 ** 31 - 1)
        if cfg_now and cfg_now > 1.0 and neg is None:
            # CFG asked for mid-run on a run that has no negative encoded (a CFG-free family): render without it
            logger.warning(f"[sample] CFG {cfg_now:g} needs a negative prompt this run did not encode - this preview "
                           "renders at CFG 1")
            cfg_now = 1.0
        _record_round(sample_dir, output_name, epoch, prompts)   # before any picture of this round appears
        nonlocal ckpt_previews
        on_ck = ckpt_previews is not None
        if strict_epoch and on_ck:
            raise RuntimeError("1 MP matched research requires resident-model previews")
        if ov and ov.get("checkpoint") is not None and not slider and encoded is not None:
            # the Samples tab's preview-model tick, changed while the run goes: unticked = this round on the training
            # model (with the tab's own steps and CFG), ticked = on the checkpoint, loaded the first time it's asked for
            want = ov["checkpoint"]
            if not want:
                on_ck = False
            elif ckpt_previews is None or os.path.normcase(ckpt_previews.path) != os.path.normcase(want):
                if ck_tried[0] != want:         # asked once per file: a run that can't take it says so once
                    ck_tried[0] = want
                    ckpt_previews = _make_ckpt_previews(want) or ckpt_previews
                on_ck = ckpt_previews is not None and os.path.normcase(ckpt_previews.path) == os.path.normcase(want)
        if speed_now is not None:       # the Turbo LoRA at this round's strength; 0 = this round without it
            if strength_now <= 0:
                speed_now = None
            elif not on_ck or slider:     # on the training model: loaded the first time it is asked for
                if net.has(SPEED) or (not speed_bad[0] and _add_speed(strength_now)):
                    net.set_strength(SPEED, strength_now)
                else:
                    speed_bad[0], speed_now = True, None
            if on_ck and speed_now is not None and ckpt_previews.speed is None:
                speed_now = None                # the Turbo LoRA was added for the training model's previews
        if on_ck and not slider:
            ck = desc.preview_checkpoint_sampling          # the checkpoint's own recipe (Distilled: 4 steps, no CFG)
            # a checkpoint that takes the speed LoRA (Kromoss): this round with it while its strength is above 0
            turbo_ck = ckpt_previews.speed is not None and speed_now is not None
            ck_steps = (steps_now if turbo_ck else (ask_steps or ck.steps))
            ck_cfg = (cfg_now if turbo_ck else (ck.cfg if ask_cfg is None else ask_cfg))
            if not turbo_ck and ck.cfg <= 1.0 < ck_cfg:
                # a guidance-distilled checkpoint (Qwen's Turbo, Klein's Distilled) renders burnt above CFG 1
                logger.info(f"[sample] {os.path.basename(ckpt_previews.path)} renders at CFG 1 (it's distilled); the "
                            f"CFG {ck_cfg:g} asked for is for the training model's previews")
                ck_cfg = 1.0
            # a helper renders this round on the same checkpoint, from the epoch's LoRA (#339: MOSS-Image's SFT
            # previews stayed on the training GPU with a helper standing by); Check picture stays on this GPU
            hp_ck = _helper_previews(output_dir) if not (ref_latents or finetune or calibration_active) else None
            pcf = desc.preview_checkpoint()
            if hp_ck and not hp_ck.get("compare") and pcf is not None:
                rd = os.path.join(output_dir, HELPER_ROUNDS, f"{epoch:06d}")
                try:
                    os.makedirs(rd, exist_ok=True)
                    if ema is not None:
                        ema.swap_in()
                    try:
                        net.save(os.path.join(rd, "lora.safetensors"), dtype=torch.bfloat16)   # as the checkpoint takes it
                    finally:
                        if ema is not None:
                            ema.swap_out()
                    cpu = lambda x: ({k: cpu(v) for k, v in x.items()} if isinstance(x, dict) else
                                     [cpu(v) for v in x] if isinstance(x, (list, tuple)) else
                                     x.detach().cpu() if torch.is_tensor(x) else x)
                    torch.save({"conds": cpu(conds), "neg": cpu(neg)}, os.path.join(rd, "conds.pt"))
                    job = {"family": desc.key, "epoch": epoch, "output_name": output_name, "prompts": list(prompts),
                           "conds": "conds.pt", "negative": (sample_negative or "") if neg is not None else None,
                           "seed": sd, "width": w, "height": h, "steps": ck_steps, "cfg": ck_cfg,
                           "turbo": strength_now if turbo_ck else 0.0, "look": 0.0, "strengths": [],
                           "checkpoint": {"pref_key": pcf[0].pref_key, "name": os.path.basename(ckpt_previews.path),
                                          "int8": bool(ckpt_previews.int8), "turbo": bool(turbo_ck)},
                           "network": {"dim": network_dim, "alpha": network_alpha, "type": network_type,
                                       "factor": lokr_factor, "blocks": None},
                           "options": dict(family_options or {}), "precision": precision,
                           "context": [context_lora_path, context_lora_strength] if context_lora_path else None,
                           "lowmem": False}
                    with open(os.path.join(rd, "round.json.tmp"), "w", encoding="utf-8") as f:
                        json.dump(job, f)
                    os.replace(os.path.join(rd, "round.json.tmp"), os.path.join(rd, "round.json"))
                    logger.info(f"[sample] epoch {epoch}: previews on {os.path.basename(ckpt_previews.path)} handed to "
                                f"{hp_ck.get('name') or 'the helper'} - training carries on")
                    write_mode({"model": os.path.basename(ckpt_previews.path), "steps": ck_steps, "cfg": ck_cfg,
                                "turbo": speed_desc.name if turbo_ck else "", "strength": strength_now if turbo_ck else 0},
                               epoch, False, hp_ck.get("name") or "helper")
                    last_prompt[0] = prompts[-1] if prompts else None
                    _record_prompts(sample_dir, output_name, epoch, prompts)
                    return
                except RestorationError:
                    raise
                except Exception:
                    logger.warning("[sample] could not hand the previews to the helper - rendering them here",
                                   exc_info=True)
                    shutil.rmtree(rd, ignore_errors=True)

            def _ck_render(m, fl, swp):
                if turbo_ck and not fl.has(SPEED):     # loaded onto the checkpoint the first round that asks for it
                    fl.add_file(ckpt_previews.speed[0], SPEED, strength_now)
                    driver.frozen_file_added(m, ckpt_previews.speed[0], strength_now, "speed")
                if ckpt_previews.speed is not None and fl.has(SPEED):
                    fl.set_strength(SPEED, strength_now if turbo_ck else 0.0)
                return _render_previews(
                    driver, m, fl, vae, conds, sample_dir, epoch, output_name=output_name, steps=ck_steps, cfg=ck_cfg,
                    neg=neg, width=w, height=h, seed=sd,
                    # the asked CFG, not the checkpoint's own: _render_previews reads CFG 1 as "the recipe's"
                    speed=speed_desc.settings if turbo_ck else dataclasses.replace(ck, cfg=ck_cfg),
                    swapped=bool(swp), refs=ref_latents)
            ckpt_previews.render(dit, net, ema, _ck_render)
            write_mode({"model": os.path.basename(ckpt_previews.path), "steps": ck_steps, "cfg": ck_cfg,
                        "turbo": speed_desc.name if turbo_ck else "", "strength": strength_now if turbo_ck else 0},
                       epoch)
            last_prompt[0] = prompts[-1] if prompts else None
            _record_prompts(sample_dir, output_name, epoch, prompts)
            return
        hp = _helper_previews(output_dir) if not (strict_epoch or slider or ref_latents or finetune or calibration_active) else None
        compare = None  # Check picture: this round renders here too, and the helper's is compared with it
        if hp and hp.get("compare") and hp["compare"] == compared[0]:
            hp = {**hp, "compare": 0}                   # that request was this run's already
        if hp:          # a helper renders this round from the epoch's LoRA, with the same setup: training goes on
            lp, ls = ((ov["look"], ov.get("look_strength")) if ov and ov.get("look") is not None
                      else (preview_lora, preview_lora_strength))
            look_on = bool(lp) and look_said[0] != "bad"   # ticked: the helper fetches its own copy if need be
            if hp.get("compare"):                           # Check picture: exactly as this GPU renders it now
                look_on = bool(_look_ready(lp, ls)) if lp else False
            rd = os.path.join(output_dir, HELPER_ROUNDS, f"{epoch:06d}")
            try:
                os.makedirs(rd, exist_ok=True)
                if ema is not None:
                    ema.swap_in()
                try:
                    # exactly what trains; half the size (bf16) for a helper on a slow link (the lead measures it)
                    net.save(os.path.join(rd, "lora.safetensors"),
                             dtype=torch.bfloat16 if hp.get("dtype") == "bf16" else torch.float32)
                finally:
                    if ema is not None:
                        ema.swap_out()
                # the encoded prompts too: the helper needs no text encoder, and conditions exactly as here
                cpu = lambda x: ({k: cpu(v) for k, v in x.items()} if isinstance(x, dict) else
                                 [cpu(v) for v in x] if isinstance(x, (list, tuple)) else
                                 x.detach().cpu() if torch.is_tensor(x) else x)
                torch.save({"conds": cpu(conds), "neg": cpu(neg)}, os.path.join(rd, "conds.pt"))
                job = {"family": desc.key, "epoch": epoch, "output_name": output_name, "prompts": list(prompts),
                       "conds": "conds.pt",
                       "negative": (sample_negative or "") if neg is not None else None, "seed": sd,
                       "width": w, "height": h, "steps": steps_now, "cfg": cfg_now,
                       "turbo": strength_now if speed_now is not None else 0.0,
                       "look": (ls or preview_lora_strength) if look_on else 0.0,
                       "strengths": list(sample_strengths) if epoch > 0 else [],
                       "network": {"dim": network_dim, "alpha": network_alpha, "type": network_type,
                                   "factor": lokr_factor, "blocks": sorted(train_blocks) if train_blocks else None},
                       "options": dict(family_options or {}),
                       "precision": precision, "context": [context_lora_path, context_lora_strength]
                       if context_lora_path else None, "lowmem": bool(lowmem)}
                if hp.get("compare"):
                    compared[0] = hp["compare"]
                    compare = (rd, job)
                    raise _Compare
                with open(os.path.join(rd, "round.json.tmp"), "w", encoding="utf-8") as f:
                    json.dump(job, f)
                os.replace(os.path.join(rd, "round.json.tmp"), os.path.join(rd, "round.json"))
                logger.info(f"[sample] epoch {epoch}: previews handed to {hp.get('name') or 'the helper'} "
                            "- training carries on")
                last_prompt[0] = prompts[-1] if prompts else None
                _record_prompts(sample_dir, output_name, epoch, prompts)
                write_mode({"model": "", "steps": steps_now, "cfg": cfg_now,
                            "turbo": speed_desc.name if speed_now else "",
                            "strength": strength_now if speed_now else 0}, epoch, look_on, hp.get("name") or "helper")
                return
            except _Compare:
                logger.info(f"[sample] epoch {epoch}: Check picture - rendered here and on "
                            f"{hp.get('name') or 'the helper'}, to compare")
            except RestorationError:
                raise
            except Exception:
                logger.warning("[sample] could not hand the previews to the helper - rendering them here",
                               exc_info=True)
                shutil.rmtree(rd, ignore_errors=True)
        local = _render_previews(driver, dit, net, vae, conds, sample_dir, epoch, output_name=output_name,
                         steps=steps_now, cfg=cfg_now, neg=neg, width=w, height=h,
                         seed=sd, ema=ema,
                         speed=speed_now, lowmem=lowmem,
                         swapped=bool(swapped), refs=ref_latents, slider=slider,
                         boundary=boundary if strict_epoch else None, park_vae=park_vae,
                         strengths=sample_strengths if epoch > 0 else (),   # before training the LoRA is all zero
                         look=(look_now := (_look_ready() if not ov or ov.get("look") is None   # as launched
                                            else ov["look"] != "" and _look_ready(ov["look"], ov.get("look_strength")))))
        if adam_final and hasattr(optimizer,"_validate_live"):
            optimizer._validate_live()  # preview must preserve trainable slab storage
        if compare is not None:     # the helper's copy of this round, for Check picture (not for the gallery)
            rd, job = compare
            job["compare"] = [os.path.abspath(p) for p in local]
            with open(os.path.join(rd, "round.json.tmp"), "w", encoding="utf-8") as f:
                json.dump(job, f)
            os.replace(os.path.join(rd, "round.json.tmp"), os.path.join(rd, "round.json"))
        last_prompt[0] = prompts[-1] if prompts else None
        _record_prompts(sample_dir, output_name, epoch, prompts)
        write_mode({"model": "", "steps": steps_now, "cfg": cfg_now, "turbo": speed_desc.name if speed_now else "",
                    "strength": strength_now if speed_now else 0}, epoch, look_now)

    def _make_ckpt_previews(path):
        """Previews on this preview checkpoint, or None (with the reason logged): at the start, or when the Samples
        tab's tick turns it on mid-run."""
        if not desc.train_preview_checkpoint:
            logger.warning(f"[sample] {desc.display_name} has no checkpoint previews - ignoring --preview_checkpoint")
        elif finetune:      # the checkpoint carries a LoRA; a fine-tune changes the model itself, so it previews on that
            logger.info("[sample] a fine-tune previews on the model it trains, not the preview checkpoint")
        elif not os.path.isfile(path):
            logger.warning(f"[sample] preview checkpoint {path} not found - previews use the training model")
        else:
            from fizgig.families.base_check import checkpoint_takes_speed
            ck_speed = speed_lora if (speed_lora and speed_desc and checkpoint_takes_speed(desc, path)) else None
            if ck_speed:
                logger.info(f"[sample] {os.path.basename(path)} takes the {speed_desc.name}: previews on it use it "
                            f"while its strength is above 0")
            return _CheckpointPreviews(
                driver, path, device, preview_checkpoint_cache, preview_int8,
                context=(context_lora_path, context_lora_strength) if context_lora_path else None,
                speed=(ck_speed, speed_desc.strength if speed_lora_strength is None else speed_lora_strength)
                if ck_speed else None)
        return None

    ckpt_previews = _make_ckpt_previews(preview_checkpoint) if (preview_checkpoint and encoded is not None) else None
    def write_mode(mode, epoch=None, look=False, helper=""):
        """What this run's previews render with now, for the gallery (<sample_dir>/.previews_<name>.json): written at
        the start and after each preview round, so a live change of steps, CFG or Turbo strength shows. After a round
        (`epoch`) its setup joins `rounds` (epoch -> checkpoint / look / turbo), so each picture keeps its own."""
        if mode.get("turbo") and speed_desc is not None and speed_desc.gallery_note:
            mode = {**mode, "turbo_note": speed_desc.gallery_note}     # the family's word on its Turbo previews
        path = os.path.join(sample_dir, f".previews_{output_name}.json")
        try:
            with open(path, encoding="utf-8") as f:
                rounds = json.load(f).get("rounds") or {}               # this run's earlier rounds (a resume's too)
        except (OSError, ValueError, AttributeError):
            rounds = {}
        if epoch is not None:
            rounds[str(epoch)] = {"checkpoint": bool(mode.get("model")), "look": bool(look),
                                  **({"small": f"{sample_width} × {sample_height}"} if small_from else {}),
                                  "turbo": bool(mode.get("turbo")), **({"helper": helper} if helper else {})}
        mode = {**mode, "family": desc.key, "rounds": rounds}
        try:
            os.makedirs(sample_dir, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(mode, f)
        except OSError as e:
            logger.warning(f"[sample] could not record the preview settings ({e})")

    if encoded is not None:         # what this run's previews render with, at the start
        if ckpt_previews is not None and not slider:
            ck = desc.preview_checkpoint_sampling
            mode = {"model": os.path.basename(preview_checkpoint), "turbo": "",
                    "steps": asked_steps or (ck.steps if ck else sample_steps),
                    "cfg": (ck.cfg if ck else sample_cfg_scale) if asked_cfg is None
                    else (1.0 if ck and ck.cfg <= 1.0 else asked_cfg)}
            if ckpt_previews.speed is not None and not speed_idle:
                mode.update(turbo=speed_desc.name, strength=ckpt_previews.speed[1], steps=sample_steps,
                            cfg=sample_cfg_scale)
        else:
            mode = {"model": "", "steps": sample_steps, "cfg": sample_cfg_scale,
                    "turbo": speed_desc.name if (speed_lora and speed_desc and not speed_idle) else "",
                    "strength": (speed_desc.strength if speed_lora_strength is None else speed_lora_strength)
                    if (speed_lora and speed_desc and not speed_idle) else 0}
        write_mode(mode)

    def state(epoch, required=False, mid=None):
        """Save the resume state. A failed write (a full disk, or a sync / antivirus program holding the file) is
        retried once, then only warned about: the epoch's LoRA is already saved, and the state only serves a resume.
        A pause needs it (required=True), so there the second failure stops the run.
        mid: a Save & stop restore point inside epoch `epoch` + 1 (the batches it already trained, see
        _save_and_stop), saved as that epoch's folder."""
        if vesper_case in (vesper.COMPACT_CASES if vesper_case else ()):
            if mid is not None:
                raise RuntimeError("Vesper research supports epoch-boundary checkpoints only")
            _contract = json.loads((Path(output_dir).parent / vm.MANIFEST).read_text(encoding="utf-8"))["dataset_contract"]
            _vesper_payload = vc.pack(driver,optimizer,gen,loader.generator,list(getattr(group,"datasets",[])),
                case=vesper_case,profile=vesper_profile,epoch=epoch,step=global_step,contract=_contract,
                rows=vesper_rows,validation=vesper_val,initial=vesper_initial,previous=vesper_previous)
            _vesper_payload["raw_fingerprint"] = vm.fingerprint(vm.snapshot(net))
            _vesper_payload["optimizer_fingerprint"] = vm.input_hash(optimizer.state_dict())
            _vesper_payload["ema_fingerprint"] = vm.input_hash(ema.state_dict())
        else:
            _vesper_payload = None
        for attempt in (1, 2):
            try:
                _save_state(output_dir, output_name, net, optimizer, epoch=epoch, global_step=global_step,
                            arch_id=state_arch, ema=ema, folder_epoch=None if mid is None else epoch + 1,
                            calibration_path=calibration_file, vesper_payload=_vesper_payload, training_generator=gen,
                            extra={"learning_rate": box_learning_rate,
                                   "gradient_accumulation_steps": accum,
                                   "scheduler_steps": None if scheduler is None else int(scheduler.last_epoch),
                                   "scheduler_recipe": scheduler_recipe,
                                   **({"adaptive_lr_state": adaptive.state_dict()} if adaptive else {}),
                                   **({"mid_epoch": mid} if mid is not None else {}),
                                   **({"early_stop": es.state_dict()} if es is not None else {}),
                                   **({"batch_size": bsz} if bsz > 1 else {}),
                                   **({"selective_global_replay": driver.selective_state_dict()}
                                      if selective_global_replay else {}),
                                   # the pictures set aside for validation: a resume holds out the same ones
                                   **({"validation_holdout": {"paths": holdout_list["paths"],
                                                              "names": holdout_list.get("names") or []}}
                                      if holdout_list else {})})
                return True
            except NumericalError:
                raise
            except (OSError, RuntimeError) as e:
                if attempt == 2 and required:
                    raise
                if attempt == 1:
                    what = f"epoch {epoch} resume state" if mid is None else "Save & stop restore point"
                    logger.warning(f"[state] saving the {what} failed ({e}) - trying again")
                    time.sleep(5)
                else:
                    # Staged publication preserves an existing valid restore point.
                    logger.warning(f"[state] the epoch {epoch} resume state could not be saved ({e}). Training "
                                   f"carries on and the epoch's LoRA is saved; only resuming from this epoch is "
                                   f"lost. Check free disk space, and keep the output folder out of OneDrive / "
                                   f"Dropbox sync: {output_dir}")
        return False

    if sample_at_first and start_epoch == 0:
        previews(ftr.epochs_done if ftr is not None else 0)

    # ---- train ----------------------------------------------------------------------------------
    gen = torch.Generator().manual_seed(seed + start_epoch)
    if resume_state_dir and vesper_resume is None:
        saved_gen = meta.get("_training_generator_state")
        if saved_gen is not None and int(meta.get("batch_size",1)) == bsz:
            gen.set_state(saved_gen)
        else:
            logger.warning("[resume] private generator continuation unavailable (legacy state or changed batch size)")
    pause_flag = os.path.join(output_dir, ".pause_requested")
    recorder = LossRecorder()
    # the web UI's loss graph: each step's loss, numbered across a resume / a fine-tune's continuation
    step_off = ftr.epochs_done * steps_per_epoch if ftr is not None else 0
    steplog = StepLog(output_dir, output_name, start_step=step_off + global_step)
    _pf_seen = [None]                    # PoLoRA: the last optimizer step whose factor sizes went to the graph
    for _w in ("sample", "save", "reclaim", "savestop"):   # a request left from an earlier run is not this one's
        take_request(output_dir, _w)
    # Save & stop (Pause pressed again): the batches this epoch has trained so far, [keys, loss or None] each, so a
    # resume from the restore point trains only the rest of the epoch. The epoch's batches are the same on a resume
    # (buckets shuffle by seed + epoch); only their order is drawn afresh, hence the keys.
    epoch_done = []
    best_train_candidate = [None]  # score from _flush; only saved at an optimizer boundary
    resume_left = {}                 # the restore point's batches still to pass over: key -> [losses]
    if resume_mid:
        for _k, _l in resume_mid.get("batches") or []:
            resume_left.setdefault(tuple(_k), []).append(_l)
        _seeds = resume_mid.get("dataset_seeds") or []
        _dss = list(getattr(group, "datasets", []))
        if len(_seeds) == len(_dss) and all(isinstance(x, int) for x in _seeds):
            for _ds, _sd in zip(_dss, _seeds):      # before the first batch: the epoch's buckets shuffle as they did
                _ds.seed = _sd
    # Reclaim VRAM (training/vram_reclaim.py): Windows' sysmem fallback put part of the run in system RAM and it
    # stays there after the other app lets go. Auto: a sustained slowdown, then a reclaim once the whole card shows
    # a little free VRAM again (vram_reclaim.RECLAIM_FREE_GB, 0.1 GB) - it waits as long as that takes.
    _cuda = torch.device(device).type == "cuda" and torch.cuda.is_available()
    vram_watch = vram_reclaim.SlowdownWatch(
        ratio=reclaim_slowdown, slow_steps=reclaim_slow_steps, warmup_steps=reclaim_warmup_steps,
        cooldown=reclaim_cooldown, max_tries=reclaim_max_tries, min_free_gb=reclaim_min_free_gb) if (auto_reclaim_vram and _cuda and ftr is None) \
        else None
    step_clock = {"t": 0.0, "dirty": True}  # this optimizer step's training seconds; dirty: not a clean step

    def _reclaim_vram(why, manual=False):
        _tr = time.time()
        try:
            res = vram_reclaim.reclaim(modules=(dit, net), optimizers=(optimizer,),
                                       extra=(ema.shadow,) if ema is not None else (), device=device)
            say(logger, vram_reclaim.describe(res))
            logger.debug(f"[vram] reclaim ({why}) at step {global_step}: {res}")
        except Exception as _e:              # never the end of a run: it trains on where it was
            say(logger, f"[vram] Reclaim failed ({_e}); training goes on as it was.", logging.WARNING)
            step_clock["reclaim_failed"] = True
        else:
            step_clock["reclaim_failed"] = False
        if vram_watch is not None:
            vram_watch.reclaimed(manual=manual)
        step_clock["dirty"] = True
        progress.start_t += time.time() - _tr    # the bar's rate stays the training's
    # a test setting, ignored unless set: FIZGIG_TEST_VRAM_CAP_GB caps this process's VRAM (a real CUDA out-of-memory
    # where Windows would otherwise spill into shared memory), from step FIZGIG_TEST_VRAM_CAP_AT_STEP (default 0)
    test_cap = _test_vram_cap(device)
    progress = tqdm(total=step_off + (1 if vesper_block27 else 8 if vesper_trace else steps_per_epoch * max_train_epochs), initial=step_off + global_step,
                    desc="steps", smoothing=0)
    between = [None]          # when the last epoch's steps ended: the time until the next epoch's is left out of s/it
    dit.train()
    pending = 0                            # micro-batches backpropagated since the last optimizer step
    lr_acc = []                            # this window's per-step LR multipliers (driver.step_policy)

    _block_params = {}

    def _step_freeze(blocks):
        """requires_grad off for the trainable adapter's parameters in `blocks` (block ids) - under a fine-tune, the
        active window's weights in those blocks; returns them."""
        if not blocks:
            return []
        if ftr is not None:
            out = [p for p in ftr.be.params_in_blocks(blocks) if p.requires_grad]
            for p in out:
                p.requires_grad_(False)
            return out
        if not _block_params:
            from fizgig.families.lora import TRAINABLE as _TR
            for _full, _w in net.wrapped.items():
                if _TR in _w.adapters:
                    _block_params.setdefault(driver.block_of(_full), []).extend(_w.adapters[_TR].parameters())
        out = [p for b in blocks for p in _block_params.get(b, ())]
        for p in out:
            p.requires_grad_(False)
        return out

    def _share_combine(sn):
        """The helper's share back: start + this GPU's change + the helper's (what one GPU would have moved over the
        whole epoch, give or take both halves starting from the same point). If it doesn't come back in time, the
        round's epochs it held are returned: this GPU then trains those images itself, so every image still trains
        every epoch."""
        from safetensors.torch import load_file, save_file
        took = time.time() - sn["t0"]
        _write_json(os.path.join(sn["dir"], "lead.json"), {"steps": sn["steps"], "seconds": round(took, 1)})
        theirs = os.path.join(sn["dir"], "theirs.safetensors")
        deadline, cap = time.time() + max(120.0, 3 * took), time.time() + 900
        if not os.path.exists(theirs):
            logger.info(f"[share] epoch {sn['epoch']}: waiting for {sn['name']}'s share")
        while not os.path.exists(theirs) and time.time() < min(deadline, cap):
            if os.path.exists(os.path.join(sn["dir"], "failed.json")):
                break
            _f = _helper_share(output_dir)              # still sending, training or handing it back: wait on
            if _f and int(_f.get("busy") or 0) == sn["epoch"]:
                deadline = max(deadline, time.time() + 60)
            time.sleep(0.5)
        # closed: whatever arrives for this round from now on is too late (the helper's side drops it)
        _write_json(os.path.join(sn["dir"], "closed.json"), {"at": time.time()})
        try:
            if not os.path.exists(theirs):
                logger.warning(f"[share] epoch {sn['epoch']}: {sn['name']}'s share didn't come back - this GPU "
                               "trains its images too")
                return list(range(sn["epoch"], sn["last"] + 1))
            mine = net.state_dict(torch.float32)
            try:
                th = load_file(theirs)                  # the helper's change over the round
                bad = next((k for k, v in th.items() if k not in mine or v.shape != mine[k].shape
                            or not torch.isfinite(v).all()), None)
            except Exception as e:
                th, bad = None, f"unreadable ({e})"
            if th is None or bad is not None:
                logger.warning(f"[share] epoch {sn['epoch']}: {sn['name']}'s share came back wrong ({bad}) - this "
                               "GPU trains its images too")
                return list(range(sn["epoch"], sn["last"] + 1))
            comb = {k: (v + th[k].float()) if k in th else v for k, v in mine.items()}
            save_file(comb, os.path.join(sn["dir"], "combined.safetensors"))
            before = [p.detach().float().clone() for p in ema.params] if ema is not None else None
            net.load_trainable(os.path.join(sn["dir"], "combined.safetensors"))
            if ema is not None:          # the average moves by the helper's change too, or saves and previews (made
                with torch.no_grad():    # from it) would hold only this GPU's half of the round
                    for sh, p, b in zip(ema.shadow, ema.params, before):
                        sh.add_(p.detach().float().to(sh.device) - b.to(sh.device))
            logger.info(f"[share] epoch {sn['epoch']}: combined - {sn['steps']} images here, the rest on {sn['name']} "
                        f"(waited {max(0.0, time.time() - sn['t0'] - took):.0f} s for it)")
            return []
        finally:
            for n in ("start.safetensors", "combined.safetensors", "theirs.safetensors"):
                try:
                    os.remove(os.path.join(sn["dir"], n))
                except OSError:
                    pass

    last_gn = [None]
    # A step's numbers (its loss, each picture's loss, the grad norm) reach the CPU one step late: copied without
    # waiting (the caching host allocator gives a pinned buffer) and read at the next step's record point, by when
    # the GPU has finished them. Reading them at once (.item(), float()) made the CPU wait for the GPU at the end of
    # every step, so the next step's loading and set-up couldn't overlap its work (#221, from OneTrainer's
    # one-step-behind loss read). Flushed at the epoch's end, before anything reads the records.
    lag = []

    live_rate = [None]          # the last live rate read (every 20 steps): the bar's for an optimizer owning its rate

    def _step_rate(raw=False):
        """The rate the step applied: the optimizer's (Automagic v4: its working rate, rate x mean brake, #353), or
        under a fine-tune's free-each-gradient - one optimizer per weight, none to read (#312) - the stepper's rate
        times this step's multiplier. raw (the bar, every step): the group rate, read without a GPU sync - except
        for an optimizer that owns its rate (Automagic, Prodigy), whose group rate is only its start: the last live
        rate read instead (#353: the run card showed the Learning rate box's value)."""
        if optimizer is not None:
            if raw:
                if owns_its_rate(optimizer) and live_rate[0] is not None:
                    return live_rate[0]
                return float(optimizer.param_groups[0]["lr"])
            live_rate[0] = shown_lr(optimizer)
            return live_rate[0]
        if ftr is not None and ftr.fused is not None:
            return float(ftr.fused.lr) * float(ftr.fused.scale)
        return float(learning_rate)

    def _later(fn, **vals):
        """Call fn(**vals as Python numbers / lists) one step from now, without waiting for the GPU now."""
        cpu = {k: (v.detach().to("cpu", non_blocking=True) if torch.is_tensor(v) and v.is_cuda else v)
               for k, v in vals.items()}
        ev = None
        if any(torch.is_tensor(v) and v.is_cuda for v in vals.values()):
            ev = torch.cuda.Event()
            ev.record()
        lag.append((ev, fn, cpu))

    def _flush():
        while lag:
            ev, fn, cpu = lag.pop(0)
            if ev is not None:
                ev.synchronize()
            fn(**{k: (v.tolist() if torch.is_tensor(v) else v) for k, v in cpu.items()})

    def _gn_done(gn, clip):
        last_gn[0] = float(gn)             # the run card's Grad norm
        if clip:
            adaptive.record_clip(gn, max_grad_norm)

    def _update():
        nonlocal pending, geometry_updates, vesper_initial, vesper_previous
        if ftr is not None and ftr.fused is not None:
            pending = 0                    # every parameter already stepped from its own gradient hook
            lr_acc.clear()
            return
        if ema is not None:
            ema.assert_raw()
        if _adam_research:
            for st in optimizer.state.values():
                if st and (type(st.get("step")) is not int or not 0<=st["step"]<2**31-1):
                    raise RuntimeError("Invalid Adam research moment age before update")
        if max_grad_norm:
            # The matched Adam research arms must refuse a nonfinite norm
            # before either native or packed optimizer mutates its state.
            pre = torch.nn.utils.clip_grad_norm_(params, max_grad_norm, error_if_nonfinite=True) if _adam_research else torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
            _later(_gn_done, gn=pre, clip=bool(adaptive is not None and adaptive.clip_signal))   # read next step
        m = sum(lr_acc) / len(lr_acc) if lr_acc else 1.0
        lr_acc.clear()
        if owns_its_rate(optimizer) and not _polora:
            m = 1.0                        # Automagic v3 / Prodigy owns the rate (PoLoRA's per-image LR scales it)
        if m != 1.0:                       # the window's mean, composed into the LR for this step only (never the loss:
            held = [g["lr"] for g in optimizer.param_groups]        # Adam is invariant to a constant on the gradient)
            for g in optimizer.param_groups:
                g["lr"] = g["lr"] * m
        if vesper_case:
            before = vm.snapshot(net)
            if vesper_initial is None:
                vesper_initial = vm.fingerprint(before)
            active = driver.selective_active_blocks() if selective_global_replay else list(range(28))
            independent_mask_difference = None
            if vesper_input_control is not None:
                independent_mask_difference = vesper.check_input(vesper_input_control, len(vesper_rows), vesper_initial,
                                   vesper_input_hash, vesper_input_components,
                                   active if vesper_case == vesper.FAST else None)
            if vesper_case == vesper.FAST and not vesper_trace:
                if sorted(active) != vesper.expected_fast_active(vesper_rows,len(vesper_rows)):
                    raise RuntimeError("Vesper applied mask differs from own audited probe; no optimizer update applied")
            if vesper_case in vesper.COMPACT_CASES:
                vesper.require_finite_optimizer(optimizer,"before step")
            if selective_global_replay:
                if any((p.grad is not None) != (b in active) for b, ps in driver._selective_params_by_block.items() for p in ps):
                    raise RuntimeError("Vesper gradient mask mismatch")
                inactive = vm.selective_audit(optimizer, driver, vesper_case, active)
        if vesper_trace:
            from fizgig.training.vesper_trajectory import factor_hashes
            trajectory = {"replay": driver._vesper_trace,
                          "before": factor_hashes(net,optimizer,gradients=True)}
        selective_snapshot = driver.selective_snapshot_before_step() if selective_global_replay else None
        if vesper_case and vesper_case == vesper.FAST and not vesper_trace and (len(vesper_rows)+1)%8 == 0:
            try:
                vesper.validate_fast_probe(selective_snapshot,len(vesper_rows)+1,prior=driver._selective_scores)
            except (RuntimeError, KeyError, TypeError, ValueError):
                vm.checkpoint(output_dir,vesper_case,failed_same_state_probe=selective_snapshot)
                raise
        if geometry_timing:
            torch.cuda.synchronize(device)
            _geo_t0 = time.perf_counter()
        if closeout_probe is not None:
            closeout_probe.before(geometry_updates + 1)
        if vesper_case:
            torch.cuda.synchronize(device)
            vesper_t0 = time.perf_counter()
        optimizer.step()
        if vesper_case:
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - vesper_t0
            if vesper_case in vesper.COMPACT_CASES:
                vesper.require_finite_optimizer(optimizer,"after step")
            row = vm.movement(before, net)
            unchanged = not selective_global_replay or inactive == vm.selective_audit(optimizer, driver, vesper_case, active)
            if not unchanged:
                raise RuntimeError("Vesper mutated suspended weights or state")
            row.update(update=len(vesper_rows)+1, input_hash=vesper_input_hash,
                       input_components=vesper_input_components, active_blocks=active,
                       reactivated_blocks=sorted(set(active)-vesper_previous), inactive_state_unchanged=unchanged,
                       optimizer_seconds_including_sync=elapsed, cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                       cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
            if independent_mask_difference is not None:
                row["independent_reference_mask_difference"] = independent_mask_difference
            if vesper_trace:
                trajectory["after"] = factor_hashes(net,optimizer,gradients=False)
                row["trajectory"] = trajectory
            if selective_snapshot is not None:
                row["selective_probe"] = selective_snapshot
            if vesper_case in vesper.COMPACT_CASES:
                ratio, norm = float(optimizer.last_tangent_clip_ratio), float(optimizer.last_tangent_norm)
                if not math.isfinite(ratio) or not 0 <= ratio <= 1 or not math.isfinite(norm) or norm < 0:
                    raise RuntimeError("Invalid Vesper clipping telemetry")
                row.update(tangent_clip_ratio=ratio, tangent_norm=norm)
            vesper_previous = set(active)
            vesper_rows.append(row)
            vm.checkpoint(output_dir, vesper_case, steps=vesper_rows, initial_fingerprint=vesper_initial)
        if closeout_probe is not None:
            closeout_probe.after(geometry_updates + 1)
        if geometry_fit_steps or geometry_timing or full_quality:
            geometry_updates += 1
        if geometry_timing:
            torch.cuda.synchronize(device)
            _geo_ms = (time.perf_counter() - _geo_t0) * 1000
            _geo_mem = torch.cuda.memory_stats(device)
            logger.info("[geometry-opt] update=%d ms=%.3f allocated_bytes=%d reserved_bytes=%d alloc_retries=%d",
                        geometry_updates, _geo_ms, torch.cuda.memory_allocated(device),
                        torch.cuda.memory_reserved(device), _geo_mem.get("num_alloc_retries", 0))
        if selective_global_replay:
            selective_status = driver.finish_selective_optimizer_step(selective_snapshot)
            if selective_status is not None:
                if selective_status["kind"] == "probe":
                    skipped = selective_status["total"] - selective_status["active"]
                    logger.info(f"[selective-replay] probe {driver.selective_state_dict()['optimizer_steps']}: "
                                f"{selective_status['active']}/{selective_status['total']} blocks active; "
                                f"{skipped} uphill/neutral blocks skip adapter-gradient computation until rechecked.")
                else:
                    logger.info(f"[selective-replay] periodic reactivation: all "
                                f"{selective_status['total']} blocks are active for the next probe update.")
        if m != 1.0:
            for g, lr in zip(optimizer.param_groups, held):
                g["lr"] = lr
        if _polora:                        # its factor sizes at its logging steps: the graph's green line
            _pn = optimizer.last_norms
            if _pn is not None and _pn["step"] != _pf_seen[0]:
                _pf_seen[0] = _pn["step"]
                steplog.add_polora(step_off + global_step, 0.5 * (_pn["sigma_A"] + _pn["sigma_B"]), _pn["magnitude"])
        driver.after_optimizer_step()
        if scheduler is not None and not catching[0]:
            scheduler.step()
        if ema is not None:
            ema.update()                   # after the clipped step, so the average tracks what was applied
        pending = 0

    def _early_final(final, epoch):
        """Early stop: the best check's LoRA becomes the final one (name.safetensors). The normal saves stay; the
        stop's own epoch is left unnumbered when it stopped inside it (every-N-steps checks)."""
        whole = not stop_mid[0]                     # stopped at an epoch's end, its saves made
        if es.best_saved and os.path.isfile(best_path):
            shutil.copyfile(best_path, final)
            os.remove(best_path)                    # the final is the best now: one file, not two
            logger.info(f"[early stop] Final LoRA = best validation, step {es.best_step} (epoch {es.best_epoch}): "
                        f"{os.path.basename(final)}")
        else:
            save_lora(final, epoch + 1)
            logger.warning("[early stop] the best LoRA wasn't kept, so the final LoRA is the last weights")
        if save_state_on_train_end:
            state(epoch + 1) if whole else state(epoch, mid=_mid_point(epoch))
        logger.info(f"Training complete -> {final}")
        return final

    def _mid_point(epoch):
        """Where inside epoch `epoch` + 1 the run is: what a restore point there needs to train only the rest."""
        return {"epoch": epoch + 1, "steps": len(epoch_done), "steps_per_epoch": steps_per_epoch,
                "global_step": global_step, "batches": [list(b) for b in epoch_done],
                # each dataset's shuffle seed (drawn afresh at every launch): the resume makes the same batches
                "dataset_seeds": [getattr(ds, "seed", None) for ds in getattr(group, "datasets", [])],
                "scheduler_steps": None if scheduler is None else int(scheduler.last_epoch)}

    def _save_and_stop(epoch, only):
        """Pause pressed a second time: a full restore point now (between optimizer steps), then a clean stop - the
        server records the run as paused, and Resume trains the rest of this epoch from it. Not saved: the run goes
        on (still pausing at the epoch's end, as the first press asked) and the reason goes to the log and the UI."""
        why = None
        if share_worker:
            return
        if share_now[0] is not None or only is not None or catching[0]:
            why = (f"a helper is training its share of epoch {share_now[0]['epoch'] if share_now[0] else epoch + 1}"
                   + (f"-{share_now[0]['last']}" if share_now[0] and share_now[0]['last'] > share_now[0]['epoch']
                      else "") + ", so the run pauses when that round ends instead")
        elif optimizer is None:
            why = "this run has no optimizer state to save mid-epoch"
        else:
            _flush()                        # the last step's loss, so the restore point records it
            mid = _mid_point(epoch)
            steplog.flush()
            if validator is not None:
                validator.save()
            _tp = time.time()
            try:
                ok = state(epoch, required=True, mid=mid)
            except Exception as e:          # a full disk, a locked file: the run goes on, it doesn't stop unsaved
                ok, why = False, f"saving it failed: {e}"
            else:
                if not ok:
                    why = "saving it failed (see the warning above)"
            progress.start_t += time.time() - _tp
            if ok:
                _dir = f"{output_name}-{epoch + 1:06d}-state"
                logger.info(f"[pause] Restore point saved at step {global_step} (epoch {epoch + 1}, step "
                            f"{len(epoch_done)}/{steps_per_epoch} of it) in {_dir}. Training stopped; Resume carries "
                            f"on from there.")
                progress.close()
                sys.exit(0)
        logger.warning(f"[pause] Save & stop: no restore point - {why}. Training goes on and pauses at the end of "
                       f"epoch {epoch + 1}.")
        try:
            with open(os.path.join(output_dir, ".savestop_failed"), "w", encoding="utf-8") as f:
                f.write(why)
        except OSError:
            pass

    # Warm-up reassurance: a run's first steps are slow (first-sight kernel planning, cuBLAS picks, allocator and
    # cache warm-up, and on a compiled run the blocks compiling once for each picture size - every size comes up in
    # the first epoch) and speed up step by step, so a crawling bar can look like a hang. Measured, not assumed: the
    # note only appears once the warm-up has run 30 s (a quick one says nothing), repeats every ~30 s with the speed
    # now against the first steps', and ends with "Up to speed" once steps stop getting faster - or with epoch 3.
    _sizes = len({tuple(k[-2:]) for ds in getattr(group, "datasets", [])
                  for k in getattr(getattr(ds, "batch_manager", None), "bucket_resos", ())}) or 1
    warm = {"start": time.time(), "said": 0.0, "prev": None, "dts": [], "done": False}

    def _warmup_tick(ep):
        if warm["done"]:
            return
        now = time.time()
        if warm["prev"] is not None:
            warm["dts"].append(now - warm["prev"])
        warm["prev"] = now
        dts = warm["dts"]
        med = lambda xs: sorted(xs)[len(xs) // 2]
        # steady: the last 10 steps no faster than the 10 before (within 10%), once every picture size has been
        # met (the first epoch done) where a new size could still compile
        steady = (len(dts) >= 20 and med(dts[-10:]) >= 0.9 * med(dts[-20:-10])
                  and (ep >= 1 or _sizes <= 1 or not do_compile))
        if ep >= 2 or steady:
            warm["done"] = True
            if warm["said"]:
                logger.info(f"[warm-up] Up to speed: {med(dts[-10:]):.2f} s/step"
                            + (f", from {med(dts[:3]):.1f} s at the start." if len(dts) >= 3 else "."))
            return
        if now - warm["start"] < 30.0 or now - warm["said"] < 30.0:
            return
        first = not warm["said"]
        warm["said"] = now
        if first:
            logger.info("[warm-up] Speeding up: the first steps are slow while the GPU plans its kernels"
                        + (f", compiles the blocks once for each of the run's {_sizes} picture sizes"
                           if do_compile and _sizes > 1 else ", compiles the blocks" if do_compile else "")
                        + " and fills its caches. Each step is quicker than the last until it settles"
                        + (" within the first epoch or two" if steps_per_epoch > 1 else "")
                        + ". Nothing is stuck.")
        elif len(dts) >= 6:
            logger.info(_slow_step.warmup_line(med(dts[-5:]), med(dts[:3])))
    share_now = [None]       # this epoch's training share: {frac, epoch, ...} or None (this GPU trains every image)
    _share_keys = sorted({str(it.item_key) for ds in getattr(group, "datasets", [])
                          for b in getattr(getattr(ds, "batch_manager", None), "buckets", {}).values() for it in b})
    # The validation-best mode deliberately captures a point *inside* an epoch.
    # If the user's normal validation is epoch-only, choose a safe mid-epoch cadence;
    # explicitly configured every-N-steps validation remains unchanged.
    if best_checkpoint_mode == "validation" and not validation_every_steps:
        validation_every_steps = max(1, min(100, steps_per_epoch // 2))
        logger.info(f"[best checkpoint] validation every {validation_every_steps} step(s) to capture "
                    "mid-epoch points; the ordinary epoch-only setting is left unchanged in the form")
    # the fixed validation loss (the loss graph's steadiest line): picked from the run's own images
    validator = None
    if validation_loss:
        if slider or ftr is not None or not _share_keys:
            logger.info("[validation] fixed validation loss is off for this run (sliders, fine-tunes and runs "
                        "without a cached image dataset don't have it)")
        else:
            from fizgig.training.val_loss import FixedValidation
            # each picture's bucket size: the groups are dealt in shape order, so every group spans the shapes
            _val_shapes = {str(it.item_key): reso for ds in getattr(group, "datasets", [])
                           for reso, b in getattr(getattr(ds, "batch_manager", None), "buckets", {}).items()
                           for it in b}
            _val_shapes.update({k: reso for k, (reso, _it) in val_held.items()})
            validator = FixedValidation(val_keys or _share_keys, images=validation_images,
                                        timesteps=validation_timesteps, seed=validation_seed,
                                        every_steps=validation_every_steps, picked=validation_picked,
                                        groups=validation_groups, shapes=_val_shapes)
            logger.info(f"[validation] fixed validation loss on: {len(validator.wanted)} "
                        + ("picked" if validator.picked else "auto-picked") + " image(s) x "
                        f"{len(validator.ts)} noise level(s), seed {validation_seed}, "
                        + (f"every {validation_every_steps} steps" if validation_every_steps else "each epoch"))
            if len(validator.groups) > 1:
                logger.info(f"[validation] {len(validator.groups)} validation groups of "
                            + " / ".join(str(len(g)) for g in validator.groups) + " image(s): each group is its own "
                            "line on the graph, and early stop and Adaptive LR go by the average of them all")
            # its snapshot (the images with the captions they had when first kept): a resume checks the same again
            _vsnap = os.path.join(output_dir, f".fizgig_val_{output_name}.pt")
            if resume_state_dir:
                _vs = validator.restore(_vsnap)
                if _vs == "kept":
                    logger.info("[validation] Resumed with the same validation images and captions as before.")
                elif _vs == "changed":
                    say(logger, "[validation] Your validation settings changed, so the validation line starts a new "
                                f"section from epoch {start_epoch + 1}.")
            else:
                validator.snapshot_path = _vsnap
                try:
                    os.remove(_vsnap)        # an earlier run of this name's: this run keeps its own
                except OSError:
                    pass
            if val_held and not validator.ready:   # held out: never drawn by training, so kept straight from the cache
                validator.prefill([], val_held)
    if calibration_active and calibration_info and not calibration_info.get("resume"):
        image_check = {
            "accepted": False,
            "held_out_images": len(validator.wanted) if validator is not None else 0,
            "timesteps": len(validator.ts) if validator is not None else 0,
        }
        if validator is None or not validator.ready:
            image_check["reason"] = "the existing Image Validation hold-out was not fully prefetched"
        else:
            from fizgig.training.val_loss import run_or_skip
            try:
                net.set_enabled(CALIBRATION, False)
                baseline, baseline_failed = run_or_skip(validator, driver, dit, device, net, swapped=bool(swapped))
                if baseline_failed or baseline is None:
                    image_check["reason"] = "baseline held-out Image Validation failed"
                    validator = None
                else:
                    net.set_enabled(CALIBRATION, True)
                    calibrated, calibrated_failed = run_or_skip(validator, driver, dit, device, net,
                                                                  swapped=bool(swapped))
                    if calibrated_failed or calibrated is None:
                        image_check["reason"] = "calibrated held-out Image Validation failed"
                        validator = None
                    else:
                        base_loss, edited_loss = float(baseline[0]), float(calibrated[0])
                        tolerance = max(1e-5, abs(base_loss) * 0.005)
                        image_check.update(
                            baseline_loss=base_loss, calibrated_loss=edited_loss,
                            change=edited_loss - base_loss, allowed_regression=tolerance,
                            accepted=bool(edited_loss <= base_loss + tolerance))
                        if not image_check["accepted"]:
                            image_check["reason"] = "held-out validation loss regressed beyond the 0.5% tolerance"
            except Exception as exc:
                image_check["reason"] = f"{type(exc).__name__}: {exc}"
        if not image_check["accepted"]:
            logger.warning("[calibration] image validation rejected calibration: %s",
                           image_check.get("reason", "no improvement"))
            if net.has(CALIBRATION):
                net.remove(CALIBRATION)
            calibration_active = False
        else:
            logger.info("[calibration] accepted: held-out loss %.6f -> %.6f",
                        image_check["baseline_loss"], image_check["calibrated_loss"])
            net.set_enabled(CALIBRATION, True)
    if calibration_active:
        # Keep one stable copy outside the state folders: pruning an older resume
        # state must not remove the calibration needed by the current run.
        source = calibration_info["lora"]
        calibration_file = os.path.join(output_dir, f".fizgig_calibration_{output_name}.safetensors")
        os.makedirs(output_dir, exist_ok=True)
        if os.path.abspath(source) != os.path.abspath(calibration_file):
            staging = calibration_file + ".tmp"
            try:
                shutil.copyfile(source, staging)
                os.replace(staging, calibration_file)
            finally:
                if os.path.exists(staging):
                    os.remove(staging)
        logger.info("[calibration] active; preserved for future resume-state saves")
    elif calibration_info and not resume_state_dir:
        stale = os.path.join(output_dir, f".fizgig_calibration_{output_name}.safetensors")
        if os.path.isfile(stale):
            os.remove(stale)
    if calibration_info and calibration_info.get("_temporary_dir"):
        shutil.rmtree(calibration_info["_temporary_dir"], ignore_errors=True)
    best_path = os.path.join(output_dir, f"{output_name}-best.safetensors")
    best_tracker = None
    best_auto_path = best_auto_meta = ""
    if best_checkpoint_mode != "off":
        if ftr is not None or slider or share_worker or (best_checkpoint_mode == "validation" and validator is None):
            logger.warning("[best checkpoint] unavailable for this run (fine-tune, slider, share worker "
                           "or fixed validation not ready); ordinary checkpoints are unchanged")
        else:
            from fizgig.training.best_checkpoint import RollingBest
            best_tracker = RollingBest(best_checkpoint_mode, window=best_checkpoint_window,
                                       cooldown=best_checkpoint_cooldown, min_delta=best_checkpoint_min_delta)
            suffix = "train" if best_checkpoint_mode == "train" else "val"
            best_auto_path = os.path.join(output_dir, f"{output_name}-best-{suffix}.safetensors")
            best_auto_meta = os.path.join(output_dir, f".{output_name}-best-{suffix}.json")
            if resume_state_dir and best_tracker.restore(best_auto_meta,
                                                          checkpoint_exists=os.path.isfile(best_auto_path)):
                logger.info(f"[best checkpoint] resumed best {best_tracker.best:.5f} at step {best_tracker.step}")
            logger.info(f"[best checkpoint] on: {best_checkpoint_mode}, min improvement "
                        f"{best_tracker.min_delta * 100:g}%, at least {best_tracker.cooldown} steps between "
                        f"saves -> {os.path.basename(best_auto_path)}")
    if validation_early_stop and validator is None:
        logger.info("[early stop] off: it needs Image Validation, which this run doesn't have")
    elif validation_early_stop:
        from fizgig.training.early_stop import EarlyStop
        es = EarlyStop(validation_patience, validation_min_delta)
        if resume_es is not None and not es.load_state_dict(resume_es):
            logger.info("[early stop] continuing after an early stop: counting afresh from the best so far")
        logger.info(f"[early stop] on: stops after {es.patience} checks without a better validation loss. The "
                    f"best check's LoRA is kept as {os.path.basename(best_path)}")
    stop_now = [False]                # early stop: validation stopped improving, the run finishes
    stop_mid = [False]                # ... inside an epoch (a check every N steps): that epoch isn't whole

    last_val = [None]                 # the latest validation loss, not yet seen by adaptive LR
    from fizgig.training import slow_step as _slow_step
    slow_watch = _slow_step.SlowStepWatch(max(0, blocks_to_swap) if swapped else 0,
                                          driver.max_blocks_to_swap() if swapped else 0)

    def _strict_validation(epoch):
        stamp, was_training = optimizer_stamp(optimizer), dit.training
        boundary("before-validation", epoch)
        try:
            if adam_final:
                before_val=validation_digest(validator)
            out = validator.run(driver, dit, device, net, swapped=bool(swapped), strict=True)
            if adam_final:
                after_val=validation_digest(validator)
                if before_val!=after_val:
                    raise RuntimeError("Adam retained validation inputs changed during evaluation")
                logger.info("[adam-final-validation] %s",json.dumps(dict(epoch=epoch,digest=after_val),allow_nan=False))
            boundary("after-validation", epoch, check=True, training=was_training, stamp=stamp)
        except Exception:
            try:
                boundary("validation-failed", epoch)
            except Exception:
                logger.exception("[boundary] could not capture validation failure memory")
            raise
        if out is None or not math.isfinite(out[0]):
            raise RuntimeError("1 MP boundary safety requires finite held-out validation")
        return out, False

    def _val_run():
        """A validation check; its time per forward pass sets what a training step should take (slow_step)."""
        from fizgig.training.val_loss import run_or_skip
        out = _strict_validation(0) if strict_epoch else run_or_skip(validator, driver, dit, device, net, swapped=bool(swapped))
        if out[0] is not None:
            slow_watch.set_pass(out[0][2], len(validator.batches) * len(validator.ts))
        return out

    def _save_best_auto(score, epoch_no, *, seg=None):
        """Save at *current* optimizer weights, never an earlier step reconstructed later."""
        if best_tracker is None or score is None or share_now[0] is not None:
            return False
        from fizgig.training.best_checkpoint import save_snapshot
        tmp = best_auto_path + ".tmp.safetensors"
        t0_best = time.time()
        try:
            save_lora(tmp, epoch_no)
            os.replace(tmp, best_auto_path)
        except RestorationError:
            raise
        except (OSError, RuntimeError) as exc:
            logger.warning(f"[best checkpoint] couldn't save best LoRA ({exc}); keeping the previous one")
            return False
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            progress.start_t += time.time() - t0_best
        best_tracker.saved(score, step_off + global_step, epoch_no, seg=seg)
        try:
            save_snapshot(best_auto_meta, best_tracker.snapshot())
        except OSError as exc:
            logger.warning(f"[best checkpoint] checkpoint saved, but score metadata failed ({exc})")
        logger.info(f"[best checkpoint] new {best_checkpoint_mode} best {score:.6f} at step "
                    f"{step_off + global_step} (epoch {epoch_no}): {os.path.basename(best_auto_path)}")
        return True

    def _validate(epoch_no):
        nonlocal validator
        if validator is None or not validator.batches:
            return
        _tv = time.time()
        from fizgig.training.val_loss import run_or_skip
        try:      # a failed check is never fatal: one console line, the details in the log, no more checks this run
            r, failed = (_strict_validation(epoch_no) if strict_epoch else
                         run_or_skip(validator, driver, dit, device, net, swapped=bool(swapped)))
            if r is not None:       # its time per forward pass: what a training step should take (slow_step)
                slow_watch.set_pass(r[2], len(validator.batches) * len(validator.ts))
        finally:
            progress.start_t += time.time() - _tv       # the bar's s/it is training speed
        if failed:
            validator = None
        if r is None:
            return
        v, per_t, sec = r
        if vesper_case:
            vesper_val.append({"epoch": epoch_no, "step": global_step, "loss": float(v)})
            vm.checkpoint(output_dir, vesper_case, validation=vesper_val)
        last_val[0] = v                   # adaptive LR judges on it at this epoch's end
        if _meta_best[0] is None or v < _meta_best[0]:
            _meta_best[0], _meta_best[1] = v, epoch_no
        steplog.add_validation(step_off + global_step, epoch_no, v, per_t, sec, seg=validator.seg,
                               groups=getattr(validator, "last_groups", None))
        logger.info(f"[validation] step {step_off + global_step} (epoch {epoch_no}): loss {v:.5f}  "
                    f"[{', '.join(f't{t:.2f} {x:.4f}' for t, x in zip(validator.ts, per_t))}]  "
                    f"{_groups_text(validator)}{len(validator.batches)} image(s), {sec:.1f}s")
        if best_tracker is not None and best_checkpoint_mode == "validation":
            score = best_tracker.validation(v, step_off + global_step, seg=validator.seg)
            if score is not None:
                _save_best_auto(score, epoch_no, seg=validator.seg)
        if es is None:
            return
        verdict = es.observe(v, step_off + global_step, epoch_no, seg=validator.seg)
        if verdict == "best":
            _tb = time.time()
            try:                              # the best so far, kept: it becomes the final LoRA if the run stops
                save_lora(best_path, epoch_no)
                es.best_saved = True
            except RestorationError:
                raise
            except (OSError, RuntimeError) as e:
                logger.warning(f"[early stop] couldn't keep the best LoRA ({e}); training goes on")
            progress.start_t += time.time() - _tb
            logger.info(f"[early stop] best so far: {v:.5f} at step {es.best_step}")
        elif verdict == "wait":
            logger.info(f"[early stop] no better for {es.bad}/{es.patience} checks (best {es.best:.5f} at step "
                        f"{es.best_step})")
        else:
            stop_now[0] = True
            steplog.add_stop(step_off + global_step, epoch_no, es.best_step, es.best_epoch, es.best)
            logger.info(f"[early stop] no better for {es.patience} checks: stopping at step {step_off + global_step}. "
                        f"Best was step {es.best_step} (epoch {es.best_epoch}), {es.best:.5f}")

    share_skip = [0]
    share_off_said = [False]
    catching = [False]       # training a round's images the helper didn't bring back (counted once already)

    def _epoch_batches(epoch):
        """This epoch's batches as (i, batch, only): its own pass (only None), then - when it closes a round whose
        share didn't come back - the helper's images of each of the round's epochs again (only: those keys), so
        both sides stay in step: every image trains every epoch whatever happens to the helper."""
        nonlocal global_step
        low = _low_share(epoch)
        if low > 0 and low < 1:
            logger.info(f"[stages] epoch {epoch + 1}: {low * 100:.0f}% of steps at the smaller size")
        elif low == 1 and epoch == 0:
            logger.info("[stages] training at the smaller size")
        elif low_loader is not None and epoch > 0 and _low_share(epoch - 1) > 0 and low == 0:
            logger.info(f"[stages] epoch {epoch + 1}: the full size from here")
        for i, batch in enumerate(loader):
            # the step's size from the epoch and the step, so a resumed run draws the same
            if low and random.Random((epoch + 1) * 100003 + i).random() < low:
                batch = _low_batch()
            yield i, batch, None
        sn = share_now[0]
        if share_worker is not None or sn is None or epoch + 1 != sn["last"]:
            return
        if pending:                        # a partial group: settle the optimizer before the combine
            _update()
        _wn = adaptive._weight_norm(net.trainable_modules()) if adaptive and adaptive.prev_weight_norm else None
        missed = _share_combine(sn)
        _k = sn["last"] - sn["epoch"] + 1
        if _wn is not None and _k > 1:
            # the helper's change covers the round's k epochs: Adaptive LR's weight-growth check counts one
            # epoch's worth of it here, not k (or a multi-epoch round would read as a jump and roll back)
            adaptive.prev_weight_norm += (adaptive._weight_norm(net.trainable_modules()) - _wn) * (1 - 1 / _k)
        if not missed:
            return
        gs0, n0 = global_step, progress.n
        catching[0] = True
        try:
            for ep in missed:
                only = _share_split(seed, ep, _share_keys, sn["frac"])
                logger.info(f"[share] epoch {ep}: training {sn['name']}'s {len(only)} images here")
                for i, batch in enumerate(loader):
                    if str((batch.get("item_keys") or [""])[0]) in only:
                        yield i, batch, only
                        global_step, progress.n = gs0, n0      # the bar and the epoch shown stay where they are
            if pending:
                _update()
        finally:
            catching[0] = False
            global_step = gs0              # those steps were counted when they were skipped
            progress.n = n0
            progress.refresh()

    def _share_ok():
        # gradient_checkpointing off (or partly): a big card planned this run without it, and a helper trains with it - the halves
        # would differ, so no share (set a helper to share before the run starts and it keeps checkpointing)
        return (not (slider or ftr is not None or dop_cond) and watch.watch is None and optimizer is not None
                and gradient_checkpointing and not gc_off_blocks)

    def _worker_epochs():
        """--share_worker: each epoch the lead hands over (its job file: the start LoRA, the share, the LR), in turn;
        a stop file, or no job for 30 minutes, ends it."""
        _write_json(os.path.join(share_worker, "ready.json"), {"at": time.time(), "steps_per_epoch": steps_per_epoch})
        idle = time.time()
        while True:
            jobs = sorted(glob.glob(os.path.join(glob.escape(share_worker), "*.job.json")))
            if os.path.exists(os.path.join(share_worker, "stop")) or (not jobs and time.time() - idle > 1800):
                return
            if not jobs:
                time.sleep(0.5)
                continue
            work = jobs[0][:-len(".job.json")] + ".working"
            os.replace(jobs[0], work)
            with open(work, encoding="utf-8") as f:
                job = json.load(f)
            job["work"] = work
            share_now[0] = job
            for ep in job.get("epochs") or [job["epoch"]]:
                yield int(ep) - 1
            idle = time.time()

    if share_worker is None:
        # what keeps this run's previews on this GPU (a helper renders a normal LoRA run's only), for the web UI to say
        # (previews on the family's preview checkpoint go to the helper too, since #339)
        _pv_off = ("a slider's previews" if slider else "an edit LoRA's previews" if ref_latents else
                   "a fine-tune's previews" if finetune else "")
        _write_json(os.path.join(output_dir, HELPER_PREVIEWS_OFF), {"run": output_name, "launch": _launch, "why": _pv_off})
        if _pv_off and _helper_previews(output_dir):
            logger.info(f"[helpers] this run's previews render on this GPU: helpers don't render {_pv_off} yet")
    if share_worker is None and _share_ok():
        # Start together (the Helpers tab's tick): while the web UI is getting this run's helper ready, the first
        # epoch waits for it, so both sides train from the start. Unticked, the helper leaving or its start giving
        # up lets go of the wait (as does a web UI that stopped refreshing it)
        _noted = 0.0
        while _helper_share(output_dir, output_name) is None and not os.path.exists(pause_flag):
            _w = _share_wait_note(output_dir, output_name, _launch)
            if _w is None:
                break
            if time.time() - _noted > 30:
                logger.info(f"[share] waiting for {_w.get('name') or 'the helper'} to get ready before the first "
                            f"epoch, so both train from the start" + (f": {_w['text']}" if _w.get("text") else "")
                            + " (untick Start together on the Helpers tab to start now)")
                _noted = time.time()
            time.sleep(2)
    # the step-0 baseline: the untrained LoRA on the validation images, the line's first point and Adaptive LR's
    # first best (epoch 1 is judged against it). Not on a resume that already has a best.
    if validator is not None and not share_worker and (not resume_state_dir or (adaptive and adaptive.best_val is None)):
        from fizgig.training.val_loss import run_or_skip
        baseline_ok = _baseline(validator, adaptive if adaptive_lr_on_val else None, getattr(group, "datasets", []), steplog, step_off + global_step, start_epoch,
                  _val_run)
        if adam_final and not baseline_ok:
            raise RuntimeError("Adam research requires complete baseline validation")
    elif adam_final:
        raise RuntimeError("Adam research requires a holdout validator")
    prior = _MaskPrior(driver, dit, net, mask_prior, swapped) if mask_prior else None
    # the CPU / GPU / disk readout (training/perf_watch.py): sampled on its own thread from here; train_family ends it
    from fizgig.training import perf_watch as _perf_watch
    if not highres:
        _perf_watch.start(output_dir, output_name, loader.stats, getattr(device, "index", None) or 0,
                          background_loading=loader.enabled, gpu=getattr(device, "type", "") == "cuda")
    # Training maps (training/train_maps.py): where a few fixed pictures are still wrong and where the LoRA acts
    maps = None
    if training_maps:
        if not desc.training_maps or slider or ftr is not None or share_worker:
            logger.info("[maps] training maps are off for this run (" + (
                "sliders" if slider else "fine-tunes" if ftr is not None else "a helper's share" if share_worker
                else f"{desc.display_name} doesn't have them") + ")")
        else:
            from fizgig.training.train_maps import TrainingMaps
            maps = TrainingMaps(output_dir, output_name, getattr(group, "datasets", []), images=training_maps_images,
                                driver=driver, desc=desc,
                                trigger=str(dop_trigger or trigger_word or metadata_trigger_phrase or "").strip())
            if maps.keys:
                maps.start(resume=bool(resume_state_dir))
                if not resume_state_dir:
                    maps.capture(0, driver, dit, net, device, swapped=bool(swapped), ema=ema)
            else:
                logger.info("[maps] training maps: no picture could be read from the cache - off for this run")
                maps = None
    pair_trace = None
    if pair_case:
        from fizgig.training.memory_pair import PairTrace
        from fizgig.families.lora import TRAINABLE as _PAIR_TRAINABLE
        targets = {name: (list(w.adapters[_PAIR_TRAINABLE].parameters()), w.scales[_PAIR_TRAINABLE])
                   for name,w in net.wrapped.items() if _PAIR_TRAINABLE in w.adapters}
        if {id(p) for ps,_ in targets.values() for p in ps} != {id(p) for p in params}:
            raise RuntimeError("paired trace target manifest differs from trained parameters")
        # CPU-only QR diagnostics are intentionally not throughput benchmarks.
        torch.set_num_threads(min(4, torch.get_num_threads()))
        pair_trace = PairTrace(targets, output_dir, pair_case, min(geometry_fit_steps, steps_per_epoch))
    geometry_fit_started = time.monotonic() if geometry_fit_steps else None
    if resume_state_dir and vesper_resume is None and meta.get("_global_rng_state") is not None:
        from fizgig.training.state_safety import restore_global_rng
        restore_global_rng(meta["_global_rng_state"])
    if vesper_resume is not None:
        _contract = json.loads((Path(output_dir).parent / vm.MANIFEST).read_text(encoding="utf-8"))["dataset_contract"]
        if (vm.fingerprint(vm.snapshot(net)) != vesper_resume["raw_fingerprint"]
                or vm.input_hash(optimizer.state_dict()) != vesper_resume["optimizer_fingerprint"]
                or vm.input_hash(ema.state_dict()) != vesper_resume["ema_fingerprint"]):
            raise RuntimeError("Vesper loaded raw, optimizer or EMA state differs from the saved state")
        vc.restore(vesper_resume,driver,optimizer,gen,loader.generator,list(getattr(group,"datasets",[])),
                   epoch=start_epoch,step=global_step,contract=_contract)
        vesper_rows = vesper_resume["rows"]
        vesper_val = vesper_resume["validation"]
        vesper_initial = vesper_resume["initial"]
        vesper_previous = set(vesper_resume["previous"])
        vm.checkpoint(output_dir,vesper_case,status="running",steps=vesper_rows,validation=vesper_val,
                      initial_fingerprint=vesper_initial)
        vesper_resume = None
        logger.info("[vesper] restored exact epoch-boundary checkpoint, selector anchors and private RNGs")
    for epoch in (_worker_epochs() if share_worker else range(start_epoch, max_train_epochs)):
        while face_phase.get("said"):        # the boost's switches during the last epoch, each on a line of its own
            logger.info(face_phase["said"].pop(0))
        face_phase["epoch"] = epoch
        if face_on and _face_cyc[1] > 0 and not any(_face_end):   # Boost the face on N epochs, then M normal
            face_phase["on"] = epoch % (_face_cyc[0] + _face_cyc[1]) < _face_cyc[0]   # ones, repeating from epoch 1
            logger.info(f"[face boost] epoch {epoch + 1}: " + ("boosted" if face_phase["on"] else "normal (no boost)"))
        shared_epoch.value = epoch + 1
        driver.begin_epoch(epoch + 1 + (ftr.epochs_done if ftr is not None else 0))   # a continued fine-tune counts on
        if not share_worker:
            # The web counter must not depend on tqdm producing a numeric speed.
            # Report the true epoch start even while the first (possibly long)
            # Global Replay block backward is still running. Resume keeps the
            # already completed micro-batches in the position.
            _epoch_off = ftr.epochs_done if ftr is not None else 0
            _done_at_start = max(0, min(steps_per_epoch, global_step - epoch * steps_per_epoch))
            logger.info(f"[training-progress] epoch {epoch + 1 + _epoch_off}/{max_train_epochs + _epoch_off} "
                        f"start step {step_off + global_step}/{step_off + steps_per_epoch * max_train_epochs}, "
                        f"{_done_at_start}/{steps_per_epoch} in epoch")
        if share_worker and epoch + 1 == int(share_now[0]["epoch"]):   # a round's first epoch: the lead's LoRA
            _sj = share_now[0]
            if net.load_trainable(_sj["start"]) == 0:
                raise RuntimeError("[share] the lead's LoRA matched none of this model's layers")
            # the lead's rate: its scheduler's place (this run's own schedule, stepped to it), or none - Adaptive LR
            # or a constant rate, held for the round as the lead holds it through an epoch
            scheduler = None
            if _sj.get("sched") is not None:
                scheduler = _step_scheduler(optimizer, lr_scheduler, lr_warmup_steps,
                                            updates_per_epoch * max_train_epochs, lr_scheduler_num_cycles,
                                            lr_scheduler_power)
                import warnings
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=r"Detected call of `lr_scheduler\.step\(\)` before")
                    for _ in range(int(_sj["sched"])):
                        scheduler.step()
            else:
                for g, lr in zip(optimizer.param_groups, _sj.get("lrs") or []):
                    g["lr"] = lr
            logger.info(f"[share] epoch {epoch + 1}: from the lead's LoRA, LR {optimizer.param_groups[0]['lr']:.3g}"
                        + (" (its schedule, at the lead's step)" if scheduler is not None else ""))
            _sj.update(steps=0, t0=time.time())
        elif share_worker is None:
            if share_now[0] is not None and epoch + 1 > share_now[0]["last"]:
                share_now[0] = None
            _hs = (_helper_share(output_dir, output_name)
                   if share_now[0] is None and _share_ok() and not (resume_left and epoch == start_epoch) else None)
            if ((not gradient_checkpointing or gc_off_blocks) and not share_off_said[0] and share_now[0] is None
                    and _helper_share(output_dir, output_name)):
                share_off_said[0] = True
                logger.info("[share] a helper is ready to share, but this run trains without (all of) gradient checkpointing "
                            "(a big card's plan) and a helper trains with it - the halves would differ, so this GPU "
                            "trains every image. Set the helper to share before starting a run and both keep it on.")
            if _hs:                  # a helper trains its share of this round's epochs, from the same start
                # the round: up to `every` epochs, ending early at any epoch that previews or saves (so the pictures
                # and files hold both halves), at a pause, and at the run's end
                _last = epoch + 1
                while (_last < epoch + max(1, int(_hs.get("every") or 1)) and _last < max_train_epochs
                       and not (sample_every_n_epochs and _preview_due(_last))
                       and not preview_due(_last, save_every_n_epochs, save_until_epoch, save_every_n_epochs_after)
                       and not os.path.exists(pause_flag)):
                    _last += 1
                _sd = os.path.join(output_dir, SHARE_DIR, f"{epoch + 1:06d}")
                shutil.rmtree(_sd, ignore_errors=True)    # a resumed run's earlier go at this epoch: not this round
                os.makedirs(_sd, exist_ok=True)
                net.save(os.path.join(_sd, "start.safetensors"), dtype=torch.bfloat16)
                _write_json(os.path.join(_sd, "job.json"), {
                    "epoch": epoch + 1, "epochs": list(range(epoch + 1, _last + 1)), "frac": float(_hs["frac"]),
                    "seed": seed, "lrs": [g["lr"] for g in optimizer.param_groups],
                    "sched": scheduler.last_epoch if scheduler is not None else None, "launch": _launch})
                share_now[0] = {"epoch": epoch + 1, "last": _last, "frac": float(_hs["frac"]), "dir": _sd,
                                "steps": 0, "t0": time.time(), "name": _hs.get("name") or "the helper"}
                logger.info(f"[share] epoch{'s' if _last > epoch + 1 else ''} {epoch + 1}"
                            + (f"-{_last}" if _last > epoch + 1 else "") + f": {share_now[0]['name']} trains about "
                            f"{float(_hs['frac']) * 100:.0f}% of the images, combined at the end")
        if ftr is not None and ftr.needs_window(epoch):
            optimizer = params = None       # let go of the outgoing window before the swap, or both sit in VRAM
            params, optimizer = ftr.enter(epoch)                 # the epoch's window, and a fresh optimizer for it
        if ftr is not None and dop_cond and dop_ft is None:
            if ftr.epochs_done > 0 or start_epoch > 0:      # continued: the model is no longer the original
                if os.path.isfile(dop_ft_file):
                    dop_ft = torch.load(dop_ft_file, weights_only=False)
                    logger.info(f"[dop] the original model's predictions from {os.path.basename(dop_ft_file)}")
                else:
                    logger.warning(f"[dop] off: this fine-tune continues from a checkpoint and "
                                   f"{os.path.basename(dop_ft_file)} isn't in the output folder - DOP's targets "
                                   "are made from the original model at a fine-tune's start")
                    dop_ft, dop_cond = {}, {}
            else:
                _tp = time.time()
                dop_ft = _dop_ft_targets(driver, dit, loader, dop_cond, dop_cond_for, device,
                                         samples=dop_ft_samples, seed=seed, min_t=min_timestep, max_t=max_timestep)
                torch.save(dop_ft, dop_ft_file)
                mb = sum(t.numel() * t.element_size() for rows in dop_ft.values() for s, p in rows
                         for t in [p, *(v for v in s.values() if torch.is_tensor(v))]) / 1e6
                logger.info(f"[dop] fine-tune: {dop_ft_samples} of the original model's predictions for each of "
                            f"{len(dop_ft)} images ({mb:.0f} MB, {time.time() - _tp:.0f} s) - each DOP pass holds "
                            f"the model to one of them. Saved for a continued run: {os.path.basename(dop_ft_file)}")
        if between[0] is not None:          # the last epoch's end work (saves, checks, previews, the next epoch's
            progress.start_t += time.time() - between[0]   # set-up) out of the bar's s/it: training speed only
            between[0] = None
        if strict_epoch:
            boundary("epoch-start", epoch+1, check=True, training=True)
        if memory_probe is not None:
            memory_probe.epoch_reset()
        else:
            torch.cuda.reset_peak_memory_stats()
        if closeout_probe is not None:
            closeout_probe.epoch_reset()
        t0 = time.time()
        _theirs = (_share_split(seed, epoch + 1, _share_keys, share_now[0]["frac"]) if share_now[0] is not None
                   else None)                       # the helper's images this epoch (both sides draw the same)
        epoch_done.clear()
        if adam_final:
            adam_epoch_digest=hashlib.sha256()
        warm["prev"] = None                  # an epoch's first step isn't timed against the last one's end
        for i, batch, _only in _epoch_batches(epoch):
            _cur = None
            if _only is None:
                _bk = _batch_key(batch, i)
                if resume_left and epoch == start_epoch and resume_left.get(_bk):
                    _l = resume_left[_bk].pop(0)       # trained before Save & stop: counted in global_step already
                    if _l is None:
                        recorder.drop(step=i)
                    else:
                        recorder.add(epoch=epoch, step=i, loss=float(_l))
                    epoch_done.append([list(_bk), _l])
                    continue
                _cur = [list(_bk), None]
                epoch_done.append(_cur)
            _warmup_tick(epoch - start_epoch)
            if _only is not None:              # a catch-up: the helper's images this GPU trains after all
                pass
            elif share_now[0] is not None:
                _mine = (str((batch.get("item_keys") or [""])[0]) in _theirs) == bool(share_worker)
                if _mine and share_worker and os.path.exists(share_now[0]["work"][:-len(".working")] + ".cancel"):
                    _mine = False              # the lead went on without this round: the rest of it is skipped
                if not _mine:                  # the other GPU trains this one this epoch
                    recorder.drop(step=i)
                    global_step += 1
                    progress.update(1)
                    share_skip[0] += 1
                    if scheduler is not None and share_skip[0] % accum == 0:
                        scheduler.step()       # the schedule stays where one GPU's would be
                    continue
                share_now[0]["steps"] += 1
            if watch.excluded(batch):          # two failed AI recaptions and still stuck: no forward, no loss
                recorder.drop(step=i)
                global_step += 1
                progress.update(1)
                continue
            _skip, _lrm = driver.step_policy(batch, epoch + 1 + (ftr.epochs_done if ftr is not None else 0))
            if _skip:                          # a retired category ("stop"): no forward, no loss, no record
                recorder.drop(step=i)
                global_step += 1
                progress.update(1)
                continue
            if lr_boost:             # experimental: items whose name holds a pattern train at a multiple of the LR
                _ik = " ".join(str(k) for k in batch.get("item_keys") or [])
                _lrm *= next((m for pat, m in lr_boost if pat in _ik), 1.0)
            if adam_final:
                update_batch_digest(adam_epoch_digest,batch)
            lr_acc.append(_lrm)
            _t_step = time.time()
            # Research-only: move the existing zero_grad across the forward boundary.
            # Keep the old path for every other training mode and for matched controls.
            if quality_memory:
                if pending != 0 or optimizer is None or slider or getattr(driver, "manual_loss_backward", False):
                    raise RuntimeError("Round 9B requires ordinary single-microbatch optimizer updates")
                forward_gradients = forward_gradient_inventory(optimizer, params, pending, early_gradient_clear)
            elif full_quality and early_gradient_clear:
                if pending != 0 or optimizer is None or slider or getattr(driver, 'manual_loss_backward', False):
                    raise RuntimeError('full quality early clear requires ordinary single-microbatch updates')
                optimizer.zero_grad(set_to_none=True)
            if i == 0:
                step_clock["dirty"] = True     # an epoch's first step carries its start-up work
            latents = batch["latents"].to(device)
            if fixed_case:
                # Exit before the normal training path, optimizer update, save or preview.
                from fizgig.training.fixed_probe import run_fixed
                from fizgig.families.lora import TRAINABLE as _FIXED_TRAINABLE
                targets = {name: (list(w.adapters[_FIXED_TRAINABLE].parameters()), w.scales[_FIXED_TRAINABLE])
                           for name,w in net.wrapped.items() if _FIXED_TRAINABLE in w.adapters}
                if {id(p) for ps,_ in targets.values() for p in ps} != {id(p) for p in params}:
                    raise RuntimeError("fixed trace target manifest differs from trained parameters")
                if _loss_mask(batch) is not None or any(k.startswith("latents_control_") for k in batch):
                    raise RuntimeError("fixed diagnostic requires ordinary unmasked training input")
                torch.set_num_threads(min(4, torch.get_num_threads()))
                from contextlib import nullcontext
                from fizgig.training.backward_suite import research_ops
                with research_ops(suite_features) if suite_features else nullcontext():
                    meta = run_fixed(driver, dit, targets, optimizer, latents, driver.batch_cond(batch, device),
                                     batch.get("item_keys") or [], case=fixed_case, output_dir=output_dir,
                                     seed=seed, min_t=min_timestep, max_t=max_timestep, phase=_memory_phase,
                                     emit=lambda marker, rec: logger.info("%s %s", marker, json.dumps(rec, allow_nan=False, separators=(",", ":"))),
                                     suite_features=suite_features)
                torch.cuda.synchronize(device)
                allocated, reserved = _memory_training_peaks()
                if geometry_updates or optimizer.state:
                    raise RuntimeError("fixed diagnostic must not update optimizer")
                logger.info("[geometry-fixed-fit] complete trials=%d updates=0 allocated_bytes=%d reserved_bytes=%d wall_seconds=%.3f",
                            meta["trials"], allocated, reserved, time.monotonic() - geometry_fit_started)
                progress.close()
                return None
            # a batched step only when this step really holds more than one item: a single-item bucket in a batched
            # run (an H3 clip or voice, which always train alone, or a bucket's last picture) takes the one-item path
            _many = bsz > 1 and len(batch.get("item_keys") or [None] * latents.shape[0]) > 1
            if slider:
                # both poles backpropagate before the strength flips: checkpointed blocks recompute their forward
                # in backward, at whatever strength is set then. The family's per-step freeze applies as on any step
                # (H3: the Training mode's block window, never the token refiner)
                optimizer.zero_grad(set_to_none=True)
                _frozen_sl = _step_freeze(driver.step_frozen_blocks(batch))
                if slider_prompts:
                    _l, _t, _al = _prompt_slider_step(
                        driver, dit, net, latents, slider_enc, gen, guidance=slider_guidance, min_t=min_timestep,
                        max_t=max_timestep, anchor=anchor_enc[global_step % len(anchor_enc)] if anchor_enc else None,
                        anchor_weight=slider_anchor_weight)
                    if _al is not None:
                        anchor_losses.append(_al)
                else:
                    cond = driver.batch_cond(batch, device)
                    _neg = batch.get("latents_control_0")
                    if _neg is None:
                        raise RuntimeError("[slider] this item has no pair image - an image-pair slider needs one in "
                                           "the second folder for every training image, matched by file name")
                    _neg = _neg.to(device)
                    _lm = _loss_mask(batch)
                    _l = 0.0
                    try:
                        for m, a, b in ((1.0, latents, _neg), (-1.0, _neg, latents)):
                            net.set_trainable_multiplier(m)
                            _pl, _info = driver.training_loss(dit, a, cond, gen, min_t=min_timestep,
                                                              max_t=max_timestep, diff_ref=b,
                                                              diff_weight=slider_diff_weight,
                                                              **({"loss_mask": _lm} if _lm is not None else {}))
                            (0.5 * _pl).backward()
                            _l += 0.5 * _pl.item()
                    finally:
                        net.set_trainable_multiplier(1.0)
                    _t = _info.get("t", 0.5)
                for _p in _frozen_sl:
                    _p.requires_grad_(True)
                loss, _info = torch.tensor(_l), {"t": _t}
            else:
                if _many:
                    _frozen_now = _step_freeze(driver.step_frozen_blocks(batch))
                    with _memory_phase("forward", global_step + 1):
                        loss, _info = _batch_loss(batch, latents)
                else:
                    cond = driver.batch_cond(batch, device)
                    # caption dropout: this step's draw from the step number, so a resumed run drops the same steps
                    if uncond is not None and random.Random(global_step * 7919 + 17).random() < caption_dropout:
                        cond = {**cond, **{k: v.to(device) for k, v in uncond.items()}}
                    refs = [batch[k].to(device) for k in sorted((k for k in batch if k.startswith("latents_control_")),
                                                                key=lambda k: int(k.rsplit("_", 1)[1]))]
                    # per-step routing (a family's step_frozen_blocks): those blocks' trainable weights sit out this
                    # step's forward and backward, so the backward stops at the first trained block and they get no grad
                    _frozen_now = _step_freeze(driver.step_frozen_blocks(batch))
                    _lm = _loss_mask(batch)
                    if pair_trace is not None:
                        driver._geometry_pair_input = lambda lat, c, noise, t: pair_trace.begin(
                            global_step + 1, batch.get("item_keys") or [], lat, c, noise, t)
                    with _update_research_ops(), _memory_phase("forward", global_step + 1):
                        loss, _info = driver.training_loss(dit, latents, cond, gen, min_t=min_timestep, max_t=max_timestep,
                                                           **({"refs": refs} if refs else {}),
                                                           **({"loss_mask": _lm} if _lm is not None else {}),
                                                           **({"prior": prior} if prior is not None and _lm is not None
                                                              else {}))
                    if pair_trace is not None:
                        driver._geometry_pair_input = None
                if "lr_mult" in _info and lr_acc:
                    lr_acc[-1] *= _info["lr_mult"]     # where the step landed (the H3 noise-band LR)
                if pending == 0 and optimizer is not None and not early_gradient_clear:
                    optimizer.zero_grad(set_to_none=True)
                _fw = folder_loss_mult(batch.get("item_keys"), folder_weights)
                _wb = watch.weigh(_info, batch.get("item_keys"), reg_keys, reg_lr_multiplier) if _many else None
                if _wb is not None:                # a batch: each picture at its own weight (loss_watch.Watch.weigh)
                    _scaled, loss, _kept = _wb
                    if _fw != 1.0:
                        _scaled = _scaled * _fw      # folder weight: recorded loss stays the unweighted mean
                    mult = _fw
                else:
                    if reg_keys and all(str(k) in reg_keys for k in batch.get("item_keys") or [None]):
                        mult = reg_lr_multiplier * _fw  # a regularisation image: a fixed nudge, never the watch's
                    else:
                        mult = watch.multiplier(batch) * _fw  # per-image LR: the raw loss is still what's recorded
                    _scaled = loss * mult if mult != 1.0 else loss
                _dc = dop_cond_for(batch, cond) if dop_cond and global_step % dop_every == 0 else None
                _dk = str((batch.get("item_te_paths") or [None])[0])
                if _dc is not None and ftr is not None and dop_ft and _dk in dop_ft:
                    # one backward for both: the free-each-gradient fine-tune steps each weight as its gradient
                    # lands, so a second backward would be a second optimizer step
                    _dl = _dop_ft_loss(driver, dit, dop_ft[_dk], _dc, device)
                    _scaled = _scaled + dop_weight * _dl
                    dop_sum[0] += _dl.item()
                    dop_sum[1] += 1
                    _dc = None
                if ftr is not None and ftr.fused is not None:
                    ftr.fused.scale = lr_acc[-1] if lr_acc else 1.0   # each weight steps in this backward's hooks
                if getattr(driver, "manual_loss_backward", False):
                    if _wb is not None:
                        raise RuntimeError("Global replay does not support batched loss weighting.")
                    driver.backward_training_loss(float(mult) / (accum if accum > 1 else 1))
                    if vesper_block27:
                        result = driver._vesper_block27_result
                        vesper_initial = vm.fingerprint(vm.snapshot(net))
                        if not _info.get("input_hash"):
                            raise RuntimeError("Missing Block 27 realized input fingerprint")
                        vm.checkpoint(output_dir,vesper_case,status="diagnostic_complete",steps=[],
                                      block27=result, initial_fingerprint=vesper_initial,
                                      input_hash=vm.input_hash(batch.get("item_keys"),_info["input_hash"]),
                                      input_components={"items":vm.input_hash(batch.get("item_keys")),**_info["input_components"]})
                        vm.refresh(os.path.dirname(output_dir))
                        progress.update(1)
                        progress.close()
                        logger.info("[vesper] block 27 diagnostic complete; zero optimizer updates; no adapter exported")
                        return None
                else:
                    with _update_research_ops(), _memory_phase("backward", global_step + 1):
                        (_scaled / accum if accum > 1 else _scaled).backward()
                if _dc is not None and ftr is None:
                    dop_sum[0] += _dop_step(driver, dit, net, latents, _dc, gen, weight=dop_weight,
                                            min_t=min_timestep, max_t=max_timestep, accum=accum,
                                            swapped=bool(swapped))
                    dop_sum[1] += 1
                for _p in _frozen_now:
                    _p.requires_grad_(True)
            if vesper_case:
                if not _info.get("input_hash"):
                    raise RuntimeError("Missing Vesper realized input fingerprint")
                vesper_input_hash = vm.input_hash(batch.get("item_keys"), _info["input_hash"])
                vesper_input_components = {"items": vm.input_hash(batch.get("item_keys")),
                                           **_info["input_components"]}
            pending += 1
            if pending >= accum:
                if pair_trace is not None:
                    pair_trace.pre_update(loss)
                with _memory_phase("optimizer", global_step + 1):
                    _update()
                if highres and geometry_updates == epoch * steps_per_epoch + 1:
                    boundary("first-update", epoch+1, check=True, training=True)
                if pair_trace is not None:
                    logger.info("[geometry-pair-step] %s", json.dumps(pair_trace.end(), allow_nan=False, separators=(",", ":")))
                if memory_research:
                    info = optimizer_inventory(optimizer)
                    ab = getattr(dit, "activation_offload_budget", None)
                    if ab is not None:
                        if activation_mode == "async":
                            ab.drain()
                            info["activation"] = ab.snapshot()
                            if ab.live:
                                raise RuntimeError("async activation leases remain live after backward")
                        else:
                            info["activation"] = {k:getattr(ab,k) for k in ("cap","live","peak","accepted","skipped","layout_skipped")}
                    info["step"] = global_step + 1
                    if quality_memory:
                        info["forward_gradients"] = forward_gradients
                    info["weight_transfers"] = dict(getattr(getattr(dit, "offloader", None), "transfers", {}))
                    logger.info("[geometry-memory-state] %s", json.dumps(info, separators=(",",":")))
            step_clock["t"] += time.time() - _t_step
            global_step += 1
            if test_cap and global_step >= test_cap[1]:
                _apply_test_vram_cap(*test_cap)
                test_cap = None
            _flush()                           # the last step's numbers: finished on the GPU by now

            def _rec(lv, per=None, _e=epoch, _i=i, _g=global_step, _keys=batch.get("item_keys"), _ts=_info.get("ts"),
                     _t=_info.get("t", 0.5), _c=_cur, _kept=(_kept if not slider and _many and _wb is not None else None),
                     _rate=_step_rate(), _ready=(pending == 0)):
                recorder.add(epoch=_e, step=_i, loss=lv)
                if memory_fit:
                    # Already materialized by the deferred callback; no extra CUDA synchronization.
                    logger.info("[geometry-memory-loss] %s", json.dumps({"step": _g, "loss": float(lv), "items": len(_keys or [])}, separators=(",", ":")))
                if best_tracker is not None and best_checkpoint_mode == "train":
                    candidate = best_tracker.training(lv, step_off + _g, ready=_ready)
                    if candidate is not None:
                        best_train_candidate[0] = candidate
                if _c is not None:             # this epoch's restore-point record (Save & stop)
                    _c[1] = round(float(lv), 6)
                steplog.add(step_off + _g, _e + 1 + (ftr.epochs_done if ftr is not None else 0), lv, _rate)
                if per is not None:            # a batch: one record per picture
                    watch.observe_each(_e + 1, _g, _keys, _ts, per, _kept)
                else:
                    watch.observe(_e + 1, _g, {"item_keys": _keys}, _t, lv)
            _per = (_info.get("per_raw") or _info["per"].detach().float()) \
                if not slider and _many and _wb is not None else None
            _later(_rec, lv=loss.detach().float(), per=_per)
            # In the ordinary fast loop the deferred loss callback is flushed on
            # the *next* step. At an eligible best-save boundary synchronize the
            # current loss instead: a checkpoint must contain this exact step's
            # post-update weights, not the following optimizer step's parameters.
            # The cooldown and warm-up skip synchronization when no save is possible.
            if (best_tracker is not None and best_checkpoint_mode == "train"
                    and pending == 0 and
                    len(best_tracker.values) >= best_tracker.window - 1 and
                    (best_tracker.step is None or
                     step_off + global_step - best_tracker.step >= best_tracker.cooldown)):
                _flush()
                if best_train_candidate[0] is not None:
                    _save_best_auto(best_train_candidate[0], epoch + 1)
                    best_train_candidate[0] = None
            if validator is not None:
                validator.offer(batch)
                if pending == 0 and validator.due(global_step):
                    _validate(epoch + 1)
                    step_clock["dirty"] = True
            if pending == 0 and ftr is None:   # the web UI's Sample now / Save now / Reclaim VRAM, between steps
                if not step_clock["dirty"]:
                    _slow_msg = slow_watch.observe(step_clock["t"])
                    if _slow_msg:
                        say(logger, _slow_msg, logging.WARNING)
                if vram_watch is not None:
                    if not step_clock["dirty"]:
                        _ev = vram_watch.observe(step_clock["t"])
                        if _ev == "improved":
                            if step_clock.get("reclaim_failed"):   # it sped up by itself, not by the reclaim
                                say(logger, f"[vram] Speed is back to {vram_watch.last_eval:.2f} s/it.")
                            else:
                                say(logger, f"[vram] VRAM reclaimed, back to {vram_watch.last_eval:.2f} s/it.")
                        elif _ev == "no_improvement":
                            say(logger, "[vram] Reclaiming didn't bring the speed back, so this run needs more VRAM "
                                        "than the card has free. Try raising Blocks Swap next run.", logging.WARNING)
                step_clock["t"], step_clock["dirty"] = 0.0, False    # work below marks the next step unclean
                if vram_watch is not None:
                    _act = vram_watch.check(*vram_reclaim.vram_free_total(device)) if vram_watch.slow else None
                    if _act == "reclaim":
                        _reclaim_vram("automatic: slowdown, and VRAM has room now")
                    elif _act == "wait_log":          # once per slowdown; it then waits quietly for room
                        say(logger, "[vram] Training spilled into system RAM and slowed down. It'll move back "
                                    "on its own once a little VRAM frees up, so closing other GPU apps helps.")
                if take_request(output_dir, "reclaim"):
                    if adam_final:
                        raise RuntimeError("Adam research forbids manual reclaim")
                    if _cuda:
                        _reclaim_vram("Reclaim VRAM button", manual=True)
                    else:
                        say(logger, "[vram] Nothing to reclaim on this device.")
                if take_request(output_dir, "save"):
                    save_lora(os.path.join(output_dir, f"{output_name}-step{global_step:07d}.safetensors"), epoch + 1)
                    step_clock["dirty"] = True
                    logger.info(f"[save now] step {global_step} saved as {output_name}-step{global_step:07d}.safetensors")
                if take_request(output_dir, "savestop"):
                    _save_and_stop(epoch, _only)
                    step_clock["dirty"] = True
                if take_request(output_dir, "sample"):
                    if adam_final:
                        raise RuntimeError("Adam research forbids ad hoc previews")
                    logger.info(f"[sample now] previews at step {global_step} (epoch {epoch + 1} in progress)")
                    _tp = time.time()
                    previews(epoch + 1)
                    step_clock["dirty"] = True
                    progress.start_t += time.time() - _tp
            # the run card's Learning: loss, the step's learning rate (Adaptive LR's, Automagic's) and grad norm
            progress.set_postfix(avr_loss=f"{recorder.moving_average:.4f}",
                                 lr=f"{_step_rate(raw=True):.2e}",
                                 **({"gn": f"{last_gn[0]:.3f}"} if last_gn[0] is not None else {}), refresh=False)
            progress.update(1)
            if vesper_trace and pending == 0 and len(vesper_rows) == 8:
                _flush()
                steplog.flush()
                vm.checkpoint(output_dir,vesper_case,status="diagnostic_complete",
                              steps=vesper_rows,initial_fingerprint=vesper_initial)
                vm.refresh(os.path.dirname(output_dir))
                logger.info("[vesper] eight-update trajectory diagnostic complete; no training checkpoint exported")
                progress.close()
                return None
            if geometry_fit_steps and pending == 0 and global_step >= min(geometry_fit_steps, steps_per_epoch):
                _flush()
                steplog.flush()
                torch.cuda.synchronize(device)
                allocated, reserved = _memory_training_peaks()
                if geometry_updates != min(geometry_fit_steps, steps_per_epoch):
                    raise RuntimeError(f"Geometry fit expected {min(geometry_fit_steps, steps_per_epoch)} optimizer calls, got {geometry_updates}")
                if pair_trace is not None:
                    logger.info("[geometry-pair-complete] %s", json.dumps(pair_trace.finish(), allow_nan=False, separators=(",", ":")))
                logger.info("[geometry-fit] complete updates=%d allocated_bytes=%d reserved_bytes=%d wall_seconds=%.3f",
                            geometry_updates, allocated, reserved, time.monotonic() - geometry_fit_started)
                progress.close()
                # Diagnostic-only: do not label a partial epoch as a completed
                # training checkpoint or export an unfinished adapter.
                return None
            if stop_now[0]:                    # early stop at a check every N steps
                break

        if stop_now[0] and len(epoch_done) < steps_per_epoch:   # early stop inside an epoch (every N steps)
            if pending:
                _update()
            stop_mid[0] = True
            break
        if pending:                        # a partial group: settle the optimizer before the epoch-end work
            _update()
        if resume_left and epoch == start_epoch:
            _miss = sum(len(v) for v in resume_left.values())
            if _miss:
                logger.warning(f"[resume] {_miss} of the restore point's steps matched none of this epoch's batches "
                               "(the training images changed?) - the rest of the epoch trained as usual")
            resume_left.clear()
        _flush()                           # the epoch's last numbers, before the epoch-end work reads the records
        between[0] = time.time()          # the epoch-end work starts: left out of the bar's s/it (above)
        _off = ftr.epochs_done if ftr is not None else 0
        if adam_final:
            elapsed = time.time()-t0
            require_finite_tensors(enumerate(net.parameters()),"Adam final adapter")
            require_finite_tensors(tensor_leaves(list(optimizer.state.values())),"Adam final optimizer state")
            inv = optimizer_inventory(optimizer)
            ages = [int(v["step"]) for v in optimizer.state.values() if "step" in v]
            inv.update(epoch=epoch+1,updates=geometry_updates,training_seconds=elapsed,
                       realized_input_digest=adam_epoch_digest.hexdigest(),
                       cuda_peaks_bytes=list(_memory_training_peaks()),
                       minimum_moment_age=min(ages,default=0),maximum_moment_age=max(ages,default=0))
            logger.info("[adam-final-epoch] %s",json.dumps(inv,allow_nan=False))
        if soap_final:
            # Outside the measured training loop: inspect real optimizer state once per epoch.
            soap_elapsed = time.time()-t0
            require_finite_tensors(tensor_leaves(optimizer.state_dict()["state"]), "SOAP final optimizer state")
            require_finite_tensors(enumerate(net.parameters()), "SOAP final adapter")
            soap_inv = optimizer_inventory(optimizer)
            soap_dtypes = set(soap_inv["state_by_dtype"])
            if "torch.float32" not in soap_dtypes or soap_dtypes - {"torch.float32","torch.int64"}:
                raise RuntimeError("SOAP floating optimizer state must remain FP32")
            ages = [int(v["step"]) for v in optimizer.state.values() if "step" in v]
            repair = [v for v in optimizer.state.values() if "refresh_added_variance" in v]
            soap_inv.update(epoch=epoch+1, updates=geometry_updates,
                            training_seconds=soap_elapsed, cuda_peaks_bytes=list(_memory_training_peaks()),
                            minimum_moment_age=min(ages,default=0), maximum_moment_age=max(ages,default=0),
                            refresh_repaired_variance=sum(float(v["refresh_added_variance"]) for v in repair),
                            refresh_mass_error=sum(abs(float(v.get("refresh_mass_error",0))) for v in repair))
            logger.info("[soap-final-epoch] %s", json.dumps(soap_inv,allow_nan=False))
        if full_quality:
            inv = optimizer_inventory(optimizer)
            if not quality_state_ok(full_quality_case, inv):
                raise RuntimeError('full quality optimizer floating state is not FP32')
            inv.update(epoch=epoch+1, updates=geometry_updates, cuda_peaks_bytes=list(_memory_training_peaks()),
                       training_seconds=time.time()-t0)
            if closeout_probe is not None:
                inv['closeout_probe'] = closeout_probe.evidence()
            logger.info('[geometry-quality-epoch] %s', json.dumps(inv, allow_nan=False, separators=(',', ':')))
        logger.info(f"epoch {epoch + 1 + _off}/{max_train_epochs + _off}  avr_loss={recorder.moving_average:.4f}  "
                    f"step={global_step}  {(time.time() - t0) / max(1, steps_per_epoch):.2f}s/step  "
                    f"lr={_step_rate():.3e}  "
                    + (f"({automagic4_detail(optimizer)})  " if automagic4_detail(optimizer) else "")
                    + (f"({group_rates(optimizer)})  " if optimizer is not None and group_rates(optimizer) else "") +
                    f"peak VRAM {_memory_training_peaks()[1] / 1024 ** 3:.1f} GB")
        _train_peak[0] = max(_train_peak[0], _memory_training_peaks()[1] / 1024 ** 3
                             if torch.cuda.is_available() else 0.0)
        _vram_record()
        steplog.flush()
        if strict_epoch:
            boundary("epoch-end", epoch+1)
            if pending:
                raise RuntimeError("boundary gradient clear with pending accumulation")
            optimizer.zero_grad(set_to_none=True)
            if any(p.grad is not None for p in net.parameters()):
                raise RuntimeError("boundary settled gradient clear incomplete")
            boundary("after-clear", epoch+1, check=True, training=True)
        if validator is not None and not share_worker and not validation_every_steps:
            _validate(epoch + 1)
        if share_worker and epoch + 1 < int((share_now[0].get("epochs") or [share_now[0]["epoch"]])[-1]):
            continue                         # a round of several epochs: the LoRA goes back after its last
        if share_now[0] is not None and share_worker:
            _sj = share_now[0]
            # its change over the round, against the start it was handed (small numbers: bf16 keeps them)
            from safetensors.torch import load_file, save_file
            _st = load_file(_sj["start"])
            _now = net.state_dict(torch.float32)
            save_file({k: (v - _st[k].float()).to(torch.bfloat16).contiguous() for k, v in _now.items() if k in _st},
                      _sj["out"] + ".part")
            os.replace(_sj["out"] + ".part", _sj["out"])
            _write_json(_sj["work"][:-len(".working")] + ".done.json",
                        {"ok": True, "steps": _sj["steps"], "seconds": round(time.time() - _sj["t0"], 1)})
            os.remove(_sj["work"])
            logger.info(f"[share] epoch {epoch + 1}: {_sj['steps']} images trained here, handed back")
            continue
        if dop_sum[1]:
            logger.info(f"[dop] epoch {epoch + 1}: preservation loss {dop_sum[0] / dop_sum[1]:.5f} over {dop_sum[1]} "
                        "step(s) - how far the LoRA moves the class prompt from the base model")
            dop_sum[0], dop_sum[1] = 0.0, 0
        if adaptive:
            adaptive.epoch_boundary(epoch, recorder.moving_average, net.trainable_modules(), optimizer,
                                    val_loss=last_val[0] if adaptive_lr_on_val else None)
            last_val[0] = None
        # problem-image verdicts + queued caption fixes / auto-recaptions, re-encoded before the next epoch
        watch.boundary(epoch + 1, dit, device, parkable=not swapped)

        done = epoch + 1
        # the save schedule (the Training tab's How often to save; a fine-tune saves at whole rotations)
        cadence = done < max_train_epochs and preview_due(
            done, save_every_n_epochs, *((0, 0) if ftr is not None else (save_until_epoch, save_every_n_epochs_after)))
        if ftr is not None:
            # a fine-tune saves and previews at whole rotations only, and the preview renders the checkpoint just
            # saved: the window goes back to NF4 (the master holds every trained weight) and its optimizer is
            # dropped first, which is also what frees the VRAM the render needs
            if os.path.exists(pause_flag) and done < max_train_epochs and not ftr.rotation_done(done):
                ftr.note_pause(done)
            if cadence or (os.path.exists(pause_flag) and done < max_train_epochs and ftr.rotation_done(done)):
                optimizer = params = None
                ftr.park()
                n_ep = done + ftr.epochs_done
                save_lora(os.path.join(output_dir, f"{output_name}-{n_ep:06d}.safetensors"), done)
                if cadence and sample_every_n_epochs:
                    previews(n_ep)
                if os.path.exists(pause_flag):
                    logger.info(f"[pause] requested - rotation complete at epoch {n_ep}, checkpoint saved; exiting "
                                f"cleanly (continue from {output_name}-{n_ep:06d}.safetensors)")
                    progress.close()
                    sys.exit(0)
            continue
        if cadence:
            save_lora(os.path.join(output_dir, f"{output_name}-{done:06d}.safetensors"), done)
        state_saved = False
        if save_state and cadence and not vesper_case:
            state_saved = state(done)
            if state_saved:
                prune_state_dirs(output_dir, output_name, keep_last_n_states)
        if sample_every_n_epochs and _preview_due(done):
            previews(done)
            _vram_record()                  # the preview's peak, now measured too
            # this epoch's checkpoint was saved before its preview existed, with the previous epoch's as its
            # thumbnail (#122): re-embed its own. An explicit --metadata_thumbnail (or "off") stays.
            if cadence and not (metadata_thumbnail or "").strip():
                own = sample_for_epoch(output_dir, output_name, done)
                if own:
                    refresh_checkpoint_thumbnail(os.path.join(output_dir, f"{output_name}-{done:06d}.safetensors"), own)
        if maps is not None:           # epoch-end work: already left out of the bar's s/it (between)
            maps.capture(done, driver, dit, net, device, swapped=bool(swapped), ema=ema)
        # Vesper's resumable state represents the next epoch entry, after
        # preview/validation work, including all private RNG positions.
        if vesper_case and save_state and cadence:
            state_saved = state(done)
            if state_saved:
                prune_state_dirs(output_dir,output_name,keep_last_n_states)
        if (os.path.exists(pause_flag) and done < max_train_epochs and not stop_now[0]
                and not (share_now[0] is not None and done < share_now[0]["last"])):   # a share round ends first
            if state_saved:
                logger.info(f"[pause] requested - state for epoch {done} already saved; exiting cleanly")
            else:
                logger.info(f"[pause] requested - saving state at epoch {done} and exiting cleanly")
                state(done, required=True)
            progress.close()
            sys.exit(0)
        if anchor_losses:                # how far the dial moved its anchors this epoch (0 = not at all)
            logger.info(f"[slider] anchor loss, epoch {done}: {sum(anchor_losses) / len(anchor_losses):.5f} "
                        f"over {len(anchor_losses)} steps")
            anchor_losses.clear()
        if slider_prompts and done < max_train_epochs:
            slider_live(done)
        if stop_now[0]:                  # early stop at an epoch's check: that epoch's own saves are done
            break

    if share_worker:                     # a helper's share: the lead keeps the LoRA
        progress.close()
        logger.info("[share] the lead's run is done here")
        return None
    progress.close()
    while face_phase.get("said"):
        logger.info(face_phase["said"].pop(0))
    steplog.flush()
    # the share's rounds and bundles: done with
    for _old in glob.glob(os.path.join(glob.escape(output_dir), SHARE_DIR, "*")):
        if os.path.basename(_old) != "setup.json":
            try:                         # a file the web UI has open stays (Windows): never the run's final save
                shutil.rmtree(_old, ignore_errors=True) if os.path.isdir(_old) else os.remove(_old)
            except OSError:
                pass
    final = os.path.join(output_dir, f"{output_name}.safetensors")
    if ftr is not None:
        optimizer = params = None
        ftr.park()
        save_lora(final, max_train_epochs)
        ftr.be.cleanup()                  # the final checkpoint holds everything the scratch did
        if sample_every_n_epochs:
            previews(max_train_epochs + ftr.epochs_done)
        logger.info(f"Fine-tune complete -> {final}")
        return final
    if stop_now[0]:
        return _early_final(final, epoch)
    save_lora(final, max_train_epochs)
    if es is not None and es.best_saved and os.path.isfile(best_path):
        logger.info(f"[early stop] didn't stop early. Best validation was step {es.best_step} (epoch "
                    f"{es.best_epoch}): {os.path.basename(best_path)}")
    # the last epoch under its number too (#176): a resumed run that extends this one ends on the same plain name, and
    # without a numbered copy that epoch would be overwritten and lost
    shutil.copyfile(final, os.path.join(output_dir, f"{output_name}-{max_train_epochs:06d}.safetensors"))
    if save_state_on_train_end:
        state(max_train_epochs)
    if vesper_case:
        vm.finish(output_dir, vesper_case, type(optimizer).__name__, float(learning_rate), vesper_rows, vesper_val, vesper_initial)
    logger.info(f"Training complete -> {final}")
    return final


def setup_parser():
    p = argparse.ArgumentParser(description="LoRA training for a described model family (standard layer)")
    p.add_argument("--family", required=True, help="family key, e.g. qwen_image21")
    p.add_argument("--dit", required=True)
    p.add_argument("--dataset_config", default=None, help="The dataset TOML (not used by a prompt-pair slider)")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--output_name", required=True)
    p.add_argument("--precision", default="bf16", choices=("auto",) + quant.PRECISIONS,
                   help="base precision: bf16, int8 (8-bit, int8 matmuls), nf4 (4-bit) or auto (fits free VRAM)")
    p.add_argument("--blocks_to_swap", type=int, default=0,
                   help="blocks streamed between CPU and GPU (not with nf4); -1 = as few as fit free VRAM")
    p.add_argument("--network_dim", type=int, default=32)
    p.add_argument("--network_type", default="lora", choices=("lora", "lokr"))
    p.add_argument("--preview_lora", default=None,
                   help="a LoRA on previews of the training model only, never in training (MOSS-Image's SFT look "
                        "LoRA); a file not there yet is picked up at a later preview")
    p.add_argument("--preview_lora_strength", type=float, default=1.0)
    p.add_argument("--speed_lora_strength", type=float, default=None,
                   help="the preview speed LoRA's strength (default: the family's recommended value)")
    p.add_argument("--log_per_image_loss", action="store_true", help="detect problem images (Problem Images window)")
    p.add_argument("--validation_loss", action="store_true",
                   help="fixed validation loss: the same images, noise levels and noise every check (the loss graph)")
    p.add_argument("--validation_images", type=int, default=4)
    p.add_argument("--validation_timesteps", type=int, default=4)
    p.add_argument("--validation_seed", type=int, default=42)
    p.add_argument("--validation_every_steps", type=int, default=0, help="0 = at the end of each epoch")
    p.add_argument("--validation_groups", type=int, default=1,
                   help="1 to 3: check that many separate sets of --validation_images pictures, each its own line "
                        "on the loss graph (1 = one set, as ever)")
    p.add_argument("--int8_rotated_backward", action="store_true",
                   help="experimental: an INT8 backward for INT8 bases, after a Hadamard rotation (may harm likeness)")
    p.add_argument("--validation_holdout", action="store_true",
                   help="no longer used (kept so older commands still run): the validation hold-out is the dataset "
                        "TOML's holdout_file, set by Start")
    p.add_argument("--validation_pick", action="append", default=None,
                   help="a training image to check (its file name; repeat for more). None: an even spread")
    p.add_argument("--best_checkpoint_mode", choices=("off", "train", "validation"), default="off",
                   help="Rolling best mid-epoch LoRA: smoothed training loss or fixed validation loss")
    p.add_argument("--best_checkpoint_window", type=int, default=32,
                   help="Number of recent training batches to average before judging a best score")
    p.add_argument("--best_checkpoint_cooldown", type=int, default=100,
                   help="Minimum optimizer/batch steps between best checkpoint writes")
    p.add_argument("--best_checkpoint_min_delta", type=float, default=0.005,
                   help="Required relative improvement over the best saved score (0.005 = 0.5 percent)")
    p.add_argument("--validation_early_stop", action="store_true",
                   help="with --validation_loss: finish the run once validation stops improving; the best check's "
                        "LoRA becomes the final one")
    p.add_argument("--validation_patience", type=int, default=3,
                   help="early stop: checks in a row without a better validation loss before the run stops")
    p.add_argument("--validation_min_delta", type=float, default=0.001,
                   help="early stop: what counts as better - below the best by more than this fraction of it")
    p.add_argument("--send_only_force", action="store_true",
                   help="faster block swap even where it won't help (low system RAM, few blocks, big pictures)")
    p.add_argument("--background_loading", action=argparse.BooleanOptionalAction, default=True,
                   help="read the next batches from the cache while the GPU trains (the same batches, in the same "
                        "order); --no-background_loading = read each step's as it starts. FIZGIG_BACKGROUND_LOADING=0/1 "
                        "overrides")
    p.add_argument("--send_only_swap", action=argparse.BooleanOptionalAction, default=True,
                   help="block swap on a LoRA run streams the frozen base host -> device only, never copying a block "
                        "back (Krea 2, MOSS-Image); --no-send_only_swap = the classic swap")
    p.add_argument("--auto_reclaim_vram", action=argparse.BooleanOptionalAction, default=True,
                   help="after a sustained slowdown (Windows put part of the run in system RAM), move the run back "
                        "into VRAM once the card has room again (CUDA only)")
    p.add_argument("--reclaim_slowdown", type=float, default=1.5, help="a step this many times the usual is slow")
    p.add_argument("--reclaim_slow_steps", type=int, default=20, help="slow steps in a row before it counts")
    p.add_argument("--reclaim_warmup_steps", type=int, default=50, help="steps that only learn the usual speed")
    p.add_argument("--reclaim_min_free_gb", type=float, default=vram_reclaim.RECLAIM_FREE_GB,
                   help="free VRAM (whole card) needed before the automatic reclaim runs")
    p.add_argument("--reclaim_cooldown", type=int, default=200, help="steps between automatic reclaims")
    p.add_argument("--reclaim_max_tries", type=int, default=3, help="automatic reclaims a run at most")
    p.add_argument("--training_maps", action="store_true",
                   help="training maps: where a few fixed pictures are still wrong and where the LoRA acts, each epoch")
    p.add_argument("--training_maps_images", type=int, default=3, help="how many pictures the training maps follow")
    p.add_argument("--per_image_lr", action="store_true", help="scale each step by the image's loss-watch multiplier")
    p.add_argument("--auto_recaption", action="store_true",
                   help="recaption stuck images (needs --captioner or --recaption_with)")
    p.add_argument("--warmup_look_outliers", action="store_true", help="LR warm-up for Look Filter outliers")
    p.add_argument("--trigger_position", default="start", choices=("start", "end"))
    p.add_argument("--recaption_triggers", default=None,
                   help="auto-recaption's trigger word per other folder, as JSON {key prefix: word}")
    p.add_argument("--recaption_instruction", default=None)
    p.add_argument("--recaption_instruction_detailed", default=None)
    p.add_argument("--recaption_task", default=None, help="the first try's Captions tab task, for the log")
    p.add_argument("--recaption_task_detailed", default=None, help="the second try's Captions tab task, for the log")
    p.add_argument("--captioner", default=None,
                   help="auto-recaption's Qwen3-VL captioner: the Krea 2 Qwen3-VL-4B text encoder file")
    p.add_argument("--recaption_with", default=None,
                   help="auto-recaption's model when not Qwen3-VL: the Captions tab's Florence-2 or tagger, as JSON")
    p.add_argument("--lokr_factor", type=int, default=8, help="LoKR only: w1 is about factor x factor")
    p.add_argument("--network_alpha", type=float, default=32)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--max_train_epochs", type=int, default=16)
    p.add_argument("--save_every_n_epochs", type=int, default=1)
    p.add_argument("--save_until_epoch", type=int, default=0,
                   help="With --save_every_n_epochs_after: saves every --save_every_n_epochs up to this epoch")
    p.add_argument("--save_every_n_epochs_after", type=int, default=0, help="...then on whole multiples of this")
    p.add_argument("--save_state", action="store_true")
    p.add_argument("--save_state_on_train_end", action="store_true")
    p.add_argument("--keep_last_n_states", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--training_adapter", default=None, help="Frozen training adapter (off in previews and saves)")
    p.add_argument("--training_adapter_strength", type=float, default=1.0)
    p.add_argument("--context_lora_path", default=None)
    p.add_argument("--context_lora_strength", type=float, default=1.0)
    p.add_argument("--speed_lora", default=None,
                   help="The family's preview speed LoRA (description.preview_speed_lora): previews only")
    p.add_argument("--min_timestep", type=float, default=0.0, help="Noise band floor (0-1)")
    p.add_argument("--max_timestep", type=float, default=1.0, help="Noise band ceiling (0-1)")
    p.add_argument("--timestep_spread", default="default", type=str.lower,
                   choices=("default", "detail", "balanced", "composition"),
                   help="Timestep focus: which noise levels the steps go to (detail = more at the clean end, "
                        "composition = more at the noisy end, balanced = more even). Not MOSS-Image (its Clean-end "
                        "share), MiniMax H3 or ACE-Step; SDXL has no balanced")
    p.add_argument("--vae", default=None)
    p.add_argument("--text_encoder", default=None)
    p.add_argument("--sample_prompts", default=None, help="One prompt per line")
    p.add_argument("--sample_every_n_epochs", type=int, default=0)
    p.add_argument("--preview_small_card_cap", type=int, default=0,
                   help="on a card under 20 GB, cap the previews' long side to this many px (the Faster, smaller "
                        "previews tick)")
    p.add_argument("--sample_until_epoch", type=int, default=0,
                   help="With --sample_every_n_epochs_after: previews every --sample_every_n_epochs up to this epoch")
    p.add_argument("--sample_every_n_epochs_after", type=int, default=0,
                   help="...then on whole multiples of this")
    p.add_argument("--sample_width", type=int, default=None)
    p.add_argument("--sample_height", type=int, default=None)
    p.add_argument("--sample_steps", type=int, default=None)
    p.add_argument("--sample_cfg_scale", type=float, default=None)
    p.add_argument("--sample_negative", default=None)
    p.add_argument("--sample_at_first", action="store_true")
    p.add_argument("--sample_seed", type=int, default=42)
    p.add_argument("--sample_strengths", default="",
                   help="Also render each preview at these LoRA strengths, comma-separated (e.g. 0.5)")
    p.add_argument("--family_option", action="append", default=[], metavar="KEY=VALUE",
                   help="a family's own training option (the driver's set_options), e.g. photo_blocks=20-49")
    p.add_argument("--preview_checkpoint", default=None,
                   help="Render training previews on this checkpoint (families with train_preview_checkpoint)")
    p.add_argument("--preview_checkpoint_cache", default="auto", choices=("auto", "on", "off"),
                   help="Keep the preview checkpoint in system RAM between epochs")
    p.add_argument("--preview_int8", action="store_true", help="INT8 matmuls on the preview checkpoint")
    p.add_argument("--sample_reference", nargs="+", default=None,
                   help="Edit previews: the photo every preview prompt edits, then any extra pictures it brings in")
    p.add_argument("--sample_image", default=None,
                   help="A picture previews see through the text encoder's vision path (families with preview_image)")
    p.add_argument("--slider_pairs", action="store_true",
                   help="Slider from image pairs: each training image is the +1 pole, its control_directory pair "
                        "(same file name) the -1 pole")
    p.add_argument("--slider_diff_weight", type=float, default=1.0,
                   help="Image-pair slider: 0 = plain loss, 1 = concentrate where the two images differ")
    p.add_argument("--slider_prompts", nargs=3, default=None, metavar=("NEUTRAL", "POSITIVE", "NEGATIVE"),
                   help="Slider from three prompts, no images (needs --text_encoder and --vae)")
    p.add_argument("--slider_guidance", type=float, default=3.0, help="Prompt-pair slider: how hard to push")
    p.add_argument("--slider_anchors", nargs="+", default=None, metavar="PROMPT",
                   help="Prompt-pair slider: prompts the dial must leave as they are (one a step, in turn)")
    p.add_argument("--slider_anchor_weight", type=float, default=1.0,
                   help="Prompt-pair slider: how much the anchors count against the dial's own loss")
    p.add_argument("--slider_bank", type=int, default=16, help="Prompt-pair slider: practice images to render")
    p.add_argument("--train_blocks", default="",
                   help="Comma-separated block ids (the driver's block map) to train; empty = every block")
    p.add_argument("--slider_bank_res", type=int, default=768, help="Prompt-pair slider: practice image size")
    for k in ("title", "author", "description", "license", "tags", "trigger_phrase", "thumbnail"):
        p.add_argument(f"--metadata_{k}", default=None)
    p.add_argument("--trigger_word", default=None, help="Recorded as the trigger phrase when none is given")
    p.add_argument("--resume", default=None)
    p.add_argument("--share_worker", default=None, help="a helper's training share: take each epoch's start LoRA "
                   "and share from this folder's job files, train this computer's images, write the result back")
    p.add_argument("--adaptive_lr", action="store_true")
    p.add_argument("--adaptive_lr_min", type=float, default=1e-4)
    p.add_argument("--adaptive_lr_max", type=float, default=2e-4)
    p.add_argument("--adaptive_lr_train_loss", action="store_true",
                   help="Adaptive LR follows the smoothed training loss even when validation loss is on")
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1,
                   help="micro-batches averaged into one optimizer step (sliders: always 1)")
    p.add_argument("--finetune", action="store_true",
                   help="full fine-tune of the base model (families whose driver offers one), a component window at a "
                        "time; saves full checkpoints at whole rotations")
    p.add_argument("--ft_rotations", type=int, default=10, help="fine-tune length in full rotations")
    p.add_argument("--ft_save_every_rotations", type=int, default=1,
                   help="checkpoint (and preview) every N rotations; never mid-rotation")
    p.add_argument("--ft_rotate_every", type=int, default=1, help="epochs each window trains before the next")
    p.add_argument("--ft_max_parts", type=int, default=0,
                   help="most parts per fine-tune window (0 = as many as fit; 1 = one part per window, most headroom)")
    p.add_argument("--ft_start_window", type=int, default=0, help="continuing: the window to start at")
    p.add_argument("--ft_epochs_done", type=int, default=0, help="continuing: epochs already trained (numbering)")
    p.add_argument("--vram_margin_gb", type=float, default=1.5,
                   help="Auto plan: GB of VRAM left free beyond every estimate (Preferences > Training memory)")
    from fizgig.training.optimizers import FT_OPTIMIZERS as _FT_OPTS
    p.add_argument("--ft_optimizer", default="adafactor", choices=tuple(_FT_OPTS),
                   help="the fine-tune's optimizer: Adafactor (default), AdamW8bit, AdamW, AdEMAMix8bit, Lion8bit, "
                        "or CMuon - Muon with each fused weight (QKV, gate+up, AdaLN) orthogonalised part by part "
                        "(arXiv 2608.02502). Muon, Prodigy, Automagic and PoLoRA are LoRA-only.")
    p.add_argument("--ft_fused_backward", action="store_true",
                   help="step each weight as its gradient lands and free it (less VRAM; no clipping or accumulation)")
    p.add_argument("--reg_lr_multiplier", type=float, default=0.2,
                   help="LR multiplier for images in a dataset block marked is_reg = true (a fine-tune's or a LoRA's "
                        "regularisation set)")
    p.add_argument("--reg_per_epoch", type=int, default=0,
                   help="regularisation images an epoch trains on (a different handful each epoch); 0 = all of them")
    p.add_argument("--batch_size_auto", action="store_true",
                   help="Batch size Auto: the family's measured fastest batch on a 40 GB+ card (description batch_auto)")
    p.add_argument("--gradient_checkpointing", default="auto", choices=("auto", "on"),
                   help="auto: off for a compiled LoRA run with no block swap when the measured peak fits free VRAM")
    p.add_argument("--compile_blocks", default="auto", choices=("auto", "on", "outside", "off"),
                   help="torch.compile the DiT blocks (families with compiles=True); auto weighs warm-up vs run length")
    p.add_argument("--ema_decay", type=lambda v: v if str(v).lower().startswith("short") else float(v), default=0.0,
                   help="EMA decay (0.98), 0 = off, or 'short' (sized to the run)")
    p.add_argument("--optimizer_type", default=None,
                   help="default: adamw for a LoRA, adafactor for a fine-tune (which takes adafactor, adamw8bit, "
                        "adamw, pagedadamw8bit, ademamix8bit, pagedademamix8bit, lion8bit or cmuon; anything else "
                        "trains a fine-tune with adafactor). On a fine-tune, --ft_optimizer wins when it is set.")
    p.add_argument("--optimizer_args", default="")
    p.add_argument("--lr_scheduler", default="constant",
                   choices=["constant", "constant_with_warmup", "cosine", "cosine_with_restarts", "linear",
                            "polynomial"])
    p.add_argument("--lr_warmup_steps", type=int, default=0)
    p.add_argument("--lr_scheduler_num_cycles", type=int, default=1)
    p.add_argument("--lr_scheduler_power", type=float, default=1.0)
    p.add_argument("--dop", action="store_true",
                   help="Differential Output Preservation: without the trigger the LoRA is held to the base model")
    p.add_argument("--dop_trigger", default=None, help="DOP: the trigger(s) in the captions, comma-separated for several subjects "
                   "(default --trigger_word)")
    p.add_argument("--dop_class", default="",
                   help="DOP: what replaces each trigger, e.g. 'woman, man' (one for all, or one per "
                   "trigger in order); empty = the triggers are dropped")
    p.add_argument("--dop_weight", type=float, default=1.0, help="DOP: the preservation loss's weight")
    p.add_argument("--dop_every", type=int, default=1, help="DOP: a preservation pass every N steps")
    p.add_argument("--lr_boost", action="append", default=[], metavar="PATTERN=MULT",
                   help="experimental: items whose name contains PATTERN train at MULT x the LR on their step")
    p.add_argument("--dop_ft_samples", type=int, default=8,
                   help="DOP on a fine-tune: the original model's predictions made per image before the first step")
    p.add_argument("--stage_dataset_config", default=None,
                   help="Start at a smaller size: that size's dataset TOML (its own cache folder)")
    p.add_argument("--stage_until", type=float, default=0.3,
                   help="the share of the run at the smaller size (the change blends over --stage_blend of it)")
    p.add_argument("--stage_blend", type=float, default=0.1, help="the share of the run the change blends over")
    p.add_argument("--caption_dropout", type=float, default=0.0,
                   help="the share of steps that train with no caption (the empty caption's encoding, made once)")
    p.add_argument("--masked_training", action="store_true",
                   help="weight each picture's loss by its mask (photo-masklabel.png beside photo.png): white counts "
                        "fully, grey partly, black at --mask_floor; pictures without a mask train as normal")
    p.add_argument("--mask_floor", type=float, default=0.1,
                   help="masked training: how much outside the mask counts (0 = nothing, 1 = as much as inside)")
    p.add_argument("--face_weight", type=float, default=1.0,
                   help="Boost the face (an experiment): each still's largest face counts this many times as much in "
                        "the loss (a soft oval from the face detector), on top of any mask; 1 = off, 0 = the face not at all")
    p.add_argument("--face_cycle", default="1:0",
                   help="--face_weight on N epochs then off M, repeating from epoch 1 (N:M; the off ones train as if "
                        "it were off): 1:1 = every 2nd epoch, 2:1 = two boosted then one normal, 1:0 = every epoch")
    p.add_argument("--face_until", default="0:0",
                   help="--face_weight ends after epoch E or step S, whichever comes first (E:S, 0 = no limit; it "
                        "can stop mid-epoch): 12:600 = the first 12 epochs or 600 steps")
    p.add_argument("--face_area", choices=("face", "head", "person", "no_clothes", "body_clothes", "body", "clothes",
                                           "not_faces", "background"), default="face",
                   help="--face_weight's area: the face, or the head (face and hair; a mask trims it to the person)")
    p.add_argument("--mask_prior", type=float, default=0.0,
                   help="masked training: outside the mask, keep the LoRA to the model's own prediction (LoRA at 0) "
                        "at this weight (OneTrainer's masked prior preservation; 0 = off; one extra forward a step)")
    return p


def main():
    if sys.platform != "win32" and os.environ.get("FIZGIG_NO_EXPANDABLE") != "1":
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        if os.environ.get("FIZGIG_GPU_BACKEND") == "rocm":    # ROCm reads its own name, not the CUDA one (#341)
            os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("KMP_BLOCKTIME", "0")
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    logging.basicConfig(level=logging.INFO)
    a = setup_parser().parse_args()
    prompts = None
    if a.sample_prompts and os.path.exists(a.sample_prompts):
        with open(a.sample_prompts, encoding="utf-8") as f:
            prompts = [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    if not prompts and a.sample_image and a.sample_prompts:
        prompts = [""]          # a reference alone: 'generate from this picture'
    train_family(
        a.family, a.dit, a.dataset_config, a.output_dir, a.output_name, precision=a.precision,
        blocks_to_swap=a.blocks_to_swap, speed_lora_strength=a.speed_lora_strength, network_type=a.network_type, lokr_factor=a.lokr_factor,
        log_per_image_loss=a.log_per_image_loss, per_image_lr=a.per_image_lr, auto_recaption=a.auto_recaption,
        validation_loss=a.validation_loss, validation_images=a.validation_images,
        validation_timesteps=a.validation_timesteps, validation_seed=a.validation_seed,
        validation_every_steps=a.validation_every_steps, validation_picked=a.validation_pick,
        validation_holdout=a.validation_holdout, validation_groups=a.validation_groups,
        int8_rotated_backward=a.int8_rotated_backward,
        validation_early_stop=a.validation_early_stop, validation_patience=a.validation_patience,
        validation_min_delta=a.validation_min_delta,
        best_checkpoint_mode=a.best_checkpoint_mode, best_checkpoint_window=a.best_checkpoint_window,
        best_checkpoint_cooldown=a.best_checkpoint_cooldown, best_checkpoint_min_delta=a.best_checkpoint_min_delta,
        auto_reclaim_vram=a.auto_reclaim_vram, reclaim_slowdown=a.reclaim_slowdown, send_only_swap=a.send_only_swap,
        background_loading=a.background_loading,
        send_only_force=a.send_only_force,
        reclaim_slow_steps=a.reclaim_slow_steps, reclaim_warmup_steps=a.reclaim_warmup_steps,
        reclaim_min_free_gb=a.reclaim_min_free_gb, reclaim_cooldown=a.reclaim_cooldown,
        reclaim_max_tries=a.reclaim_max_tries,
        training_maps=a.training_maps, training_maps_images=a.training_maps_images,
        warmup_look_outliers=a.warmup_look_outliers, trigger_word=a.trigger_word, trigger_position=a.trigger_position,
        recaption_triggers=a.recaption_triggers,
        recaption_instruction=a.recaption_instruction,
        recaption_instruction_detailed=a.recaption_instruction_detailed, captioner=a.captioner,
        recaption_with=a.recaption_with,
        recaption_task=a.recaption_task, recaption_task_detailed=a.recaption_task_detailed,
        network_dim=a.network_dim, network_alpha=a.network_alpha, learning_rate=a.learning_rate,
        max_train_epochs=a.max_train_epochs, save_every_n_epochs=a.save_every_n_epochs,
        save_until_epoch=a.save_until_epoch, save_every_n_epochs_after=a.save_every_n_epochs_after, save_state=a.save_state,
        save_state_on_train_end=a.save_state_on_train_end, keep_last_n_states=a.keep_last_n_states, seed=a.seed,
        training_adapter=a.training_adapter, training_adapter_strength=a.training_adapter_strength,
        context_lora_path=a.context_lora_path, context_lora_strength=a.context_lora_strength,
        min_timestep=a.min_timestep, max_timestep=a.max_timestep, speed_lora=a.speed_lora, preview_lora=a.preview_lora,
        preview_lora_strength=a.preview_lora_strength,
        vae_path=a.vae, te_path=a.text_encoder,
        sample_prompts=prompts, sample_every_n_epochs=a.sample_every_n_epochs,
        preview_small_card_cap=a.preview_small_card_cap,
        sample_until_epoch=a.sample_until_epoch, sample_every_n_epochs_after=a.sample_every_n_epochs_after,
        sample_width=a.sample_width,
        sample_height=a.sample_height, sample_steps=a.sample_steps, sample_cfg_scale=a.sample_cfg_scale,
        sample_negative=a.sample_negative, sample_at_first=a.sample_at_first, sample_seed=a.sample_seed,
        sample_strengths=tuple(float(x) for x in a.sample_strengths.split(",") if x.strip()),
        sample_reference=list(a.sample_reference) if a.sample_reference else None, sample_image=a.sample_image,
        slider_pairs=a.slider_pairs, slider_diff_weight=a.slider_diff_weight, slider_prompts=a.slider_prompts,
        slider_guidance=a.slider_guidance, slider_anchors=a.slider_anchors or (),
        slider_anchor_weight=a.slider_anchor_weight, slider_bank=a.slider_bank, slider_bank_res=a.slider_bank_res,
        train_blocks=[b.strip() for b in a.train_blocks.split(",") if b.strip()] or None,
        metadata_title=a.metadata_title, metadata_author=a.metadata_author,
        metadata_description=a.metadata_description, metadata_license=a.metadata_license,
        metadata_tags=a.metadata_tags, metadata_trigger_phrase=a.metadata_trigger_phrase or a.trigger_word,
        metadata_thumbnail=a.metadata_thumbnail, resume_state_dir=a.resume, adaptive_lr=a.adaptive_lr,
        adaptive_lr_on_val=not a.adaptive_lr_train_loss, adaptive_lr_min=a.adaptive_lr_min, adaptive_lr_max=a.adaptive_lr_max, max_grad_norm=a.max_grad_norm,
        ema_decay=a.ema_decay, optimizer_type=a.optimizer_type, optimizer_args=a.optimizer_args,
        lr_scheduler=a.lr_scheduler, lr_warmup_steps=a.lr_warmup_steps,
        lr_scheduler_num_cycles=a.lr_scheduler_num_cycles, lr_scheduler_power=a.lr_scheduler_power,
        gradient_accumulation_steps=a.gradient_accumulation_steps, compile_blocks=a.compile_blocks,
        gradient_checkpointing=True if a.gradient_checkpointing == "on" else "auto",
        batch_size_auto=a.batch_size_auto,
        finetune=a.finetune, ft_rotations=a.ft_rotations, ft_save_every_rotations=a.ft_save_every_rotations,
        ft_rotate_every=a.ft_rotate_every, ft_max_parts=a.ft_max_parts, ft_start_window=a.ft_start_window, ft_epochs_done=a.ft_epochs_done,
        ft_fused_backward=a.ft_fused_backward, ft_optimizer=a.ft_optimizer, vram_margin_gb=a.vram_margin_gb,
        reg_lr_multiplier=a.reg_lr_multiplier, reg_per_epoch=a.reg_per_epoch,
        preview_checkpoint=a.preview_checkpoint, preview_checkpoint_cache=a.preview_checkpoint_cache,
        preview_int8=a.preview_int8,
        family_options={**dict(o.split("=", 1) for o in a.family_option if "=" in o),
                        **({"timestep_spread": a.timestep_spread} if a.timestep_spread != "default" else {})},
        dop=a.dop, dop_trigger=a.dop_trigger, dop_class=a.dop_class, dop_weight=a.dop_weight, dop_every=a.dop_every,
        dop_ft_samples=a.dop_ft_samples,
        lr_boost=[(x.split("=", 1)[0], float(x.split("=", 1)[1])) for x in a.lr_boost if "=" in x] or None,
        share_worker=a.share_worker, masked_training=a.masked_training, mask_floor=a.mask_floor,
        mask_prior=a.mask_prior, face_weight=a.face_weight, face_area=a.face_area, face_cycle=a.face_cycle, face_until=a.face_until, caption_dropout=a.caption_dropout, stage_dataset_config=a.stage_dataset_config,
        stage_until=a.stage_until, stage_blend=a.stage_blend)


if __name__ == "__main__":
    main()
