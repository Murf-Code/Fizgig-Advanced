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
from fizgig.training.best_checkpoint import DEFAULT_WINDOW as BEST_CHECKPOINT_DEFAULT_WINDOW  # noqa: E402
from fizgig.training.resume_lr import resume_lr  # noqa: E402
from fizgig.families.sample_prompts import prompt_entries, round_seeds, seed_at  # noqa: E402
from fizgig.training.metadata import (build_metadata, training_metadata, bucket_resolutions, latest_sample_image, refresh_checkpoint_thumbnail,  # noqa: E402
                                      resolve_title, sample_for_epoch, thumbnail_data_uri)
from fizgig.training.numerical_safety import (NumericalError, checked_clip_grad_norm, require_finite,  # noqa: E402
    require_finite_tensors, require_finite_score, save_finite_safetensors, tensor_leaves)
from fizgig.training.train_utils import LossRecorder, prune_state_dirs, validate_output_name  # noqa: E402
from fizgig.training.step_log import StepLog, take_request  # noqa: E402
from fizgig.training import vram_reclaim  # noqa: E402
from fizgig.training.console_notes import say  # noqa: E402
from fizgig.training.progress import training_activity  # noqa: E402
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
    key = tuple(str(k) for k in keys) if keys else ("#", str(i))
    # Low and full-size copies can have identical image keys, but are not the same training input.
    if isinstance(batch, dict) and batch.get("_resolution_crop_keys"):
        return ("#batched-crop", *batch["_resolution_crop_keys"], "#sources", *key)
    if isinstance(batch, dict) and batch.get("_resolution_crop_key"):
        return ("#rare-crop", batch["_resolution_crop_key"], *key)
    return ("#low-resolution", *key) if isinstance(batch, dict) and batch.get("_fizgig_resume_stage") == "low" else key


@training_activity(logger, "restore-save")
def _save_state(output_dir, output_name, net, optimizer, *, epoch, global_step, arch_id, extra=None, ema=None,
                folder_epoch=None, calibration_path=None, training_generator=None, vesper_payload=None, early_best_path=None):
    """folder_epoch: the number in the folder's name when it isn't `epoch` - a Save & stop restore point mid-epoch is
    named after the epoch in progress (so it is the newest), while its training_state.json says the epochs done."""
    state_dir = os.path.join(output_dir, f"{output_name}-{epoch if folder_epoch is None else folder_epoch:06d}-state")
    # Validate before touching an existing restore point or its completion marker.
    from fizgig.training.eval_weights import schedule_free, ScheduleFreeWeights
    if schedule_free(optimizer):
        ScheduleFreeWeights(optimizer).assert_raw()
    if isinstance(net, FamilyLoRA):
        net.require_training_health("resume adapter")
    else:
        require_finite_tensors(enumerate(net.parameters()), "resume adapter")
    opt_state = optimizer.state_dict()
    require_finite_tensors(tensor_leaves(opt_state), "resume optimizer")
    ema_state = ema.state_dict() if ema is not None else None
    require_finite_tensors(tensor_leaves(ema_state), "resume EMA")
    from fizgig.training.state_safety import staged_state, parameter_identity, capture_global_rng
    identity = parameter_identity(net, optimizer)
    extra = dict(extra or {})
    selective = extra.get("selective_global_replay")
    anchors = None
    if isinstance(selective, dict) and selective.get("version") == 2:
        selective = dict(selective)
        anchors = selective.pop("anchors")
        require_finite_tensors(tensor_leaves(anchors), "resume Selective anchors")
        extra["selective_global_replay"] = selective
    with staged_state(state_dir) as stage:
        if isinstance(net, FamilyLoRA):
            net.save_training_state(os.path.join(stage, "lora.safetensors"))
            if getattr(net, "stage_frozen_state", None) is not None:
                from fizgig.krea2.stage_runtime import FROZEN_PAYLOAD
                from fizgig.training.numerical_safety import save_finite_safetensors
                save_finite_safetensors(net.stage_frozen_state, os.path.join(stage, FROZEN_PAYLOAD))
                extra["stage_frozen_active"] = True
        else:
            net.save(os.path.join(stage, "lora.safetensors"), dtype=torch.float32)
        if calibration_path:
            if not os.path.isfile(calibration_path):
                raise RuntimeError(f"[calibration] accepted calibration missing at state save: {calibration_path}")
            shutil.copyfile(calibration_path, os.path.join(stage, "calibration.safetensors"))
        if early_best_path is not None:
            from fizgig.training.early_stop import EMBEDDED_BEST
            shutil.copyfile(early_best_path, os.path.join(stage, EMBEDDED_BEST))
            extra["early_stop_embedded"] = True
        torch.save(opt_state, os.path.join(stage, "optimizer.pt"))
        if ema is not None:
            torch.save(ema_state, os.path.join(stage, "ema.pt"))
        rng = capture_global_rng()
        if training_generator is not None:
            rng["training_generator"] = training_generator.get_state()
        if anchors is not None:
            rng["selective_anchors"] = anchors
        torch.save(rng, os.path.join(stage, "rng.pt"))
        if vesper_payload is not None:
            torch.save(vesper_payload, os.path.join(stage, "vesper-wip.pt"))
        with open(os.path.join(stage, "training_state.json"), "w", encoding="utf-8") as f:
            json.dump({"epoch": epoch, "global_step": global_step, "architecture": arch_id,
                       "optimizer": optimizer.__class__.__name__,
                       **(extra or {}), "calibration_active": bool(calibration_path),
                       "ema_active": ema is not None, "integrity_version": 1,
                       "adapter_format": "native-split-v1" if isinstance(net, FamilyLoRA) else "native",
                       "parameter_identity": identity,
                       **({"bounded_me_recipe": optimizer._fizgig_me_recipe}
                          if getattr(optimizer, "_fizgig_me_recipe", None) is not None else {}),
                       **({"vesper_wip": True} if vesper_payload is not None else {})}, f)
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


@training_activity(logger, "restore-load")
def _load_state(state_dir, net, optimizer, device, arch, untagged_own=False, driver=None, *,
                already_resolved=False, stage_rank_transition=False, stage_optimizer_transition=False,
                stage_promote_ema=False):
    """(epoch, global step, training_state.json) of a saved state, its LoRA weights and RNG restored. The optimizer
    (and, by the caller, the EMA) is restored only from a state this family wrote: another trainer's (the original
    Krea 2's) orders its parameters differently, so its moments would land on the wrong tensors - that state goes on
    from its weights with a fresh optimizer.
    A pause saved by an accelerate trainer (the old Klein trainer: model.safetensors holding the LoRA, the epoch in the
    folder name, adaptive_lr_state.json beside it) goes on the same way; its global step is None (the caller counts
    it from the epoch)."""
    from fizgig.training.state_safety import (parameter_identity, validate_optimizer_scalars,
                                              validate_optimizer_layout, restore_global_rng, resolve_state)
    resolved = state_dir if already_resolved else resolve_state(state_dir)
    if resolved is None:
        raise RuntimeError(f"[resume] checkpoint integrity or required files invalid: {state_dir}")
    state_dir = resolved
    vesper_candidate = type(optimizer).__module__ == "fizgig.training.lora_tsd_r13_compact"
    legacy = os.path.join(state_dir, "model.safetensors")
    if not os.path.isfile(os.path.join(state_dir, "training_state.json")) and os.path.isfile(legacy):
        if vesper_candidate or getattr(optimizer, "_fizgig_me_recipe", None) is not None:
            raise RuntimeError("ME optimizer requires its own identified checkpoint")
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
    meta["own_state"] = meta.get("architecture") == arch or (untagged_own and "architecture" not in meta)
    if stage_rank_transition:
        # Prior raw factors have already been installed as the immutable
        # prefix. The new zero-B residual and optimizer are intentionally fresh.
        if (not meta["own_state"] or meta.get("mid_epoch") or not meta.get("resolution_recipe")
                or meta.get("vesper_wip") or vesper_candidate or not isinstance(net, FamilyLoRA)
                or net.stage_frozen_state is None):
            raise RuntimeError("Rank transition requires a sealed ordinary staged epoch-boundary checkpoint.")
        rng = torch.load(os.path.join(state_dir, "rng.pt"), map_location="cpu")
        if "training_generator" in rng:
            meta["_training_generator_state"] = rng["training_generator"]
        restore_global_rng(rng)
        meta["_global_rng_state"] = rng
        meta["fresh_optimizer"] = True
        require_finite_tensors(enumerate(net.parameters()), "fresh stage residual")
        return int(meta["epoch"]), int(meta["global_step"]), meta
    current_me = getattr(optimizer, "_fizgig_me_recipe", None)
    if stage_optimizer_transition:
        if (not meta["own_state"] or meta.get("mid_epoch") or not meta.get("resolution_recipe")
                or meta.get("integrity_version") != 1):
            raise RuntimeError("Optimizer changes require a sealed staged epoch-boundary checkpoint.")
        meta["fresh_optimizer"] = True
        logger.info("[resolution] optimizer recipe changed: restore raw LoRA and RNG, initialize fresh optimizer and LR state")
    if not stage_optimizer_transition and meta.get("bounded_me_recipe") != current_me:
        raise RuntimeError("Bounded ME checkpoint implementation differs; use exported LoRA weights to start fresh")
    if current_me is not None and (not meta["own_state"] or not meta.get("parameter_identity")):
        raise RuntimeError("Bounded ME requires its own identified checkpoint")
    if not stage_optimizer_transition and (meta.get("vesper_checkpoint") or bool(meta.get("vesper_wip")) != vesper_candidate):
        raise RuntimeError("Vesper checkpoint implementation differs; use exported LoRA weights to start fresh")
    if vesper_candidate and not stage_optimizer_transition:
        if not meta["own_state"] or meta.get("mid_epoch"):
            raise RuntimeError("Vesper requires its own sealed epoch-boundary checkpoint")
        meta["_vesper_wip"] = torch.load(os.path.join(state_dir, "vesper-wip.pt"), map_location="cpu", weights_only=True)
        if (meta["_vesper_wip"].get("version") != 1
                or meta["_vesper_wip"].get("step") != meta.get("global_step")):
            raise RuntimeError("Invalid Vesper WIP continuation metadata")
    saved_identity = meta.get("parameter_identity")
    current_identity = parameter_identity(net, optimizer) if optimizer is not None else None
    if saved_identity is not None and current_identity is not None and meta["own_state"]:
        if saved_identity["adapter"] != current_identity["adapter"]:
            raise RuntimeError("[resume] adapter parameter layout differs; start a new run from LoRA weights instead")
    elif meta["own_state"]:
        logger.warning("[resume] legacy state lacks ordered parameter identity; exact compatibility cannot be verified")
    if (meta["own_state"] and isinstance(net, FamilyLoRA) and net.desc.lora.save_fused
            and meta.get("adapter_format") != "native-split-v1"):
        raise RuntimeError("[resume] historical fused Fibo 2 factors cannot safely reuse optimizer moments; "
                           "start a new run from the exported LoRA weights instead")
    restore_optimizer = False
    if meta["own_state"] and not stage_optimizer_transition:
        sd = torch.load(os.path.join(state_dir, "optimizer.pt"), map_location="cpu")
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
        if was and was != now:
            why = f"it trained with {was}, and this resume uses {now}"
        elif saved_identity is not None and current_identity is not None and saved_identity["groups"] != current_identity["groups"]:
            why = "saved optimizer parameter order differs"
        elif len(sd.get("param_groups") or []) != len(optimizer.param_groups):
            why = "it trained with another Optimizer Type than this resume uses"
        else:
            why = ""
        if why:
            if vesper_candidate or current_me is not None:
                raise RuntimeError("ME optimizer cannot resume with a fresh optimizer: " + why)
            meta["fresh_optimizer"] = True
            logger.info(f"[resume] {why}: continuing from the state's LoRA weights and epoch, with a fresh "
                        f"optimizer (it settles within a few steps). To carry the optimizer on too, resume with "
                        f"{was or 'the run' + chr(39) + 's own'} Optimizer Type.")
        else:
            if saved_identity is not None or perm is not None:
                validate_optimizer_layout(optimizer, sd)
            restore_optimizer = True
    elif not stage_optimizer_transition:
        logger.info("[resume] this state was saved by another trainer: continuing from its LoRA weights, with a "
                    "fresh optimizer and weight average (they settle within a few steps)")
    if saved_identity is not None and meta["own_state"] and isinstance(net, FamilyLoRA):
        loaded = net.load_trainable(os.path.join(state_dir, "lora.safetensors"), strict=True, native_split=meta.get("adapter_format") == "native-split-v1")
    else:
        loaded = net.load_trainable(os.path.join(state_dir, "lora.safetensors"))
    if loaded == 0:
        raise RuntimeError(f"[resume] {state_dir} matched none of this LoRA's modules - different rank or "
                           f"target modules?")
    if stage_promote_ema:
        if not stage_optimizer_transition or not meta.get("ema_active"):
            raise RuntimeError("EMA promotion requires a fresh stage optimizer and saved EMA")
        from fizgig.krea2.stage_runtime import ema_eval_parameters
        previous_ema = torch.load(os.path.join(state_dir, "ema.pt"), map_location="cpu", weights_only=True)
        parameters = dict(net.named_parameters())
        averaged = ema_eval_parameters({name: p.detach() for name, p in parameters.items()},
                                       previous_ema, saved_identity)
        with torch.no_grad():
            for name, p in parameters.items():
                p.copy_(averaged[name])
        del previous_ema, averaged
        logger.info("[resolution] Promoted sampled EMA to raw weights for the EMA-off stage")
    elif stage_optimizer_transition and meta.get("optimizer") == "ProdigyPlusScheduleFree":
        # A fresh optimizer cannot continue the former schedule-free y/z
        # trajectory. Start it from the previous inference coordinates.
        from fizgig.krea2.stage_runtime import schedule_free_eval_parameters
        previous_optimizer = torch.load(os.path.join(state_dir, "optimizer.pt"), map_location="cpu", weights_only=True)
        parameters = dict(net.named_parameters())
        averaged = schedule_free_eval_parameters(
            {name: p.detach().cpu() for name, p in parameters.items()}, previous_optimizer, saved_identity)
        with torch.no_grad():
            for name, p in parameters.items():
                p.copy_(averaged[name])
        del previous_optimizer, averaged
        logger.info("[resolution] Restored preceding schedule-free inference factors for the fresh optimizer")
    if isinstance(net, FamilyLoRA):
        net.require_training_health("loaded resume adapter")
    else:
        require_finite_tensors(enumerate(net.parameters()), "loaded resume adapter")
    if restore_optimizer:
        optimizer.load_state_dict(sd)
    rng_path = os.path.join(state_dir, "rng.pt")
    if os.path.exists(rng_path):
        rng = torch.load(rng_path, map_location="cpu")
        if meta["own_state"] and "training_generator" in rng:
            meta["_training_generator_state"] = rng["training_generator"]
        restore_global_rng(rng)
        if meta["own_state"]:
            meta["_global_rng_state"] = rng
    selective = meta.get("selective_global_replay")
    if meta["own_state"] and isinstance(selective, dict) and selective.get("version") == 2:
        payload = meta.get("_global_rng_state", {}).get("selective_anchors")
        if not isinstance(payload, dict):
            raise RuntimeError("[resume] Selective anchor payload missing")
        selective["anchors"] = payload
    saved_step = meta.get("global_step")
    return int(meta.get("epoch", 0)), int(saved_step) if saved_step is not None else None, meta


PREVIEW_PEAK_GB = [0.0]     # the largest reserved peak a preview reached this run (the Auto plan learns from it)


def _preview_vram(tag, reset_peak=False):
    """One line of VRAM state at a preview waypoint (the same lines Krea 2 logs, #123); keeps PREVIEW_PEAK_GB."""
    try:
        if not torch.cuda.is_available():
            return
        if reset_peak:
            torch.cuda.reset_peak_memory_stats()
        a = torch.cuda.memory_allocated() / 1024 ** 3
        r = torch.cuda.memory_reserved() / 1024 ** 3
        pk = torch.cuda.max_memory_reserved() / 1024 ** 3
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
        entries = prompt_entries([p for p in prompts if p])
        prompts = [text for text, _ in entries]
        seeds = [seed for _, seed in entries]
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
                    "prompt_seeds": seeds if any(seed is not None for seed in seeds) else None,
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
    from fizgig.training.epoch_safety import StateRestorationError, restore_all
    try:
        tok = driver.park_for(dit, device, te_gb + 2.0, "the override prompt's text encoder")
        park = tok is None and parkable and quant.free_vram_gb() < te_gb + 2.0
        if park:
            quant.move(dit, "cpu")
    except Exception as exc:
        raise StateRestorationError("Override prompt parking failed; training placement uncertain") from exc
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
            actions.append(("override model placement", lambda: driver.unpark(dit, device, tok)))
        if park:
            actions.append(("override model device", lambda: quant.move(dit, device)))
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
            require_finite(loss, "prompt slider loss")
            (0.5 * loss).backward()
            total += 0.5 * loss.item()
            if v_a is not None:          # its own forward and backward, so the peak is one prediction's, as before
                a_loss = F.mse_loss(driver.predict(dit, state, anchor).float(), v_a)
                require_finite(a_loss, "prompt slider anchor loss")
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
                                 dit_path=run.get("dit"), retire_krea_nf4=bool(run.get("retire_krea_nf4")))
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


def _load_dop_cond(path, *, expected=None):
    """A DOP text encoding from its file, batched as the loader batches the cache."""
    from fizgig.dataset import compact_text
    from fizgig.dataset import cache_validation
    from safetensors import safe_open
    with safe_open(path, framework="pt", device="cpu") as f:
        strict = (f.metadata() or {}).get("architecture") == "krea2drv"
    sd = cache_validation.read(path, strict=True, expected=expected) if strict or expected is not None else compact_text.load(path)
    require_finite_tensors(sd.items(), f"auxiliary conditioning {path}")
    return {k[len("cond__"):]: v[None] for k, v in sd.items() if k.startswith("cond__")}


POLORA_FACTOR_EVERY = 25           # PoLoRA: its factor sizes go to the graph and the log every this many steps

# Faster block swap (send-only) switches itself off for a run where it won't help - easy to tune here:
SEND_ONLY_LOW_RAM_GB = 33.0   # system RAM at or under this (a "32 GB" PC reports about 31.8): too little room to spare
SEND_ONLY_MIN_BLOCKS = 6      # fewer blocks swapped than this: little copying to save
SEND_ONLY_MAX_MP = 1.0        # pictures bigger than this (megapixels): each step's work hides the copying anyway
SEND_ONLY_FORCE_TIP = ("To use it anyway, tick \"Override automatic eligibility checks\" under Preferences > Training memory.")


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
    if wont_help:                     # send_only_wont_help's reason (Preferences' "Override automatic eligibility checks": none)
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
    scaled = loss * weight / accum
    require_finite(scaled, "DOP loss")
    scaled.backward()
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
                     strengths=(), look=False):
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
    # Resolve the multiplier only for previews that actually change it.
    # A dedicated preview setter must not eagerly evaluate the fallback.
    if slider or strengths:
        preview_multiplier = getattr(net, "set_preview_multiplier", None) or net.set_trainable_multiplier
    was_training = dit.training
    done = set()           # what this preview has changed, so the finally undoes exactly that, wherever it failed
    try:
        net.set_enabled(ADAPTER, False)
        done.add("adapter")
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
                    preview_multiplier(1.0 if m is None else m)
                if speed is not None:
                    # the speed LoRA's own CFG, unless the Samples tab asks for more (then the negative applies too)
                    _cfg = cfg if cfg and cfg > 1.0 else speed.cfg
                    lats.append(driver.generate(dit, cond, width, height, steps=steps, seed=seed_at(seed, i), cfg=_cfg,
                                                neg_cond=neg if _cfg > 1.0 else None,
                                                sigmas=speed.sigmas, options=speed.options, **ref_kw))
                else:
                    lats.append(driver.generate(dit, cond, width, height, steps=steps, seed=seed_at(seed, i), cfg=cfg,
                                                neg_cond=neg, **ref_kw))
        from fizgig.training.epoch_safety import StateRestorationError
        try:
            tok = driver.park_for(dit, device, None, "decode")   # None = the shared rule below
        except Exception as exc:
            raise StateRestorationError("Preview decode parking failed; training placement uncertain") from exc
        if tok is not None:
            done.add("decode_park")
        park = lowmem and not swapped and tok is None   # a swapped DiT is already mostly on CPU
        if park:                            # #123: never hold the training DiT and the VAE decode together
            done.add("lowmem_park")
            _preview_vram("before decode")
            quant.move(dit, "cpu")
            torch.cuda.empty_cache()
            _preview_vram("DiT parked for the decode")
        per = len(mults)
        for i in range(len(lats) // per):
            p = os.path.join(out_dir, f"{output_name}_e{epoch:06d}_{i:02d}_{ts}_{seed_at(seed, i)}.png")
            if slider:
                frames = [driver.decode(vae, lat, width, height) for lat in lats[i * per:(i + 1) * per]]
                strip = driver.slider_preview(frames, SLIDER_PREVIEW_MULTIPLIERS)
                paths += driver.save_preview(_slider_strip(frames, SLIDER_PREVIEW_MULTIPLIERS) if strip is None
                                             else strip, p)
                continue
            for m, lat in zip(mults, lats[i * per:(i + 1) * per]):      # decoded one at a time: a song is big
                q = p if m is None else f"{p[:-4]}_s{int(round(m * 100)):03d}.png"
                paths += driver.save_preview(driver.decode(vae, lat, width, height), q)
    finally:
        from fizgig.training.epoch_safety import restore_all
        actions = []
        if "eager" in done:
            actions.append(("eager", lambda: _eager.__exit__(None, None, None)))
        if "i8a" in done:
            actions.append(("attention", lambda: _i8.__exit__(None, None, None)))
        if slider or strengths:
            actions.append(("multiplier", lambda: preview_multiplier(1.0)))
        if "decode_park" in done:
            actions.append(("decode park", lambda: driver.unpark(dit, device, tok)))
        if "lowmem_park" in done:
            actions.append(("DiT device", lambda: quant.move(dit, device)))
        if "swap" in done:
            actions.append(("training block swap mode", lambda: driver.block_swap_mode(dit, inference=False)))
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
        from fizgig.training.epoch_safety import StateRestorationError
        try:
            token = self.driver.park_for_preview(dit, self.device)
        except Exception as exc:
            # No token means we cannot safely infer how much placement changed.
            raise StateRestorationError("Preview model parking failed; training placement uncertain") from exc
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
            gc.collect()
            gc.collect()
            from fizgig.training.epoch_safety import restore_all
            actions = [("preview allocator cache", torch.cuda.empty_cache),
                       ("preview model placement", lambda: self.driver.unpark_after_preview(dit, self.device, token)),
                       ("preview CPU RNG", lambda: torch.set_rng_state(rng))]
            if cuda_rng is not None:
                actions.append(("preview CUDA RNG", lambda: torch.cuda.set_rng_state_all(cuda_rng)))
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
        # Validate the requested implementation before sizing the window.
        # An optimizer substitution changes both the training and its memory.
        import inspect
        from fizgig.training.optimizer_metadata import ft_optimizer
        opt = ft_optimizer(optimizer_type)
        can_plan = getattr(self.be, "plans_optimizer_state", False)
        if not can_plan:
            params = inspect.signature(self.be.plan).parameters
            can_plan = "state_factor" in params or "opt_state" in params
        if opt != "adafactor" and not can_plan:
            raise ValueError(f"{desc.display_name}'s fine-tune cannot plan memory for {opt}; "
                             "select Adafactor explicitly or update the backend's optimizer memory model")
        probe, resolved = ft.make_optimizer([torch.zeros(8, device=device, requires_grad=True)], lr, opt)
        del probe
        if resolved != opt:
            raise RuntimeError(f"[finetune] requested {opt}; optimizer construction returned {resolved}")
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
        self.memory_reference_gib = getattr(self.be, "memory_reference_gib", None)
        if self.memory_reference_gib is not None:
            self.memory_reference_gib += batch_gb*1e9/2**30
        self.sched = ft.schedule(windows, n_blocks, rotate_every=max(1, int(rotate_every)),
                                 start_window=int(start_window))
        self.cycle = self.sched.cycle_epochs
        self.epochs = max(1, int(rotations)) * self.cycle
        self.save_every = max(1, int(save_every_rotations)) * self.cycle
        self.epochs_done = int(epochs_done)
        self.streamer = getattr(self.be, "streamer", None) or (True if stream else None)
        driver.ft_cycle(self.cycle, self.epochs_done, self.epochs)
        self.fused = ft.FusedSteps(lr, opt) if fused else None
        self.opt_label = ("per-parameter " if fused else "") + opt + " (fine-tune)"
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
        torch.cuda.reset_peak_memory_stats()
        n = self.be.rotate(want)
        self.rotation_peak_gib = torch.cuda.max_memory_reserved() / 2**30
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


def _baseline(validator, adaptive, datasets, steplog, step, epoch, run, *, stage_baseline=False, report=None):
    """The step-0 validation baseline (see train_family): -> True when it ran. run() -> (result, failed) as
    val_loss.run_or_skip. A failed check is never fatal: the run goes on, the per-epoch checks as before."""
    if not validator.prefill(datasets):
        logger.info("[validation] baseline skipped: not every validation image could be read from the cache yet")
        return False
    r, failed = run()
    if failed or r is None:
        return False
    v, per_t, sec = r
    require_finite_score(v, "baseline validation loss")
    groups = getattr(validator, "last_groups", None)
    if stage_baseline:
        steplog.add_validation(step, epoch, v, per_t, sec, seg=validator.seg, groups=groups, phase="stage_baseline")
    else:
        steplog.add_validation(step, epoch, v, per_t, sec, seg=validator.seg, groups=groups)
    if report is not None:
        report(r, groups)
    logger.info(f"[validation] step {step} ({'stage baseline' if stage_baseline else 'baseline'}): loss {v:.5f}  "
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
        from fizgig.training import phase_timing
        phase_timing.clear()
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


def _reg_limit(group, per_epoch, say=False, quota_mode="fractional-v4"):
    """A LoRA's regularisation set (dataset blocks marked is_reg): at most per_epoch of its pictures an epoch, a
    different handful each epoch (BucketBatchManager.limit). 0 = every one, as a fine-tune's set trains. The group's
    length follows, so the steps an epoch (and the run card's totals) count only what trains."""
    if not per_epoch:
        return
    for ds in getattr(group, "datasets", None) or []:
        if getattr(ds, "is_reg", False) and getattr(ds, "batch_manager", None) is not None:
            have = ds.batch_manager.limit(int(per_epoch), quota_mode=quota_mode)
            if say:
                logger.info(f"[reg] {have} regularisation picture(s); each epoch uses "
                            f"{min(int(per_epoch), have)} of them, a different handful each epoch")
    group.cumulative_sizes = group.cumsum(group.datasets)


def _train_family(family, dit_path, dataset_config, output_dir, output_name, *, network_dim=32, network_alpha=32,
                 preview_small_card_cap=0,
                 learning_rate=1e-4, max_train_epochs=16, save_every_n_epochs=1, save_until_epoch=0,
                 save_every_n_epochs_after=0, save_state=False,
                 save_state_on_train_end=False, keep_last_n_states=2, seed=42, precision="bf16",
                 refined_int4_archive=None, refined_int4_on_demand=False, legacy_krea2_auto_nf4=False,
                 training_adapter=None, training_adapter_strength=1.0,
                 context_lora_path=None, context_lora_strength=1.0, min_timestep=0.0, max_timestep=1.0,
                 speed_lora=None, speed_lora_strength=None, preview_lora=None, preview_lora_strength=1.0,
                 vae_path=None, te_path=None, sample_prompts=None, sample_every_n_epochs=0, sample_until_epoch=0,
                 sample_every_n_epochs_after=0, sample_width=None,
                 sample_height=None, sample_steps=None, sample_cfg_scale=None, sample_negative=None,
                 sample_at_first=False, sample_seed=42, sample_prompt_seeds=None, sample_reference=None, sample_image=None,
                 sample_strengths=(), slider_pairs=False, slider_diff_weight=1.0, slider_prompts=None, slider_guidance=3.0,
                 slider_anchors=(), slider_anchor_weight=1.0,
                 train_blocks=None,
                 slider_bank=16, slider_bank_res=768,
                 metadata_title=None, metadata_author=None, metadata_description=None, metadata_license=None,
                 metadata_tags=None, metadata_trigger_phrase=None, metadata_thumbnail=None,
                 resume_state_dir=None, adaptive_lr=False, adaptive_lr_min=1e-4, adaptive_lr_max=2e-4,
                 adaptive_lr_on_val=True,
                 max_grad_norm=1.0, ema_decay=0.0, ema_device=None, optimizer_type=None, optimizer_args="",
                 lr_scheduler="constant", lr_warmup_steps=0, lr_scheduler_num_cycles=1, lr_scheduler_power=1.0,
                 gradient_accumulation_steps=1, compile_blocks="auto", gradient_checkpointing="auto", blocks_to_swap=0, adaptive_swap=False, network_type="lora", lokr_factor=8,
                 log_per_image_loss=False, per_image_lr=False, auto_recaption=False, warmup_look_outliers=False,
                 validation_loss=False, validation_images=4, validation_timesteps=4, validation_seed=42,
                 validation_every_steps=0, validation_picked=None, validation_holdout=False, validation_groups=1,
                 int8_rotated_backward=False,
                 validation_early_stop=False, validation_patience=3, validation_min_delta=0.001,
                 best_checkpoint_mode="off", best_checkpoint_window=BEST_CHECKPOINT_DEFAULT_WINDOW, best_checkpoint_cooldown=100,
                 best_checkpoint_min_delta=0.005,
                 auto_reclaim_vram=True, reclaim_slowdown=1.5, reclaim_slow_steps=20, reclaim_warmup_steps=50,
                 reclaim_min_free_gb=vram_reclaim.RECLAIM_FREE_GB, reclaim_cooldown=200, reclaim_max_tries=3,
                 send_only_swap=True, send_only_force=False, background_loading=True,
                 training_maps=False, training_maps_images=3,
                 trigger_word=None, trigger_position="start", recaption_triggers=None, recaption_instruction=None,
                 recaption_instruction_detailed=None, recaption_task=None, recaption_task_detailed=None,
                 captioner=None, recaption_with=None, finetune=False, ft_rotations=10, ft_save_every_rotations=1, ft_rotate_every=1, ft_max_parts=0,
                 ft_start_window=0,
                 ft_epochs_done=0, ft_fused_backward=False, ft_optimizer=None, reg_lr_multiplier=0.2, reg_per_epoch=0,
                 preview_checkpoint=None,
                 preview_checkpoint_cache="auto", preview_int8=False, family_options=None,
                 dop=False, dop_trigger=None, dop_class="", dop_weight=1.0, dop_every=1, dop_ft_samples=8,
                 lr_boost=None, vram_margin_gb=0.3, share_worker=None, masked_training=False, mask_floor=0.1, mask_prior=0.0, face_weight=1.0, face_area="face", face_cycle="1:0", face_until="0:0",
                 caption_dropout=0.0, resolution_plan=None, stage_dataset_config=None, stage_until=0.3, stage_blend=0.1,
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
    _meta_t0 = time.time()                     # the saved LoRA's training time (training_metadata)
    _meta_best = [None, None]                  # best validation loss and its epoch, with or without early stop
    _meta_best_seg = None
    validate_output_name(output_name)          # before any model loads, not at the first save an epoch in (#70)
    # Only a headless command that omitted the dedicated fine-tune choice
    # can use the old --optimizer_type spelling for a fine-tune optimizer.
    if finetune:
        from fizgig.training.optimizer_metadata import ft_optimizer as _ft_name
        ft_optimizer_type = _ft_name(ft_optimizer if ft_optimizer is not None else optimizer_type)
        optimizer_type = optimizer_type or "adamw"
    else:
        ft_optimizer_type, optimizer_type = "adafactor", optimizer_type or "adamw"
    if resume_state_dir and not finetune:
        from fizgig.training.state_safety import resolve_state
        resolved = resolve_state(resume_state_dir)
        if resolved is None:
            raise RuntimeError(f"[resume] checkpoint integrity or required files invalid: {resume_state_dir}")
        resume_state_dir = resolved
    stage_active_optimizer = None
    stage_initial_optimizer = None
    stage_optimizer_transition = False
    if resolution_plan and not finetune:
        from fizgig.krea2 import resolution_staging as _stage_plan
        with open(resolution_plan, encoding="utf-8-sig") as handle:
            _early_resolution = json.load(handle)
        stage_initial_optimizer = _early_resolution.get("initial_optimizer")
        if stage_initial_optimizer is not None:
            _early_header = {}
            if resume_state_dir:
                _header_path = os.path.join(resume_state_dir, "training_state.json")
                if os.path.isfile(_header_path):
                    with open(_header_path, encoding="utf-8") as handle:
                        _early_header = json.load(handle)
            _epoch = int(_early_header.get("epoch", 0))
            _stages = _early_resolution["stages"]
            _index = _stage_plan.at_epoch(_stages, min(_epoch, sum(s["epochs"] for s in _stages)-1))[0]
            stage_active_optimizer = _stage_plan.optimizer_at(_stages, _index, stage_initial_optimizer)
            if _early_header.get("resolution_recipe"):
                _old_initial = _early_header.get("stage_initial_optimizer", stage_initial_optimizer)
                if _old_initial != stage_initial_optimizer:
                    raise ValueError("Restore the initial stage optimizer recipe before resuming.")
                _old_stages = _early_header["resolution_recipe"]["stages"]
                _old_index = _stage_plan.at_epoch(_old_stages, min(max(0, _epoch - (not _early_header.get("mid_epoch"))),
                    sum(s["epochs"] for s in _old_stages)-1))[0]
                _saved = _early_header.get("stage_active_optimizer") or _stage_plan.optimizer_at(_old_stages, _old_index, _old_initial)
                stage_optimizer_transition = _saved != stage_active_optimizer
                if stage_optimizer_transition and _early_header.get("mid_epoch"):
                    raise ValueError("An optimizer recipe cannot change inside an in-progress epoch.")
            optimizer_type, learning_rate, optimizer_args, adaptive_lr, max_grad_norm = stage_active_optimizer
    _prodigyplus = not finetune and str(optimizer_type).strip().lower() == "prodigyplus"
    if _prodigyplus:
        if share_worker is not None:
            raise ValueError("Prodigy + Schedule-Free cannot merge independent helper optimizer trajectories.")
        learning_rate, ema_decay, adaptive_lr, max_grad_norm = 1.0, 0.0, False, 0.0
        logger.info("[optimizer] Schedule-Free averaging: EMA, adaptive LR and gradient clipping off")
    if context_lora_path and finetune:
        raise RuntimeError("A Context LoRA trains a LoRA on top of another one; a fine-tune trains the base model "
                           "itself, so the two don't combine. Drop --context_lora_path.")
    from fizgig.training.optimizer_me import BOUNDED_ME, can_park_optimizer_state
    bounded_me = str(optimizer_type or "").strip().lower() in BOUNDED_ME
    if bounded_me:
        if stage_active_optimizer is not None:
            # Same native bounded-optimizer policy as the ordinary launch command.
            auto_reclaim_vram = False
        # Preserve the initial Matrix scope. Slab-backed factors cannot be relocated/rebound.
        if (desc.key != "krea2" or finetune or str(network_type or "lora").lower() != "lora"
                or getattr(desc, "trainable_dtype", "fp32") != "fp32"
                or train_blocks or slider_pairs or slider_prompts or dop or share_worker is not None
                or batch_size_auto or precision not in ("bf16", "int8")
                or not 0 <= int(blocks_to_swap) <= 26 or compile_blocks != "off" or auto_reclaim_vram
                or int8_rotated_backward or stage_dataset_config or auto_recaption
                or str((family_options or {}).get("training_method") or "").strip().lower() not in ("", "standard")):
            raise ValueError("Bounded ME candidate requires standard Krea 2 FP32 LoRA, explicit BF16/INT8, "
                             "fixed swap 0–26, compile and auto reclaim off, no staged training or auto batch.")
    if not finetune and str(optimizer_type).strip().lower() == "puresoap":
        if getattr(desc, "trainable_dtype", "fp32") not in ("fp32", "bf16") or str(network_type or "lora").lower() != "lora":
            raise ValueError("PureSOAP requires standard FP32 or BF16 LoRA matrix factors (not LoKR).")
    from fizgig.families.thinning import parse_background_kept
    background_kept = parse_background_kept((family_options or {}).get("background_kept"))
    native_gqa = str((family_options or {}).get("krea2_native_gqa", "")).lower() in ("1", "true", "on", "yes")
    if native_gqa and (desc.key != "krea2" or finetune or slider_pairs or slider_prompts):
        raise RuntimeError("Attention without padding is currently supported on Krea 2 LoRA training runs.")
    if background_kept < 1 and (desc.key not in ("krea2", "moss_image", "anima", "anima_29b", "zimage", "zimage_base", "qwen_image21", "klein", "flux3", "fibo2", "minimax_image") or not masked_training or batch_size_auto or finetune
            or slider_pairs or slider_prompts or dop or share_worker is not None or (face_weight is not None and float(face_weight) != 1)
            or str(network_type or "lora").lower() != "lora"
            or str((family_options or {}).get("training_method", "") or "").lower() not in
                (("", "standard", "global_replay", "selective_global_replay", "selective_global_replay_h2d")
                 if desc.key == "krea2" else ("", "standard"))):
        mode = "LoRA" if desc.key == "krea2" else "Standard LoRA"
        batch_label = "fixed batch size"
        raise RuntimeError(f"Background thinning needs masked {desc.display_name} {mode}, {batch_label}, "
                           "without Face Boost, DOP, shared training or slider data. Choose All to use these settings.")
    driver = desc.load_driver()
    driver.set_options(dict(family_options or {}))      # before the data: an option may shape the dataset
    _method = str((family_options or {}).get("training_method", "") or "").strip()
    if desc.key == "krea2" and _method and not getattr(driver, "global_replay", False):
        # a method from the test build that was not kept (Blockwise flow, Residual-path hybrid): train Standard
        logger.warning(f"[selective-replay] training method {_method!r} is no longer offered; training with "
                       "Standard instead.")
        driver.options.pop("training_method", None)
    global_replay = bool(desc.key == "krea2" and getattr(driver, "global_replay", False))
    selective_global_replay = bool(global_replay and getattr(driver, "selective_global_replay", False))
    from fizgig.krea2.refined_int4_archive import qualification_recipe, require_resume_base, qualify_workload
    requested_precision, requested_swap = precision, blocks_to_swap
    # Retiring an Auto candidate is independent of permission to fetch model files.
    retire_krea_nf4 = desc.key == "krea2" and not resume_state_dir and not legacy_krea2_auto_nf4
    saved_base = None
    auto_joint_resolved = False
    if resume_state_dir:
        resume_header = {}
        state_header = os.path.join(resume_state_dir, "training_state.json")
        if os.path.isfile(state_header):
            with open(state_header, encoding="utf-8") as f:
                resume_header = json.load(f)
            saved_base = resume_header.get("refined_int4_base")
            saved_plan = resume_header.get("resolved_krea2_base")
            if desc.key == "krea2" and saved_plan is not None:
                from fizgig.krea2.refined_int4_archive import resolve_saved_base
                precision, blocks_to_swap = resolve_saved_base(precision, blocks_to_swap, saved_plan)
                auto_joint_resolved = saved_plan.get("joint_memory_plan") is True
        if parse_background_kept(resume_header.get("background_kept")) != background_kept:
            raise RuntimeError("[resume] Background thinning changed; restore the saved setting or start from LoRA weights.")
        if bool(resume_header.get("krea2_native_gqa", False)) != native_gqa:
            raise RuntimeError("[resume] Attention without padding changed; restore the saved setting or start from LoRA weights.")
    if desc.key == "krea2" and precision == "refined_int4" and refined_int4_on_demand:
        from fizgig.krea2.refined_int4_archive import ensure_local_archive
        from fizgig.krea2.refined_int4_loader import check_device
        check_device(torch.device("cuda"))
        qualification_recipe(family=desc.key, precision=precision, archive_path=refined_int4_archive,
            global_replay=global_replay, selective=selective_global_replay, optimizer=str(optimizer_type),
            swap=blocks_to_swap, auto_batch=batch_size_auto, auto_reclaim=auto_reclaim_vram,
            allow_auto_swap=True, estimate_without_archive=True)
        qualify_workload(network_dim, network_alpha, 1.0)
        refined_int4_archive = ensure_local_archive(refined_int4_archive)
    # Fresh joint Auto must use real cached buckets and effective preview dimensions.
    # Only resumes have a sealed architecture before cache construction.
    explicit_packed_auto_swap = precision == "refined_int4" and blocks_to_swap == -1
    deferred_joint = False
    if desc.key == "krea2" and (requested_precision == "auto" or explicit_packed_auto_swap):
        from fizgig.krea2.refined_int4_archive import auto_recipe, available_archive, auto_device_supported
        deferred_joint = bool(not resume_state_dir and (available_archive(refined_int4_archive) or refined_int4_on_demand) and auto_recipe(
                global_replay=global_replay, selective=selective_global_replay,
                optimizer=optimizer_type, rank=network_dim, alpha=network_alpha,
                auto_batch=batch_size_auto, auto_reclaim=auto_reclaim_vram,
                ordinary=(str(network_type).lower() == "lora" and not
                          (finetune or slider_pairs or slider_prompts or dop or share_worker
                           or stage_dataset_config or int8_rotated_backward or auto_recaption
                           or training_adapter or context_lora_path))) and auto_device_supported())
        if explicit_packed_auto_swap and not deferred_joint:
            raise RuntimeError("Refined INT4 Auto block swap could not be resolved; "
                               "check optimizer, fixed batch size, archive and CUDA support.")
        if precision != "refined_int4" and not deferred_joint:
            refined_int4_archive = None
    refined_base = None if deferred_joint else qualification_recipe(
        family=desc.key, precision=precision, archive_path=refined_int4_archive,
        global_replay=global_replay, selective=selective_global_replay,
        optimizer=str(optimizer_type), swap=blocks_to_swap, auto_batch=batch_size_auto,
        auto_reclaim=auto_reclaim_vram)
    if resume_state_dir:
        require_resume_base(saved_base, refined_base)
    if refined_base is not None:
        from fizgig.krea2.refined_int4_loader import check_device
        check_device(torch.device("cuda"))
        qualify_workload(network_dim, network_alpha, 1.0)
    selective_compensation = str((family_options or {}).get("selective_compensation", "")).strip().lower() in (
        "1", "true", "on", "yes")
    from fizgig.training.optimizers import parse_optimizer_args
    vesper_candidate = (str(optimizer_type).lower() == "lora_tsd"
                        and parse_optimizer_args(optimizer_args or "").get("research_r13") == "compact")
    if vesper_candidate:
        from fizgig.training import vesper
        issues = vesper.recipe_problems(
            args=optimizer_args, selective=selective_global_replay, compensation=selective_compensation,
            finetune=finetune, accumulation=gradient_accumulation_steps, rate=learning_rate,
            ema=ema_decay, adaptive=adaptive_lr, per_image=per_image_lr, recaption=auto_recaption,
            early_stop=validation_early_stop, staged=stage_dataset_config,
            warmup=warmup_look_outliers, scheduler=lr_scheduler, warmup_steps=lr_warmup_steps,
            plain_lora=str(network_type or "lora").lower() == "lora" and not (slider_pairs or slider_prompts or dop or share_worker is not None))
        if issues:
            raise RuntimeError("; ".join(issues))
        vesper.verify_sources()
        max_grad_norm = 0.0  # Round 13 performs gauge-invariant tangent clipping internally.
        vesper_method = vesper.training_method(global_replay=global_replay, selective=selective_global_replay)
        logger.info("[vesper] Compact Round 13, %s%s", vesper_method,
                    " with guarded same-state accelerated selector" if selective_global_replay else "")
    if selective_compensation and (not selective_global_replay or str(optimizer_type).strip().lower() != "muon"):
        raise RuntimeError("Selective LR compensation requires Krea 2 Global replay, "
                           "Selective block check and the built-in Muon optimizer.")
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
            raise RuntimeError("Krea 2 Global replay needs a plain LoRA run; unsupported: "
                               + ", ".join(unsupported) + ".")
        if str(compile_blocks or "off").lower() in ("auto", "outside"):
            logger.info("[global-replay] Compile Blocks stays off unless On is selected explicitly.")
        if gradient_checkpointing not in (False, "off", "Off", "0"):
            logger.info("[global-replay] gradient checkpointing is off: block replay already bounds live "
                        "activations.")
    _check_timestep_spread(desc, driver)
    if train_blocks:
        train_blocks = driver.expand_train_blocks(train_blocks)
    arch = desc.arch_id
    state_arch = f"{arch}:selective-global-replay-v1" if global_replay else arch   # the test build's tag: its states resume
    if refined_base is not None:
        state_arch += ":refined-int4-v1"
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
    random.seed(seed)  # dataset blueprint uses Python RNG; saved mid-epoch seeds still override it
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
    _dataset_setup_at = time.monotonic()
    logger.info("[training] Preparing cached dataset...")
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
                dit=dit_path, retire_krea_nf4=retire_krea_nf4,
                slider=slider, finetune=finetune, dop=bool(dop), share=share_worker is not None,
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
        if desc.masked_training:
            from fizgig.dataset.image_dataset import ImageDataset
            ImageDataset.side_by_side_masks = True     # LoRA Isolation's side-by-sides: the stranger's background out (#407)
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
    from fizgig.dataset import smart_bucketing as _sb
    smart_bucket_layout = _sb.signature(user_config)
    smart_bucket_plans = _sb.snapshot(user_config)
    balance_bucket_mode = any(getattr(ds, "balance_buckets", False) for ds in group.datasets)
    if balance_bucket_mode and smart_bucket_layout:
        raise ValueError("Smart Bucketing and Balance Buckets are mutually exclusive")
    if resume_state_dir and not finetune:
        state_file = os.path.join(resume_state_dir, "training_state.json")
        saved_layout = None
        if os.path.isfile(state_file):
            with open(state_file, encoding="utf-8") as f:
                _bucket_state = json.load(f)
                saved_layout = _bucket_state.get("smart_bucket_layout")
                if bool(_bucket_state.get("balance_bucket_mode")) != balance_bucket_mode:
                    raise RuntimeError("Balance Buckets checkpoint mode changed; restore the saved mode or start from LoRA weights.")
        _sb.require_resume(saved_layout, smart_bucket_layout)
    cache_model_shas = {}

    def _validate_krea2_cache(group, *, remember=False):
        if desc.key != "krea2":
            return
        from fizgig.families.cache import encoder_stamp, vae_stamp
        from safetensors import safe_open
        text_stamp = encoder_stamp(te_path, strict=True) if te_path else None
        latent_stamp = vae_stamp(vae_path, strict=True) if vae_path else None
        seen = set()
        for ds in group.datasets:
            bm = ds.batch_manager
            for bucket in bm.buckets.values():
                for item in bucket:
                    for path, field in ((item.text_encoder_output_cache_path, "text_encoder"),
                                        (item.latent_cache_path, "vae_encoder")):
                        if path in seen:
                            continue
                        seen.add(path)
                        with safe_open(path, framework="pt", device="cpu") as f:
                            stamp = (f.metadata() or {}).get(field, "")
                        expected = text_stamp if field == "text_encoder" else latent_stamp
                        if not stamp.startswith("sha256:") or (expected is not None and stamp != expected):
                            raise RuntimeError(f"Krea 2 cache is outdated ({field}): {path}. Enable Prepare the cache and retry.")
                        if field == "text_encoder":
                            text_stamp = stamp
                        else:
                            latent_stamp = stamp
            bm.krea2_text_stamp, bm.krea2_vae_stamp = text_stamp, latent_stamp
        if seen:
            if remember and text_stamp and latent_stamp:
                # Keep the verified inputs even when cached stages were skipped
                # and the web cache plan therefore has no model paths.
                cache_model_shas.update(latents=latent_stamp.removeprefix("sha256:"),
                                        text=text_stamp.removeprefix("sha256:"))
            logger.info("[cache] Krea 2 encoder and VAE provenance verified for %d caches", len(seen))

    if not slider_prompts:
        if desc.key == "krea2":
            _verify_at = time.monotonic()
            logger.info("[training] Verifying Krea 2 cached dataset...")
        _validate_krea2_cache(group, remember=True)
        if desc.key == "krea2":
            logger.info("[training] Cache verification complete (%.2fs)", time.monotonic() - _verify_at)
    if group.num_train_items == 0:
        raise RuntimeError("No training items - run the cache stages (families/cache.py) first.")
    # Validation hold-out (training/holdout.py): the pictures the run's list sets aside were left out of the dataset
    # before its cache was built, so they never train; their own cache (the cache folder's _fizgig_holdout/) is the
    # validation set, so validation measures pictures the LoRA has never seen
    val_keys, val_held, holdout_list = None, {}, None
    validation_config = user_config
    _hfile = (user_config.get("general") or {}).get("holdout_file") if not slider_prompts else None
    if _hfile and resolution_plan:
        with open(resolution_plan, encoding="utf-8-sig") as handle:
            _val_plan = json.load(handle)
        if _val_plan.get("validation_dataset"):
            validation_config = load_user_config(_val_plan["validation_dataset"])
            _validation_hfile = (validation_config.get("general") or {}).get("holdout_file")
            if not _validation_hfile or os.path.realpath(_validation_hfile) != os.path.realpath(_hfile):
                raise ValueError("Training and fixed validation caches have different hold-out lists.")
    if _hfile:
        from fizgig.training import holdout as _holdout
        holdout_list = _holdout.read(_hfile)
        if not holdout_list.get("paths"):
            holdout_list = None
        elif slider or finetune:
            logger.info("[validation] hold-out is off: sliders and fine-tunes have no fixed validation loss")
            holdout_list = None
    if holdout_list:
        _hbp = BlueprintGenerator(ConfigSanitizer()).generate(validation_config, argparse.Namespace(), architecture=arch,
                                                              holdout_only=True)
        _hgroup = generate_dataset_group_by_blueprint(_hbp.dataset_group, training=True, num_timestep_buckets=None,
                                                      shared_epoch=shared_epoch)
        _validate_krea2_cache(_hgroup)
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
        if not val_held:
            # Do not silently replace the saved hold-out with training data.
            validation_loss = False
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
    from fizgig.dataset.image_dataset import side_by_side
    sbs_masked = sum(1 for ds in group.datasets for b in ds.batch_manager.buckets.values() for it in b
                     if getattr(it, "mask_path", None) and side_by_side(it.item_key))
    if background_kept < 1 and (not masked_images or sbs_masked):
        raise RuntimeError("Background thinning needs at least one ordinary masked image and no Isolation pairs. "
                           "Choose All to train without thinning.")
    if sbs_masked:
        logger.info(f"[masks] LoRA Isolation: {sbs_masked} side-by-side picture(s): the stranger's background counts "
                    f"x0, whatever the masked-training setting")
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
        # Preserve original conditioning and picture order for variable-token
        # thinning. Krea 2 has its own packed batch/replay implementation.
        if background_kept < 1 and desc.key != "krea2":
            from fizgig.families.thinning import thinned_batch_loss
            return thinned_batch_loss(driver, dit, latents, {"items": conds}, gen,
                                      min_t=min_timestep, max_t=max_timestep,
                                      loss_mask=_loss_mask(batch), thinning_mask=batch.get("loss_mask"))
        groups, whole = [], driver.stack_conds(conds)
        if whole is not None:
            groups = [(list(range(n)), whole)]
        else:
            shapes = {}
            for i, c in enumerate(conds):
                shapes.setdefault(tuple((k, tuple(v.shape)) for k, v in c.items() if torch.is_tensor(v)), []).append(i)
            groups = [(ix, driver.stack_conds([conds[i] for i in ix])) for ix in shapes.values()]
        if (global_replay or refined_base is not None) and len(groups) != 1:
            raise RuntimeError("Batched Krea 2 replay/Refined INT4 requires compatible cached conditioning shapes; recache captions.")
        lm = _loss_mask(batch)
        total, ts = 0.0, []
        per, raw, tpic = [None] * n, [None] * n, [None] * n      # each picture's own, in the batch's order
        for ix, cond in groups:
            sel = torch.tensor(ix, device=latents.device)
            raw_mask = batch.get("loss_mask")
            thinning = ({"thinning_mask": raw_mask.index_select(0, sel.to(raw_mask.device))}
                        if desc.key == "krea2" and background_kept < 1 and raw_mask is not None else {})
            l, info = driver.training_loss_batch(dit, latents.index_select(0, sel), cond, gen, min_t=min_timestep,
                                                 max_t=max_timestep,
                                                 loss_mask=None if lm is None else lm.index_select(0, sel.to(lm.device)), **thinning)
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
        """The step's per-cell loss weights (masked training), or None: a picture without a mask trains as normal.
        LoRA Isolation's side-by-sides weigh by their masks at floor 0 whatever the run's setting (#407)."""
        from fizgig.dataset.image_dataset import side_by_side
        sbs = [side_by_side(k) for k in batch.get("item_keys") or []]
        m = batch.get("loss_mask") if masked_training or any(sbs) else None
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
        from fizgig.dataset.masks import mask_weight, weights_with_side_by_sides
        w = None
        if m is not None and torch.is_tensor(m) and any(sbs) and len(sbs) == m.shape[0]:
            w = weights_with_side_by_sides(m.to(device).float(), sbs, mask_floor, masked_training)
        elif m is not None:
            w = mask_weight(m.to(device).float(), mask_floor)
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
    bucket_areas = []
    if desc.key == "krea2" and not (finetune or slider or share_worker is not None):
        bucket_areas = [k[-2]*k[-1]/1e6 for ds in group.datasets
                        for k in getattr(getattr(ds, "batch_manager", None), "bucket_resos", ())]
    if refined_base is not None or auto_joint_resolved or deferred_joint:
        if not bucket_areas or stage_dataset_config:
            raise RuntimeError("Refined INT4 qualification requires a verified fixed-size bucket inventory")
        qualify_workload(network_dim, network_alpha, max(bucket_areas))
    if global_replay and bsz > 1 and precision not in ("auto", "int8", "refined_int4"):
        raise RuntimeError("Batched Krea 2 replay requires Native INT8 or Refined INT4.")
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
    # Read the sampling policy before limit() builds or sorts any capped buckets. Old mid-epoch
    # checkpoints can have fixed quotas; new ones must reproduce the exact saved sampling schedule.
    from fizgig.training import regularisation_resume as _reg_resume
    _reg_meta = {}
    if resume_state_dir:
        _reg_state_path = os.path.join(resume_state_dir, "training_state.json")
        if os.path.isfile(_reg_state_path):
            with open(_reg_state_path, encoding="utf-8") as _f:
                _header = json.load(_f)
            if _header.get("architecture") == state_arch or (desc.resumes_untagged_states and
                                                             "architecture" not in _header):
                _reg_meta = _header
    if background_kept < 1:
        logger.info(f"[masks] background thinning: keeping {background_kept:.0%} of non-border background")
        if bsz > 1 and desc.key != "krea2":
            logger.info("[masks] variable-token batch: individual forwards, shared weighted backward and optimizer update")
    _reg_staged = bool(stage_dataset_config and not slider and not finetune and share_worker is None)
    _reg_mode = _reg_resume.prepare(group, reg_per_epoch, _reg_meta, bsz, staged=_reg_staged, log=logger.info)
    _reg_capped = bool(_reg_resume.capped(group, reg_per_epoch))
    _reg_limit(group, reg_per_epoch, say=True, quota_mode=_reg_mode)
    from fizgig.training import epoch_order as _epoch_order
    balance_bucket_layout = _epoch_order.layout(group) if balance_bucket_mode else None
    if balance_bucket_mode and resume_state_dir and _reg_meta.get("balance_bucket_layout") != balance_bucket_layout:
        if _reg_meta.get("live_schedule_changed") and not _reg_meta.get("mid_epoch"):
            logger.warning("[balance buckets] rebuilding rotation after live dataset changes; continuation is not trajectory-exact")
        else:
            raise RuntimeError("Balance Buckets checkpoint inventory or batch size changed; restore the saved layout or start from LoRA weights.")
    _saved_order = _reg_meta.get("epoch_order") or {}
    _saved_mid = _reg_meta.get("mid_epoch") or {}
    # Legacy staged mid-epoch states predate the independent low-resolution stream. Preserve their
    # old best-effort policy; new staged runs and epoch-boundary resumes use versioned ordering.
    _mid_same_batch = bool(_saved_mid and int(_reg_meta.get("batch_size", 1)) == bsz)
    if _mid_same_batch and _saved_order and bool("stage" in _saved_order) != _reg_staged:
        raise RuntimeError("[resume] staged training setting changed; restore the original settings "
                           "or use an epoch-boundary checkpoint")
    _staged_order = _reg_staged and (not _mid_same_batch or "stage" in _saved_order)
    _ordered = not (slider_prompts or share_worker is not None or finetune or (_reg_staged and not _staged_order))
    if _mid_same_batch and "stage" in _saved_order and not _ordered:
        raise RuntimeError("[resume] staged sampler cannot be restored with these training settings; "
                           "restore the original settings or use an epoch-boundary checkpoint")
    if _reg_staged and not _staged_order:
        logger.warning("[resume] legacy staged checkpoint: batch-key continuation only, not exact stage ordering")
    _order_gen = torch.Generator() if _ordered else None
    _order_contract = None
    if _ordered:
        if _saved_order:
            _reg_resume.restore_seeds(group, _saved_order.get("dataset_seeds"))
        _order_contract = _epoch_order.contract(group, seed)

    loader = DataLoader(group, batch_size=1, shuffle=True, num_workers=0, generator=_order_gen,
                        collate_fn=(lambda b: b[0]) if slider_prompts else _Collator(shared_epoch, group))
    # Background loading (training/prefetch.py): the next batches are read from the cache while the GPU trains -
    # the same batches in the same order. Its timing feeds the CPU / GPU / disk readout either way.
    from fizgig.training import prefetch as _prefetch
    _bg = _prefetch.wanted(background_loading) and not slider_prompts
    if _bg and _prefetch.reads_draw_global_random(group):
        logger.info("[data] background loading: off for this run - its reference distillation picks a reference "
                    "as each picture is read, which has to happen in step with training")
        _bg = False
    elif not _prefetch.wanted(background_loading) and not slider_prompts:
        logger.info("[data] background loading: off (Preferences > Training memory or FIZGIG_BACKGROUND_LOADING=0)"
                    " - each step reads its pictures' cache as it starts")
    loader = _prefetch.Prefetch(loader, enabled=_bg)
    resolution = None
    crop_batched = False
    stage_request_seen = None
    stage_ema_recipe = None
    stage_ema_reset = False
    stage_promote_ema = False
    stage_rank_recipe = None
    stage_rank_transition = False
    stage_frozen_paths = []
    if resolution_plan:
        from fizgig.krea2 import resolution_staging as staging, stage_runtime
        with open(resolution_plan, encoding="utf-8-sig") as handle:
            resolution = json.load(handle)
        if share_worker or finetune or slider or desc.key != "krea2":
            raise ValueError("Resolution and crop views require ordinary Krea 2 LoRA training.")
        crop_batched = bsz > 1 and bool(resolution["percent"] or staging.additive_crops(resolution))
        if bsz != 1 and ((len(resolution["stages"]) > 1 and not resolution.get("on_demand")) or
                resolution.get("active_batch") != bsz or resolution.get("primary_mp") is None or
                resolution["reinforce"] or global_replay or refined_base is not None or
                auto_joint_resolved or deferred_joint or lr_scheduler != "constant" or lr_warmup_steps or vesper_candidate):
            raise ValueError("Batched stages require native Standard BF16/INT8, constant or Adaptive LR, and no high-res rehearsal.")
        if crop_batched and (_reg_capped or _epoch_order.has_live_schedule(group)):
            raise ValueError("Batched crops require uncapped, fixed ordinary buckets.")
        resolution_recipe = {k: v for k, v in resolution.items()
                             if k not in ("views", "sources", "on_demand", "initial_ema", "initial_rank",
                                          "initial_batch", "active_batch", "primary_mp", "initial_optimizer", "concept_loss", "setup_rows",
                                          "holdout_file", "validation_dataset")}
        if not staging.compatible(_reg_meta.get("resolution_recipe", resolution_recipe), resolution_recipe):
            saved_recipe = _reg_meta.get("resolution_recipe")
            if (not isinstance(saved_recipe, dict) or lr_scheduler != "constant" or
                    {k: v for k, v in saved_recipe.items() if k != "stages"} !=
                    {k: v for k, v in resolution_recipe.items() if k != "stages"}):
                raise ValueError("Restore the saved resolution and cropping settings before resuming.")
            stage_runtime.validate_future(saved_recipe["stages"], resolution_recipe["stages"],
                                          completed=int(_reg_meta["epoch"]),
                                          mid_epoch=bool(_reg_meta.get("mid_epoch")),
                                          available=None if resolution.get("on_demand") else resolution["views"],
                                          crops=bool(resolution["percent"] or staging.additive_crops(resolution)))
        if resolution.get("initial_ema"):
            stage_ema_recipe = stage_runtime.ema_recipe(ema_decay, ema_device == "cpu")
            saved_ema = _reg_meta.get("stage_ema")
            if saved_ema is None and _reg_meta.get("resolution_recipe"):
                old_stages = _reg_meta["resolution_recipe"]["stages"]
                old_epoch = int(_reg_meta.get("epoch", 0))
                old_index = staging.at_epoch(old_stages, max(0, old_epoch - (not _reg_meta.get("mid_epoch"))))[0]
                saved_ema = stage_runtime.ema_at(old_stages, old_index, resolution["initial_ema"])
            if saved_ema is not None and saved_ema != stage_ema_recipe:
                if _reg_meta.get("mid_epoch"):
                    raise ValueError("EMA cannot change inside an in-progress epoch.")
                # Preserve an existing average across decay/storage changes.
                # EMA-off instead promotes the sampled adapter, resetting
                # moments tied to the previous raw coordinates.
                stage_ema_reset = saved_ema[0] == "Off" or stage_ema_recipe[0] == "Off"
                stage_promote_ema = saved_ema[0] != "Off" and stage_ema_recipe[0] == "Off"
                if stage_promote_ema or (vesper_candidate and saved_ema[0] != stage_ema_recipe[0]):
                    stage_optimizer_transition = True
                logger.info("[resolution] EMA %s -> %s%s", saved_ema, stage_ema_recipe,
                             " · promote previous average, fresh optimizer" if stage_promote_ema
                             else " · initialize average" if stage_ema_reset else " · retain average")
        if resolution.get("initial_rank"):
            stage_rank_recipe = stage_runtime.rank_recipe(network_dim, network_alpha)
            saved_rank = _reg_meta.get("stage_rank")
            if saved_rank is None and _reg_meta.get("resolution_recipe"):
                old_stages = _reg_meta["resolution_recipe"]["stages"]
                old_epoch = int(_reg_meta.get("epoch", 0))
                old_index = staging.at_epoch(old_stages, max(0, old_epoch - (not _reg_meta.get("mid_epoch"))))[0]
                saved_rank = stage_runtime.rank_at(old_stages, old_index, resolution["initial_rank"])
            stage_rank_transition = bool(saved_rank is not None and saved_rank != stage_rank_recipe)
            if stage_rank_transition:
                if (_reg_meta.get("mid_epoch") or lr_scheduler != "constant" or
                        str(network_type).lower() != "lora" or vesper_candidate or global_replay):
                    raise ValueError("Rank changes need ordinary LoRA and an epoch-boundary constant-LR state.")
                stage_ema_reset = True
                logger.info("[resolution] Freeze prior sampled rank %s · fresh residual rank %s", saved_rank, stage_rank_recipe)
        if _reg_meta.get("stage_frozen_active"):
            stage_frozen_paths.append(os.path.join(resume_state_dir, stage_runtime.FROZEN_PAYLOAD))
        if stage_rank_transition:
            stage_frozen_paths.append(os.path.join(resume_state_dir, "lora.safetensors"))
        if stage_active_optimizer is None and _reg_meta.get("stage_optimizer"):
            optimizer_type, learning_rate = _reg_meta["stage_optimizer"][:2]
            optimizer_args = (_reg_meta["stage_optimizer"][2] if len(_reg_meta["stage_optimizer"]) > 2 else "")
        view_indices, crop_variants, rare_exposures = {}, {}, {}
        additive_rare = staging.additive_crops(resolution)
        for name, path in resolution["views"].items():
            bp = BlueprintGenerator(ConfigSanitizer()).generate(load_user_config(path),
                                                                 argparse.Namespace(), architecture=arch)
            alternate = generate_dataset_group_by_blueprint(bp.dataset_group, training=True,
                                                            num_timestep_buckets=None, shared_epoch=shared_epoch)
            _validate_krea2_cache(alternate)
            view_indices[name] = staging.index_view(alternate)
            logger.info(f"[resolution] {name} ready · {len(view_indices[name])} images")
        if additive_rare or resolution.get("rare_crop_level", 1) > 1:
            audit_path = os.path.splitext(resolution_plan)[0] + ".audit.json"
            with open(audit_path, encoding="utf-8") as handle:
                audit = json.load(handle)
            if additive_rare:
                exposure_reader = (staging.additive_crop_exposures if resolution.get("rare_crop_policy") == "additive-v2"
                                   else staging.rare_crop_exposures)
                rare_exposures = exposure_reader(audit, view_indices, staging.training_source_keys(group))
                if _order_contract is not None:
                    _order_contract["rare_exposures"] = {view: [list(pair) for pair in pairs]
                                                        for view, pairs in rare_exposures.items()}
            else:
                crop_variants = staging.crop_variant_index(audit, view_indices)
        if crop_batched and _order_contract is not None:
            _order_contract["batched_crops"] = "metadata-buckets-v1"
    elif _reg_meta.get("resolution_recipe"):
        raise ValueError("Resume with the original resolution and crop options enabled.")
    switched_optimizer = _reg_meta.get("stage_optimizer")
    # Start at a smaller size: the first stage_until of the epochs draw from this dataset (its own cache folder),
    # blending into the full size over stage_blend of the run
    low_loader = low_group = None
    _low_order_gen = torch.Generator() if _staged_order else None
    if stage_dataset_config and not slider and not finetune and share_worker is None:
        _lbp = BlueprintGenerator(ConfigSanitizer()).generate(load_user_config(stage_dataset_config),
                                                              argparse.Namespace(), architecture=arch)
        low_group = generate_dataset_group_by_blueprint(_lbp.dataset_group, training=True, num_timestep_buckets=None,
                                                        shared_epoch=shared_epoch)
        _validate_krea2_cache(low_group)
        if low_group.num_train_items == 0:
            logger.warning("[stages] the smaller size has no cache - this run trains at the full size throughout")
        else:
            _reg_resume.restore_seeds(low_group, (_reg_meta.get("regularisation_schedule") or {}).get("low_dataset_seeds"))
            _reg_limit(low_group, reg_per_epoch, quota_mode=_reg_mode)
            if _staged_order:
                _saved_low = (_saved_order.get("stage") or {}).get("low") or {}
                if _saved_low:
                    _reg_resume.restore_seeds(low_group, _saved_low.get("dataset_seeds"))
            low_loader = DataLoader(low_group, batch_size=1, shuffle=True, num_workers=0,
                                    generator=_low_order_gen, collate_fn=_Collator(shared_epoch, low_group))
            logger.info(f"[stages] the first {float(stage_until) * 100:.0f}% of the epochs at the smaller size "
                        f"({low_group.num_train_items} items), blending into the full size over "
                        f"{float(stage_blend) * 100:.0f}% of the run")
    if _staged_order and _ordered:
        _order_contract = _epoch_order.staged_contract(_order_contract, low_group if low_loader is not None else None,
            seed, until=stage_until, blend=stage_blend, epochs=max_train_epochs)
    if _ordered and _mid_same_batch and _saved_order:
        if _saved_order != _order_contract:
            raise RuntimeError("[resume] epoch sampler contract changed; restore original dataset/settings or choose an epoch-boundary state")
    if _reg_meta.get("live_schedule_changed"):
        if _saved_mid:
            raise RuntimeError("[resume] live-admitted dataset pool cannot be reconstructed mid-epoch; use an epoch-boundary checkpoint")
        logger.warning("[resume] rebuilding current dataset after live image admission; continuation is not trajectory-exact")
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
    additive_rare = bool(resolution and additive_rare)
    crop_clock = additive_rare or crop_batched
    base_steps_per_epoch = len(loader)
    rare_counts = ({float(name.split("-", 1)[1]): len(rare_exposures.get(name, ()))
                    for name in view_indices if name.startswith("crop-")} if crop_clock else {})
    active_epoch = min(int(_reg_meta.get("epoch", 0)), max_train_epochs - 1)
    active_mp = (staging.at_epoch(resolution["stages"], active_epoch)[1]["mp"] if crop_clock else None)

    def _planned_crop_batches(epoch, mp):
        view = f"crop-{mp:g}"
        if view not in view_indices:
            raise RuntimeError(f"Missing active crop view {view}. Rebuild the crop cache.")
        return staging.plan_batched_crop_epoch(
            group, view_indices[view], rare_exposures.get(view, ()),
            resolution["percent"], mp, bsz, epoch, seed)

    crop_batch_plan = _planned_crop_batches(active_epoch, active_mp) if crop_batched else None
    if crop_batched:
        rare_counts[float(active_mp)] = len(crop_batch_plan) - base_steps_per_epoch
    steps_per_epoch = base_steps_per_epoch + rare_counts.get(active_mp, 0)
    if crop_clock:
        logger.info("[resolution] %d base steps · %d planned steps/epoch including crop exposures",
                    base_steps_per_epoch, steps_per_epoch)
        if any(float(row["mp"]) not in rare_counts for row in resolution["stages"]):
            logger.info("[resolution] Future uncached stage crop counts are provisional until prepared.")
    _reg_mid = _reg_meta.get("mid_epoch") or {}
    if crop_clock and _reg_mid and int(_reg_mid.get("steps_per_epoch", steps_per_epoch)) != steps_per_epoch:
        raise RuntimeError("[resume] rare crop exposure count changed; restore the original crop cache/settings.")
    if (_reg_capped and _reg_mid and int(_reg_meta.get("batch_size", 1)) == bsz
            and _reg_mid.get("steps_per_epoch") is not None
            and int(_reg_mid["steps_per_epoch"]) != steps_per_epoch):
        raise RuntimeError("[resume] steps per epoch changed for a capped regularisation restore point; "
                           "restore the original dataset/settings or use an epoch-boundary checkpoint")
    if balance_bucket_mode:
        logger.info("[balance buckets] requested epochs are logical exposure-budget epochs; a run may end inside a padded cycle.")
    logger.info(f"{desc.display_name} training: {group.num_train_items} items, {max_train_epochs} epochs, "
                f"{steps_per_epoch} steps/epoch")
    _launch = uuid.uuid4().hex[:12]      # this launch: a re-run of the same name is a new training share
    # what keeps this run on one GPU (the share's half would train without it), for the Helpers tab to say so
    _share_off = ("crop training with expanded epoch schedule" if crop_clock else
                  "a fine-tune" if finetune else
                  "Balance Buckets rotation" if balance_bucket_mode else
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
    logger.info("[training] Dataset preparation complete (%.2fs)", time.monotonic() - _dataset_setup_at)
    _plan_at = time.monotonic()
    say(logger, "[vram] Resolving memory plan...")
    auto_precision = precision == "auto"
    from fizgig.families import vram_plan
    _res = user_config.get("general", {}).get("resolution") or [1024, 1024]
    _vram_mp = (_res[0] * _res[1] if isinstance(_res, (list, tuple)) else _res * _res) / 1e6
    if bucket_areas:
        _vram_mp = max(_vram_mp, max(bucket_areas))
    if not finetune:
        _vram_mp = driver.shared_plan_megapixels(group, _vram_mp)
        if low_group is not None:
            _vram_mp = driver.shared_plan_megapixels(low_group, _vram_mp)
    # this run's LoRA rank and optimizer past the figures' recipe, and what past runs measured (vram_plan); a
    # fine-tune trains no LoRA and plans its windows itself
    if ema_device not in (None, "cpu", "gpu"):
        raise ValueError("EMA device must be cpu or gpu.")
    _ema_on_cpu = (ema_device == "cpu") if ema_device is not None else os.environ.get("FIZGIG_EMA_ON_CPU", "0") == "1"
    _vram_learn = background_kept >= 1 and not finetune and bool(getattr(desc, "train_memory", None))
    try:
        _ema_on = float(ema_decay or 0) > 0
    except (TypeError, ValueError):
        _ema_on = str(ema_decay).lower().startswith("short")
    _ema_on_cpu = _ema_on_cpu and _ema_on
    # Disable legacy history learning for CPU EMA without dropping its
    # adapter inventory or calibrated phase estimate from the launch planner.
    _vram_include_adapter = _vram_learn
    if _ema_on_cpu:
        _vram_learn = False
    # ... and beside them: the EMA shadow, the optimizer's step and compile, frozen LoRA files, a small card's reserve
    _vram_adapter, _vram_why = (vram_plan.extra_gb(desc, dit_path, network_type, network_dim, optimizer_type,
                                                   optimizer_args=optimizer_args, ema=_ema_on,
                                                   frozen_files=(context_lora_path, training_adapter, *stage_frozen_paths),
                                                   card_gb=quant.card_gb(),
                                                   megapixels=_vram_mp, pictures=bsz)
                                if _vram_learn else (0.0, ""))
    # the small card's reserve stays on top of whatever past runs teach; previews: their peak is what the figures hold
    _vram_reserve = vram_plan.reserve_gb(desc, quant.card_gb()) if _vram_learn else 0.0
    _vram_previews = bool(sample_prompts and (sample_every_n_epochs or sample_at_first))
    _vram_corr = {}
    try:
        _vram_gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    except Exception:
        _vram_gpu = ""
    PREVIEW_PEAK_GB[0] = 0.0
    vram_margin_gb = vram_plan.margin(vram_margin_gb)
    if finetune:
        from fizgig.families import ft as _ft_mod
        _ft_mod.MARGIN_GB = vram_margin_gb
    run_plan = dict(
        dit_path=dit_path, network_type=network_type, network_dim=network_dim, lokr_factor=lokr_factor,
        network_alpha=network_alpha, previews=_vram_previews,
        portable_reference_ordinary=(desc.key in ("anima", "sdxl") and not (finetune or slider or dop
            or share_worker or stage_dataset_config or masked_training or auto_recaption)),
        optimizer_type=optimizer_type, optimizer_args=optimizer_args, training_adapter=training_adapter, context_lora_path=context_lora_path,
        stage_frozen_paths=stage_frozen_paths,
        staged_memory_advisory=bool(resolution),
        train_blocks=train_blocks, global_replay=global_replay, family_options=family_options,
        selective_global_replay=selective_global_replay, auto_batch=batch_size_auto,
        gradient_accumulation_steps=1 if slider else max(1, int(gradient_accumulation_steps or 1)),
        gradient_checkpointing=gradient_checkpointing, compile_blocks=compile_blocks,
        auto_reclaim=auto_reclaim_vram, refined_archive=refined_int4_archive,
        refined_auto=deferred_joint, preview_mp=sample_width*sample_height/1e6,
        estimate_without_archive=bool(deferred_joint and refined_int4_on_demand),
        retire_krea_nf4=retire_krea_nf4,
        ema_decay=0.98 if str(ema_decay).lower().startswith("short") else ema_decay,
        ema_on_cpu=_ema_on_cpu)
    # Reassess the resolved joint plan against current free memory after caches.
    if auto_joint_resolved:
        run_plan["refined_auto_resolved"] = True
        # The pre-cache precision already determines the state architecture.
        # Fresh Auto swap is not sealed until actual cached buckets are known.
        # Re-search that precision's layouts, never change a resume or manual swap.
        if not resume_state_dir and requested_swap == -1:
            blocks_to_swap = -1
    planned = None
    own_planned = False
    if precision == "auto" or blocks_to_swap < 0 or (desc.key == "krea2" and not finetune):
        req = (precision, blocks_to_swap)
        mp = _vram_mp
        own = driver.plan_run(precision, blocks_to_swap, group=group, run=run_plan)
        if own is not None:
            own_planned = True
            precision, blocks_to_swap, why = own
        else:
            planned = vram_plan.shared_plan(
                desc, driver, precision, blocks_to_swap, run=run_plan, megapixels=mp, pictures=bsz,
                margin_gb=vram_margin_gb, gpu=_vram_gpu, previews=_vram_previews,
                use_history=_vram_learn, include_adapter=_vram_include_adapter)
            precision, blocks_to_swap, why = planned["precision"], planned["swap"], planned["reason"]
            if desc.key in ("krea2", "vimoo") and not finetune:
                from fizgig.families.hardware_plan import enforce_launch_assessment
                if deferred_joint and not planned.get("provisional"):
                    raise RuntimeError("Memory preflight: compatible joint layout could not be resolved; " + planned["reason"])
                gate = enforce_launch_assessment(planned, advisory_estimates=True)
                if gate == "estimate_warning":
                    say(logger, "[vram] Estimated memory fit unverified; starting with "
                        f"{precision}, {blocks_to_swap} swapped blocks. RAM spill or OOM is possible. "
                        + planned["reason"], logging.WARNING)
            if deferred_joint:
                auto_joint_resolved = True
                if precision != "refined_int4":
                    refined_int4_archive = None
                elif refined_int4_on_demand:
                    from fizgig.krea2.refined_int4_archive import ensure_local_archive
                    refined_int4_archive = ensure_local_archive(refined_int4_archive)
                refined_base = qualification_recipe(
                    family=desc.key, precision=precision, archive_path=refined_int4_archive,
                    global_replay=global_replay, selective=selective_global_replay,
                    optimizer=str(optimizer_type), swap=blocks_to_swap, auto_batch=batch_size_auto,
                    auto_reclaim=auto_reclaim_vram)
                if refined_base is not None:
                    from fizgig.krea2.refined_int4_loader import check_device
                    check_device(device)
                    state_arch += ":refined-int4-v1"
            if planned.get("fits") and planned.get("peak_gb") is not None and planned.get("free_gb") is not None:
                headroom = planned["free_gb"] - planned["peak_gb"]
                if headroom < 0.5:
                    say(logger, f"[vram] Tight predicted VRAM headroom: {headroom:.2f} GiB after peak allocations. "
                                "Training is permitted by the configured margin; monitor dedicated and shared memory.", logging.WARNING)
            _vram_adapter, _vram_why = planned["extra_gb"], planned["extra_why"]
            _vram_corr = planned["corrections"]
            for line in [_vram_why] + planned["correction_notes"] + (
                    [f"safety margin {vram_margin_gb:g} GB"] if abs(vram_margin_gb - vram_plan.DEFAULT_MARGIN_GB) > 1e-9 else []):
                if line:
                    say(logger, f"[vram] plan: {line}")
            if planned["peak_gb"] is not None and _vram_learn:
                say(logger, f"[vram] plan: predicted peak {planned['peak_gb']:.2f} GB"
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
        plan_label = "Auto" if requested_precision == "auto" or requested_swap == -1 else "Manual"
        logger.info(f"[precision] {plan_label} plan: {precision}, block swap {blocks_to_swap} ({why}); asked {req}")

    say(logger, f"[vram] Initial memory planning complete ({time.monotonic() - _plan_at:.2f}s)")

    # ---- torch.compile (Krea 2's rule), decided here on the empty card as the original does - the free VRAM its
    # checks read would be the loaded DiT's leftovers later - and applied last, after every LoRA has patched the
    # forwards and the slider bank has rendered. Auto weighs the warm-up against this run's length; On places the
    # checkpoint where it fits at the largest bucket.
    do_compile = False
    cb = str(compile_blocks or "off").lower()
    # Auto must continue to reject swapping. On can opt a frozen Krea 2 base into
    # compiling only block.forward, and the driver then verifies the actual offloader.
    compile_stream_swap = (desc.compiles and cb == "on" and blocks_to_swap > 0 and send_only_swap
                           and driver.compile_send_only_swap and not (finetune or slider or global_replay or dop)
                           and share_worker is None and str(network_type).lower() == "lora"
                           and refined_base is None and not int8_rotated_backward and precision != "nf4")
    replay_compile_requested = bool(desc.compiles and global_replay and cb == "on" and refined_base is None
                                    and precision in ("int8", "bf16"))
    if replay_compile_requested:
        do_compile = "replay"
    elif desc.compiles and global_replay and cb == "on" and refined_base is None:
        logger.info("[compile] Global Replay block compilation requires Native INT8 or BF16; running eager.")
    if desc.compiles and cb != "off" and not global_replay and refined_base is None:
        try:
            mp_max = max(k[-2] * k[-1] / 1e6 for ds in group.datasets for k in ds.batch_manager.bucket_resos)
        except Exception:
            mp_max = 0.25
        do_compile, why = driver.compile_plan(cb, group.num_train_items * max_train_epochs, precision,
                                              max(0, blocks_to_swap) if precision != "nf4" else 0,
                                              mp=mp_max * bsz if bsz > 1 else mp_max)
        if compile_stream_swap:
            do_compile, why = "outside", ""
        if cb == "auto":
            logger.info("[compile] auto: %s - %s", "ENABLED (checkpoint outside)" if do_compile == "outside"
                        else ("ENABLED" if do_compile else "off"), why)
        elif why:
            logger.info("[compile] %s", why)
    if auto_precision and not auto_joint_resolved and not do_compile and not (global_replay and bsz > 1):
        alt = driver.auto_uncompiled_precision(dit_path, precision)
        if alt and alt != precision:
            logger.info(f"[precision] Auto: {desc.precision_labels.get(alt, alt)} instead of {precision} - this run "
                        "is not compiled, and uncompiled that is the faster base for this file")
            precision = alt
            if desc.key == "krea2" and not finetune:
                planned = vram_plan.shared_plan(desc, driver, precision, blocks_to_swap, run=run_plan,
                    megapixels=_vram_mp, pictures=bsz, margin_gb=vram_margin_gb, gpu=_vram_gpu,
                    previews=_vram_previews, use_history=_vram_learn, include_adapter=_vram_include_adapter)
                from fizgig.families.hardware_plan import enforce_launch_assessment
                gate = enforce_launch_assessment(planned, advisory_estimates=True)
                if gate == "estimate_warning":
                    say(logger, "[vram] Updated Auto precision has an unverified memory fit; continuing. "
                        + planned["reason"], logging.WARNING)
                _vram_adapter = planned["extra_gb"]
                _vram_corr = planned["corrections"]

    # Bind the actual resolved base after planning, not the requested label.
    if desc.key == "krea2":
        if precision == "refined_int4" and refined_base is None:
            # No positive Auto profile exists yet. This fail-closed check also
            # prevents any future candidate from taking the native loader path.
            raise RuntimeError("Refined INT4 Auto resolution is not qualified")
        resolved_krea2_base = {"precision": precision, "swap": int(blocks_to_swap),
                              "requested_precision": requested_precision, "requested_swap": requested_swap,
                              "joint_memory_plan": auto_joint_resolved}
    else:
        resolved_krea2_base = None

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
    if refined_base is not None and not global_replay:
        # Standard autograd must recompute each swapped block before its
        # backward reads the packed ring. Never allow partial/no checkpointing
        # with the packed ring or compile across the residency boundary.
        gradient_checkpointing = True
        gc_off_blocks = 0
        do_compile = False
        logger.info("[refined-int4] Standard training: full gradient checkpointing; packed projections stay eager.")

    # Local evidence uses actual cache geometry, not the UI container-duration estimate.
    _memory_cal_run = None
    _memory_cal_reference = None
    _memory_cal_windows = set()
    _memory_cal_phases = {}
    if background_kept >= 1 and not share_worker and torch.cuda.is_available() and (finetune or desc.key in ("minimax", "vimoo", "anima", "sdxl")):
        try:
            clip = None
            if desc.key == "minimax":
                from fizgig.minimax.common import _max_clip_act_item
                t, spatial = _max_clip_act_item(group)
                if t > 1:
                    clip = {"latent_frames": t, "spatial_mp": spatial}
            elif desc.key == "vimoo":
                effective, t = driver._heaviest_item(group, clips_only=True)
                if t > 1:
                    clip = {"latent_frames": t, "spatial_mp": effective/t}
            from fizgig.families import memory_calibration as mc
            still = mc.still_lora(desc.key, run_plan)
            if finetune or clip or still:
                _memory_cal_run = {**run_plan, "finetune": bool(finetune), "video_reference": clip,
                    "ft_fused": bool(ft_fused_backward), "ft_held_grads": not ft_fused_backward or bool(dop),
                    "margin_gb": vram_margin_gb}
                if still:
                    _memory_cal_reference = vram_plan.shared_plan(desc, driver, precision, blocks_to_swap,
                        run=run_plan, megapixels=_vram_mp, pictures=bsz, margin_gb=vram_margin_gb,
                        gpu=_vram_gpu, previews=_vram_previews, use_history=False).get("peak_gb")
                elif not finetune:
                    effective = max(_vram_mp, clip["latent_frames"]*clip["spatial_mp"])
                    if desc.key == "minimax":
                        _memory_cal_reference = driver._plan(precision, blocks_to_swap, run_plan, effective,
                                                            _vram_mp, bsz, quiet=True, preview=True).get("peak_gb")
                    else:
                        _memory_cal_reference = vram_plan.shared_plan(desc, driver, precision, blocks_to_swap,
                            run=run_plan, megapixels=effective, pictures=bsz, margin_gb=vram_margin_gb,
                            gpu=_vram_gpu, use_history=False).get("peak_gb")
        except Exception:
            logger.debug("[memory calibration] reference unavailable", exc_info=True)

    # ---- optional Krea 2 calibration: before the full DiT/VAE occupy VRAM -----------------------------
    calibration_info = _prepare_krea2_direction_edit(
        desc, family_options, network_type, slider, finetune, share_worker, group, val_held,
        dit_path, te_path, output_dir, output_name, seed, device, resume_state_dir=resume_state_dir)
    calibration_active = False
    calibration_file = None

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
            _stamp = _cache.encoder_stamp(te_path, strict=desc.arch_id == "krea2drv") if desc.arch_id == "krea2drv" else None
            new = [k for k in sorted(todo) if not _cache.cond_file_matches(_dop_path(caps[k][1]), todo[k], encoder=_stamp)]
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
                                _cache.save_cond_file(desc, _dop_path(caps[k][1]), todo[k], c, k, encoder=_stamp)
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
            _stamp = _cache.encoder_stamp(te_path, strict=True) if desc.arch_id == "krea2drv" else None
            if not _cache.cond_file_matches(up, "", encoder=_stamp):
                te = driver.load_text_encoder(te_path, device)
                try:
                    _cache.save_cond_file(desc, up, "", driver.encode_text(te, [""])[0], "uncond", encoder=_stamp)
                finally:
                    driver.unload_text_encoder(te)
                    del te
                    torch.cuda.empty_cache()
            uncond = _load_dop_cond(up, expected=_stamp)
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
    _dop_encoder_stamp = None
    if dop_cond and desc.arch_id == "krea2drv":
        from fizgig.families.cache import encoder_stamp
        _dop_encoder_stamp = encoder_stamp(te_path, strict=True)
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
        for n, v in _load_dop_cond(dop_cond[keys[0]], expected=_dop_encoder_stamp).items():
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
        vae = driver.load_vae(vae_path, device)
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
    if refined_base is not None:
        from fizgig.krea2.refined_int4_loader import load_refined_base
        if str(network_type).lower() != "lora" or finetune or slider or share_worker is not None or dop or int8_rotated_backward:
            raise RuntimeError("Refined INT4 requires ordinary fixed-batch LoRA training")
        dit, swapped = load_refined_base(driver, dit_path, refined_int4_archive, device,
                                         blocks_to_swap, send_only=bool(blocks_to_swap))
    else:
        load_mode = planned.get("native_load_mode") if planned is not None and precision == "int8" else None
        dit, swapped = quant.load_base(driver, dit_path, device, precision, blocks_to_swap, send_only=send_only,
                                        **({"native_load_mode": load_mode} if load_mode else {}))
    if swapped:
        from fizgig.families.swap_memory import model_swap_snapshot
        try:
            transfer_inventory = model_swap_snapshot(dit)
            if transfer_inventory:
                logger.info("[block swap] initialized transfer storage (bytes, pinned is a subset of host): %s",
                            transfer_inventory)
        except Exception:
            logger.debug("[block swap] transfer storage diagnostics unavailable", exc_info=True)
    if global_replay and bsz > 1 and swapped and not hasattr(getattr(dit, "offloader", None), "copier"):
        raise RuntimeError("Batched Krea 2 replay requires H2D-only block streaming; classic fallback is not qualified")
    if resolved_krea2_base is not None:
        resolved_krea2_base["swap"] = int(swapped)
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
    if native_gqa:
        dit.native_gqa = True
        logger.info("[attention] Krea 2 attention without padding requested; unsupported kernels use ordinary attention.")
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
                        max_parts=ft_max_parts, held_grads=(not ft_fused_backward or bool(dop_cond)), optimizer_type=ft_optimizer_type,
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
        if stage_frozen_paths:
            from safetensors.torch import load_file
            frozen_states = [load_file(path) for path in stage_frozen_paths]
            if stage_rank_transition and _reg_meta.get("ema_active"):
                # The previous stage's deployable LoRA and previews were EMA.
                # Freeze that exact adapter, not a potentially very different raw
                # trajectory, before initializing the new zero-B residual.
                from fizgig.families.lora import TRAINABLE
                targets = {full: net._keys(full) for full, wrapped in net.wrapped.items()
                           if TRAINABLE in wrapped.adapters}
                previous_ema = torch.load(os.path.join(resume_state_dir, "ema.pt"),
                                          map_location="cpu", weights_only=True)
                frozen_states[-1] = stage_runtime.freeze_ema_factors(
                    frozen_states[-1], previous_ema, _reg_meta.get("parameter_identity"), targets)
                del previous_ema
                logger.info("[resolution] Freezing preceding stage's EMA factors (the sampled adapter)")
            elif stage_rank_transition and _reg_meta.get("optimizer") == "ProdigyPlusScheduleFree":
                from fizgig.families.lora import TRAINABLE
                targets = {full: net._keys(full) for full, wrapped in net.wrapped.items()
                           if TRAINABLE in wrapped.adapters}
                previous_optimizer = torch.load(os.path.join(resume_state_dir, "optimizer.pt"),
                                                map_location="cpu", weights_only=True)
                frozen_states[-1] = stage_runtime.freeze_schedule_free_factors(
                    frozen_states[-1], previous_optimizer, _reg_meta.get("parameter_identity"), targets)
                del previous_optimizer
                logger.info("[resolution] Freezing preceding stage's schedule-free inference factors")
            net.attach_stage_frozen(frozen_states)
            del frozen_states
            logger.info("[resolution] Frozen earlier residuals attached; only rank %d is trainable", network_dim)
        if selective_global_replay:
            driver.configure_selective_global_replay(dit, net, warmup_updates=8, reactivate_every=8, score_decay=0.5,
                                                     effective_score=vesper_candidate)
            if vesper_candidate:
                driver._vesper_fast = True
                driver._vesper_same_state_gate = True
                driver._vesper_shadow = True
                driver._vesper_shadow_limit = None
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
    if do_compile == "replay":
        if not driver.compile_blocks(dit, "outside", blocks_to_swap if swapped else 0, replay_precision=precision):
            do_compile = False
    elif do_compile:                     # decided before the load (below the Auto plan), applied last
        compiled = driver.compile_blocks(
            dit, "outside" if do_compile == "outside" else "inside", blocks_to_swap if swapped else 0,
            **({"stream_swap": True} if compile_stream_swap and send_only and swapped else {}))
        if compiled is False:          # None is the legacy contract of some custom drivers
            do_compile = False
    if refined_base is not None and cb == "on":
        from fizgig.krea2.refined_int4_compile import active as refined_math_active, enable as enable_refined_math_compile
        if enable_refined_math_compile(dit):
            do_compile = "refined_pointwise"

    def active_block_compile():
        if do_compile == "refined_pointwise" and not refined_math_active(dit):
            return False
        if do_compile == "replay" and not getattr(getattr(dit, "_replay_block_compile", None), "active", False):
            return False
        return do_compile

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
        if str(optimizer_type or "").lower() in ("polora", "polaris_me", "lora_tsd"):   # each LoRA's down/up pair together
            from fizgig.training.optimizers import polora_pairs
            opt_params = polora_pairs(net)
            logger.info(f"[optimizer] { {'polora': 'PoLoRA', 'polaris_me': 'Polaris-ME', 'lora_tsd': 'LoRA-TSD'}[str(optimizer_type).lower()] }: "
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
        if "(fallback)" in opt_label and stage_active_optimizer is not None:
            raise RuntimeError(f"Cannot initialize staged optimizer {optimizer_type}; no substitute optimizer was used.")
        if "(fallback)" in opt_label and (planned is not None or own_planned):
            raise RuntimeError("Auto VRAM plan cannot guarantee capacity after optimizer fallback; select AdamW explicitly and restart.")
        if planned is not None and planned.get("target_inventory") is not None:
            from fizgig.families.lora import TRAINABLE
            actual = sorted((name, (w.adapters[TRAINABLE][1].weight.shape[0],
                                    w.adapters[TRAINABLE][0].weight.shape[1]))
                            for name,w in net.wrapped.items()
                            if TRAINABLE in w.adapters and isinstance(w.adapters[TRAINABLE], torch.nn.Sequential))
            if actual != planned["target_inventory"]:
                say(logger, "[vram] loaded trainable map differs from header plan; history disabled for this run")
                _vram_learn = False
                # Compare the actual cost before starting training. A wider/unexpected map
                # cannot silently invalidate the capacity calculation.
                actual_extra, _ = vram_plan.extra_gb(
                    desc, dit_path, network_type, network_dim, optimizer_type,
                    optimizer_args=optimizer_args, ema=_ema_on,
                    frozen_files=(context_lora_path, training_adapter), card_gb=quant.card_gb(),
                    megapixels=_vram_mp, pictures=bsz, shapes=[shape for _,shape in actual])
                if actual_extra > planned["adapter_extra_gb"] + 1e-8:
                    say(logger, "[vram] Loaded adapter memory exceeds the estimate; continuing with the requested settings. Monitor VRAM and system RAM.", logging.WARNING)
    if vesper_candidate:
        from fizgig.families.lora import TRAINABLE
        scales = {id(w.adapters[TRAINABLE][0].weight): w.scales[TRAINABLE]
                  for w in net.wrapped.values() if TRAINABLE in w.adapters
                  and isinstance(w.adapters[TRAINABLE], torch.nn.Sequential)}
        optimizer.set_adapter_scales([scales[id(g["params"][0])] for g in optimizer.param_groups])
        if not optimizer.clips_internally:
            raise RuntimeError("Vesper requires internal tangent clipping")
    if selective_compensation:
        from fizgig.training.muon import Muon, BatchedMuon
        if not isinstance(optimizer, (Muon, BatchedMuon)) or any(
                g.get("adjust_lr_fn") != "match_rms_adamw" for g in optimizer.param_groups):
            raise RuntimeError("Selective LR compensation needs built-in Muon with match_rms_adamw")
        driver.validate_selective_compensation_optimizer(optimizer)
        logger.info("[selective-compensation] enabled: active learning term × min(1.5, sqrt(total/active)); "
                    "native group LR, full probes, decay and skipped momentum are unchanged.")
    _polora = optimizer.__class__.__name__ == "Polora"
    if _polora:
        # PoLoRA: Adaptive LR moves its actual starting rate (magnitude_scale stays as set); the LR scheduler stands down. Its factor sizes go to the graph and,
        # at the same steps, to the log (the graph's "PoLoRA factor size" switch shows or hides both).
        optimizer.log_norms_every = optimizer.record_every = optimizer.log_norms_every or POLORA_FACTOR_EVERY
        optimizer.set_magnitude_factors(image=1.0, adaptive=1.0)
        if per_image_lr:
            logger.info("[per-image LR] on with PoLoRA: each image has its own loss weight")
        if adaptive_lr:
            logger.info("[adaptive_lr] on with PoLoRA: it moves the learning rate from its starting value "
                        "(magnitude_scale stays as set)")
        logger.info(f"[optimizer] {opt_label} steps at {optimizer_lr(optimizer):.2e}"
                    + (" (Adaptive LR moves it)" if adaptive_lr else "") + "; the LR scheduler stands down")
    elif owns_its_rate(optimizer):        # native rate controller: global Adaptive LR stands down
        if adaptive_lr:
            logger.info(f"[adaptive_lr] off - {optimizer_type} owns its global learning rate")
        adaptive_lr = False
        logger.info(f"[optimizer] {opt_label} owns the learning rate from here ({optimizer_lr(optimizer):.2e} is its start); "
                    f"the LR scheduler stands down")
    if per_image_lr or warmup_look_outliers:
        logger.info("[loss-watch] per-image weighting enabled; native optimizer rate controller unchanged")
    box_learning_rate = learning_rate
    adaptive = (AdaptiveLR.from_start(learning_rate, clip_signal=desc.adaptive_lr_clip_signal)
                if adaptive_lr else None)
    if adaptive:
        adaptive_lr_min, adaptive_lr_max = adaptive.min_lr, adaptive.max_lr
        logger.info(f"[adaptive_lr] ENABLED - start_lr={learning_rate:.3e} "
                    f"emergency floor={adaptive_lr_min:.3e} ceiling={adaptive_lr_max:.3e}; "
                    f"legacy Min/Max ignored; optimizer {optimizer_type}; "
                    f"following {'validation loss when it runs' if adaptive_lr_on_val else 'smoothed training loss'}")
    accum = 1 if slider else max(1, int(gradient_accumulation_steps or 1))
    ema = None
    from fizgig.training.epoch_safety import TransactionalEMA
    from fizgig.training.ema import EMAWeights
    _ema_class = TransactionalEMA if desc.key == "krea2" else EMAWeights
    # Explicit experimental override until CPU EMA has its own planner recipe and GPU qualification.
    _short_ema = str(ema_decay).lower().startswith("short")
    if _short_ema:
        # short-run mode (from H3): the normal ramp never reaches 0.98 on a short run, so the window is sized to the
        # run instead - decay 1 - 4/steps (about the last quarter), fast ramp
        from fizgig.training.update_cadence import short_ema_schedule
        _total, ema_decay = short_ema_schedule(steps_per_epoch, accum, max_train_epochs)
        ema = _ema_class(net, ema_decay, ramp=2, on_cpu=_ema_on_cpu)
        logger.info(f"[ema] SHORT-RUN mode: {_total} optimizer updates -> decay {ema_decay:.3f} (window ~ a quarter of the run), "
                    f"fast ramp - checkpoints and previews use the average")
    elif ema_decay and float(ema_decay) > 0:
        ema = _ema_class(net, float(ema_decay), on_cpu=_ema_on_cpu)
        logger.info(f"[ema] ON at decay {float(ema_decay):g} - checkpoints and previews use the running average")

    if ema is not None and ema.on_cpu:
        logger.info("[ema] experimental CPU shadow and asynchronous averaging; planner remains conservative")
        # Do not record this configuration as evidence for the ordinary GPU EMA recipe.
        _vram_learn = False
        _memory_cal_run = None

    from fizgig.training.eval_weights import ScheduleFreeWeights
    sf_weights = ScheduleFreeWeights(optimizer) if _prodigyplus else None
    export_weights = sf_weights if sf_weights is not None else ema

    start_epoch = global_step = 0
    stage_clock_offset = 0
    staged_clock = bool(crop_clock or (resolution and resolution.get("on_demand") and "initial_batch" in resolution))
    resume_mid = None                # a Save & stop restore point: where inside its epoch the run stopped
    resume_es = None                 # the early stop's count, from the resumed state
    resume_es_embedded = False
    resume_validation_snapshot = None
    validation_snapshot_token = None
    validation_snapshot_segment = None
    resume_validation_best = None
    best_clock_offset = 0
    best_run_id = os.environ.get("FIZGIG_RUN_ID") or uuid.uuid4().hex
    resume_validation_cadence = None
    es = None                        # early stopping on the validation loss (training/early_stop.py)
    if resume_state_dir:
        _fresh_lrs = [g["lr"] for g in optimizer.param_groups] if optimizer is not None else []
        start_epoch, global_step, meta = _load_state(resume_state_dir, net, optimizer, device, state_arch,
                                                     untagged_own=desc.resumes_untagged_states, driver=driver,
                                                     already_resolved=True, stage_rank_transition=stage_rank_transition,
                                                     stage_optimizer_transition=stage_optimizer_transition,
                                                      stage_promote_ema=stage_promote_ema and not stage_rank_transition)
        if sf_weights is not None:
            sf_weights.assert_raw()
        saved_best_clock = meta.get("best_checkpoint_clock", global_step)
        if vesper_candidate and not stage_optimizer_transition:
            vesper.require_resume_recipe(meta, order=_order_contract, rate=box_learning_rate,
                                         batch=bsz, accumulation=accum, adaptive=adaptive is not None,
                                         adaptive_on_val=adaptive_lr_on_val)
            if bool(meta.get("ema_active")) != (ema is not None):
                raise RuntimeError("Vesper resume requires the original EMA mode")
        if bool(meta.get("selective_compensation", False)) != selective_compensation:
            raise RuntimeError("Resume requires the same Selective LR compensation setting as the saved state.")
        if selective_compensation and (not meta.get("own_state") or meta.get("selective_global_replay") is None):
            raise RuntimeError("Compensated Selective resume requires its own saved replay state.")
        if selective_compensation and any(g.get("adjust_lr_fn") != "match_rms_adamw" for g in optimizer.param_groups):
            raise RuntimeError("Compensated Selective resume requires match_rms_adamw.")
        if isinstance(meta.get("mid_epoch"), dict) and meta["own_state"]:
            resume_mid = meta["mid_epoch"]
        saved_batch_size = int(meta.get("batch_size", 1))
        if desc.key == "krea2" and (global_replay or refined_base is not None) and max(bsz, saved_batch_size) > 1:
            if saved_batch_size != bsz or int(meta.get("gradient_accumulation_steps", 1)) != accum:
                raise RuntimeError("Batched Krea 2 replay/Refined INT4 resume requires unchanged batching and accumulation.")
        if global_step is None:
            # Old state files did not always record global_step. A Save & stop point also has already-trained batches
            # inside its epoch; include them so the live counter and loss-log cutoff stay on the same step.
            global_step = start_epoch * steps_per_epoch
            if resume_mid and saved_batch_size == bsz:
                global_step += int(resume_mid.get("steps") or 0)
        elif saved_batch_size != bsz and not staged_clock:
            # It trained at another Batch size: count its completed epochs at this run's steps per epoch. A mid-epoch
            # batch set will not match the new batching, so those batches are trained again rather than counted here.
            logger.info(f"[resume] it trained {saved_batch_size} picture(s) a step and goes on at {bsz}: "
                        f"step {global_step} -> {start_epoch * steps_per_epoch}")
            global_step = start_epoch * steps_per_epoch
        if staged_clock and saved_batch_size != bsz and resume_mid:
            raise RuntimeError("Stage batch changes require a completed epoch checkpoint.")
        if staged_clock:
            stage_clock_offset = global_step - start_epoch * steps_per_epoch - int((resume_mid or {}).get("steps") or 0)
        if resume_mid and saved_batch_size != bsz:
            # New batching cannot safely skip the old epoch's batch identities.
            logger.warning("[resume] batch size changed: retraining the in-progress epoch, not exact continuation")
            resume_mid = None
        resume_es = meta.get("early_stop")
        # Web Continue keeps its history identity. CLI continuation can recover
        # its saved identity; an explicitly different web run remains isolated.
        if not os.environ.get("FIZGIG_RUN_ID") and meta.get("best_run_id"):
            best_run_id = str(meta["best_run_id"])
        if meta.get("best_run_id") == best_run_id:
            resume_es_embedded = meta.get("early_stop_embedded") is True
            resume_validation_snapshot = meta.get("validation_snapshot")
            resume_validation_best = meta.get("validation_best")
            if type(saved_best_clock) is int and saved_best_clock >= 0:
                best_clock_offset = saved_best_clock - global_step
        else:
            resume_es = None
        resume_validation_cadence = meta.get("validation_cadence")
        if adaptive and not (stage_optimizer_transition or stage_rank_transition):
            adaptive.load_state_dict(meta.get("adaptive_lr_state"))
        if _polora:                      # an older state's magnitude factors: the rate carries Adaptive LR now
            optimizer.set_magnitude_factors(image=1.0, adaptive=1.0)
        if (optimizer is not None and meta.get("own_state") and not meta.get("fresh_optimizer")
                and (not owns_its_rate(optimizer) or _polora)):
            resume_lr(optimizer, _fresh_lrs, meta, box_learning_rate, adaptive)
        if (ema is not None and not stage_ema_reset and meta["own_state"] and
                os.path.exists(os.path.join(resume_state_dir, "ema.pt"))):
            _esd = torch.load(os.path.join(resume_state_dir, "ema.pt"), map_location="cpu")
            if meta.get("legacy_perm"):     # an older trainer's order, as the optimizer's
                _sh = [None] * len(_esd["shadow"])
                for _i, _t in enumerate(_esd["shadow"]):
                    _sh[meta["legacy_perm"][_i]] = _t
                _esd["shadow"] = _sh
            require_finite_tensors(tensor_leaves(_esd), "loaded resume EMA")
            if _short_ema and meta.get("ema_schedule", "short") == "short":
                from fizgig.training.update_cadence import restored_short_ema
                ema.decay, ema.ramp = restored_short_ema(_esd)
                ema_decay = ema.decay
            if vesper_candidate and not stage_optimizer_transition and float(_esd.get("decay", .98)) != ema.decay:
                raise RuntimeError("Vesper resume requires the original EMA decay")
            if len(_esd["shadow"]) != len(ema.shadow) or any(a.shape != b.shape for a, b in zip(_esd["shadow"], ema.shadow)):
                raise NumericalError("[resume] EMA shadow layout mismatch")
            ema.load_state_dict(_esd)
            del _esd
        elif ema is not None:
            if meta.get("own_state") and meta.get("ema_active") and not stage_ema_reset:
                raise NumericalError("[resume] promised EMA shadow is missing")
            ema.reset_from_raw()
            logger.info("[resume] initialized new EMA shadow from restored raw adapter")
        logger.info(f"[resume] from {resume_state_dir}: continuing at epoch {start_epoch + 1}/{max_train_epochs}"
                    + (f", after the {len(resume_mid.get('batches') or [])} of its steps trained before Save & stop"
                       if resume_mid else ""))
        if stage_optimizer_transition:
            # Selector statistics describe the old update rule. Re-anchor at
            # the restored raw weights and let the new optimizer warm up.
            if selective_global_replay:
                driver.configure_selective_global_replay(dit, net, warmup_updates=8, reactivate_every=8,
                                                         score_decay=0.5, effective_score=vesper_candidate)
        elif vesper_candidate:
            payload = meta["_vesper_wip"]
            # Historical compact checkpoints used magnitude 3 exclusively.
            # Preserve the original magnitude for exact continuation, just as with LR.
            optimizer.magnitude_scale = vesper.resume_magnitude(payload, optimizer.magnitude_scale)
            optimizer._step_count = vesper.continuation_counter(payload, method=vesper_method,
                step=global_step, scales=optimizer._adapter_scales)
            if selective_global_replay:
                from fizgig.training.vesper_checkpoint import restore_selector
                restore_selector(driver, payload["selector"])
                if driver._selective_optimizer_steps != optimizer._step_count:
                    raise RuntimeError("Vesper checkpoint selector/optimizer update counters disagree")
        elif selective_global_replay and meta.get("selective_global_replay") is None:
            logger.info("[selective-replay] the resume state has no block-check scores (the check was off): "
                        "starting the checks fresh.")
        elif selective_global_replay:
            driver.load_selective_state_dict(meta.get("selective_global_replay"))
            from fizgig.krea2.refined_int4_archive import release_restored_anchors
            release_restored_anchors(meta)
        if selective_global_replay and not stage_optimizer_transition and meta.get("selective_global_replay") is not None:
            logger.info("[selective-replay] restored block activity and descent scores from the resume state: "
                        f"{len(driver.selective_active_blocks())}/{len(dit.blocks)} blocks active.")
    if isinstance(net, FamilyLoRA) and ftr is None:
        net.require_training_health("before training")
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
    concept_watch = None
    if (resolution and (resolution.get("percent") or additive_rare)
            and resolution.get("concept_loss", os.environ.get("FIZGIG_CONCEPT_LOSS", "0") == "1")):
        from fizgig.krea2.concept_loss import ConceptWatch
        audit_path = os.path.splitext(resolution_plan)[0] + ".audit.json"
        try:
            concept_watch = ConceptWatch(output_dir, audit_path, resume=bool(resume_state_dir),
                                         start_epoch=start_epoch)
            logger.info("[concept-loss] prototype enabled; crop weighting %s",
                        "on" if per_image_lr else "report only")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("[concept-loss] disabled: %s", exc)
    # Gradient accumulation (Krea 2's rule): N micro-batches average into one update - each loss is divided by N, the
    # optimizer steps every N and at every epoch end (a partial group is flushed), so updates per epoch are
    # ceil(steps / N) and the schedule runs in those updates. Sliders already backpropagate two poles per step: 1.
    updates_per_epoch = math.ceil(steps_per_epoch / accum)
    total_steps = stage_clock_offset + steps_per_epoch * max_train_epochs
    total_updates = updates_per_epoch * max_train_epochs
    if crop_clock:
        remaining_steps, remaining_updates = staging.exposure_budget(
            resolution["stages"], base_steps_per_epoch, rare_counts, start=start_epoch,
            fallback=steps_per_epoch - base_steps_per_epoch, accumulation=accum)
        mid_steps = int((resume_mid or {}).get("steps") or 0)
        total_steps = global_step - mid_steps + remaining_steps
        completed_updates = int(meta.get("scheduler_steps") or 0) if resume_state_dir else 0
        if resume_state_dir and meta.get("scheduler_steps") is None:
            completed_updates = math.ceil(global_step / accum)
        total_updates = completed_updates - math.ceil(mid_steps / accum) + remaining_updates
    if accum > 1:
        logger.info(f"[grad_accum] {accum} micro-batches per optimizer step (effective batch {accum}); "
                    f"{updates_per_epoch} updates/epoch")
    elif int(gradient_accumulation_steps or 1) > 1:
        logger.info("[grad_accum] off for sliders: each step already backpropagates both ends")
    scheduler = None
    scheduler_recipe = None
    if ftr is None and not adaptive and not owns_its_rate(optimizer):
        scheduler_recipe = [lr_scheduler, lr_warmup_steps, total_updates,
                            lr_scheduler_num_cycles, lr_scheduler_power]
        scheduler = _step_scheduler(optimizer, lr_scheduler, lr_warmup_steps, total_updates,
                                    lr_scheduler_num_cycles, lr_scheduler_power)
        import warnings
        with warnings.catch_warnings():
            # a resume moves the schedule to where the run paused before the first optimizer step, on purpose;
            # PyTorch's "lr_scheduler.step() before optimizer.step()" warning is for training loops, not this
            warnings.filterwarnings("ignore", message=r"Detected call of `lr_scheduler\.step\(\)` before")
            from fizgig.training.state_safety import resume_scheduler_steps
            _n = 0
            if resume_state_dir and not (stage_optimizer_transition or stage_rank_transition):
                if meta.get("scheduler_recipe") not in (None, scheduler_recipe):
                    logger.warning("[resume] scheduler configuration changed; continuing with the new schedule")
                if meta.get("gradient_accumulation_steps") not in (None, accum):
                    logger.warning("[resume] gradient accumulation changed; schedule position reconstructed for new accumulation")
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
                if desc.preview_park_optimizer and can_park_optimizer_state(optimizer):     # preserve packed storage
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
        except NumericalError:
            raise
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
        if getattr(optimizer, "_puresoap_recipe", None) is not None:
            md["fizgig_puresoap_policy"] = json.dumps(optimizer.puresoap_policy())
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
            if background_kept < 1:
                md["ss_background_kept"] = f"{background_kept:g}"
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
                    "torch_compile": bool(active_block_compile()),
                    "compiled_checkpoint_outside": active_block_compile() == "outside",
                    **({"compiled_replay_block_forward": True} if active_block_compile() == "replay" else {}),
                    **({"compile_scope": "refined_pointwise"} if active_block_compile() == "refined_pointwise" else {}),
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
                    "selective_compensation": selective_compensation,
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
                    max_steps=total_steps if crop_clock else stage_clock_offset + steps_per_epoch * max_train_epochs, num_images=group.num_train_items,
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

    @training_activity(logger, "checkpoint")
    def save_lora(path, epoch):
        if ftr is not None:
            ftr.save(path, epoch)
            return
        if export_weights is not None:
            export_weights.swap_in()
        try:
            if isinstance(net, FamilyLoRA):
                net.require_training_health(f"export at epoch {epoch}")
            if calibration_active and net.has(CALIBRATION) and ftr is None:
                from fizgig.families.lora import TRAINABLE as _TRAINABLE
                baked, ranks = net.bake([_TRAINABLE, CALIBRATION], dtype=torch.bfloat16)
                if desc.lora.save_fused:
                    baked = driver.export_lora_state_dict(baked)
                md = metadata(epoch)
                merged_rank = max(ranks.values() or [int(network_dim)])
                md["ss_network_dim"] = str(merged_rank)
                md["ss_network_alpha"] = str(merged_rank)
                save_finite_safetensors(baked, path, metadata={k: str(v) for k, v in md.items()})
            else:
                net.save(path, metadata(epoch))
        finally:
            if export_weights is not None:
                export_weights.swap_out()
        logger.info(f"[save] {path}")

    previews_off = [False]

    _train_peak = [0.0]                      # training's own reserved peak over the epochs so far
    _history_epoch = [-1]
    _history_allocated = [0.0]
    _stage_memory = {}

    auto_swap = None
    if (adaptive_swap and requested_swap == -1 and desc.key == "krea2" and swapped and precision in ("int8", "bf16")
            and network_type == "lora" and not (finetune or slider or selective_global_replay or do_compile)
            and share_worker is None and accum == 1 and torch.device(device).type == "cuda"
            and getattr(getattr(dit, "offloader", None), "copier", None) is not None):
        from fizgig.training.auto_swap import AutoSwap
        recipe = (desc.key, dit_path, precision, global_replay, optimizer_type, network_dim, bsz,
                  gradient_checkpointing, gc_off_blocks, ema_decay, masked_training, optimizer_args,
                  ema_device, tuple(stage_frozen_paths))
        auto_swap = AutoSwap(driver, dit, params, recipe, lambda message: say(logger, message))

    elif adaptive_swap:
        say(logger, "Auto VRAM · using planner placement. Live tuning requires Auto swap, uncompiled "
            "CUDA Krea 2 Standard or Global Replay LoRA, INT8 or BF16, H2D-only swap and accumulation 1.")

    def _vram_record(completed_epoch=None):
        """What the plan said against what this run held - training's peak and its previews' (vram_plan.record)."""
        if auto_swap is not None and auto_swap.changed:
            # A mixed-placement peak cannot train a fixed-placement memory estimate.
            return
        if (replay_compile_requested and active_block_compile() != "replay"
                or refined_base is not None and cb == "on" and active_block_compile() != "refined_pointwise"):
            # Do not teach an explicit compile recipe from an eager run.
            return
        if _memory_cal_run is not None and _train_peak[0] > 0:
            try:
                from fizgig.families import memory_calibration as mc
                actual = {"precision": precision, "swap": max(0, blocks_to_swap)}
                reference = _memory_cal_reference
                complete = True
                if mc.still_lora(desc.key, _memory_cal_run):
                    actual["swap"] = int(swapped or 0)
                    if completed_epoch is not None:
                        _memory_cal_windows.add(completed_epoch)
                    complete = bool(_memory_cal_windows)
                if ftr is not None:
                    if completed_epoch is not None:
                        _memory_cal_windows.add(ftr.sched.window_at(completed_epoch))
                    actual.update(ft_windows=ftr.sched.components, ft_streamed=ftr.streamer is not None,
                                  ft_optimizer=ftr.opt_kind)
                    reference = ftr.memory_reference_gib
                    complete = len(_memory_cal_windows) == ftr.sched.n_windows
                recipe = mc.profile(desc.key, _memory_cal_run, actual, _vram_mp, bsz, mc.hardware())
                mc.record(recipe, f"{output_name}:{_meta_t0}", predicted=reference, measured=_train_peak[0],
                          preview=PREVIEW_PEAK_GB[0] or None, complete=complete,
                          runtime={"checkpointing": gradient_checkpointing, "partial_checkpoint_blocks": gc_off_blocks,
                                   "compile": active_block_compile(), "optimizer": ftr.opt_kind if ftr is not None else opt_label,
                                   "streaming": ("rotation" if ftr is not None and ftr.streamer else
                                                 "h2d" if getattr(dit, "_h2d_offloader", None) is not None else
                                                 "synchronous_frozen" if getattr(dit, "_frozen_block_stream", None) is not None else
                                                 "parking" if swapped else "resident"),
                                   "resolved_swap": int(swapped or 0),
                                   "epoch": completed_epoch+1 if completed_epoch is not None else None,
                                   "windows_seen": len(_memory_cal_windows)}, phases=_memory_cal_phases)
            except Exception:
                logger.debug("[memory calibration] could not save local observation", exc_info=True)
        if completed_epoch is not None:
            _history_epoch[0] = completed_epoch
        if not (_vram_learn and not share_worker and torch.cuda.is_available() and _train_peak[0] > 0):
            return
        # Disconnected or zero-gradient replay is not qualified memory evidence.
        if desc.key == "krea2" and global_replay and ftr is None and (
                last_gn[0] is None or last_gn[0] <= 0 or previews_off[0]):
            return
        try:
            _swap = max(0, blocks_to_swap) if precision != "nf4" else 0
            if planned is None or not planned.get("exact_targets"):
                return
            reference = planned.get("training_reference_gib")
            if reference is None or planned.get("swap") != _swap or planned.get("precision") != precision:
                return
            history_key = planned["history_keys"][precision]
            run_id = output_name
            measured = _train_peak[0]
            info = {"rank": int(network_dim), "mp": round(_vram_mp, 3), "swap": _swap,
                    "batch": bsz, "training_reference_gib": reference,
                    "preview_reference_gib": planned.get("preview_reference_gib"),
                    "measurement": "torch_reserved_not_dedicated",
                    "previews": _vram_previews, "card": round(quant.card_gb(), 1),
                    **({"gpu": _vram_gpu} if _vram_gpu else {}),
                    **({"preview": round(PREVIEW_PEAK_GB[0], 3)} if PREVIEW_PEAK_GB[0] else {})}
            if desc.key == "krea2":
                # One independent process/run identity, rather than a reused
                # output name. An unfinished run is retained as evidence but
                # cannot automatically change the next launch budget.
                run_id = f"{output_name}:{_meta_t0}"
                info.update(allocated_peak_gib=round(_history_allocated[0], 3),
                            completed_epoch=_history_epoch[0]+1,
                            advisory_only=(bool(resume_state_dir) or _history_epoch[0]+1 < max_train_epochs
                                           or (_vram_previews and not PREVIEW_PEAK_GB[0])
                                           or previews_off[0]))
                try:
                    free, capacity = torch.cuda.mem_get_info()
                    info["device_used_snapshot_gib"] = round((capacity-free)/2**30, 3)
                except Exception:
                    pass  # a device-wide snapshot is not a measured dedicated peak
                if resolution:
                    # The primary cache may still be 1 MP while lower-resolution
                    # alternate views actually train. Separate stage evidence
                    # until the mixed workload/frozen payload is matched by the
                    # UI planner. Never learn against the wrong phase reference.
                    if not _stage_memory.get("reserved") or not _stage_memory.get("max_mp"):
                        return
                    history_key = vram_plan.stage_history_key(history_key, _stage_memory["stage"],
                        nominal_mp=_stage_memory["nominal_mp"], optimizer=optimizer_type,
                        args=optimizer_args or "", rank=int(network_dim), batch=bsz,
                        reinforcement=resolution["reinforce"], crops=resolution["percent"])
                    measured = _stage_memory["reserved"]
                    info.update(advisory_only=True, stage=_stage_memory["stage"],
                                stage_nominal_mp=_stage_memory["nominal_mp"],
                                planned_mp=round(_vram_mp, 6),
                                mp=round(_stage_memory["max_mp"], 6),
                                observed_min_mp=round(_stage_memory["min_mp"], 6),
                                allocated_peak_gib=round(_stage_memory["allocated"], 3),
                                actual_optimizer=optimizer_type,
                                actual_optimizer_args=optimizer_args or "",
                                reinforcement_percent=resolution["reinforce"],
                                crop_percent=resolution["percent"])
            vram_plan.record(history_key, run_id,
                             reference + _vram_corr.get(precision, 0.0), measured, info=info)
        except Exception:
            logger.debug("[vram] couldn't record this run's peak", exc_info=True)

    def previews(epoch):
        """The epoch's previews. A preview that fails (out of memory, say) switches previews off for the rest of the
        run and training carries on, as the original Krea 2 trainer did: a picture is never worth the run."""
        if encoded is None or previews_off[0]:
            return
        if auto_swap is not None:
            auto_swap.preview()
        return _active_previews(epoch)

    @training_activity(logger, "sampling")
    def _active_previews(epoch):
        if torch.cuda.is_available():         # preserve training peak before the preview resets the counter
            if ftr is None and (desc.key != "krea2" or epoch > 0):
                _train_peak[0] = max(_train_peak[0], torch.cuda.max_memory_reserved() / 1024 ** 3)
            if _memory_cal_run is not None:
                torch.cuda.reset_peak_memory_stats()
        parked = []
        try:
            if desc.preview_park_optimizer and can_park_optimizer_state(optimizer):
                for st in optimizer.state.values():
                    for k, v in st.items():
                        if torch.is_tensor(v) and v.is_cuda:
                            st[k] = v.to("cpu")
                            parked.append((st, k))
                if parked:
                    torch.cuda.empty_cache()
                    logger.info(f"[preview] {len(parked)} optimizer tensors parked on CPU for the preview")
            _previews(epoch)
        except NumericalError:
            raise
        except Exception as exc:
            previews_off[0] = True
            logger.warning(f"[previews] the epoch {epoch} preview failed ({type(exc).__name__}: {str(exc)[:200]}) - "
                           f"previews are off for the rest of this run; training continues", exc_info=True)
            gc.collect()
            torch.cuda.empty_cache()
        finally:
            from fizgig.training.epoch_safety import restore_all
            def restore_optimizer_tensor(st, k):
                st[k] = st[k].to(device)
            restore_all([("optimizer tensor", lambda st=st, k=k: restore_optimizer_tensor(st, k))
                         for st, k in parked])
            if _memory_cal_run is not None:
                _memory_cal_phases["preview"] = max(_memory_cal_phases.get("preview", 0.),
                    PREVIEW_PEAK_GB[0], torch.cuda.max_memory_reserved()/2**30)
                torch.cuda.reset_peak_memory_stats()
            elif desc.key == "krea2" and torch.cuda.is_available():
                # Sampling in the middle of an epoch must not become its training peak.
                torch.cuda.reset_peak_memory_stats()

    ov_cache = [None, None]                  # the override's prompts and their encoding, kept while they don't change

    def _preview_due(done):
        """This epoch previews, by the launch cadence or the live override's (the Samples tab, changed mid-run)."""
        every, until, after = sample_every_n_epochs, sample_until_epoch, sample_every_n_epochs_after
        ov = _read_sample_override(output_dir)
        if ov:
            every = ov["every"] if ov.get("every") else every
            until = ov["until"] if ov.get("until") is not None else until
            after = ov["after"] if ov.get("after") is not None else after
        return preview_due(done, every, until, after)
    speed_bad = [False]                      # the speed LoRA matched no layers: not tried again
    ck_tried = [None]                        # the preview checkpoint a live change last asked for
    compared = [0]                           # the helper's last Check picture request this run answered

    handoff_diagnostic = False

    def _previews(epoch):
        preview_dim, preview_alpha = (net.export_rank_alpha() if getattr(net, "stage_frozen_state", None) is not None
                                      else (network_dim, network_alpha))
        conds, w, h, sd, prompts = encoded, sample_width, sample_height, sample_seed, sample_prompts
        own_seeds = sample_prompt_seeds
        steps_now, cfg_now, ask_steps, ask_cfg = sample_steps, sample_cfg_scale, asked_steps, asked_cfg
        speed_now = speed_desc.settings if (speed_lora and speed_desc) else None
        base_strength = (speed_desc.strength if speed_lora_strength is None else speed_lora_strength) \
            if speed_now is not None else 0
        strength_now = base_strength
        ov = _read_sample_override(output_dir)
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
                sd, prompts, own_seeds = ov["seed"], list(ov["prompts"]), ov["prompt_seeds"]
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
            except NumericalError:
                raise
            except Exception:
                logger.exception("[sample override] could not encode the override prompt - using the configured ones")
                conds, w, h, sd, prompts = encoded, sample_width, sample_height, sample_seed, sample_prompts
                own_seeds = sample_prompt_seeds
        if not sd:          # seed 0 = a fresh random seed every preview round, as on the other trainers
            sd = random.randint(1, 2 ** 31 - 1)
        render_seed = round_seeds(sd, own_seeds, len(prompts or ())) if not slider else sd
        seed_fields = {"seed": sd, **({"prompt_seeds": render_seed} if isinstance(render_seed, list) else {})}
        if cfg_now and cfg_now > 1.0 and neg is None:
            # CFG asked for mid-run on a run that has no negative encoded (a CFG-free family): render without it
            logger.warning(f"[sample] CFG {cfg_now:g} needs a negative prompt this run did not encode - this preview "
                           "renders at CFG 1")
            cfg_now = 1.0
        _record_round(sample_dir, output_name, epoch, prompts)   # before any picture of this round appears
        nonlocal ckpt_previews
        on_ck = ckpt_previews is not None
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
            hp_ck = _helper_previews(output_dir) if not (handoff_diagnostic or ref_latents or finetune or calibration_active) else None
            pcf = desc.preview_checkpoint()
            if hp_ck and not hp_ck.get("compare") and pcf is not None:
                rd = os.path.join(output_dir, HELPER_ROUNDS, f"{epoch:06d}")
                try:
                    os.makedirs(rd, exist_ok=True)
                    if export_weights is not None:
                        export_weights.swap_in()
                    try:
                        net.save(os.path.join(rd, "lora.safetensors"), dtype=torch.bfloat16)   # as the checkpoint takes it
                    finally:
                        if export_weights is not None:
                            export_weights.swap_out()
                    cpu = lambda x: ({k: cpu(v) for k, v in x.items()} if isinstance(x, dict) else
                                     [cpu(v) for v in x] if isinstance(x, (list, tuple)) else
                                     x.detach().cpu() if torch.is_tensor(x) else x)
                    torch.save({"conds": cpu(conds), "neg": cpu(neg)}, os.path.join(rd, "conds.pt"))
                    job = {"family": desc.key, "epoch": epoch, "output_name": output_name, "prompts": list(prompts),
                           "conds": "conds.pt", "negative": (sample_negative or "") if neg is not None else None,
                           **seed_fields, "width": w, "height": h, "steps": ck_steps, "cfg": ck_cfg,
                           "turbo": strength_now if turbo_ck else 0.0, "look": 0.0, "strengths": [],
                           "checkpoint": {"pref_key": pcf[0].pref_key, "name": os.path.basename(ckpt_previews.path),
                                          "int8": bool(ckpt_previews.int8), "turbo": bool(turbo_ck)},
                           "network": {"dim": preview_dim, "alpha": preview_alpha, "type": network_type,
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
                except NumericalError:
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
                    neg=neg, width=w, height=h, seed=render_seed,
                    # the asked CFG, not the checkpoint's own: _render_previews reads CFG 1 as "the recipe's"
                    speed=speed_desc.settings if turbo_ck else dataclasses.replace(ck, cfg=ck_cfg),
                    swapped=bool(swp), refs=ref_latents)
            ckpt_previews.render(dit, net, export_weights, _ck_render)
            write_mode({"model": os.path.basename(ckpt_previews.path), "steps": ck_steps, "cfg": ck_cfg,
                        "turbo": speed_desc.name if turbo_ck else "", "strength": strength_now if turbo_ck else 0},
                       epoch)
            last_prompt[0] = prompts[-1] if prompts else None
            _record_prompts(sample_dir, output_name, epoch, prompts)
            return
        hp = _helper_previews(output_dir) if not (handoff_diagnostic or slider or ref_latents or finetune or calibration_active) else None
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
                if export_weights is not None:
                    export_weights.swap_in()
                try:
                    # exactly what trains; half the size (bf16) for a helper on a slow link (the lead measures it)
                    net.save(os.path.join(rd, "lora.safetensors"),
                             dtype=torch.bfloat16 if hp.get("dtype") == "bf16" else torch.float32)
                finally:
                    if export_weights is not None:
                        export_weights.swap_out()
                # the encoded prompts too: the helper needs no text encoder, and conditions exactly as here
                cpu = lambda x: ({k: cpu(v) for k, v in x.items()} if isinstance(x, dict) else
                                 [cpu(v) for v in x] if isinstance(x, (list, tuple)) else
                                 x.detach().cpu() if torch.is_tensor(x) else x)
                torch.save({"conds": cpu(conds), "neg": cpu(neg)}, os.path.join(rd, "conds.pt"))
                job = {"family": desc.key, "epoch": epoch, "output_name": output_name, "prompts": list(prompts),
                       "conds": "conds.pt",
                       "negative": (sample_negative or "") if neg is not None else None, **seed_fields,
                       "width": w, "height": h, "steps": steps_now, "cfg": cfg_now,
                       "turbo": strength_now if speed_now is not None else 0.0,
                       "look": (ls or preview_lora_strength) if look_on else 0.0,
                       "strengths": list(sample_strengths) if epoch > 0 else [],
                       "network": {"dim": preview_dim, "alpha": preview_alpha, "type": network_type,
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
            except NumericalError:
                raise
            except Exception:
                logger.warning("[sample] could not hand the previews to the helper - rendering them here",
                               exc_info=True)
                shutil.rmtree(rd, ignore_errors=True)
        local = _render_previews(driver, dit, net, vae, conds, sample_dir, epoch, output_name=output_name,
                         steps=steps_now, cfg=cfg_now, neg=neg, width=w, height=h,
                         seed=render_seed, ema=export_weights,
                         speed=speed_now, lowmem=lowmem,
                         swapped=bool(swapped), refs=ref_latents, slider=slider,
                         strengths=sample_strengths if epoch > 0 else (),   # before training the LoRA is all zero
                         look=(look_now := (_look_ready() if not ov or ov.get("look") is None   # as launched
                                            else ov["look"] != "" and _look_ready(ov["look"], ov.get("look_strength")))))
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
        vesper_payload = None
        if vesper_candidate:
            if mid is not None:
                raise RuntimeError("Vesper WIP supports epoch-boundary restore points only")
            from fizgig.training.vesper_checkpoint import selector_state
            vesper_payload = {"version": 1, "step": global_step, "counter": optimizer._step_count,
                              "selector": selector_state(driver) if selective_global_replay else None,
                              "training_method": vesper_method, "scales": list(optimizer._adapter_scales),
                              "magnitude_scale": optimizer.magnitude_scale}
        _live_schedule = _epoch_order.has_live_schedule(group) or _epoch_order.has_live_schedule(low_group)
        if mid is not None and (_live_schedule or (_reg_staged and not _staged_order)):
            # Do not publish a new checkpoint whose stage/pool sequence cannot be reconstructed.
            msg = ("live-admitted image pool" if _live_schedule else "legacy staged sampler") + " requires an epoch-boundary restore point"
            if required:
                raise RuntimeError(msg)
            logger.warning("[state] %s; retaining the prior valid restore point", msg)
            return False
        for attempt in (1, 2):
            try:
                _save_state(output_dir, output_name, net, optimizer, epoch=epoch, global_step=global_step,
                            arch_id=state_arch, ema=ema, folder_epoch=None if mid is None else epoch + 1,
                            calibration_path=calibration_file, training_generator=gen, vesper_payload=vesper_payload,
                            early_best_path=best_path if es is not None and es.best_saved else None,
                            extra={"learning_rate": box_learning_rate,
                                   "best_run_id": best_run_id,
                                   "best_checkpoint_clock": global_step + step_off + best_clock_offset,
                                   "ema_schedule": "short" if _short_ema else "fixed",
                                   "validation_cadence": validation_cadence.snapshot(),
                                   "validation_snapshot": {"token": validation_snapshot_token, "seg": validation_snapshot_segment}
                                   if validation_snapshot_token is not None else None,
                                   "validation_best": {"score": _meta_best[0], "epoch": _meta_best[1],
                                                       "seg": _meta_best_seg},
                                   **({"refined_int4_base": refined_base} if refined_base is not None else {}),
                                   **({"resolved_krea2_base": resolved_krea2_base} if resolved_krea2_base is not None else {}),
                                   **({"cache_model_shas": cache_model_shas} if cache_model_shas else {}),
                                   **({"smart_bucket_layout": smart_bucket_layout, "smart_bucket_plans": smart_bucket_plans}
                                      if smart_bucket_layout else {}),
                                   **({"background_kept": background_kept} if background_kept < 1 else {}),
                                   **({"krea2_native_gqa": True} if native_gqa else {}),
                                   **({"balance_bucket_mode": True, "balance_bucket_layout": balance_bucket_layout}
                                      if balance_bucket_mode else {}),
                                   "gradient_accumulation_steps": accum,
                                   "scheduler_steps": None if scheduler is None else int(scheduler.last_epoch),
                                   "scheduler_recipe": scheduler_recipe,
                                   **({"resolution_recipe": resolution_recipe, "stage_optimizer": switched_optimizer,
                                       "stage_ema": stage_ema_recipe, "stage_rank": stage_rank_recipe,
                                        "stage_setup_rows": resolution.get("setup_rows")}
                                      if resolution else {}),
                                   **({"stage_initial_optimizer": stage_initial_optimizer,
                                       "stage_active_optimizer": stage_active_optimizer}
                                      if stage_active_optimizer is not None else {}),
                                   **({"adaptive_lr_state": adaptive.state_dict()} if adaptive else {}),
                                   **({"vesper_adaptive_lr_on_val": bool(adaptive_lr_on_val)}
                                      if vesper_candidate and adaptive else {}),
                                   **({"mid_epoch": mid} if mid is not None else {}),
                                   **({"epoch_order": _order_contract} if _order_contract is not None and not _live_schedule else {}),
                                   **({"live_schedule_changed": True} if _live_schedule else {}),
                                   **({"regularisation_schedule": _reg_resume.snapshot(group, _reg_mode, reg_per_epoch,
                                                                                       low_group if low_loader is not None else None)}
                                      if _reg_capped else {}),
                                   **({"early_stop": es.state_dict()} if es is not None else {}),
                                   **({"batch_size": bsz} if bsz > 1 else {}),
                                   **({"selective_compensation": True} if selective_compensation else {}),
                                   **({"selective_global_replay": driver.selective_state_dict(include_anchors=not vesper_candidate)}
                                      if selective_global_replay else {}),
                                   # the pictures set aside for validation: a resume holds out the same ones
                                   **({"validation_holdout": {"paths": holdout_list["paths"],
                                                              "names": holdout_list.get("names") or []}}
                                      if holdout_list else {})})
                return True
            except NumericalError:
                raise  # numerical failure is not an intermittent disk error
            except (OSError, RuntimeError) as e:
                if attempt == 2 and required:
                    raise
                if attempt == 1:
                    what = f"epoch {epoch} resume state" if mid is None else "Save & stop restore point"
                    logger.warning(f"[state] saving the {what} failed ({e}) - trying again")
                    time.sleep(5)
                else:
                    # Staged publication preserves the previous valid restore point on write failure.
                    logger.warning(f"[state] the epoch {epoch} resume state could not be saved ({e}). Training "
                                   f"carries on and the epoch's LoRA is saved; only resuming from this epoch is "
                                   f"lost. Check free disk space, and keep the output folder out of OneDrive / "
                                   f"Dropbox sync: {output_dir}")
        return False

    if sample_at_first and start_epoch == 0:
        previews(ftr.epochs_done if ftr is not None else 0)
    elif (resolution and resume_state_dir and start_epoch > 0 and not resume_mid
          and encoded is not None and (stage_rank_transition or stage_optimizer_transition
               or any(start_epoch == sum(s["epochs"] for s in resolution["stages"][:i])
                      for i in range(1, len(resolution["stages"]))))):
        # Render before the next optimizer update. Keep this diagnostic separate
        # from the original epoch's samples and the normal sample gallery.
        _ordinary_sample_dir = sample_dir
        sample_dir = os.path.join(output_dir, "stage-handoff", f"epoch-{start_epoch:06d}", "sample")
        handoff_diagnostic = True
        logger.info("[resolution] Pre-update handoff sample at epoch %d -> %d; %s LR %.6g, rank %d, alpha %.6g",
                    start_epoch, start_epoch + 1, optimizer_type, optimizer_lr(optimizer), network_dim, network_alpha)
        try:
            os.makedirs(sample_dir, exist_ok=True)
            previews(start_epoch)
        finally:
            handoff_diagnostic = False
            sample_dir = _ordinary_sample_dir
            # A diagnostic preview failure must not disable ordinary previews.
            previews_off[0] = False

    # ---- train ----------------------------------------------------------------------------------
    gen = torch.Generator().manual_seed(seed + start_epoch)
    if resume_state_dir:
        saved_gen = meta.get("_training_generator_state")
        if saved_gen is not None and (int(meta.get("batch_size", 1)) == bsz or staged_clock):
            gen.set_state(saved_gen)
            logger.info("[resume] restored private training noise/timestep generator")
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
    # (buckets shuffle by seed + epoch). Versioned ordinary runs also reproduce sampler order.
    epoch_done = []
    resume_left = {}                 # the restore point's batches still to pass over: key -> [losses]
    _strict_prefix = bool(resume_mid and _ordered and _saved_order and _saved_order == _order_contract)
    _prefix = (resume_mid.get("batches") or []) if _strict_prefix else []
    if resume_mid and not _strict_prefix:
        logger.warning("[resume] legacy/staged sampler: matching completed batch keys, not exact batch-order continuation")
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
    from fizgig.training import phase_timing
    phase_steps = phase_timing.requested_steps() if desc.key == "krea2" and not finetune and not slider else 0
    phase_seen = 0
    if phase_steps:
        logger.info("[phase-timing] synchronized diagnostics enabled for first %d local batches; timing is intrusive", phase_steps)

    @training_activity(logger, "reclaim")
    def _reclaim_vram(why, manual=False):
        _tr = time.time()
        try:
            res = vram_reclaim.reclaim(modules=(dit, net), optimizers=(optimizer,),
                                       extra=(ema.shadow,) if ema is not None else (), device=device)
            say(logger, vram_reclaim.describe(res))
            logger.debug(f"[vram] reclaim ({why}) at step {global_step}: {res}")
        except vram_reclaim.ReclaimRestoreError:
            # A partial restoration is unsafe: never perform another optimizer step.
            say(logger, "[vram] Reclaim could not restore training state; stopping safely")
            logger.exception("VRAM reclaim restoration failed")
            raise
        except Exception as _e:              # staging failed, but all moved tensors were restored
            say(logger, f"[vram] Reclaim failed ({_e}); training goes on as it was.", logging.WARNING)
            step_clock["reclaim_failed"] = True
        else:
            step_clock["reclaim_failed"] = False
            if auto_swap is not None:
                auto_swap.reclaimed()
        if vram_watch is not None:
            vram_watch.reclaimed(manual=manual)
        step_clock["dirty"] = True
        progress.start_t += time.time() - _tr    # the bar's rate stays the training's
    # a test setting, ignored unless set: FIZGIG_TEST_VRAM_CAP_GB caps this process's VRAM (a real CUDA out-of-memory
    # where Windows would otherwise spill into shared memory), from step FIZGIG_TEST_VRAM_CAP_AT_STEP (default 0)
    test_cap = _test_vram_cap(device)
    progress = tqdm(total=step_off + (total_steps if crop_clock else stage_clock_offset + steps_per_epoch * max_train_epochs), initial=step_off + global_step,
                    desc="steps", smoothing=0)
    between = [None]          # when the last epoch's steps ended: the time until the next epoch's is left out of s/it
    dit.train()
    pending = 0                            # micro-batches backpropagated since the last optimizer step
    _batched_krea = desc.key == "krea2" and bsz > 1 and (global_replay or refined_base is not None)
    # Standard batched objectives are means too. Sum retained-image contributions
    # across variable-sized microbatches, then divide once before clipping.
    _image_accum = (bsz > 1 and accum > 1 and not _batched_krea and not slider
                    and not dop and not getattr(driver, "manual_loss_backward", False))
    _window_images = 0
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

    @training_activity(logger, "helper")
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
            if ema is not None:
                ema.sync()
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
    zero_grad_streak = [0]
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
        if desc.key == "krea2" and ftr is None and global_replay and not slider:
            zero_grad_streak[0] = zero_grad_streak[0] + 1 if gn == 0.0 else 0
            if zero_grad_streak[0] >= 8:
                raise NumericalError("[numerical safety] eight consecutive zero-gradient replay updates; "
                                     "check the adapter, base and replay state; training stopped")
        if clip:
            adaptive.record_clip(gn, max_grad_norm)

    def _update():
        nonlocal pending, _window_images
        if sf_weights is not None:
            sf_weights.assert_raw()
        if _batched_krea or _image_accum:
            if _window_images <= 0:
                raise RuntimeError("Batched update has no retained images")
            if accum > 1:
                for p in params:
                    if p.grad is not None:
                        p.grad.div_(_window_images)
            _window_images = 0
        if ftr is not None and ftr.fused is not None:
            pending = 0                    # every parameter already stepped from its own gradient hook
            lr_acc.clear()
            return
        # All ordinary backwards divide by accum. Correct a short window
        # before clipping or scoring, except replay's already normalized
        # retained-image sums and slider's separately managed backwards.
        if not (_batched_krea or _image_accum) and not slider and 0 < pending < accum:
            scale = accum / pending
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(scale)
        pre = checked_clip_grad_norm(params, max_grad_norm, f"step {global_step + 1}")
        if max_grad_norm:
            _later(_gn_done, gn=pre, clip=bool(adaptive is not None and adaptive.clip_signal))   # read next step
        m = sum(lr_acc) / len(lr_acc) if lr_acc else 1.0
        lr_acc.clear()
        if owns_its_rate(optimizer) and not _polora:
            m = 1.0                        # Automagic v3 / Prodigy owns the rate (PoLoRA's per-image LR scales it)
        if m != 1.0:                       # the window's mean, composed into the LR for this step only (never the loss:
            held = [g["lr"] for g in optimizer.param_groups]        # Adam is invariant to a constant on the gradient)
            for g in optimizer.param_groups:
                g["lr"] = g["lr"] * m
        selective_snapshot = driver.selective_snapshot_before_step() if selective_global_replay else None
        if vesper_candidate and selective_global_replay and driver.selective_probe_due:
            vesper.validate_fast_probe(selective_snapshot, driver._selective_optimizer_steps + 1,
                                       prior=driver._selective_scores, allow_unscored=True)
        if selective_compensation:
            scale = driver.selective_learning_multiplier()
            optimizer.step(learning_multiplier=scale)
            logger.debug("[selective-compensation] update %d learning multiplier %.6f", global_step + 1, scale)
        else:
            optimizer.step()
        if selective_global_replay:
            selective_status = driver.finish_selective_optimizer_step(selective_snapshot)
            if selective_status is not None:
                if selective_status["kind"] == "probe":
                    skipped = selective_status["total"] - selective_status["active"]
                    if selective_compensation:
                        from fizgig.training.selective_compensation import active_count_multiplier
                        logger.info("[selective-compensation] selected %d/%d blocks; nominal learning multiplier %.6f between probes",
                                    selective_status["active"], selective_status["total"],
                                    active_count_multiplier(selective_status["active"], selective_status["total"]))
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
        if ftr is None:
            if isinstance(net, FamilyLoRA):
                net.require_training_health(f"after optimizer at step {global_step + 1}")
            else:
                require_finite_tensors(enumerate(params), f"adapter after optimizer at step {global_step + 1}")
        # Shared runs use the full dataset's logical accumulation clock, not
        # this device's independent optimizer update count.
        if scheduler is not None and not catching[0] and share_now[0] is None:
            scheduler.step()
        if ema is not None:
            ema.update()                   # after the clipped step, so the average tracks what was applied
        pending = 0

    @training_activity(logger, "final-save")
    def _early_final(final, epoch):
        """Early stop: the best check's LoRA becomes the final one (name.safetensors). The normal saves stay; the
        stop's own epoch is left unnumbered when it stopped inside it (every-N-steps checks)."""
        whole = not stop_mid[0]                     # stopped at an epoch's end, its saves made
        if es.best_saved:
            from fizgig.training.best_checkpoint import install_checkpoint
            from fizgig.training.early_stop import owned_best_path
            best_path = owned_best_path(output_dir, output_name, best_run_id, es.best_token)
            if not best_path or not os.path.isfile(best_path):
                raise RuntimeError("[early stop] run-owned best weights are missing; final output was not replaced")
            install_checkpoint(final, lambda tmp: shutil.copyfile(best_path, tmp))
            logger.info(f"[early stop] Final LoRA = best validation, step {es.best_step} (epoch {es.best_epoch}): "
                        f"{os.path.basename(final)}")
        else:
            save_lora(final, epoch + 1)
            logger.warning("[early stop] the best LoRA wasn't kept, so the final LoRA is the last weights")
        if save_state_on_train_end or (vesper_candidate and save_state):
            state(epoch + 1) if whole else state(epoch, mid=_mid_point(epoch))
        if ema is not None:
            ema.close()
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
        elif vesper_candidate:
            why = "Vesper WIP requires an epoch-boundary restore point"
        elif optimizer is None:
            why = "this run has no optimizer state to save mid-epoch"
        elif _epoch_order.has_live_schedule(group) or _epoch_order.has_live_schedule(low_group):
            why = "the live-admitted image pool needs an epoch-boundary restore point"
        elif _reg_staged and not _staged_order:
            why = "the legacy staged sampler needs an epoch-boundary restore point"
        else:
            _flush()                        # the last step's loss, so the restore point records it
            mid = _mid_point(epoch)
            steplog.flush()
            if validator is not None:
                validator.save()
            _tp = time.time()
            try:
                ok = state(epoch, required=True, mid=mid)
            except NumericalError:
                raise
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
                  and (ep >= 1 or _sizes <= 1 or not active_block_compile()))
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
                           if active_block_compile() and _sizes > 1 else
                           ", compiles the blocks" if active_block_compile() else "")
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
            from fizgig.training.best_checkpoint import run_metadata_path
            validator.snapshot_owner = best_run_id
            # Check selected latent-cache identity. Captions intentionally stay frozen
            # across a genuine continuation.
            _val_items = {str(it.item_key): it for ds in getattr(group, "datasets", [])
                          for b in getattr(getattr(ds, "batch_manager", None), "buckets", {}).values() for it in b}
            _val_items.update({k: it for k, (_, it) in val_held.items()})
            _identity = []
            for k in validator.wanted:
                p = getattr(_val_items.get(k), "latent_cache_path", None)
                try:
                    st = os.stat(p)
                    _identity.append((k, os.path.realpath(p), st.st_size, st.st_mtime_ns))
                except (OSError, TypeError):
                    _identity.append((k, str(p), None, None))
            validator.snapshot_identity = _identity
            _prior = resume_validation_snapshot if isinstance(resume_validation_snapshot, dict) else {}
            _token = _prior.get("token")
            _prior_seg = _prior.get("seg", 0)
            _prior_seg = _prior_seg if type(_prior_seg) is int and _prior_seg >= 0 else 0
            _vs = "none"
            _vsnap = os.path.join(output_dir, f".fizgig_val_{output_name}.pt")
            if (resume_state_dir and isinstance(_token, str) and len(_token) == 32
                    and all(c in "0123456789abcdef" for c in _token)):
                _vs = validator.restore(run_metadata_path(_vsnap, best_run_id + ":" + _token))
            if _vs == "kept" and validator.seg != _prior_seg:
                validator.batches, validator._saved, _vs = {}, False, "changed"
            if _vs == "kept":
                validation_snapshot_token = _token
                logger.info("[validation] Resumed with the same validation images and captions as before.")
                if isinstance(resume_validation_best, dict) and resume_validation_best.get("seg") == validator.seg:
                    _meta_best[:] = [resume_validation_best.get("score"), resume_validation_best.get("epoch")]
                    _meta_best_seg = validator.seg
            else:
                validation_snapshot_token = uuid.uuid4().hex
                validator.snapshot_path = run_metadata_path(_vsnap, best_run_id + ":" + validation_snapshot_token)
                if resume_state_dir:
                    validator.seg = max(validator.seg, _prior_seg + 1)
                    say(logger, "[validation] Original validation snapshot unavailable or changed; starting a new "
                                f"section from epoch {start_epoch + 1}.")
            validation_snapshot_segment = validator.seg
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
    best_path = None
    from fizgig.training.early_stop import BestRetention
    best_retention = BestRetention(output_dir, output_name, best_run_id)
    best_tracker = None
    best_auto_path = best_auto_meta = ""
    best_auto_previous = None
    from fizgig.training.update_cadence import ValidationCadence
    validation_cadence = ValidationCadence(validation_every_steps, global_step, resume_validation_cadence)
    if best_checkpoint_mode != "off":
        if ftr is not None or slider or share_worker or (best_checkpoint_mode == "validation" and validator is None):
            logger.warning("[best checkpoint] unavailable for this run (fine-tune, slider, share worker "
                           "or fixed validation not ready); ordinary checkpoints are unchanged")
        else:
            from fizgig.training.best_checkpoint import (
                RollingBest, previous_checkpoint, existing_run_metadata, run_metadata_path,
            )
            best_tracker = RollingBest(best_checkpoint_mode, window=best_checkpoint_window,
                                       cooldown=best_checkpoint_cooldown, min_delta=best_checkpoint_min_delta)
            best_tracker.clock_offset = best_clock_offset
            suffix = "train" if best_checkpoint_mode == "train" else "val"
            best_auto_path = os.path.join(output_dir, f"{output_name}-best-{suffix}.safetensors")
            shared_meta = os.path.join(output_dir, f".{output_name}-best-{suffix}.json")
            best_auto_meta = run_metadata_path(shared_meta, best_run_id)
            restore_meta = existing_run_metadata(shared_meta, best_run_id)
            if resume_state_dir:
                best_auto_previous = previous_checkpoint(best_auto_path, restore_meta, best_checkpoint_mode,
                                                         run_id=best_run_id)
            if resume_state_dir and best_tracker.restore(restore_meta, run_id=best_run_id,
                                                          checkpoint_exists=best_auto_previous is not None):
                logger.info(f"[best checkpoint] resumed best {best_tracker.best:.5f} at step {best_tracker.step}")
            logger.info(f"[best checkpoint] on: {best_checkpoint_mode}, min improvement "
                        f"{best_tracker.min_delta * 100:g}%, at least {best_tracker.cooldown} steps between "
                        f"saves -> {os.path.splitext(os.path.basename(best_auto_path))[0]}-stepNNNNNNN.safetensors")
    if validation_early_stop and validator is None:
        logger.info("[early stop] off: it needs Image Validation, which this run doesn't have")
    elif validation_early_stop:
        from fizgig.training.early_stop import EarlyStop
        es = EarlyStop(validation_patience, validation_min_delta)
        if isinstance(resume_es, dict) and _vs == "kept":
            continuing = not es.load_state_dict(resume_es)
            if es.best_saved and es.seg == validator.seg:
                es.best_token, best_path = best_retention.restore(resume_state_dir, es.best_token,
                                                                 embedded=resume_es_embedded)
            if not es.best_saved or es.seg != validator.seg or not best_path or not os.path.isfile(best_path):
                es = EarlyStop(validation_patience, validation_min_delta)
                best_path = None
                logger.warning("[early stop] prior best weights could not be verified; establishing a new best")
            elif continuing:
                logger.info("[early stop] continuing after an early stop: counting afresh from the best so far")
        logger.info(f"[early stop] on: stops after {es.patience} checks without a better validation loss. "
                    "The best check's LoRA is kept in a run-owned checkpoint.")
    stop_now = [False]                # early stop: validation stopped improving, the run finishes
    stop_mid = [False]                # ... inside an epoch (a check every N steps): that epoch isn't whole

    def _publish_stop(epoch_no, *, epoch_finished=False):
        from fizgig.training.early_stop import stop_at_boundary
        if es is None or not es.stopped or stop_now[0]:
            return
        if not stop_at_boundary(epoch_only=vesper_candidate, epoch_finished=epoch_finished):
            logger.info("[early stop] patience reached; completing the epoch for Vesper continuation")
            return
        stop_now[0] = True
        steplog.add_stop(step_off + global_step, epoch_no, es.best_step, es.best_epoch, es.best)
        logger.info(f"[early stop] no better for {es.patience} checks: stopping at step {step_off + global_step}. "
                    f"Best was step {es.best_step} (epoch {es.best_epoch}), {es.best:.5f}")

    def _share_unsettled():
        return share_worker is not None or (share_now[0] is not None and not share_now[0].get("settled"))

    last_val = [None]                 # the latest validation loss, not yet seen by adaptive LR
    from fizgig.training import slow_step as _slow_step
    slow_watch = _slow_step.SlowStepWatch(max(0, blocks_to_swap) if swapped else 0,
                                          driver.max_blocks_to_swap() if desc.streams_blocks(precision) else 0)
    _pressure_watch = (_slow_step.AllocatorPressureWatch(torch.cuda.get_device_properties(device).total_memory/2**30,
        bsz, max(0, blocks_to_swap) if swapped else 0,
        driver.max_blocks_to_swap() if desc.streams_blocks(precision) else 0) if torch.cuda.is_available() and torch.device(device).type == "cuda" else None)

    def _val_run():
        """A validation check; its time per forward pass sets what a training step should take (slow_step)."""
        from fizgig.training.val_loss import run_or_skip
        if sf_weights is not None:
            with sf_weights.averaged():
                out = run_or_skip(validator, driver, dit, device, net, swapped=bool(swapped))
        else:
            out = run_or_skip(validator, driver, dit, device, net, swapped=bool(swapped))
        if out[0] is not None:
            slow_watch.set_pass(out[0][2], len(validator.batches) * len(validator.ts))
        return out

    def _handoff_report(phase, stage, result, groups):
        v, per_t, seconds = result
        require_finite_score(v, "stage handoff validation " + phase)
        steplog.add_handoff_validation(step_off + global_step, stage, phase, v, per_t, groups,
                                      snapshot=validation_snapshot_token, seg=validator.seg)
        logger.info("[validation-handoff] stage %d %s · step %d · loss %.6f · snapshot %s · segment %d",
                    stage, phase, step_off + global_step, v, validation_snapshot_token, validator.seg)

    def _handoff_probe(phase, stage, weights=None):
        # Diagnostic only: no Adaptive LR, early stop, best checkpoint or image loss updates.
        if validator is None or not validator.ready or not validation_snapshot_token or _share_unsettled():
            return
        from fizgig.training.epoch_safety import restore_all
        old_groups = validator.last_groups
        try:
            if weights is not None:
                weights.swap_in()
            try:
                result = validator.run(driver, dit, device, net, swapped=bool(swapped))
                if result is not None:
                    _handoff_report(phase, stage, result, validator.last_groups)
            finally:
                if weights is not None:
                    restore_all([("handoff evaluation weights", weights.swap_out)])
        except NumericalError:
            raise
        except Exception:
            logger.warning("[validation-handoff] optional %s probe unavailable", phase, exc_info=True)
        finally:
            validator.last_groups = old_groups

    def _save_best_auto(score, epoch_no, *, seg=None):
        """Save at *current* optimizer weights, never an earlier step reconstructed later."""
        nonlocal best_auto_previous
        if best_tracker is None or score is None or _share_unsettled():
            return False
        from fizgig.training.best_checkpoint import publish
        saved_step = step_off + global_step
        t0_best = time.time()
        try:
            path = publish(best_tracker, best_auto_path, best_auto_meta, score=score,
                           step=saved_step, epoch=epoch_no, seg=seg, run_id=best_run_id,
                           write=lambda tmp: save_lora(tmp, epoch_no))
        except NumericalError:
            raise
        except (OSError, RuntimeError) as exc:
            logger.warning(f"[best checkpoint] publication failed ({exc}); keeping the previous best")
            return False
        finally:
            progress.start_t += time.time() - t0_best
        if best_auto_previous and best_auto_previous != path:
            try:
                os.remove(best_auto_previous)
            except FileNotFoundError:
                pass
            except OSError as exc:
                logger.warning(f"[best checkpoint] couldn't remove prior best ({exc})")
        best_auto_previous = path
        logger.info(f"[best checkpoint] new {best_checkpoint_mode} best {score:.6f} at step "
                    f"{saved_step} (epoch {epoch_no}): {os.path.basename(path)}")
        return True

    def _validate(epoch_no):
        nonlocal validator, best_path, _meta_best_seg
        if validator is None or not validator.batches or _share_unsettled():
            return
        if auto_swap is not None:
            auto_swap.preview()
        _tv = time.time()
        from fizgig.training.val_loss import run_or_skip
        if _memory_cal_run is not None:
            _train_peak[0] = max(_train_peak[0], torch.cuda.max_memory_reserved()/2**30)
            torch.cuda.reset_peak_memory_stats()
        try:      # a failed check is never fatal: one console line, the details in the log, no more checks this run
            if sf_weights is not None:
                with sf_weights.averaged():
                    r, failed = run_or_skip(validator, driver, dit, device, net, swapped=bool(swapped))
            else:
                r, failed = run_or_skip(validator, driver, dit, device, net, swapped=bool(swapped))
            if r is not None:       # its time per forward pass: what a training step should take (slow_step)
                slow_watch.set_pass(r[2], len(validator.batches) * len(validator.ts))
        finally:
            if _memory_cal_run is not None:
                _memory_cal_phases["validation"] = max(_memory_cal_phases.get("validation", 0.),
                    torch.cuda.max_memory_reserved()/2**30)
                torch.cuda.reset_peak_memory_stats()
            progress.start_t += time.time() - _tv       # the bar's s/it is training speed
        if failed:
            validator = None
        if r is None:
            return
        v, per_t, sec = r
        require_finite_score(v, f"validation loss at step {global_step}")
        last_val[0] = v                   # adaptive LR judges on it at this epoch's end
        if _meta_best_seg != validator.seg or _meta_best[0] is None or v < _meta_best[0]:
            _meta_best[0], _meta_best[1], _meta_best_seg = v, epoch_no, validator.seg
        steplog.add_validation(step_off + global_step, epoch_no, v, per_t, sec, seg=validator.seg,
                               groups=getattr(validator, "last_groups", None))
        logger.info(f"[validation] step {step_off + global_step} (epoch {epoch_no}): loss {v:.5f}  "
                    f"[{', '.join(f't{t:.2f} {x:.4f}' for t, x in zip(validator.ts, per_t))}]  "
                    f"{_groups_text(validator)}{len(validator.batches)} image(s), {sec:.1f}s")
        if best_tracker is not None and best_checkpoint_mode == "validation":
            score = best_tracker.validation(v, step_off + global_step, seg=validator.seg)
            if score is not None:
                _save_best_auto(score, epoch_no, seg=validator.seg)
        if es is None or es.stopped:
            return
        prior_es = es.state_dict()
        verdict = es.observe(v, step_off + global_step, epoch_no, seg=validator.seg)
        if verdict == "best":
            _tb = time.time()
            try:
                es.best_token, best_path = best_retention.keep(lambda tmp: save_lora(tmp, epoch_no))
                es.best_saved = True
                best_retention.prune(es.best_token)
            except NumericalError:
                raise
            except (OSError, RuntimeError) as e:
                es.load_state_dict(prior_es)
                logger.warning(f"[early stop] couldn't keep the best LoRA ({e}); training goes on")
                return
            finally:
                progress.start_t += time.time() - _tb
            logger.info(f"[early stop] best so far: {v:.5f} at step {es.best_step}")
        elif verdict == "wait":
            logger.info(f"[early stop] no better for {es.bad}/{es.patience} checks (best {es.best:.5f} at step "
                        f"{es.best_step})")
        else:
            _publish_stop(epoch_no)

    def _completed_update(epoch_no, *, combined=False):
        """Observe settled weights; helper-local and recovery updates defer observation."""
        if _share_unsettled():
            return
        if (not combined and best_tracker is not None and best_checkpoint_mode == "train"
                and len(best_tracker.values) >= best_tracker.window - 1
                and best_tracker.cooldown_elapsed(step_off + global_step)):
            _flush()
            score = best_tracker.training_candidate(step_off + global_step)
            if score is not None:
                _save_best_auto(score, epoch_no)
        if validator is not None and validation_cadence.due(global_step, validator.ready):
            validation_cadence.served(global_step)
            _validate(epoch_no)
            step_clock["dirty"] = True

    share_off_said = [False]
    catching = [False]       # training a round's images the helper didn't bring back (counted once already)

    def _shared_scheduler_boundary(i):
        """Advance the full-dataset clock once per logical accumulation window.

        Each device still accumulates its own gradients and takes its own optimizer
        steps. The last local partial window must use the epoch's final LR before
        advancing the clock. Missing-helper catch-up is already counted and must
        never advance it a second time.
        """
        if scheduler is None or share_now[0] is None or catching[0]:
            return
        last = i + 1 == steps_per_epoch
        if not last and (i + 1) % accum:
            return
        if last and pending:
            _update()
        # A virtual boundary can precede this device's first actual optimizer
        # step when the other device owns the first window. That is intentional.
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"Detected call of `lr_scheduler\.step\(\)` before")
            scheduler.step()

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
        if _order_gen is not None:
            _epoch_order.generator_for_epoch(_order_gen, seed, epoch)
        if _low_order_gen is not None:
            _epoch_order.start_low_epoch(_low_order_gen, seed, epoch)
            low_iter[0] = None  # each versioned stage epoch begins its own reproducible low stream
        if crop_batched:
            for i, entry in enumerate(crop_batch_plan):
                yield i, staging.read_batched_crop(entry, current_stage["mp"]), None
            return
        if additive_rare:
            crop_view = f"crop-{current_stage['mp']:g}"
            extras = rare_exposures.get(crop_view, ())
            protected = {source for source, _ in extras}
            slots = staging.interleave_rare_crops(base_steps_per_epoch, extras, epoch, seed)
            base_iter = iter(loader)
            base_i = 0
            for i, slot in enumerate(slots):
                if slot is not None:
                    key, crop_key = slot
                    manager, index = view_indices[crop_view][crop_key]
                    manager.epoch = epoch + 1
                    batch = dict(manager[index], item_keys=[key], _resolution_crop_key=crop_key)
                    if concept_watch is not None:
                        kind = "crop" if crop_key == key else "crop:" + crop_key
                        batch["_concept_view"] = (str(key), kind, float(current_stage["mp"]))
                else:
                    batch = next(base_iter)
                    key = batch["item_keys"][0]
                    view = staging.select_view(resolution, current_stage, epoch, base_i, seed)
                    base_i += 1
                    if key in protected and view and view.startswith("crop-"):
                        view = (f"whole-{current_stage['mp']:g}"
                                if current_stage["mp"] != resolution["stages"][0]["mp"] else None)
                    if not key.startswith("reg:"):
                        if view:
                            if key not in view_indices[view]:
                                raise ValueError(f"Missing {view} cache for {key}. Rebuild the dataset cache.")
                            manager, index = view_indices[view][key]
                            manager.epoch = epoch + 1
                            batch = manager[index]
                        if concept_watch is not None:
                            kind, mp = (view or f"whole-{resolution['stages'][0]['mp']:g}").split("-", 1)
                            batch = dict(batch, _concept_view=(str(key), kind, float(mp)))
                yield i, batch, None
            return
        for i, batch in enumerate(loader):
            # the step's size from the epoch and the step, so a resumed run draws the same
            if low and random.Random((epoch + 1) * 100003 + i).random() < low:
                batch = _low_batch()
                if _low_order_gen is not None:
                    batch = _epoch_order.mark_low_batch(batch)
            if resolution:
                view = staging.select_view(resolution, current_stage, epoch, i, seed)
                key = batch["item_keys"][0]
                crop_key = key
                if view and not key.startswith("reg:"):
                    if view.startswith("crop-"):
                        crop_key = staging.rotated_crop_key(crop_variants, view, key, epoch, seed)
                    if crop_key not in view_indices[view]:
                        raise ValueError(f"Missing {view} cache for {crop_key}. Rebuild the dataset cache.")
                    manager, index = view_indices[view][crop_key]
                    manager.epoch = epoch + 1
                    batch = manager[index]
                    if crop_key != key:
                        # Keep the source identity for per-image LR and source counts;
                        # retain the exact view key for resume and concept attribution.
                        batch = dict(batch, item_keys=[key], _resolution_crop_key=crop_key)
                if concept_watch is not None and not key.startswith("reg:"):
                    name = view or f"whole-{resolution['stages'][0]['mp']:g}"
                    kind, mp = name.split("-", 1)
                    if crop_key != key:
                        kind = "crop:" + crop_key
                    batch = dict(batch, _concept_view=(str(key), kind, float(mp)))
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
        end_index = scheduler.last_epoch if scheduler is not None else None
        round_end_lrs = [g["lr"] for g in optimizer.param_groups] if end_index is not None else []
        try:
            for ep in missed:
                only = _share_split(seed, ep, _share_keys, sn["frac"])
                logger.info(f"[share] epoch {ep}: training {sn['name']}'s {len(only)} images here")
                for i, batch in enumerate(loader):
                    if str((batch.get("item_keys") or [""])[0]) in only:
                        if end_index is not None:
                            # Reuse the rate for this missed logical window. The last
                            # microbatch in a local accumulation group determines its
                            # update rate. Never rewind/advance the scheduler itself;
                            # its current terminal rate can be zero.
                            index = max(0, end_index - (sn["last"] - ep + 1) * updates_per_epoch
                                        + i // accum)
                            for group, base, schedule in zip(optimizer.param_groups, scheduler.base_lrs,
                                                             scheduler.lr_lambdas):
                                group["lr"] = base * schedule(index)
                        yield i, batch, only
                        global_step, progress.n = gs0, n0      # the bar and the epoch shown stay where they are
            if pending:
                _update()
        finally:
            if end_index is not None:
                for group, lr in zip(optimizer.param_groups, round_end_lrs):
                    group["lr"] = lr
            catching[0] = False
            global_step = gs0              # those steps were counted when they were skipped
            progress.n = n0
            progress.refresh()

    def _share_ok():
        if sf_weights is not None:
            return False
        # gradient_checkpointing off (or partly): a big card planned this run without it, and a helper trains with it - the halves
        # would differ, so no share (set a helper to share before the run starts and it keeps checkpointing)
        return (not crop_clock and background_kept >= 1 and not (slider or ftr is not None or dop_cond or balance_bucket_mode) and watch.watch is None and optimizer is not None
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
    handoff_stage = (next((i + 1 for i in range(1, len(resolution["stages"]))
                           if start_epoch == sum(s["epochs"] for s in resolution["stages"][:i])), None)
                     if resolution and resume_state_dir and not resume_mid else None)
    post_phase = "frozen" if stage_rank_transition else "post_handoff"
    if validator is not None and not share_worker and (not resume_state_dir or (adaptive and adaptive.best_val is None)):
        _baseline(validator, adaptive if adaptive_lr_on_val else None, getattr(group, "datasets", []), steplog,
                  step_off + global_step, start_epoch, _val_run, stage_baseline=handoff_stage is not None,
                  report=(lambda result, groups: _handoff_report(post_phase, handoff_stage, result, groups))
                  if handoff_stage is not None else None)
    elif handoff_stage is not None:
        _handoff_probe(post_phase, handoff_stage, sf_weights)
    prior = _MaskPrior(driver, dit, net, mask_prior, swapped) if mask_prior else None
    # the CPU / GPU / disk readout (training/perf_watch.py): sampled on its own thread from here; train_family ends it
    from fizgig.training import perf_watch as _perf_watch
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
                    maps.capture(0, driver, dit, net, device, swapped=bool(swapped), ema=export_weights)
            else:
                logger.info("[maps] training maps: no picture could be read from the cache - off for this run")
                maps = None
    # Setup can consume global randomness after _load_state. Restore it at the training boundary.
    _resume_rng = (meta.get("_global_rng_state") if resume_state_dir and meta.get("own_state")
                   and saved_batch_size == bsz and (not meta.get("fresh_optimizer") or stage_rank_transition
                                                    or stage_optimizer_transition) else None)
    if _resume_rng is not None:
        from fizgig.training.state_safety import restore_global_rng
        restore_global_rng(_resume_rng)
    # Replay deterministic skipped batches; restore before FETCHING the first new batch,
    # so any real epoch transition during that fetch is preserved. Reference reads remain best effort.
    _prefix_rng = (_resume_rng if _strict_prefix and not _prefetch.reads_draw_global_random(group)
                   and (low_group is None or not _prefetch.reads_draw_global_random(low_group)) else None)
    for epoch in (_worker_epochs() if share_worker else range(start_epoch, max_train_epochs)):
        if resolution:
            # An edit is a request, not a mutation of an active stage. The trainer
            # owns the epoch boundary and independently revalidates every request.
            edit_accepted = False
            request_path = os.path.join(output_dir, stage_runtime.REQUEST)
            try:
                with open(request_path, encoding="utf-8") as handle:
                    stage_request = json.load(handle)
            except (OSError, ValueError):
                stage_request = None
            if isinstance(stage_request, dict) and stage_request.get("id") != stage_request_seen:
                stage_request_seen = stage_request.get("id")
                ack = {"id": stage_request_seen}
                try:
                    if lr_scheduler != "constant":
                        raise ValueError("Live edits require constant or Adaptive LR.")
                    request_values = stage_request["values"]
                    proposed = staging.explicit_schedule(request_values)
                    staging.validate_optimizer_stages(request_values, proposed, on_demand=bool(resolution.get("on_demand")))
                    revised = stage_runtime.validate_future(resolution["stages"], proposed, completed=epoch,
                        mid_epoch=bool(epoch == start_epoch and resume_mid),
                        available=None if resolution.get("on_demand") else view_indices,
                        crops=bool(resolution["percent"] or additive_rare))
                    edit_accepted = True
                    previous_stage_count = len(resolution["stages"])
                    resolution["stages"] = revised
                    resolution["setup_rows"] = [dict(row) for row in request_values[staging.PLAN_KEY]]
                    resolution_recipe = dict(resolution_recipe, stages=revised)
                    ack.update(ok=True, rows=request_values[staging.PLAN_KEY],
                               previous_stage_count=previous_stage_count, stage_count=len(revised),
                               total_epochs=sum(s["epochs"] for s in revised))
                except (KeyError, TypeError, ValueError, OverflowError) as exc:
                    ack.update(ok=False, error=str(exc))
                print("[resolution-edit] " + json.dumps(ack), flush=True)
            number, current_stage = staging.at_epoch(resolution["stages"], epoch)
            if _stage_memory.get("stage") != number+1:
                _stage_memory.clear()
                _stage_memory.update(stage=number+1, nominal_mp=float(current_stage["mp"]),
                                     reserved=0., allocated=0., min_mp=float("inf"), max_mp=0.)
                PREVIEW_PEAK_GB[0] = 0.
            target_batch = stage_runtime.batch_at(resolution["stages"], number, resolution.get("initial_batch", 1))
            batch_changed = target_batch != bsz or (bsz > 1 and current_stage["mp"] != resolution.get("primary_mp"))
            needs_crops = bool(resolution["percent"] or additive_rare)
            required = ({f"crop-{current_stage['mp']:g}"} if needs_crops else set()) if target_batch > 1 else (
                stage_runtime.required_views(resolution["stages"], current_stage, crops=needs_crops))
            missing = required - view_indices.keys()
            ema_changed = bool(stage_ema_recipe is not None and
                               stage_runtime.ema_at(resolution["stages"], number,
                                                    resolution["initial_ema"]) != stage_ema_recipe)
            rank_changed = bool(stage_rank_recipe is not None and
                                stage_runtime.rank_at(resolution["stages"], number,
                                                      resolution["initial_rank"]) != stage_rank_recipe)
            optimizer_changed = (stage_active_optimizer is not None and
                staging.optimizer_at(resolution["stages"], number, stage_initial_optimizer) != stage_active_optimizer)
            if missing or ema_changed or rank_changed or batch_changed or optimizer_changed:
                # Release the GPU completely before the web runner launches its
                # cache subprocesses. No weights, moments or RNG are carried by
                # an in-memory side channel: the native checkpoint is authoritative.
                if (not resolution.get("on_demand") or epoch <= 0 or
                        (epoch == start_epoch and (resume_mid or not edit_accepted))):
                    raise RuntimeError("Stage transition plan incomplete: " +
                                       (", ".join(sorted(missing)) if missing else "optimizer/EMA/rank/batch recipe"))
                if number > 0 and epoch == sum(s["epochs"] for s in resolution["stages"][:number]):
                    _handoff_probe("raw", number + 1)
                    if export_weights is not None:
                        _handoff_probe("ema" if ema is not None and sf_weights is None else "schedule_free",
                                       number + 1, export_weights)
                if not state(epoch, required=True):
                    raise RuntimeError("Cannot save the resolution handoff checkpoint.")
                progress.close()
                print("[resolution-handoff] " + json.dumps(dict(epoch=epoch, missing=sorted(missing),
                      ema_changed=ema_changed, rank_changed=rank_changed, batch_changed=batch_changed,
                      optimizer_changed=optimizer_changed)), flush=True)
                sys.exit(0)
            want = current_stage["optimizer"].lower().replace("-", "_")
            target_lr = current_stage.get("lr", .02 if want == "polaris_me" else .00045)
            target_args = current_stage.get("args", "")
            explicit_recipe = "lr" in current_stage
            if stage_active_optimizer is None and want != "inherit" and (want != optimizer_type or
                    (explicit_recipe and (target_lr != learning_rate or target_args != optimizer_args))):
                from fizgig.training.optimizers import polora_pairs
                optimizer_type = want
                learning_rate = box_learning_rate = target_lr
                optimizer_args = target_args
                scheduler = scheduler_recipe = None
                optimizer, opt_label = create_optimizer(want, polora_pairs(net) if want == "polaris_me" else params,
                                                        learning_rate, optimizer_args)
                if "(fallback)" in opt_label:
                    raise RuntimeError(f"Cannot switch optimizer to {want}")
                _polora = want == "polaris_me"
                if _polora:
                    optimizer.log_norms_every = optimizer.record_every = POLORA_FACTOR_EVERY
                switched_optimizer = [want, learning_rate, optimizer_args]
                logger.info(f"[resolution] Kept LoRA weights · fresh {want} optimizer · LR {learning_rate:g}")
            if crop_clock:
                if crop_batched:
                    crop_batch_plan = _planned_crop_batches(epoch, current_stage["mp"])
                    rare_counts[float(current_stage["mp"])] = len(crop_batch_plan) - base_steps_per_epoch
                steps_per_epoch = base_steps_per_epoch + rare_counts.get(float(current_stage["mp"]), 0)
                updates_per_epoch = math.ceil(steps_per_epoch / accum)
                mid_steps = int((resume_mid or {}).get("steps") or 0) if epoch == start_epoch else 0
                stage_clock_offset = global_step - mid_steps - epoch * steps_per_epoch
                remaining_steps, _ = staging.exposure_budget(
                    resolution["stages"], base_steps_per_epoch, rare_counts, start=epoch,
                    fallback=steps_per_epoch - base_steps_per_epoch, accumulation=accum)
                total_steps = global_step - mid_steps + remaining_steps
                progress.total = step_off + total_steps
            print("[resolution-stage] " + json.dumps(dict(stage=number+1, mp=current_stage["mp"],
                  optimizer=optimizer_type, lr=optimizer_lr(optimizer), swap=int(swapped or 0),
                  epoch=epoch+1, available=list(view_indices), ema=stage_ema_recipe, rank=stage_rank_recipe, batch=bsz,
                  on_demand=bool(resolution.get("on_demand")),
                  rare_crop_steps=steps_per_epoch - base_steps_per_epoch if crop_clock else 0,
                  steps_per_epoch=steps_per_epoch)), flush=True)
            label = f"Stage {number+1} · {current_stage['mp']:g} MP"
            logger.info(f"[resolution] {label} · epoch {epoch+1}/{max_train_epochs} · {optimizer_type} · " +
                        (f"{len(rare_exposures.get('crop-' + format(current_stage['mp'], 'g'), ()))} additional crop exposures/epoch"
                         if resolution.get("rare_crop_policy") == "additive-v2" else
                         f"{resolution['percent']:g}% detail crops"))
            if epoch == sum(s["epochs"] for s in resolution["stages"][:number]) and global_step <= stage_clock_offset + epoch * steps_per_epoch:
                steplog.add_stage(global_step + 1, label, optimizer_type, rank=network_dim)
        while face_phase.get("said"):        # the boost's switches during the last epoch, each on a line of its own
            logger.info(face_phase["said"].pop(0))
        face_phase["epoch"] = epoch
        if face_on and _face_cyc[1] > 0 and not any(_face_end):   # Boost the face on N epochs, then M normal
            face_phase["on"] = epoch % (_face_cyc[0] + _face_cyc[1]) < _face_cyc[0]   # ones, repeating from epoch 1
            logger.info(f"[face boost] epoch {epoch + 1}: " + ("boosted" if face_phase["on"] else "normal (no boost)"))
        if concept_watch is not None:
            concept_watch.begin(number, epoch + 1)
        shared_epoch.value = epoch + 1
        driver.begin_epoch(epoch + 1 + (ftr.epochs_done if ftr is not None else 0))   # a continued fine-tune counts on
        if not share_worker:
            # The web counter must not depend on tqdm producing a numeric speed.
            # Report the true epoch start even while the first (possibly long)
            # Global Replay block backward is still running. Resume keeps the
            # already completed micro-batches in the position.
            _epoch_off = ftr.epochs_done if ftr is not None else 0
            _done_at_start = max(0, min(steps_per_epoch, global_step - stage_clock_offset - epoch * steps_per_epoch))
            logger.info(f"[training-progress] epoch {epoch + 1 + _epoch_off}/{max_train_epochs + _epoch_off} "
                        f"start step {step_off + global_step}/{step_off + (total_steps if crop_clock else stage_clock_offset + steps_per_epoch * max_train_epochs)}, "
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
                if best_tracker is not None and best_checkpoint_mode == "train":
                    # Helper-local loss windows are not comparable to full-dataset weights.
                    best_tracker.clear_training_window()
                share_now[0] = {"epoch": epoch + 1, "last": _last, "frac": float(_hs["frac"]), "dir": _sd,
                                "steps": 0, "t0": time.time(), "name": _hs.get("name") or "the helper"}
                logger.info(f"[share] epoch{'s' if _last > epoch + 1 else ''} {epoch + 1}"
                            + (f"-{_last}" if _last > epoch + 1 else "") + f": {share_now[0]['name']} trains about "
                            f"{float(_hs['frac']) * 100:.0f}% of the images, combined at the end")
        if ftr is not None and ftr.needs_window(epoch):
            optimizer = params = None       # let go of the outgoing window before the swap, or both sit in VRAM
            params, optimizer = ftr.enter(epoch)                 # the epoch's window, and a fresh optimizer for it
            if _memory_cal_run is not None:
                _memory_cal_phases["rotation"] = max(_memory_cal_phases.get("rotation", 0.), ftr.rotation_peak_gib)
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
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        _theirs = (_share_split(seed, epoch + 1, _share_keys, share_now[0]["frac"]) if share_now[0] is not None
                   else None)                       # the helper's images this epoch (both sides draw the same)
        epoch_done.clear()
        warm["prev"] = None                  # an epoch's first step isn't timed against the last one's end
        _batches = _epoch_batches(epoch)
        if _prefix_rng is not None and epoch == start_epoch:
            _batches = _epoch_order.restore_before_next_batch(_batches, len(_prefix), _prefix_rng)
        for i, batch, _only in _batches:
            _cur = None
            if _only is None:
                _bk = _batch_key(batch, i)
                if _strict_prefix and epoch == start_epoch and i < len(_prefix):
                    _epoch_order.check_prefix(_bk, i, _prefix)
                if resume_left and epoch == start_epoch and resume_left.get(_bk) and (
                        not _strict_prefix or i < len(_prefix)):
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
                    _shared_scheduler_boundary(i)
                    continue
                share_now[0]["steps"] += 1
            if watch.excluded(batch):          # two failed AI recaptions and still stuck: no forward, no loss
                recorder.drop(step=i)
                global_step += 1
                progress.update(1)
                if _only is None:
                    _shared_scheduler_boundary(i)
                continue
            _skip, _lrm = driver.step_policy(batch, epoch + 1 + (ftr.epochs_done if ftr is not None else 0))
            if _skip:                          # a retired category ("stop"): no forward, no loss, no record
                recorder.drop(step=i)
                global_step += 1
                progress.update(1)
                if _only is None:
                    _shared_scheduler_boundary(i)
                continue
            if lr_boost:             # experimental: items whose name holds a pattern train at a multiple of the LR
                _ik = " ".join(str(k) for k in batch.get("item_keys") or [])
                _lrm *= next((m for pat, m in lr_boost if pat in _ik), 1.0)
            lr_acc.append(_lrm)
            if auto_swap is not None and pending == 0:
                auto_swap.begin(batch["latents"].shape)
            _t_step = time.time()
            phase = phase_timing.begin(device, phase_seen < phase_steps) if phase_steps else None
            if phase is not None:
                phase_seen += 1
            if i == 0:
                step_clock["dirty"] = True     # an epoch's first step carries its start-up work
            _where = f"step {global_step + 1}, items={batch.get('item_keys')}"
            require_finite_tensors(tensor_leaves(batch), f"cached batch ({_where})")
            latents = batch["latents"].to(device)
            if resolution and desc.key == "krea2":
                # Qwen-Image VAE spatial compression is 8x in each dimension.
                # Observe the selected cache tensor, including reinforcement
                # and regularization, without allocating or synchronizing CUDA.
                area = latents.shape[-2]*latents.shape[-1]*64/1e6
                _stage_memory["min_mp"] = min(_stage_memory["min_mp"], area)
                _stage_memory["max_mp"] = max(_stage_memory["max_mp"], area)
            # a batched step only when this step really holds more than one item: a single-item bucket in a batched
            # run (an H3 clip or voice, which always train alone, or a bucket's last picture) takes the one-item path
            _many = _batched_krea or (bsz > 1 and len(batch.get("item_keys") or [None] * latents.shape[0]) > 1)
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
                            require_finite(_pl, f"image-pair slider loss ({_where})")
                            (0.5 * _pl).backward()
                            _l += 0.5 * _pl.item()
                    finally:
                        net.set_trainable_multiplier(1.0)
                    _t = _info.get("t", 0.5)
                for _p in _frozen_sl:
                    _p.requires_grad_(True)
                loss, _info = torch.tensor(_l), {"t": _t}
            else:
                _frozen_now = []
                try:
                    if _many:
                        _frozen_now = _step_freeze(driver.step_frozen_blocks(batch))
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
                        loss, _info = driver.training_loss(dit, latents, cond, gen, min_t=min_timestep, max_t=max_timestep,
                                                           **({"refs": refs} if refs else {}),
                                                           **({"loss_mask": _lm} if _lm is not None else {}),
                                                           **({"thinning_mask": batch.get("loss_mask")}
                                                              if background_kept < 1 else {}),
                                                           **({"prior": prior} if prior is not None and _lm is not None
                                                              and not any(side_by_side(k) for k in
                                                                          batch.get("item_keys") or [])
                                                              else {}))
                    require_finite(loss, f"forward loss ({_where})")
                    if "lr_mult" in _info and lr_acc:
                        lr_acc[-1] *= _info["lr_mult"]     # where the step landed (the H3 noise-band LR)
                    if pending == 0 and optimizer is not None:
                        optimizer.zero_grad(set_to_none=True)
                    _fw = folder_loss_mult(batch.get("item_keys"), folder_weights)
                    _coeff = None
                    if _batched_krea:
                        _weighted = watch.weigh(_info, batch.get("item_keys"), reg_keys, reg_lr_multiplier, coefficients=True,
                                                  exposure_weights=batch.get("balance_weights"))
                        if _weighted is None:
                            if global_replay:
                                driver.discard_training_loss()
                            raise RuntimeError("Batched Krea 2 loss is missing per-image data")
                        _wb = _weighted[:3]
                        _coeff = _weighted[3]
                        if not _wb[2]:
                            if global_replay:
                                driver.discard_training_loss()
                            for _p in _frozen_now:
                                _p.requires_grad_(True)
                            lr_acc.pop()
                            recorder.drop(step=i)
                            global_step += 1
                            progress.update(1)
                            continue
                    else:
                        def _crop_weight(index, base):
                            if (concept_watch is None or not per_image_lr or not batch.get("_concept_views") or
                                    (uncond is not None and random.Random((global_step * 7919 + 17) * 31 + index).random() < caption_dropout)):
                                return base
                            return concept_watch.multiplier(*batch["_concept_views"][index], base)
                        _wb = watch.weigh(_info, batch.get("item_keys"), reg_keys, reg_lr_multiplier,
                                          exposure_weights=batch.get("balance_weights"),
                                          weight_transform=_crop_weight if crop_batched else None) if _many else None
                        if crop_batched and _many and _wb is None:
                            raise RuntimeError("Batched crop training requires per-image losses.")
                        if batch.get("balance_weights") is not None and _wb is None:
                            raise RuntimeError("Balance Buckets requires per-image losses for exposure compensation")
                    if _wb is not None:                # a batch: each picture at its own weight (loss_watch.Watch.weigh)
                        _scaled, loss, _kept = _wb
                        if _fw != 1.0:
                            _scaled = _scaled * _fw      # folder weight: recorded loss stays the unweighted mean
                        mult = _fw
                    else:
                        if reg_keys and all(str(k) in reg_keys for k in batch.get("item_keys") or [None]):
                            mult = reg_lr_multiplier * _fw  # a regularisation image: a fixed nudge, never the watch's
                        else:
                            _base_mult = watch.multiplier(batch)
                            if (concept_watch is not None and per_image_lr and batch.get("_concept_view")
                                    and not (uncond is not None and random.Random(global_step * 7919 + 17).random() < caption_dropout)):
                                _base_mult = concept_watch.multiplier(*batch["_concept_view"], _base_mult)
                            mult = _base_mult * _fw  # raw loss stays unweighted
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
                    require_finite(_scaled, f"weighted loss ({_where})")
                    if phase is not None:
                        phase.mark("forward_prepare")
                    if _batched_krea:
                        _count = len(_kept)
                        # Accumulation 1 already has the final denominator. Avoid
                        # multiplying and dividing around BF16 backward in that case.
                        _sum_scale = _count if accum > 1 else 1
                        if global_replay:
                            driver.backward_training_loss(float(_fw) * _sum_scale, coefficients=_coeff)
                        else:
                            (_scaled * _sum_scale).backward()
                        _window_images += _count
                    elif _image_accum:
                        _count = len(_kept) if _wb is not None else int(latents.shape[0])
                        if _count <= 0:
                            raise RuntimeError("Batched update has no retained images")
                        (_scaled * _count).backward()
                        _window_images += _count
                    elif getattr(driver, "manual_loss_backward", False):
                        if _wb is not None:
                            raise RuntimeError("Global replay does not support batched loss weighting.")
                        driver.backward_training_loss(float(mult) / (accum if accum > 1 else 1))
                    else:
                        (_scaled / accum if accum > 1 else _scaled).backward()
                    if _dc is not None and ftr is None:
                        dop_sum[0] += _dop_step(driver, dit, net, latents, _dc, gen, weight=dop_weight,
                                                min_t=min_timestep, max_t=max_timestep, accum=accum,
                                                swapped=bool(swapped))
                        dop_sum[1] += 1
                    for _p in _frozen_now:
                        _p.requires_grad_(True)
                except BaseException:
                    if _batched_krea:
                        if global_replay:
                            driver.discard_training_loss()
                        if optimizer is not None:
                            optimizer.zero_grad(set_to_none=True)
                        for _p in _frozen_now:
                            _p.requires_grad_(True)
                    raise
            if phase is not None:
                phase.mark("backward_replay")
            pending += 1
            if pending >= accum:
                _update()
                if auto_swap is not None:
                    auto_swap.finish()
                if phase is not None:
                    phase.mark("update")
            if _only is None:
                _shared_scheduler_boundary(i)
            if phase is not None:
                phase_timing.finish(phase, global_step + 1)
            step_clock["t"] += time.time() - _t_step
            global_step += 1
            if test_cap and global_step >= test_cap[1]:
                _apply_test_vram_cap(*test_cap)
                test_cap = None
            _flush()                           # the last step's numbers: finished on the GPU by now

            def _rec(lv, per=None, _e=epoch, _i=i, _g=global_step, _keys=batch.get("item_keys"), _ts=_info.get("ts"),
                     _t=_info.get("t", 0.5), _c=_cur, _kept=(_kept if not slider and _many and _wb is not None else None),
                     _rate=_step_rate(), _cv=batch.get("_concept_view"), _cv_many=batch.get("_concept_views"),
                     _drop=(uncond is not None and random.Random((global_step - 1) * 7919 + 17).random() < caption_dropout)):
                if concept_watch is not None:
                    if per is not None and _cv_many is not None:
                        for j in _kept:
                            if uncond is not None and random.Random(((_g - 1) * 7919 + 17) * 31 + j).random() < caption_dropout:
                                continue
                            concept_watch.observe(_e + 1, *_cv_many[j], float(_ts[j]), float(per[j]))
                    elif _cv is not None and not _drop:
                        concept_watch.observe(_e + 1, *_cv, float(_t), float(lv))
                recorder.add(epoch=_e, step=_i, loss=lv)
                if best_tracker is not None and best_checkpoint_mode == "train" and not _share_unsettled():
                    best_tracker.training(lv, step_off + _g, ready=False)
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
            if validator is not None:
                validator.offer(batch)
            if pending == 0:
                _completed_update(epoch + 1)
            if pending == 0 and ftr is None:   # the web UI's Sample now / Save now / Reclaim VRAM, between steps
                if not step_clock["dirty"]:
                    _slow_msg = slow_watch.observe(step_clock["t"])
                    if _slow_msg:
                        say(logger, _slow_msg, logging.WARNING)
                    if _pressure_watch is not None and not _pressure_watch.told and not slow_watch.told:
                        # Read existing allocator counters without a device sync.
                        _pressure_msg = _pressure_watch.observe(torch.cuda.memory_reserved(device)/2**30,
                            torch.cuda.max_memory_allocated(device)/2**30, step_clock["t"])
                        if _pressure_msg:
                            say(logger, _pressure_msg, logging.WARNING)
                            slow_watch.told = True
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
                    logger.info(f"[sample now] previews at step {global_step} (epoch {epoch + 1} in progress)")
                    _tp = time.time()
                    previews(epoch + 1)
                    step_clock["dirty"] = True
                    progress.start_t += time.time() - _tp
            # the run card's Learning: loss, the step's learning rate (Adaptive LR's, Automagic's) and grad norm
            progress.set_postfix(avr_loss=f"{recorder.moving_average:.4f}",
                                 lr=f"{_step_rate(raw=True):.2e}",
                                 **({"gn": f"{last_gn[0]:.3g}"} if last_gn[0] is not None else {}), refresh=False)
            progress.update(1)
            if stop_now[0]:                    # early stop at a check every N steps
                break

        if stop_now[0] and len(epoch_done) < steps_per_epoch:   # early stop inside an epoch (every N steps)
            if pending:
                _update()
            stop_mid[0] = True
            break
        if pending:                        # a partial group: settle the optimizer before the epoch-end work
            _update()
            _completed_update(epoch + 1)
        if share_worker is None and share_now[0] is not None and epoch + 1 == share_now[0]["last"]:
            # _epoch_batches has combined the returned delta or finished all missed work.
            # Flush local records before making the combined weights observable.
            _flush()
            share_now[0]["settled"] = True
            _completed_update(epoch + 1, combined=True)
        if resume_left and epoch == start_epoch:
            _miss = sum(len(v) for v in resume_left.values())
            if _strict_prefix and _miss:
                raise RuntimeError("[resume] saved batch prefix was not completely acknowledged")
            if _miss:
                logger.warning(f"[resume] {_miss} of the restore point's steps matched none of this epoch's batches "
                               "(the training images changed?) - the rest of the epoch trained as usual")
            resume_left.clear()
        _flush()                           # the epoch's last numbers, before the epoch-end work reads the records
        between[0] = time.time()          # the epoch-end work starts: left out of the bar's s/it (above)
        if (resolution and lr_scheduler == "constant" and not adaptive_lr and
                not (epoch == start_epoch and resume_mid)):
            print("[resolution-timing] " + json.dumps(dict(epoch=epoch+1, mp=current_stage["mp"],
                  optimizer=optimizer_type, lr=learning_rate, args=optimizer_args or "",
                  reinforce=resolution["reinforce"] if current_stage["mp"] < resolution["stages"][0]["mp"] else 0,
                  swap=int(swapped or 0), ema=stage_ema_recipe, rank=stage_rank_recipe, batch=bsz,
                  frozen_rank=stage_runtime.frozen_rank_at(resolution["stages"], number, resolution.get("initial_rank")), seconds=between[0]-t0)), flush=True)
        _off = ftr.epochs_done if ftr is not None else 0
        logger.info(f"epoch {epoch + 1 + _off}/{max_train_epochs + _off}  avr_loss={recorder.moving_average:.4f}  "
                    f"step={global_step}  {(time.time() - t0) / max(1, steps_per_epoch):.2f}s/step  "
                    f"lr={_step_rate():.3e}  "
                    + (f"({automagic4_detail(optimizer)})  " if automagic4_detail(optimizer) else "")
                    + (f"({group_rates(optimizer)})  " if optimizer is not None and group_rates(optimizer) else "") +
                    f"peak VRAM {torch.cuda.max_memory_reserved() / 1024 ** 3:.1f} GB")
        _train_peak[0] = max(_train_peak[0], torch.cuda.max_memory_reserved() / 1024 ** 3
                             if torch.cuda.is_available() else 0.0)
        if desc.key == "krea2" and torch.cuda.is_available():
            allocated = torch.cuda.max_memory_allocated()/2**30
            reserved = torch.cuda.max_memory_reserved()/2**30
            _history_allocated[0] = max(_history_allocated[0], allocated)
            if resolution:
                _stage_memory["allocated"] = max(_stage_memory["allocated"], allocated)
                _stage_memory["reserved"] = max(_stage_memory["reserved"], reserved)
        _vram_record(completed_epoch=epoch)
        steplog.flush()
        # Research-proven settled epoch-boundary clear; never discard an accumulation window.
        if desc.key == "krea2" and optimizer is not None and ftr is None and not share_worker and not pending:
            optimizer.zero_grad(set_to_none=True)
        if validator is not None and not _share_unsettled() and not validation_every_steps:
            _validate(epoch + 1)
            if _memory_cal_run is not None:
                _vram_record()
        if vesper_candidate:
            _publish_stop(epoch + 1, epoch_finished=True)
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
        if concept_watch is not None:
            try:
                report = concept_watch.boundary(epoch + 1, complete=not (resume_mid and epoch == start_epoch))
                if report.get("difficulty") is not None:
                    steplog.add_difficult_images(step_off + global_step, epoch + 1, number + 1, report["difficulty"])
                logger.info("[concept-loss] %d matched sources, %d rare-tag groups, %d candidate crop weights",
                            len(report["images"]), len(report["groups"]), len(report["next_crop_weights"]))
            except (OSError, ValueError) as exc:
                logger.warning("[concept-loss] report unavailable; disabling prototype: %s", exc)
                concept_watch = None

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
                    _vram_record()
                if os.path.exists(pause_flag):
                    logger.info(f"[pause] requested - rotation complete at epoch {n_ep}, checkpoint saved; exiting "
                                f"cleanly (continue from {output_name}-{n_ep:06d}.safetensors)")
                    progress.close()
                    sys.exit(0)
            continue
        if cadence:
            save_lora(os.path.join(output_dir, f"{output_name}-{done:06d}.safetensors"), done)
        state_saved = False
        # Staged runs retain a native recovery point every completed epoch,
        # independently of user-facing LoRA export cadence and Save State.
        _stage_recovery = bool(resolution and len(resolution["stages"]) > 1 and done < max_train_epochs)
        _stage_boundaries = ({sum(s["epochs"] for s in resolution["stages"][:i])
                              for i in range(1, len(resolution["stages"]))} if resolution else set())
        if ((save_state and cadence) or _stage_recovery) and not vesper_candidate:
            state_saved = state(done)
            if state_saved:
                prune_state_dirs(output_dir, output_name, keep_last_n_states, protected_epochs=_stage_boundaries)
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
            maps.capture(done, driver, dit, net, device, swapped=bool(swapped), ema=export_weights)
        if vesper_candidate and ((save_state and cadence) or _stage_recovery):
            state_saved = state(done)
            if state_saved:
                prune_state_dirs(output_dir, output_name, keep_last_n_states, protected_epochs=_stage_boundaries)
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
        if ema is not None:
            ema.close()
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
            _vram_record()
        if ema is not None:
            ema.close()
        logger.info(f"Fine-tune complete -> {final}")
        return final
    if stop_now[0]:
        return _early_final(final, epoch)
    save_lora(final, max_train_epochs)
    if es is not None and es.best_saved and best_path and os.path.isfile(best_path):
        logger.info(f"[early stop] didn't stop early. Best validation was step {es.best_step} (epoch "
                    f"{es.best_epoch}): {os.path.basename(best_path)}")
    # the last epoch under its number too (#176): a resumed run that extends this one ends on the same plain name, and
    # without a numbered copy that epoch would be overwritten and lost
    shutil.copyfile(final, os.path.join(output_dir, f"{output_name}-{max_train_epochs:06d}.safetensors"))
    if save_state_on_train_end:
        state(max_train_epochs)
    if ema is not None:
        ema.close()
    logger.info(f"Training complete -> {final}")
    return final


def setup_parser():
    p = argparse.ArgumentParser(description="LoRA training for a described model family (standard layer)")
    p.add_argument("--family", required=True, help="family key, e.g. qwen_image21")
    p.add_argument("--dit", required=True)
    p.add_argument("--dataset_config", default=None, help="The dataset TOML (not used by a prompt-pair slider)")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--output_name", required=True)
    p.add_argument("--precision", default="bf16", choices=("auto",) + quant.PRECISIONS + ("refined_int4",),
                   help="base precision: bf16, int8 (8-bit, int8 matmuls), nf4 (4-bit) or auto (fits free VRAM)")
    p.add_argument("--refined_int4_archive", default=None, help="Locked local archive for fixed-recipe qualification")
    p.add_argument("--refined_int4_on_demand", action="store_true", help="Fetch the locked archive only if selected for training")
    p.add_argument("--legacy_krea2_auto_nf4", action="store_true",
                   help="Preserve the historical Krea 2 Auto precision policy for a previously queued job")
    p.add_argument("--adaptive_swap", action="store_true", help="Tune Auto H2D placement during training")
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
    p.add_argument("--best_checkpoint_window", type=int, default=BEST_CHECKPOINT_DEFAULT_WINDOW,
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
    p.add_argument("--sample_prompt_seeds", default=None,
                   help="Comma-separated fixed seeds in prompt order; an empty entry keeps --sample_seed plus its index.")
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
    p.add_argument("--adaptive_lr_min", type=float, default=1e-4, help="Legacy compatibility only; ignored")
    p.add_argument("--adaptive_lr_max", type=float, default=2e-4, help="Legacy compatibility only; ignored")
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
    p.add_argument("--vram_margin_gb", type=float, default=0.3,
                   help="Auto plan: GB of VRAM left free beyond every estimate (Preferences > Training memory)")
    from fizgig.training.optimizers import FT_OPTIMIZERS as _FT_OPTS
    p.add_argument("--ft_optimizer", default=None, choices=tuple(_FT_OPTS),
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
    p.add_argument("--ema_device", choices=("gpu", "cpu"), default=None,
                   help="EMA shadow placement; CPU uses pinned asynchronous snapshots (experimental).")
    p.add_argument("--optimizer_type", default=None,
                   help="default: adamw for a LoRA, adafactor for a fine-tune (which takes adafactor, adamw8bit, "
                        "adamw, pagedadamw8bit, ademamix8bit, pagedademamix8bit, lion8bit or cmuon; anything else "
                        "must be changed to a supported fine-tune optimizer). On a fine-tune, --ft_optimizer wins when it is set.")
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
    p.add_argument("--resolution_plan", default=None)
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
    parser = setup_parser()
    a = parser.parse_args()
    prompts = None
    if a.sample_prompts and os.path.exists(a.sample_prompts):
        with open(a.sample_prompts, encoding="utf-8") as f:
            prompts = [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    if not prompts and a.sample_image and a.sample_prompts:
        prompts = [""]          # a reference alone: 'generate from this picture'
    from fizgig.families.sample_prompts import parse_seed_list
    try:
        prompt_seeds = parse_seed_list(a.sample_prompt_seeds, len(prompts or ()))
    except ValueError as exc:
        parser.error(str(exc))
    train_family(
        a.family, a.dit, a.dataset_config, a.output_dir, a.output_name, precision=a.precision,
        refined_int4_archive=a.refined_int4_archive, refined_int4_on_demand=a.refined_int4_on_demand,
        legacy_krea2_auto_nf4=a.legacy_krea2_auto_nf4,
        blocks_to_swap=a.blocks_to_swap, adaptive_swap=a.adaptive_swap, speed_lora_strength=a.speed_lora_strength, network_type=a.network_type, lokr_factor=a.lokr_factor,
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
        sample_prompt_seeds=prompt_seeds,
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
        ema_decay=a.ema_decay, ema_device=a.ema_device, optimizer_type=a.optimizer_type, optimizer_args=a.optimizer_args,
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
        mask_prior=a.mask_prior, face_weight=a.face_weight, face_area=a.face_area, face_cycle=a.face_cycle, face_until=a.face_until, caption_dropout=a.caption_dropout, stage_dataset_config=a.stage_dataset_config, resolution_plan=a.resolution_plan,
        stage_until=a.stage_until, stage_blend=a.stage_blend)


if __name__ == "__main__":
    main()
