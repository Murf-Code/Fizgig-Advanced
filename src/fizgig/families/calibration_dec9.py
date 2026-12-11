"""Dec 9 one-factor VRAM screening, Windows RTX 4070 Ti, CUDA 13.4.

Source: user-supplied 47-case queue, revision 0ea95ef3, 24 synthetic
images/case. Only healthy, non-paging runs are allocator anchors. Dedicated
device samples are lower bounds; the excess over baseline and allocator
peak is an empirical *allowance*, not an independent measured allocation.
No user paths, captions, GPU UUID or private dataset are retained.
"""
import math

from fizgig.training.optimizer_metadata import (
    MUON_DEFAULT_ARGS, builtin_optimizer_args, puresoap_kwargs, parse_optimizer_args,
)

REFERENCE = "dec9-4070ti-screening-v1"
TRAIN_ALLOWANCE = 1.10
PREVIEW_ALLOWANCE = .35
LOAD_ALLOWANCE = .60
# Krea2 Refined INT4, rank 32, batch 1, 26 swaps, .984064 actual MP,
# EMA .98, selective, eager, 768px preview. Allocator reserved GiB.
# Failed CAME, PureSOAP >=1536 and unobserved Vesper/Prodigy gradient
# health are intentionally absent. High-cap workspace changed subsequently.
OPTIMIZERS = {
    "muon_me": (6.90625, 6.217),
    "adamw": (7.431640625, 6.549),
    "adamw8bit": (6.376953125, 5.779),
    "pagedadamw8bit": (6.330078125, 5.717),
    "muon": (7.173828125, 6.068),
    "polaris_me": (6.98046875, 6.131),
    "polora": (6.98046875, 6.131),
    "adafactor": (6.580078125, 5.711),
    "lion8bit": (6.330078125, 5.740),
    "ademamix8bit": (6.486328125, 5.879),
    "puresoap512": (7.43359375, 6.473),
    "puresoap1024": (7.43359375, 6.365),
}
RANK_TRAIN = ((8, 5.626953125), (16, 6.072265625),
              (32, 6.90625), (64, 8.453125))
RANK_PREVIEW = ((8, 5.096), (16, 5.418), (32, 6.217), (64, 7.152))
AREA_TRAIN = ((.246016, 5.16015625), (.495616, 5.673828125),
              (.746496, 6.291015625), (.984064, 6.90625))
# The ring remains two slots. Changes include observed allocator rounding,
# not only the packed bytes (24 swapped was +0.68 GiB, not +0.43).
PACKED_LAYOUT = ((18, 2.00390625), (22, 1.12109375),
                 (24, .6796875), (26, 0.))
BATCH_ADDITION_AT_1MP = 2.49  # batch 2: +2.457; batch 4 paged: +7.469, stress evidence only


def _interp(points, x):
    if x <= points[0][0]:
        return points[0][1]
    for (a, y), (b, z) in zip(points, points[1:]):
        if x <= b:
            return y + (z-y)*(x-a)/(b-a)
    (a, y), (b, z) = points[-2:]
    return z + (z-y)*(x-b)/(b-a)


def same_card(gpu, card_gb):
    return (str(gpu or "").strip().lower().endswith("rtx 4070 ti")
            and card_gb is not None and 11.5 <= card_gb <= 12.5)


def _optimizer(run):
    key = str(run.get("optimizer_type") or "").lower()
    raw = str(run.get("optimizer_args") or "")
    try:
        if key == "puresoap":
            args = puresoap_kwargs(raw)
            cap = args["max_precond_dim"]
            if cap not in (512, 1024) or args["precondition_frequency"] != 10 or args["weight_decay"] != .01:
                return None
            return "puresoap" + str(cap)
        args = parse_optimizer_args(builtin_optimizer_args(key, raw))
        if key in ("muon", "muon_me"):
            defaults = parse_optimizer_args(MUON_DEFAULT_ARGS)
            if key == "muon_me":
                defaults.update(chunk_memory_mib=128, auto_memory_budget=False,
                                memory_reserve_mib=768, memory_growth_steps=3)
            if any(k not in defaults or defaults[k] != v for k, v in args.items()):
                return None
        elif args:
            # No unmeasured custom recipes are silently treated as defaults.
            return None
        return key if key in OPTIMIZERS else None
    except (ValueError, TypeError, KeyError):
        return None


def krea2_profile_assessment(run, inventory, mp, batch, gpu, card_gb, *, previews):
    """Return a scoped phase-model recipe, or None. One-factor interpolation
    remains provisional, and other GPUs/experimental configurations retain
    the existing planner. No fit guarantee is implied."""
    if not same_card(gpu, card_gb):
        return None, "GPU is outside the RTX 4070 Ti calibration"
    if len(inventory or ()) != 224:
        return None, "LoRA target inventory differs from the 224-target reference"
    if str(run.get("network_type") or "lora").lower() != "lora":
        return None, "network type differs from the LoRA reference"
    # Auto reclaim is a recovery operation between updates, not a different
    # forward/backward recipe. The default preference must not disqualify
    # ordinary steady-state training. Reclaim's transient peak is not measured.
    for key in ("context_lora_path", "training_adapter", "auto_batch", "video_reference", "finetune"):
        if run.get(key):
            return None, f"{key} differs from the measured recipe"
    if str(run.get("compile_blocks") or "auto").lower() not in ("auto", "outside", "off"):
        return None, "compiled blocks are outside the measured recipe"
    if not run.get("global_replay") and str(run.get("compile_blocks") or "auto").lower() != "off":
        return None, "Standard calibration requires compile Off"
    from fizgig.families.thinning import parse_background_kept
    options = run.get("family_options") or {}
    if parse_background_kept(options.get("background_kept")) < 1 or str(options.get("krea2_native_gqa", "")).lower() in ("1", "true", "on", "yes"):
        return None, "experimental attention or background thinning is not calibrated"
    try:
        rank = int(run.get("network_dim") or 16)
        preview_mp = float(run.get("preview_mp", .589824))
        ema = float(run.get("ema_decay") or 0)
    except (ValueError, TypeError):
        return None, "invalid rank, preview area or EMA"
    opt = _optimizer(run)
    if opt is None:
        return None, "optimizer or optimizer arguments are outside the measured recipes"
    if not 8 <= rank <= 64 or not .24 <= mp <= 1.05 or batch not in (1, 2, 4):
        return None, "rank, training area or batch is outside the calibrated range"
    if previews and not 0 < preview_mp <= .589825:
        return None, "preview area exceeds the calibrated canvas"
    if rank != 32 and opt != "muon_me":
        return None, "only Muon-ME has a measured rank sweep"
    if batch != 1 and not (rank == 32 and opt == "muon_me" and .95 <= mp <= 1.05
                            and run.get("global_replay")):
        return None, "this combined batch recipe was not measured"
    if not run.get("global_replay") and not (rank == 32 and opt == "muon_me" and batch == 1 and .95 <= mp <= 1.05):
        return None, "this Standard training recipe was not measured"
    if ema not in (0., .98):
        return None, "EMA decay differs from the measured recipe"
    return dict(opt=opt, rank=rank, mp=mp, batch=batch, previews=previews,
                ema_gpu=bool(ema and not run.get("ema_on_cpu")),
                replay=bool(run.get("global_replay"))), ""


def krea2_profile(run, inventory, mp, batch, gpu, card_gb, *, previews):
    return krea2_profile_assessment(run, inventory, mp, batch, gpu, card_gb, previews=previews)[0]


def krea2_phases(profile, precision, swap, storage, anchor):
    """Independent load/train/preview estimates; all launch values are
    incremental over the current device baseline. The history learner gets
    allocator references separately, without the device allowance."""
    if not profile or not storage or not anchor or not 18 <= swap <= 26:
        return None
    opt, rank, mp, batch = (profile[k] for k in ("opt", "rank", "mp", "batch"))
    if precision == "int8" and not (opt == "muon_me" and rank == 32 and batch == 1
                                  and .95 <= mp <= 1.05 and profile["replay"]):
        return None
    if precision not in ("int8", "refined_int4"):
        return None
    residency = storage["gpu_main_weights_gib"] - anchor["gpu_main_weights_gib"]
    train, preview = OPTIMIZERS[opt]
    if precision == "int8":
        train, preview = 7.205078125, 6.633
        # 22-swap observation is consistent with the exact bytes.
        train += max(residency, (26-swap)*1.426/4)
    else:
        train += max(residency, _interp(PACKED_LAYOUT, swap))
    train += _interp(RANK_TRAIN, rank) - 6.90625
    train += _interp(AREA_TRAIN, mp) - 6.90625
    preview += _interp(RANK_PREVIEW, rank) - 6.217
    preview += residency
    if not profile["ema_gpu"]:
        # 0.46875 GiB measured at rank32, but credit only the exact FP32
        # EMA shadow size at other ranks to avoid optimistic extrapolation.
        train -= .39990234375*rank/32
        preview -= min(.355, .39990234375*rank/32)
    if not profile["replay"]:
        train += 8.345703125 - 6.90625
        preview = max(preview, 6.289 + residency)
    if batch > 1:
        # The 4-image run paged badly. Use its high allocator requirement
        # to avoid optimistic fit predictions, never as a qualified peak.
        train += (batch-1)*BATCH_ADDITION_AT_1MP*max(1., mp/.984064)
    # Preview size is capped independently of training MP. No additive
    # training+preview reserve. Keep a conservative load/cache floor.
    load = max(6.0, 5.396484375 + residency + LOAD_ALLOWANCE)
    train_launch = max(storage["gpu_main_weights_gib"], train + TRAIN_ALLOWANCE)
    preview_launch = preview + PREVIEW_ALLOWANCE if profile["previews"] else 0.
    return dict(load=load, train=train_launch, preview=preview_launch,
                allocator_train=train, allocator_preview=preview if profile["previews"] else 0.,
                reference=REFERENCE, batch_paging_risk=batch == 4)


def anima_phases(run, precision, swap, mp, batch, gpu, card_gb, *, previews):
    """Only the two observed rank/area pairs; no independent rank/MP fit
    from a two-point diagonal and no transfer to other precisions."""
    if not same_card(gpu, card_gb) or precision != "int8" or swap != 0 or batch != 1:
        return None
    if not run.get("portable_reference_ordinary") or not previews or _optimizer(run) != "adamw8bit":
        return None
    if run.get("ema_on_cpu") or run.get("auto_batch") or run.get("context_lora_path") or run.get("training_adapter"):
        return None
    if str(run.get("compile_blocks") or "").lower() != "off" or str(run.get("gradient_checkpointing") or "auto").lower() != "auto":
        return None
    try:
        if float(run.get("ema_decay") or 0) != .98 or not .95 <= float(run.get("preview_mp", 1.048576)) <= 1.05:
            return None
        rank = int(run.get("network_dim"))
    except (TypeError, ValueError):
        return None
    if rank == 16 and .48 <= mp <= .52:
        train, preview = 3.470703125, 3.7421875
    elif rank == 32 and .95 <= mp <= 1.05:
        train, preview = 4.59375, 4.04296875
    else:
        return None
    return dict(load=3.14, train=train+.50, preview=preview+.35,
                allocator_train=train, allocator_preview=preview,
                reference=REFERENCE, batch_paging_risk=False)
