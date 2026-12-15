"""Shared VRAM planning for Setup and launch.

Prefer independent calibrated load, train and preview peaks when the recipe
matches; compare their maximum plus the configured safety margin to live
device memory. Model tensor inventory and host budgets separately. For
unmeasured recipes, retain explicitly provisional family/anchor estimates
until measured replacements exist. History uses exact-recipe keys and
upward corrections against frozen phase references, not the previous estimate.
Existing observations are retained in user_data/vram_history.json.
"""
from __future__ import annotations

import json
import hashlib
import math
from collections import Counter
import logging
import os
import re
import time

logger = logging.getLogger(__name__)

DEFAULT_MARGIN_GB = 0.3
TRAIN_MEMORY_RECIPE = (16, "adamw8bit")      # (rank, optimizer) the train_memory figures were measured with
CORRECTION_DOWN_GB = 6.0                     # a learned correction lowers the figures by at most this
LEARN_HEADROOM_GB = 0.3                      # a lowering stops this far above the highest measured peak
OTHER_PRECISION_SHARE = 0.5                  # runs at another precision lower the plan by half their offset
LEARN_VERSION = 4                            # history entries before this (no base / preview figures) are not used
KEEP_RUNS = 5                                # recent runs remembered per key
# optimizer state per trained weight, bytes, beyond its own value and gradient (fp32 LoRA weights: 4 + 4)
STATE_BYTES = {"adamw": 8, "adamw8bit": 2, "pagedadamw8bit": 2, "ademamix8bit": 3, "pagedademamix8bit": 3,
               "lion8bit": 1, "prodigy": 16, "prodigyplus": 16, "muon": 4, "muon_me": 4, "polora": 4, "polaris_me": 4, "automagic3": 6, "automagic4": 8, "soap": 8, "puresoap": 8,
               "lora_tsd": 4, "cmuon": 4, "adafactor": 1, "came": 8,
               "adamw_me": 8, "adamw8bit_me": 2, "lion_me": 4, "ademamix_me": 12}
UNKNOWN_STATE_BYTES = 8                      # a module.path.ClassName optimizer: planned like AdamW
SOAP_MAX_PRECOND = 10000                     # SOAP's max_precond_dim: wider sides get no matrix


def _history_path():
    from fizgig.user_data import USER_DATA
    return os.path.join(USER_DATA, "vram_history.json")


def linear_shapes(path) -> list:
    """(out, in) of every 2D weight in a .safetensors model file, read from its header; [] when it can't be read."""
    try:
        from fizgig.utils.st_meta import _header
        with open(path, "rb") as f:
            _n, head = _header(f)
    except Exception:
        return []
    out = []
    for k, info in head.items():
        shape = (info or {}).get("shape") if isinstance(info, dict) else None
        if k.endswith(".weight") and shape and len(shape) == 2 and min(shape) >= 16:
            out.append((int(shape[0]), int(shape[1])))
    return out


def state_bytes(optimizer) -> int:
    return STATE_BYTES.get(str(optimizer or "").strip().lower(), UNKNOWN_STATE_BYTES)


def _args(raw):
    from fizgig.training.optimizers import parse_optimizer_args
    try:
        return parse_optimizer_args(raw)
    except ValueError:
        return {}


def _soap_cap(opt, raw):
    if opt == "puresoap":
        from fizgig.training.optimizers import PURESOAP_MAX_PRECOND, puresoap_kwargs
        try:
            return puresoap_kwargs(raw)["max_precond_dim"]
        except ValueError:
            return PURESOAP_MAX_PRECOND
    value = _args(raw).get("max_precond_dim", SOAP_MAX_PRECOND)
    return value if type(value) is int and value > 0 else SOAP_MAX_PRECOND


def _factor_shapes(shapes, rank):
    return [(a, b) for o, i in shapes for a, b in ((rank, i), (o, rank))]


def _soap_axes(a, b, cap, args):
    """SOAP's actual merged 2-D geometry (legacy opt-in only)."""
    if not args.get("merge_dims", False):
        return (a, b)
    axes, current = [], 1
    for dim in (a, b):
        if current * dim > cap:
            if current > 1:
                axes.append(current)
                current = dim
            else:
                axes.append(dim)
                current = 1
        else:
            current *= dim
    if current > 1 or not axes:
        axes.append(current)
    return tuple(axes)


def _int_arg(args, key, default, minimum=1):
    value = args.get(key, default)
    return value if type(value) is int and value >= minimum else default


def _state_inventory(factors, opt, args, *, factor_itemsize=4):
    """Bytes of modeled persistent optimizer tensors (conservative where unqualified).
    bnb 0.50.2 uses blocksize 256, per-factor threshold and shared codebooks.
    Paged state is charged as resident. Python metadata/allocator overhead excluded.
    """
    total, quantized = 0, False
    moments = {"adamw8bit": 2, "adamw8bit_me": 2, "pagedadamw8bit": 2, "ademamix8bit": 3,
               "pagedademamix8bit": 3, "lion8bit": 1}.get(opt)
    for a, b in factors:
        n = a*b
        if moments:
            threshold = _int_arg(args, "min_8bit_size", 4096, 0)
            if n < threshold:
                total += 4*moments*n
            else:
                quantized = True
                total += moments*(n + 4*((n+255)//256))
            if args.get("max_unorm", 0):
                total += 4
        elif opt == "adafactor":
            total += 4*(a+b+1) + (4*n if args.get("beta1") is not None else 0)
        elif opt == "came":
            # FP32 first moment + two pairs of factored FP32 moments + RMS.
            total += 4*n + 8*(a+b) + 4
        elif opt == "prodigyplus":
            # z, second moment (factored FP32 or full factor dtype), sliced p0/s.
            # Include both anchors even when zero-initialized or SPEED omits s.
            factored = args.get("factored", True) and not args.get("use_focus", False) and max(a, b) >= 32
            total += factor_itemsize*n + ((4 if args.get("factored_fp32", True) else factor_itemsize)*(a+b)
                                         if factored else factor_itemsize*n) + 4*((n+10)//11) + 8
        elif opt == "prodigy":
            stride = _int_arg(args, "slice_p", 1)
            sliced = (n+stride-1)//stride
            # p0 and s; p0 is scalar when the initial factor is zero (worst case charged).
            # Prodigy does not allocate the first moment when beta1 is zero.
            betas = args.get("betas", (0.9, 0.999))
            first = not (isinstance(betas, (tuple, list)) and len(betas) == 2 and betas[0] == 0)
            # Native Prodigy allocates its moments and sliced anchors in p.dtype.
            total += factor_itemsize*((2 if first else 1)*n + 2*sliced)
        elif opt in ("automagic3", "automagic4"):
            window = min(64, max(2, _int_arg(args, "polarity_history", 8, 0)))
            # Automagic's packed history is uint8, row/column moments use
            # p.dtype and the per-parameter LR mirror is FP32.
            total += window*((n+7)//8) + factor_itemsize*(a+b) + 4
            if opt == "automagic4":
                total += 8  # one per-parameter sensitivity scalar plus conservative group share
        elif opt == "muon":
            # BatchedMuon and Muon initialize momentum with zeros_like(grad).
            total += factor_itemsize*n
        elif opt == "adamw":
            # torch.optim.AdamW uses parameter-dtype moments, unlike AdamW-ME.
            total += factor_itemsize*n*(3 if args.get("amsgrad") is True else 2) + 4
        else:
            total += n*state_bytes(opt)
            if opt == "adamw_me":
                total += 4 + (4*n if args.get("amsgrad") is True else 0)
    if quantized:
        total += 1024*(1 if moments == 1 else 2)
    return total


def factor_storage_bytes(desc, optimizer):
    """The family owns parameter/gradient dtype, independently of optimizer state.

    FamilyLoRA.add_trainable uses desc.trainable_dtype for all LoRA factors.
    State and scratch estimates remain conservative where not qualified.
    """
    return 2 if getattr(desc, "trainable_dtype", "fp32") == "bf16" else 4


def ema_shadow_gb(shapes, rank):
    """EMAWeights and TransactionalEMA keep FP32 shadows even for BF16 factors."""
    return EMA_BYTES * sum(max(1, int(rank)) * (o + i) for o, i in shapes) / 2**30


def adapter_gb(shapes, rank, optimizer, *, optimizer_args="", factor_itemsize=4) -> float:
    """GB a rank-`rank` LoRA on every Linear of `shapes` holds with `optimizer`: weights, gradients, its state."""
    rank = max(1, int(rank))
    shapes = list(shapes)
    opt = str(optimizer or "").strip().lower()
    soap = opt in ("soap", "puresoap")
    args = _args(optimizer_args)
    cap = _soap_cap(opt, optimizer_args) if soap else 0
    factors = _factor_shapes(shapes, rank)
    if factor_itemsize not in (2, 4):
        raise ValueError("unsupported factor storage size")
    total = 2*factor_itemsize*sum(a*b for a,b in factors) + _state_inventory(factors, opt, args, factor_itemsize=factor_itemsize)
    if opt in ("lion_me", "ademamix_me"):
        from fizgig.training.optimizer_me import RECIPES, bounded_payload
        total += bounded_payload((a*b for a,b in factors), RECIPES[opt][1])
    for o, i in shapes:
        if opt == "lora_tsd" and args.get("research_r13") == "compact" and args.get("budget") == "snr_inv":
            total += 8 * (1 + int(float(args.get("budget_fast_beta", 0)) > 0))
        if opt in ("polora", "polaris_me"):
            # FP32 momentum + per-channel Q/P + two warm-start vectors per factor.
            total += 4 * (i + o + 2 * min(rank, i) + 2 * min(rank, o))
        if soap:                                   # GG and Q per side (fp32) of the down (r, i) and up (o, r)
            soap_args = args if opt == "soap" else {}
            total += 8 * sum(d*d for a,b in ((rank,i),(o,rank))
                             for d in _soap_axes(a,b,cap,soap_args) if d <= cap)
    return total / 1024 ** 3


# What a step holds for a moment on top of that (bytes per trained weight) and over which weights at once: "group" for
# the optimizers that stack each shape group of same-sized weights and step it as one (PoLoRA and LoRA-TSD in fp32,
# Muon in bf16) - the largest group is the peak; "tensor" for the per-weight ones (fused AdamW, the 8-bit ones,
# Prodigy, Automagic, SOAP) - the largest single weight is.
STEP_BYTES = {"polora": (24, "group"), "lora_tsd": (16, "group"), "muon": (6, "group"), "cmuon": (6, "group"),
              "adamw": (8, "tensor"), "adamw8bit": (8, "tensor"), "pagedadamw8bit": (8, "tensor"),
              "ademamix8bit": (8, "tensor"), "pagedademamix8bit": (8, "tensor"), "lion8bit": (4, "tensor"),
              "prodigy": (12, "tensor"), "prodigyplus": (32, "tensor"), "automagic3": (8, "tensor"), "automagic4": (8, "tensor"),
              "soap": (16, "tensor"), "puresoap": (16, "tensor"), "adafactor": (8, "tensor"), "came": (20, "tensor")}
UNKNOWN_STEP_BYTES = (8, "tensor")
# An optimizer with a Compile option (PoLoRA): its compiled kernels keep two more fp32 copies of the largest group
# alive between calls, plus the compiler's own buffers on the card. Chris's 4070 Ti, Nov 2026: the same PoLoRA run
# took ~22 s a step uncompiled and ~66 s compiled at swap 17 (both spilled), so compile=True holds measurably more.
COMPILE_BYTES = {"polora": 8, "polaris_me": 8}
COMPILE_FIXED_GB = 0.25
EMA_BYTES = 4                                # the EMA's fp32 shadow, per trained weight
ADAPTER_FLOOR_GB = -0.25                     # a LoRA smaller than the figures' plans at most this much less
# The families' figures are peaks measured on big cards (a 5090 for Krea 2). On a card under 20 GB the allocator's
# reserve on top of the allocated peak and Windows' own share are a bigger part of the card: Chris's 4070 Ti (Krea 2,
# 0.25 MP, int8, Nov 2026) spilled at swap 17, planned ~0.45 GB under the figure's budget once the EMA, PoLoRA and the
# context LoRA were counted, and ran clean at swap 20. Applied only with the big-card table (not train_memory_small).
SMALL_CARD_GB = 20.0
SMALL_CARD_RESERVE_GB = 0.8


def optimizer_compiles(optimizer, optimizer_args="") -> bool:
    """Whether this optimizer runs compiled kernels: PoLoRA's Compile (on unless compile=False / 0 / off)."""
    if str(optimizer or "").strip().lower() not in COMPILE_BYTES:
        return False
    import re
    m = re.search(r"(?:^|\s)compile\s*=\s*(\S+)", str(optimizer_args or ""))
    if str(optimizer).strip().lower() == "polaris_me" and not m:
        return False
    return not (m and m.group(1).strip().lower() in ("false", "0", "off", "no"))


def _chunk_count(count, cost, budget):
    # Zero means unbounded. One matrix/pair must fit even below its estimated cost.
    try:
        budget = float(budget)
        if not math.isfinite(budget) or budget < 0:
            budget = 0
    except (ValueError, TypeError):
        budget = 0
    return count if budget == 0 else min(count, max(1, int(budget * 2**20 // cost)))


def step_gb(shapes, rank, optimizer, *, optimizer_args="", factor_itemsize=4) -> float:
    """Explicit tensor workspace estimate, not a bound on CUDA allocator/backend peaks."""
    shapes = list(shapes)
    if not shapes:
        return 0.0
    r = max(1, int(rank))
    opt = str(optimizer or "").strip().lower()
    args = _args(optimizer_args)
    factors = _factor_shapes(shapes, r)
    if opt in ("muon", "muon_me"):
        from fizgig.training.muon_me import scratch_per_matrix
        nesterov = args.get("nesterov", True)
        groups = Counter(factors)
        if opt == "muon_me":
            budget = args.get("chunk_memory_mib", 128)
            peak = max((cost := scratch_per_matrix(shape, factor_itemsize, nesterov)) *
                       _chunk_count(n, cost, budget) for shape, n in groups.items())
        else:
            lookahead = 4 * sum(a*b for a,b in factors) if nesterov else 0
            peak = lookahead + max(scratch_per_matrix(shape, 4, False) * n
                                   for shape, n in groups.items())
        return peak / 1024**3
    if opt in ("polora", "polaris_me"):
        # Native PoLoRA runs the same pair kernel with unbounded batches.
        budget = args.get("chunk_memory_mib", 128) if opt == "polaris_me" else 0
        peak = max((cost := 4 * (16*r*(i+o) + 32*r*r + 8*(i+o))) *
                   _chunk_count(n, cost, budget) for (o,i), n in Counter(shapes).items())
        return peak / 1024**3
    if opt in ("soap", "puresoap"):
        cap = _soap_cap(opt, optimizer_args)
        # Four FP32 square tensors simultaneously live at QR refresh. Count
        # the other enabled axis conservatively for retained outputs. Backend
        # workspace and FP64 eigensolver fallback still require qualification.
        # Eigh initialization may retry in FP64. Count input, eye/add and output/cast
        # conservatively as 32 bytes per enabled axis element; backend workspace remains unknown.
        soap_args = args if opt == "soap" else {}
        peak = max((16 + (8 if opt == "puresoap" and factor_itemsize == 2 else 0))*a*b + 32*sum(d*d for d in _soap_axes(a,b,cap,soap_args)
                                  if d <= cap) for a,b in factors)
        return peak / 1024**3
    if opt == "lora_tsd" and args.get("research_r13") == "compact":
        # Two FP64 eigenvector matrices, two FP64 inverse-root vectors,
        # two FP32 inverse Grams per active pair in the prepass cache.
        cache = len(shapes) * (24*r*r + 16*r)  # Gram eigenvectors use the actual factor rank even for narrow inputs
        # Retain broad transient heuristic until sequential workspace is calibrated.
        # Lower bound for explicit sequential stored-change QR: two doubled-rank
        # FP64 products plus the deltas. Retain the larger old transient estimate
        # until live CUDA allocator measurements qualify a smaller prediction.
        pair_peak = max(32*r*(i+o) for o,i in shapes)
        return (cache + max(pair_peak, _peak_weights(shapes, r, "group") * 16)) / 1024**3
    if opt == "lora_tsd":
        # Ordinary TSD's cold path explicitly forms d @ A or B @ d.
        # This is dense out*in, unlike Vesper's factored norm.
        return max(4*o*i + 16*r*(i+o) for o,i in shapes) / 1024**3
    if opt in ("adamw_me", "lion_me", "ademamix_me"):
        from fizgig.training.optimizer_me import RECIPES, bounded_payload
        scratch = bounded_payload((a*b for a,b in factors), RECIPES[opt][1])
        # AdamW foreach: conservative two weight-sized temporaries per group.
        # Lion scratch is persistent; AdEMAMix packs up to two moment planes.
        copies = 2 if opt in ("adamw_me", "ademamix_me") else 0
        if factor_itemsize == 2:
            copies += 2 if opt == "adamw_me" else 1
        return copies*scratch / 2**30
    if opt == "adamw8bit_me":
        opt = "adamw8bit"
    if opt == "adamw" and args.get("fused") is False and args.get("foreach") is not False:
        return 8*sum(a*b for a,b in factors) / 1024**3
    per, scope = STEP_BYTES.get(opt, UNKNOWN_STEP_BYTES)
    return _peak_weights(shapes, r, scope) * per / 1024 ** 3


def _peak_weights(shapes, rank, scope) -> int:
    r = max(1, int(rank))
    if not shapes:
        return 0
    if scope == "group":
        groups = {}
        for o, i in shapes:
            groups[(o, i)] = groups.get((o, i), 0) + r * (o + i)
        return max(groups.values())
    return max(r * max(o, i) for o, i in shapes)      # the larger of a pair's two factors


def file_weights_gb(path, bytes_per=2) -> float:
    """GB a frozen LoRA file takes on the GPU, loaded in bf16 (every tensor in its header); 0 when it can't be read."""
    try:
        from fizgig.utils.st_meta import _header
        with open(path, "rb") as f:
            _n, head = _header(f)
    except Exception:
        return 0.0
    n = 0
    for k, info in head.items():
        shape = (info or {}).get("shape") if isinstance(info, dict) and k != "__metadata__" else None
        if shape:
            n += _numel(shape)
    return n * bytes_per / 1024 ** 3


# Frozen files (a context LoRA, a training adapter) are not merged into the base weights. FamilyLoRA.add_file
# keeps them as a separate forward path (W x + s * B(A(x))) in bf16, and LoRAFactor is skipped by block-swap
# offloaders (its class name does not end in "Linear"), so the whole adapter stays resident on the GPU. Only the
# low-rank intermediate of the busiest block is an extra at the run's resolution (frozen adapters do not keep
# intermediates for backward; with checkpointing only one block is live).
FROZEN_BYTES = 2
_DOWN_SUF = (".lora_down.weight", ".lora_A.weight", ".lora.down.weight")
_UP_SUF = (".lora_up.weight", ".lora_B.weight", ".lora.up.weight")
_OTHER_WT = (".lokr_w1_a", ".lokr_w1_b", ".lokr_w2_a", ".lokr_w2_b", ".lokr_w1", ".lokr_w2",
             ".hada_w1_a", ".hada_w1_b", ".hada_w2_a", ".hada_w2_b")
_BLOCK_RE = re.compile(
    r"(?:^|[._])(?:double_blocks?|single_blocks?|transformer_blocks?|blocks?|layers?)[._](\d+)(?:[._]|$)",
    re.I,
)


def _numel(shape) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n if shape else 0


def _stem_kind(key):
    for suf in _DOWN_SUF:
        if key.endswith(suf):
            return key[:-len(suf)], "down"
    for suf in _UP_SUF:
        if key.endswith(suf):
            return key[:-len(suf)], "up"
    for suf in _OTHER_WT:
        if key.endswith(suf):
            return key[:-len(suf)], "other"
    return None, None


def inspect_frozen_lora(path) -> dict:
    """A frozen LoRA file's GPU footprint, read from its header only (nothing loaded).

    Fizgig loads frozen adapters in bf16 (families/lora.py LoRALinear.add), even when the file is fp32, and
    only the down/up (or A/B, LoKR, LoHa) weights stay on the card. Returns rank, layer count, weight GB,
    and whether the header could be read (otherwise a file-size fallback)."""
    name = os.path.basename(str(path or ""))
    out = {"path": path, "name": name, "rank": None, "layers": 0, "block_layers": 0,
           "weights_gb": 0.0, "ok": False, "fallback": False, "kind": "lora"}
    if not path:
        return out
    if not os.path.isfile(path):
        logger.warning("[vram] %s is missing; not counted in the plan", name or path)
        return out
    try:
        from fizgig.utils.st_meta import _header
        with open(path, "rb") as f:
            head = _header(f)[1]
    except Exception:
        gb = os.path.getsize(path) / 1024 ** 3
        logger.warning("[vram] couldn't read %s; using its file size (%.2f GB)", name, gb)
        out.update(weights_gb=gb, fallback=True)
        return out

    tensors = []
    for k, info in head.items():
        if k == "__metadata__" or not isinstance(info, dict):
            continue
        shape = info.get("shape")
        if shape:
            tensors.append((k, tuple(int(d) for d in shape)))

    elems, ranks, stems, other = 0, [], [], False
    counted = set()
    for k, shape in tensors:
        stem, kind = _stem_kind(k)
        if stem is None:
            continue
        elems += _numel(shape)
        counted.add(k)
        if kind == "down":
            ranks.append(int(shape[0]))          # (rank, in, [kH, kW])
            stems.append(stem)
        elif kind == "other":
            other = True
            stems.append(stem)

    if not counted:                              # unusual key names: skip alpha / bias (they don't stay on the GPU)
        twod = []
        for k, shape in tensors:
            kl = k.lower()
            if k.endswith(".alpha") or k.endswith(".diff_b") or kl.endswith(".bias"):
                continue
            elems += _numel(shape)
            if len(shape) >= 2:
                ranks.append(int(min(shape[:2])))
                twod.append(k)
        stems = twod[:len(twod) // 2] or twod    # each module is a down/up pair

    layers = len(set(stems))
    rank = None
    if ranks:
        lo, hi = min(ranks), max(ranks)
        rank = lo if lo == hi else (lo, hi)
    groups = {}
    for stem in set(stems):
        m = _BLOCK_RE.search(stem)
        if m:                                        # only numbered blocks; outside layers aren't all live at once
            groups[m.group(1)] = groups.get(m.group(1), 0) + 1
    out.update(ok=True, rank=rank, layers=layers,
               block_layers=max(groups.values()) if groups else (1 if layers else 0),
               weights_gb=elems * FROZEN_BYTES / 1024 ** 3,
               kind="lokr" if other and not ranks else "lora")
    return out


def frozen_act_gb(rank, block_layers, *, megapixels=0.25, pictures=1, bucket_step=16) -> float:
    """GB of the low-rank intermediate at the run's size, for the busiest block (the peak: frozen adapters do
    not keep intermediates for backward, and with checkpointing only one block is live)."""
    r = max(rank) if isinstance(rank, tuple) else int(rank or 0)
    if r <= 0 or int(block_layers or 0) <= 0:
        return 0.0
    step = max(1, int(bucket_step or 16))
    tokens = max(1, int(float(megapixels if megapixels is not None else 0.25) * 1e6 / (step * step)))
    return tokens * max(1, int(pictures or 1)) * r * FROZEN_BYTES * int(block_layers) / 1024 ** 3


def frozen_file_term(path, *, megapixels=None, pictures=1, bucket_step=16) -> tuple:
    """(plan-line label, GB) for one frozen LoRA, or ("", 0) when there is nothing to count."""
    info = inspect_frozen_lora(path)
    gb = info["weights_gb"]
    if info["ok"] and not info["fallback"]:
        gb += frozen_act_gb(info["rank"], info["block_layers"], megapixels=megapixels,
                            pictures=pictures, bucket_step=bucket_step)
    if gb <= 0:
        return "", 0.0
    name = info["name"] or os.path.basename(str(path))
    if info["fallback"]:
        return f"{name} (from file size)", gb
    bits = []
    if info["kind"] != "lora" and info["rank"] is None:
        bits.append("LoKR")
    elif isinstance(info["rank"], tuple):
        bits.append(f"rank {info['rank'][0]}-{info['rank'][1]}")
    elif info["rank"] is not None:
        bits.append(f"rank {info['rank']}")
    if info["layers"]:
        bits.append(f"{info['layers']} layers" if info["layers"] != 1 else "1 layer")
    return (f"{name} ({', '.join(bits)})" if bits else name), gb


def extra_gb(desc, dit_path, network_type, rank, optimizer, *, optimizer_args="", ema=False, frozen_files=(),
             card_gb=None, megapixels=None, pictures=1, details=False, shapes=None) -> tuple:
    """(GB, why) this run holds beyond what the family's figures were measured with (their recipe:
    TRAIN_MEMORY_RECIPE, rank 16 on AdamW8bit unless the family says otherwise), every term from this run's own
    choices:
      * the LoRA and its optimizer: weights + gradients + state against the recipe's - a proper difference, so a
        smaller LoRA or a lighter optimizer plans less (never below ADAPTER_FLOOR_GB) - plus the difference in what
        one optimizer step holds for a moment (STEP_BYTES), and compiled kernels' extra (COMPILE_BYTES);
      * the EMA's fp32 shadow; frozen LoRA files (a context LoRA, a training adapter) in bf16 at the file's real
        rank and layer count, plus a little for the low-rank intermediate at this run's size;
      * on a card under SMALL_CARD_GB planned from big-card figures, SMALL_CARD_RESERVE_GB.
    The adapter terms need a plain LoRA and a readable model file (LoKr's factors are far smaller: 0 for them)."""
    terms = []
    plain = str(network_type or "lora").lower() == "lora"
    shapes = (linear_shapes(dit_path) if shapes is None else shapes) if (dit_path and plain) else []
    opt = str(optimizer or "").strip().lower()
    if opt in ("automagic3", "automagic4") and getattr(desc, "automagic_sign_window", None) and "polarity_history" not in optimizer_args:
        optimizer_args = f"{optimizer_args} polarity_history={desc.automagic_sign_window}".strip()
    if shapes:
        ref_rank, ref_opt = getattr(desc, "train_memory_recipe", None) or TRAIN_MEMORY_RECIPE
        ref_resident = adapter_gb(shapes, ref_rank, ref_opt)
        ref_scratch = step_gb(shapes, ref_rank, ref_opt)
        itemsize = factor_storage_bytes(desc, opt)
        resident = adapter_gb(shapes, rank, opt, optimizer_args=optimizer_args, factor_itemsize=itemsize) - ref_resident
        scratch = step_gb(shapes, rank, opt, optimizer_args=optimizer_args, factor_itemsize=itemsize) - ref_scratch
        d = resident + scratch
        # Keep the old FP32 budget as a conservative floor until matched BF16
        # whole-run CUDA peaks qualify a lower launch budget.
        unqualified_headroom = 0.
        if itemsize == 2:
            legacy = (adapter_gb(shapes, rank, opt, optimizer_args=optimizer_args) - ref_resident
                      + step_gb(shapes, rank, opt, optimizer_args=optimizer_args) - ref_scratch)
            unqualified_headroom = max(0., legacy - d)
        if details:
            terms.append(("LoRA, gradients and optimizer state adjustment", resident))
            terms.append(("Optimizer workspace adjustment", scratch))
            if unqualified_headroom:
                terms.append(("Uncalibrated BF16 runtime headroom", unqualified_headroom))
            if d + unqualified_headroom < ADAPTER_FLOOR_GB:
                terms.append(("Conservative adapter floor", ADAPTER_FLOOR_GB - d - unqualified_headroom))
        else:
            terms.append((f"rank {int(rank)} {opt} vs the figures' rank {ref_rank} {ref_opt}",
                          max(ADAPTER_FLOOR_GB, d + unqualified_headroom)))
        if optimizer_compiles(opt, optimizer_args):
            c = _peak_weights(shapes, rank, "group") * COMPILE_BYTES[opt] / 1024 ** 3 + COMPILE_FIXED_GB
            terms.append((f"{opt} compile", c))
        if ema:
            terms.append(("EMA", ema_shadow_gb(shapes, rank)))
    step = getattr(desc, "bucket_step", None) or 16
    for f in frozen_files or ():
        if f:
            label, w = frozen_file_term(f, megapixels=megapixels, pictures=pictures, bucket_step=step)
            if w:
                terms.append((label, w))
    r = reserve_gb(desc, card_gb)
    if r:
        terms.append((f"{float(card_gb):.0f} GB card reserve", r))
    gb = sum(v for _n, v in terms)
    why = (" + ".join(f"{n} {v:+.2f}" for n, v in terms) + f" = {gb:+.2f} GB on the figures") if terms else ""
    return (gb, why, terms) if details else (gb, why)


def target_inventory(driver, dit_path, *, blocks=(), global_replay=False):
    """Exact name/shape census when the driver's static block map covers the header.
    A partial or ambiguous match returns None; never quietly count half a model.
    """
    from fizgig.utils.st_meta import read_header
    try:
        groups = driver.block_map(None)
        chosen = set(blocks or ())
        if global_replay:
            chosen = {b.id for b in groups[0].blocks}
        names = sorted(set(driver.lora_target_names(None)))
        if chosen:
            names = [n for n in names if driver.block_of(n) in chosen]
        hdr = read_header(dit_path)
        keys = [k for k, v in hdr.items() if k.endswith(".weight") and isinstance(v, dict)
                and len(v.get("shape") or ()) == 2]
        if not names:
            return None
        prefixes = {k[:-len(names[0])-7] for k in keys
                    if k == names[0]+".weight" or k.endswith("."+names[0]+".weight")}
        valid = [prefix for prefix in prefixes if all(prefix+n+".weight" in keys for n in names)]
        if len(valid) != 1:
            return None
        prefix = valid[0]
        return [(n, tuple(map(int, hdr[prefix+n+".weight"]["shape"]))) for n in names]
    except Exception:
        return None


def recipe_key(desc_key, precision, run, inventory, *, megapixels, pictures, swap=None):
    """Fingerprint the actual planner inputs, never reuse a low-cap run at a high cap."""
    def file_identity(path):
        if not path:
            return None
        try:
            st = os.stat(path)
            return [os.path.normcase(os.path.abspath(path)), st.st_size, st.st_mtime_ns]
        except OSError:
            return [str(path), None, None]
    payload = dict(
        optimizer_args=_args(run.get("optimizer_args") or ""),
        rank=run.get("network_dim"), ema=run.get("ema_decay"),
        targets=inventory, blocks=sorted(run.get("train_blocks") or ()),
        options=run.get("family_options") or {}, global_replay=bool(run.get("global_replay")),
        selective=bool(run.get("selective_global_replay")),
        reclaim=bool(run.get("auto_reclaim")),
        checkpointing=None if run.get("gradient_checkpointing") in (None, "auto") else run.get("gradient_checkpointing"),
        accumulation=run.get("gradient_accumulation_steps", 1),
        model=file_identity(run.get("dit_path")),
        archive=file_identity(run.get("refined_archive")) if precision == "refined_int4" else None,
        frozen=[file_identity(run.get(k)) for k in ("training_adapter", "context_lora_path")] + [file_identity(p) for p in run.get("stage_frozen_paths", [])],
        mp=round(float(megapixels), 6), pictures=int(pictures))
    if desc_key == "krea2":
        # Rebaseline all Krea2 phase observations. Older entries may reflect
        # an unhealthy optimizer or the additive preview estimate.
        payload["replay_memory_schema"] = 4
        payload["krea2_memory_schema"] = 3
        payload["swap"] = swap
        payload["previews"] = bool(run.get("previews"))
        payload["preview_mp"] = round(float(run.get("preview_mp", 1.)), 6)
    if desc_key == "anima":
        payload["memory_schema"] = 2
        payload["swap"] = swap
        payload["preview_mp"] = round(float(run.get("preview_mp", 1.)), 6)
    if run.get("ema_on_cpu"):
        payload["ema_on_cpu"] = True
    # Preserve the historic default fingerprint; explicit compile overrides
    # must not share corrections with Auto or with one another.
    compile_mode = str(run.get("compile_blocks") or "auto").lower()
    if compile_mode != "auto":
        payload["compile_blocks"] = compile_mode
    token = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:24]
    return key(desc_key, precision, run.get("network_type"), run.get("optimizer_type")) + "|" + token


def shared_plan(desc, driver, precision, swap, *, run, megapixels, pictures=1,
                free_gb=None, card_gb=None, margin_gb=None, gpu=None, previews=False,
                use_history=True, include_adapter=True):
    """One shared figures-based plan for trainer and web. All numbers are GiB.

    The measured family baseline already includes an adapter. Report adjustments,
    not fictitious absolute allocations of the model and activation buffers.
    No fit promise when the matrix census is unavailable or layout is unsupported.
    """
    from fizgig.families import quant
    free_gb = quant.free_vram_gb() if free_gb is None else free_gb
    card_gb = quant.card_gb() if card_gb is None else card_gb
    safety = margin(margin_gb)
    # Small-card Krea previews cap their longest side. Area is an upper
    # bound for a nonsquare requested preview and exact for square previews.
    cap = getattr(desc, "preview_small_card_cap", 0)
    if desc.key == "krea2" and cap and card_gb is not None and 0 < card_gb < 20:
        run = {**run, "preview_mp": min(float(run.get("preview_mp", 1.)), cap**2/1e6)}
    dit = run.get("dit_path")
    network = run.get("network_type") or "lora"
    rank = run.get("network_dim") or 16
    opt = run.get("optimizer_type") or "adamw"
    args = run.get("optimizer_args") or ""
    ema = quant.adapter_ema(run)
    inventory = target_inventory(driver, dit, blocks=run.get("train_blocks"), global_replay=run.get("global_replay")) if dit and str(network).lower()=="lora" else None
    shapes = [shape for _, shape in inventory] if inventory is not None else (linear_shapes(dit) if dit and str(network).lower()=="lora" else [])
    extra, why, terms = (extra_gb(desc, dit, network, rank, opt, optimizer_args=args,
                                  ema=ema, frozen_files=(run.get("context_lora_path"), run.get("training_adapter"), *run.get("stage_frozen_paths", [])),
                                  card_gb=card_gb, megapixels=megapixels, pictures=pictures, details=True, shapes=shapes)
                         if include_adapter else (0.0, "", []))
    cpu_ema = bool(ema and run.get("ema_on_cpu") and include_adapter)
    # FP32 shadow + at most one raw snapshot + one shadow-sized allowance
    # for pinned allocator retention, checkpoint copies and CPU conversion.
    # Do not claim a complete RAM peak when the factor census is not exact.
    ema_host_gib = 3 * ema_shadow_gb(shapes, rank) if cpu_ema and inventory is not None and shapes else 0.
    sf_backup_gib = (ema_shadow_gb(shapes, rank) if str(opt).strip().lower() == "prodigyplus"
                     and include_adapter and inventory is not None and shapes else 0.)
    # Published upstream peaks are not measured here; budget the observed
    # overhead conservatively rather than counting either experiment as a VRAM saving.
    perf_terms = []
    if desc.key == "krea2":
        from fizgig.families.thinning import parse_background_kept
        options = run.get("family_options") or {}
        if str(options.get("krea2_native_gqa", "")).lower() in ("1", "true", "on", "yes"):
            perf_terms.append(("Unpadded attention provisional reserve", 0.9))
        if parse_background_kept(options.get("background_kept")) < 1:
            perf_terms.append(("Background thinning provisional reserve", 1.0))
    perf_reserve = sum(value for _, value in perf_terms)
    replay_history = desc.key == "krea2"
    # Normalize the preview flag to the same effective value at both callers.
    run = {**run, "previews": bool(previews)}
    def keys_for(n):
        return {p: recipe_key(desc.key, p, run, inventory, megapixels=megapixels, pictures=pictures,
                              swap=n if replay_history else None) for p in desc.precisions}
    # Staged/mixed-resolution workload evidence remains advisory until the
    # active view mixture and frozen payload are matched at both call sites.
    apply_history = use_history and not run.get("staged_memory_advisory")
    def corrections_for(keys):
        return {p: learned(keys[p], desc=desc, previews=previews, card_gb=card_gb, gpu=gpu)[:2]
                for p in desc.precisions} if apply_history else {}
    keys = keys_for(swap)
    # Joint Auto candidates use their own layout-specific history below.
    corr = {} if replay_history and swap == -1 else corrections_for(keys)
    # Same provisional estimates for UI and trainer. A compatible Auto
    # request considers joint budgets before resolving precision or swap.
    from fizgig.families.hardware_plan import (host_memory_snapshot, krea2_replay_storage,
        krea2_estimated_candidates, choose_replay_estimate, replay_workload_growth,
        Budget, REPLAY_HOST_MARGIN_GIB, replay_precision_delta)
    host = host_memory_snapshot()
    estimated = None
    assessed = ()
    raw_gib = 0.
    delta = 0.
    optimizer_growth = 0.
    calibrated_replay = False
    replay_anchor_model = False
    selective = bool(run.get("selective_global_replay", getattr(driver, "selective_global_replay", False)))
    from fizgig.krea2.refined_int4_archive import packed_optimizer_supported
    selector_anchor = selector_block = 0.
    if selective and inventory is not None:
        per_block = {}
        for name,(o,i) in inventory:
            key = name.split(".")[1]
            per_block[key] = per_block.get(key,0.) + 4*int(rank)*(o+i)/2**30
        selector_anchor = sum(per_block.values())
        selector_block = max(per_block.values(), default=0.)
    packed_problem = ""
    estimate_without_archive = bool(run.get("estimate_without_archive"))
    archive_missing = False
    if desc.key == "krea2" and precision in ("auto", "refined_int4"):
        from fizgig.krea2.refined_int4_archive import qualification_recipe, available_archive
        try:
            qualification_recipe(family=desc.key, precision="refined_int4",
                archive_path=run.get("refined_archive"), global_replay=bool(run.get("global_replay")),
                selective=selective, optimizer=str(opt), swap=swap, allow_auto_swap=True,
                auto_batch=bool(run.get("auto_batch")), auto_reclaim=bool(run.get("auto_reclaim")),
                estimate_without_archive=estimate_without_archive)
            if type(pictures) is not int or pictures < 1 or str(network).lower() != "lora":
                raise ValueError("Refined INT4 requires ordinary fixed-batch LoRA")
            archive_missing = not available_archive(run.get("refined_archive"))
            if archive_missing and not estimate_without_archive:
                raise ValueError("Refined INT4 archive is missing or has the wrong size")
        except ValueError as exc:
            packed_problem = str(exc)
    from fizgig.families import calibration_dec9 as dec9
    measured_profile, calibration_reason = (
        dec9.krea2_profile_assessment(run, inventory, megapixels, pictures, gpu, card_gb, previews=previews)
        if desc.key == "krea2" and include_adapter else (None, "adapter peak model not requested"))
    if run.get("stage_frozen_paths") or run.get("staged_memory_advisory"):
        measured_profile, calibration_reason = None, "staged/frozen workload differs from measured reference"
    measured_phases = None
    def phase_model(p, n, c, anchor):
        return dec9.krea2_phases(measured_profile, p, n, c, anchor)
    # Explicit Native INT8 Global Replay uses the joint planner even when
    # the device or recipe is outside the measured Dec 9 envelope.
    native_replay = bool(desc.key == "krea2" and precision == "int8"
                         and run.get("global_replay") and inventory is not None
                         and len(inventory) == 224)
    packed_joint = (desc.key == "krea2" and
                    (precision == "refined_int4" or run.get("refined_auto") or run.get("refined_auto_resolved")))
    full_joint_inventory = (target_inventory(driver, dit, global_replay=True)
                            if packed_joint and not run.get("global_replay") else inventory)
    batched_native = desc.key == "krea2" and pictures > 1 and bool(run.get("global_replay")) and precision in ("auto", "int8")
    if (desc.key == "krea2" and full_joint_inventory is not None and inventory is not None and pictures >= 1
            and math.isfinite(megapixels) and megapixels > 0
            and (precision == "refined_int4" or (precision == "auto" and run.get("refined_auto"))
                 or (precision == "int8" and (run.get("refined_auto_resolved") or measured_profile is not None or native_replay)) or batched_native)):
        from fizgig.krea2.refined_int4_archive import available_archive, auto_device_supported
        try:
            raw_gib = os.path.getsize(dit)/2**30
        except OSError:
            raw_gib = 0.
        refined_ok = (precision in ("int8", "refined_int4") or
                      (not packed_problem and (estimate_without_archive or available_archive(run.get("refined_archive"))) and auto_device_supported()))
        if (refined_ok or batched_native) and raw_gib > 0:
            # The empirical anchor already includes rank32 Muon-ME and EMA.
            # Only charge additional workspace/residency above that recipe.
            anchor_extra, _ = extra_gb(desc, dit, "lora", 32, "muon_me", ema=True,
                card_gb=card_gb, megapixels=megapixels, pictures=pictures, shapes=shapes)
            if include_adapter:
                # Rank growth and optimizer growth are independent. Do not
                # let an empirical rank floor swallow a heavier optimizer.
                ref_extra,_ = extra_gb(desc,dit,"lora",rank,"muon_me",ema=True,
                    card_gb=card_gb,megapixels=megapixels,pictures=pictures,shapes=shapes)
                reference = optimizer_components(desc,shapes,rank,"muon_me",exact=True)
                current = optimizer_components(desc,shapes,rank,opt,optimizer_args=args,exact=True)
                optimizer_growth = max(0.,sum(current[k]-reference[k] for k in
                    ("resident_gib","workspace_gib","compile_gib")))
                delta = max(0.,ref_extra-anchor_extra,extra-anchor_extra-optimizer_growth)
            # Scope the measured-anchor model to ordinary eager replay within
            # the rank/resolution envelope, independent of optimizer and GPU name.
            replay_anchor_model = bool(include_adapter and run.get("global_replay") and pictures == 1
                and 32 <= int(rank) <= 64 and 0 < megapixels <= 1248**2/1e6
                # Replay Auto/Outside are eager at runtime, just like Off.
                and ema and not cpu_ema and str(run.get("compile_blocks") or "auto").lower() in ("auto", "outside", "off")
                and current["compile_gib"] == 0. and not perf_reserve
                and not run.get("context_lora_path") and not run.get("training_adapter") and not run.get("stage_frozen_paths")
                and not run.get("auto_batch") and not run.get("auto_reclaim")
                and packed_optimizer_supported(opt))
            if replay_anchor_model:
                optimizer_growth = sum(current[k]-reference[k] for k in ("resident_gib","workspace_gib","compile_gib"))
                delta = max(0., ref_extra-anchor_extra)
            history = {p: perf_reserve + corr.get(p, (0., ""))[0] for p in desc.precisions}
            if replay_history and apply_history and swap == -1:
                for candidate_swap in range(27):
                    for candidate_precision, (value, _) in corrections_for(keys_for(candidate_swap)).items():
                        history[candidate_precision, candidate_swap] = perf_reserve + value
            def native_peak(n):
                native = quant.predicted_gb(desc, "int8", n, megapixels, pictures)
                return None if native is None else native + max(0., extra)
            def refined_native_peak(n):
                native = quant.predicted_gb(desc, "int8", n, megapixels, pictures)
                # The measured packed anchor uses Muon-ME with EMA. A lighter
                # requested optimizer cannot lower the conservative native floor.
                floor = max(extra, anchor_extra, ref_extra if include_adapter else 0.)
                return None if native is None else native + max(0., floor)
            # Trial only within the measured replay workload envelope. Do not
            # relax Standard, unfamiliar optimizers, frozen adapters or compile.
            calibrated_replay = bool(pictures == 1 and include_adapter and run.get("global_replay")
                and int(rank) == 32 and 0.95 <= megapixels <= 1.05
                and ema and not run.get("context_lora_path") and not run.get("training_adapter") and not run.get("stage_frozen_paths")
                and str(opt).lower() == "lora_tsd"
                and _args(args).get("research_r13") == "compact"
                and _args(args).get("budget") == "snr_inv"
                and current["compile_gib"] == 0.)
            candidates = krea2_estimated_candidates(full_joint_inventory, raw_gib, megapixels,
                native_peak=native_peak, global_replay=bool(run.get("global_replay")),
                refined_available=refined_ok and (precision == "refined_int4" or bool(run.get("refined_auto")) or bool(run.get("refined_auto_resolved"))),
                adjustment_gib=delta, rank=int(rank), pictures=pictures,
                batch_extra_gib=quant.batch_extra(desc, megapixels, pictures),
                optimizer_growth_gib=optimizer_growth,
                selective_host_gib=selector_anchor+3*selector_block,
                selective_gpu_gib=2*selector_block,
                refined_native_peak=refined_native_peak,
                history_by_precision=history,
                previews=previews, host_available_gib=host["host_available_gib"],
                host_total_gib=host["host_total_gib"], direct_pin=quant.pin_swap_requested(),
                preview_mp=run.get("preview_mp", 1.), calibrated_replay=calibrated_replay,
                ema_host_gib=ema_host_gib + sf_backup_gib,
                replay_anchor_model=replay_anchor_model, phase_model=phase_model)
            estimated, assessed = choose_replay_estimate(candidates,
                Budget(free_gb, host["host_available_gib"], safety, REPLAY_HOST_MARGIN_GIB),
                # Capacity policy applies to all eligible replay workloads,
                # including higher ranks/MP. The legacy-floor exception remains
                # restricted to calibrated_replay.
                precision=precision, swap=swap,
                pressure_trial=bool(run.get("global_replay")))
    # Auto still prefers a fitting candidate. If no estimated fit exists,
    # select the least-shortfall compatible layout, without claiming it fits.
    # Prefer candidates whose exact storage lower bounds do not exceed live
    # memory. Unknown telemetry is not itself a reason to abort.
    if estimated is None and assessed:
        from fizgig.families.hardware_plan import storage_shortfalls
        host_free = host["host_available_gib"]
        def fallback_key(a):
            storage = krea2_replay_storage(full_joint_inventory, a.candidate.precision,
                                          a.candidate.swap, megapixels, pictures)
            hard = bool(storage_shortfalls(storage, free_gb, host_free))
            if storage and host_free is not None:
                hard = hard or storage["host_masters_gib"] + selector_anchor > host_free
            gpu_deficit = max(0., a.gpu_peak_gib+safety-free_gb) if free_gb is not None else 0.
            host_deficit = max(0., a.host_peak_gib+REPLAY_HOST_MARGIN_GIB-host_free) if host_free is not None else 0.
            return (hard, gpu_deficit+host_deficit, -a.candidate.swap,
                    a.candidate.precision != "int8")
        known = [a for a in assessed if a.status in ("no_fit", "unknown")
                 and a.gpu_peak_gib is not None and a.host_peak_gib is not None]
        if known:
            estimated = min(known, key=fallback_key)
    # For a manually requested layout, show its known peaks even if live
    # budget telemetry is missing. This never changes an unknown into a fit.
    if estimated is None and precision == "refined_int4" and swap >= 0 and len(assessed) == 1:
        candidate = assessed[0]
        if candidate.gpu_peak_gib is not None and candidate.host_peak_gib is not None:
            estimated = candidate
    if estimated is not None:
        p, n = estimated.candidate.precision, estimated.candidate.swap
        measured_phases = phase_model(p, n, krea2_replay_storage(full_joint_inventory, p, n, megapixels, pictures),
                                     krea2_replay_storage(full_joint_inventory, p, 26, megapixels))
        reason = ("Provisional measured replay-anchor estimate" if replay_anchor_model else
                  "Provisional calibrated replay-anchor estimate" if calibrated_replay else "Provisional joint RAM/VRAM estimate from Phase 13–16 and exact block storage"
                  if run.get("global_replay") else
                  "Provisional Standard estimate: full checkpoint boundaries, replay anchor and native training floor; not a measured Standard peak")
        if measured_phases is not None:
            reason = "Dec 9 measured phase model (provisional 4070 Ti interpolation)"
            if measured_phases["batch_paging_risk"]:
                reason += "; batch 4 paged heavily in calibration; reduce batch"
        elif pictures > 1:
            reason += "; fixed batch activation cost is provisional, not CUDA-qualified"
        if measured_phases is None and desc.key == "krea2":
            reason += "; Dec 9 phase reference not applied: " + (
                calibration_reason or "precision or swap layout outside measured range")
        elif measured_phases is not None and run.get("auto_reclaim"):
            reason += "; normal training phases only; recovery-operation peak unmeasured"
        if estimated.status != "fits":
            reason += "; " + estimated.reason
    elif precision == "refined_int4":
        # Do not feed the packed runtime to a generic NF4 or INT8 table.
        # Manual qualification only until full phase calibration is available.
        if desc.key != "krea2":
            raise ValueError("Refined INT4 is only a Krea 2 precision")
        p, n = precision, swap
        if pictures < 1:
            why_unknown = "requires a positive fixed batch size"
        elif inventory is None:
            why_unknown = "could not match the RAW model's LoRA target inventory"
        elif not math.isfinite(megapixels) or megapixels <= 0:
            why_unknown = "invalid training resolution"
        elif raw_gib <= 0:
            why_unknown = "RAW model size unavailable"
        elif not assessed:
            why_unknown = "main-block storage map or requested swap layout unsupported"
        else:
            why_unknown = "could not resolve both GPU and host memory budgets"
        reason = "Refined INT4: " + why_unknown
    elif batched_native:
        p, n, reason = "int8", swap, "Batched replay: joint memory estimate unavailable"
        packed_problem = reason
    else:
        layout_history = None
        if replay_history and swap == -1 and apply_history:
            layout_history = {(prec, layout): value
                              for layout in range(driver.max_blocks_to_swap()+1)
                              for prec, (value, _) in corrections_for(keys_for(layout)).items()}
        # For explicit Anima INT8 Auto-swap, try the measured zero-swap
        # layout before the older family table. Do not change precision.
        anima_zero = (dec9.anima_phases(run, "int8", 0, megapixels, pictures, gpu, card_gb, previews=previews)
                      if desc.key == "anima" and include_adapter and inventory is not None and precision == "int8" and swap in (-1,0) else None)
        if anima_zero is not None and (swap == 0 or (free_gb is not None and max(anima_zero[k] for k in ("load","train","preview")) + safety + corr.get("int8",(0.,""))[0] <= free_gb)):
            p, n, reason = "int8", 0, "Dec 9 measured Anima INT8 phase reference"
        else:
            p, n, reason = quant.plan(desc, driver, precision, swap, free_gb=free_gb,
                                  margin_gb=safety, megapixels=megapixels, pictures=pictures,
                                  extra_gb={p: extra + perf_reserve + 2*selector_block + c for p, (c, _) in corr.items()}
                                  or (extra + perf_reserve + 2*selector_block), dit_path=dit,
                                  layout_extra_gb=layout_history,
                                  retire_krea_nf4=bool(run.get("retire_krea_nf4")))
    if desc.key == "anima" and include_adapter and inventory is not None:
        measured_phases = dec9.anima_phases(run, p, n, megapixels, pictures, gpu, card_gb, previews=previews)
    if replay_history and swap == -1 and n >= 0:
        keys = keys_for(n)
        corr = corrections_for(keys)
    correction_value = corr.get(p, (0.0, ""))[0]
    # The trainer preserves explicit swap; Auto NF4 on non-streaming families uses zero.
    base = None if measured_phases is not None else quant.predicted_gb(desc, p, n, megapixels, pictures)
    census = bool(shapes)
    exact = inventory is not None
    peak = base + extra + perf_reserve + correction_value + 2*selector_block if base is not None else None
    total = peak + safety if peak is not None else None
    # Display the calibrated batch increment separately, without changing the peak.
    batch_extra = quant.batch_extra(desc, megapixels, pictures)
    split_batch = base is not None and batch_extra > 0 and base >= batch_extra
    breakdown = [["Measured family baseline (includes reference LoRA)", base-batch_extra if split_batch else base]]
    if split_batch:
        breakdown.append(["Additional batch memory", batch_extra])
    breakdown.extend([label, value] for label, value in [*terms, *perf_terms])
    if selector_block:
        breakdown.append(["Selective probe allowance", 2*selector_block])
    if correction_value:
        breakdown.append(["Learned upward adjustment", correction_value])
    breakdown.append(["Safety margin", safety])
    components = None
    if desc.key == "krea2" and run.get("global_replay") and inventory is not None:
        components = krea2_replay_storage(inventory, p, n, megapixels, pictures)
    if p == "refined_int4" and not run.get("global_replay") and full_joint_inventory is not None:
        components = krea2_replay_storage(full_joint_inventory, p, n, megapixels, pictures)
        if components is not None:
            components = {**components, "host_replay_modeled_gib": 0.}
    display_storage = components
    full_inventory = None
    if desc.key == "krea2" and dit:
        # Standard training may target only a subset of blocks. For display,
        # census the entire main-block inventory, not the trainable subset.
        full_inventory = target_inventory(driver, dit, global_replay=True)
        if full_inventory is not None:
            storage = krea2_replay_storage(full_inventory, p, n, megapixels, 1)
            if storage is not None:
                display_storage = {k: storage[k] for k in ("main_weights_gib", "gpu_main_weights_gib")}
                if components is not None:
                    display_storage.update(components)
                if p == "refined_int4":
                    native_storage = krea2_replay_storage(full_inventory, "int8", n, megapixels, 1)
                    if native_storage is not None:
                        display_storage.update(
                            native_int8_main_weights_gib=native_storage["main_weights_gib"],
                            native_int8_gpu_main_weights_gib=native_storage["gpu_main_weights_gib"])
    # A definite persistent-storage shortfall can reject a candidate, but
    # having room for the weights is not a complete phase memory estimate.
    from fizgig.families.hardware_plan import storage_shortfalls
    shortfalls = storage_shortfalls(components or display_storage, free_gb, host["host_available_gib"])
    host_storage_fit = False if "system RAM" in shortfalls else None
    host_fit = host_storage_fit
    gpu_storage_fit = False if "VRAM" in shortfalls else None
    for label in ("system RAM", "VRAM"):
        if label in shortfalls and (label != "VRAM" or gpu_storage_fit is False):
            needed, available = shortfalls[label]
            reason += f"; {label}: main-block weight storage needs {needed:.2f} GiB, {available:.2f} GiB available"
    display_peak = None
    display_breakdown = None
    if estimated is not None:
        peak = estimated.gpu_peak_gib
        total = peak + safety
        host_fit = (False if "system RAM" in shortfalls else
                    estimated.host_peak_gib + REPLAY_HOST_MARGIN_GIB <= host["host_available_gib"]
                    if host["host_available_gib"] is not None else None)
        breakdown = [["Provisional estimated peak (including runtime allowances)", peak - perf_reserve],
                     *perf_terms, ["Safety margin", safety]]
        if measured_phases is None and p == "refined_int4" and include_adapter and exact and shapes:
            # Keep the conservative launch/Auto budget unchanged. For the visual
            # estimate only, replace its positive-only workload allowance with
            # signed changes relative to the measured rank32 Muon-ME + EMA recipe.
            # Separate the optimizer delta at the SAME rank so a rank floor does
            # not swallow optimizer changes. All figures remain provisional.
            rank = int(rank)
            anchor = optimizer_components(desc, shapes, 32, "muon_me", exact=True)
            reference = optimizer_components(desc, shapes, rank, "muon_me", exact=True)
            current = optimizer_components(desc, shapes, rank, opt, optimizer_args=args, exact=True)
            def training_tensors(c):
                return c["resident_gib"] + c["workspace_gib"] + c["compile_gib"] + c["weights_gib"]
            modeled_rank = training_tensors(reference) - training_tensors(anchor)
            measured_rank, _ = replay_workload_growth(p, rank, megapixels, 0.)
            rank_change = max(modeled_rank, measured_rank) if rank >= 32 else modeled_rank
            previous_growth, _ = replay_workload_growth(p, rank, megapixels, delta)
            base_display = peak - previous_growth - optimizer_growth - perf_reserve
            # Rank change includes the reference EMA shadow; account for turning it off separately.
            changes = [
                ["Provisional rank adjustment (reference Muon-ME + EMA)", rank_change],
                ["LoRA, gradients and optimizer state adjustment", current["resident_gib"] - reference["resident_gib"]],
                ["Optimizer workspace adjustment", current["workspace_gib"] - reference["workspace_gib"]],
                ["Optimizer compile adjustment", current["compile_gib"] - reference["compile_gib"]],
                ["EMA adjustment", 0. if ema else -reference["weights_gib"]],
                *perf_terms,
            ]
            for label, amount in terms:
                if label not in ("LoRA, gradients and optimizer state adjustment", "Optimizer workspace adjustment",
                                 "Conservative adapter floor", "EMA") and not label.endswith(" card reserve") and not label.endswith(" compile"):
                    changes.append([label, amount])
            candidate = [["Provisional reference training peak (includes runtime allowances)", base_display]]
            candidate.extend([label, amount] for label, amount in changes if abs(amount) > 1e-12)
            modeled_peak = sum(amount for _, amount in candidate)
            if math.isfinite(modeled_peak) and modeled_peak >= 0:
                display_peak, display_breakdown = modeled_peak, candidate
    # Keep the conservative launch estimate, but the native display also shows
    # the signed optimizer/rank delta rather than the launch-only adapter floor.
    if estimated is None and peak is not None and exact and include_adapter:
        visual = [[label, value] for label, value in breakdown
                  if label not in ("Safety margin", "Conservative adapter floor")
                  and not label.endswith(" card reserve")]
        visual_peak = sum(value for _, value in visual)
        if math.isfinite(visual_peak) and visual_peak >= 0:
            display_peak, display_breakdown = visual_peak, visual
    # Compare both replay precisions on the same signed native reference.
    # Keep the matched physical reference for allocator learning and precision
    # comparisons; the main joint-budget graph uses the actual launch peak.
    # Do not transport a learned correction between precisions.
    # Standard has no paired training anchor and retains its prior estimate.
    display_calibration = None
    if (measured_phases is None and desc.key == "krea2" and p in ("int8", "refined_int4")
            and run.get("global_replay") and exact and include_adapter and pictures == 1
            and full_inventory is not None and 0 <= n <= 26
            and (p != "refined_int4" or estimated is not None)):
        native_base = quant.predicted_gb(desc, "int8", n, megapixels, pictures)
        relative = replay_precision_delta(full_inventory, n, megapixels, int(rank))
        if native_base is not None and relative is not None:
            reference = native_base + (relative if p == "refined_int4" else 0.)
            visual = [["Matched native-reference training estimate", reference]]
            visual.extend([label, amount] for label, amount in [*terms, *perf_terms]
                          if label != "Conservative adapter floor" and not label.endswith(" card reserve"))
            if correction_value:
                visual.append(["Learned upward adjustment", correction_value])
            if selective and selector_block > 0:
                visual.append(["Selective probe allowance", 2*selector_block])
            visual_peak = sum(amount for _, amount in visual)
            if math.isfinite(visual_peak) and reference >= 0 and visual_peak >= 0:
                display_peak, display_breakdown = visual_peak, visual
                display_calibration = "matched_replay_delta"
    eligibility_reason = packed_problem if p == "refined_int4" or (batched_native and estimated is None) else ""
    if eligibility_reason:
        reason += "; " + eligibility_reason
    phase_peaks = None
    if estimated is not None:
        from fizgig.families.hardware_plan import PHASES
        phase_peaks = {name: {"gpu_gib": phase.gpu_gib, "host_gib": phase.host_gib}
                       for name, phase in zip(PHASES, estimated.candidate.peaks)}
    method = ("selective_global_replay" if selective else "global_replay" if run.get("global_replay") else "standard")
    # Do not present a storage-only estimate as a calibrated host peak.
    host_components = None
    if display_storage:
        host_components = {"offloaded_weights_gib": max(0., display_storage["main_weights_gib"] -
                                                          display_storage["gpu_main_weights_gib"])}
        if components:
            host_components.update(cpu_master_gib=components["host_masters_gib"],
                                   staging_max_gib=components["host_staging_max_gib"],
                                   replay_snapshots_gib=components["host_replay_modeled_gib"])
    if host_components is not None and selective and exact and shapes:
        # The selector retains one FP32 flat anchor for each adapter factor.
        # A probe also holds the previous block anchor, fresh gradient and
        # displacement. Do not add the whole optimizer workspace to this phase.
        anchor = 4 * sum(int(rank)*(o+i) for o,i in shapes) / 2**30
        per_block = {}
        for name, (o, i) in inventory:
            block = name.split(".")[1]
            per_block[block] = per_block.get(block, 0) + 4*int(rank)*(o+i)/2**30
        largest = max(per_block.values(), default=0.)
        host_components.update(selective_anchor_gib=anchor, selective_probe_cpu_gib=3*largest)
        # Master weights and all anchors coexist. This is a known lower bound
        # (not a total host peak); the remaining buffers are advisory.
        minimum = (components["host_masters_gib"] if components else 0.) + anchor
        if host["host_available_gib"] is not None and minimum > host["host_available_gib"]:
            host_storage_fit = host_fit = False
            reason += f"; system RAM: master weights and Selective anchors need at least {minimum:.2f} GiB"
    if cpu_ema:
        reason += "; CPU EMA uses system RAM; GPU allowance retained pending qualification"
        if ema_host_gib:
            if host_components is None:
                host_components = {}
            host_components["ema_cpu_gib"] = ema_host_gib
            # The EMA allocation must coexist with resident CPU masters.
            # Joint candidates already account for this in their phase peaks.
            if estimated is None:
                masters = (components or {}).get("host_masters_gib")
                if masters is None:
                    masters = host_components.get("offloaded_weights_gib", 0.)
                need = masters + ema_host_gib
                if host["host_available_gib"] is not None and need > host["host_available_gib"]:
                    host_fit = False
                    reason += f"; modeled CPU EMA and offloaded weights need {need:.2f} GiB"
        else:
            reason += "; EMA host inventory unavailable"
    if sf_backup_gib:
        if host_components is None:
            host_components = {}
        host_components["schedule_free_backup_gib"] = sf_backup_gib
        masters = (components or {}).get("host_masters_gib", host_components.get("offloaded_weights_gib", 0.))
        need = masters + sf_backup_gib
        if host["host_available_gib"] is not None and need > host["host_available_gib"]:
            host_storage_fit = host_fit = False
            reason += f"; schedule-free export and offloaded weights need {need:.2f} GiB host RAM"
    swap_memory = None
    if dit and desc.key != "krea2" and isinstance(n, int) and n > 0:
        from fizgig.families.swap_memory import header_swap_estimate, read_swap_header
        try:
            swap_memory = header_swap_estimate(desc, driver, read_swap_header(dit), p, n, previews=previews,
                                               send_only=bool(run.get("send_only_swap", True)))
        except Exception:
            pass  # Unsupported or incomplete headers stay unknown.
        if swap_memory is not None:
            if host_components is None:
                host_components = {}
            host_components.update(swap_host_payload_gib=swap_memory["host_max_gib"],
                                   swap_staging_gib=swap_memory["staging_gib"])
            need = swap_memory["host_max_gib"] + swap_memory["staging_gib"] + ema_host_gib + sf_backup_gib
            if host["host_available_gib"] is not None and need > host["host_available_gib"]:
                reason += f"; modeled swap weights and staging may need {need:.2f} GiB system RAM (unqualified)"
    if (desc.key == "krea2" and str(run.get("compile_blocks") or "").lower() == "on"
            and (run.get("global_replay") or p == "refined_int4" or n > 0)):
        reason += "; experimental compilation peak is not calibrated"
    if measured_phases is not None:
        # Both the graph and launch use the largest independent phase, not
        # the old native floor or training peak plus a preview allowance.
        measured_peak = max(measured_phases[k] for k in ("load", "train", "preview"))
        # The joint candidate already owns its assessed GPU peak.
        peak = estimated.gpu_peak_gib if estimated is not None else measured_peak + correction_value
        total = peak + safety
        breakdown = [["Dec 9 calibrated incremental device peak", measured_peak]]
        if correction_value:
            breakdown.append(["Learned upward adjustment", correction_value])
        breakdown.append(["Safety margin", safety])
        display_peak = peak
        display_breakdown = breakdown[:-1]
        display_calibration = "dec9_measured_phases"
        if phase_peaks is None:
            phase_peaks = {k: {"gpu_gib": measured_phases[k] + (correction_value if k != "preview" or previews else 0.), "host_gib": None}
                           for k in ("load","train","preview")}
        if desc.key == "anima":
            reason = "Dec 9 measured Anima INT8 phase reference (provisional)"
    auto_requested = precision == "auto" or swap == -1
    # A manual choice may accept an estimated GPU peak shortfall only with
    # verified storage, known budgets and no compatibility/host blockers.
    # Preserve Auto (including previously resolved Auto) and batch policies.
    manual_storage = storage_shortfalls(display_storage, free_gb, host["host_available_gib"])
    manual_vram_advisory = bool(desc.key == "krea2" and p in ("int8", "refined_int4")
        and not (pictures > 1 and (p == "refined_int4" or batched_native))
        and not auto_requested and not run.get("refined_auto_resolved") and not run.get("auto_batch")
        and exact and display_storage and not manual_storage
        and not eligibility_reason and host_fit is not False
        and total is not None and free_gb is not None
        and (p != "refined_int4" or (estimated is not None and host_fit is True)))
    estimate_launch_allowed = bool(desc.key in ("krea2", "vimoo") and p not in ("auto", None, "")
        and type(n) is int and n >= 0 and not eligibility_reason
        and not (p == "refined_int4" and not packed_optimizer_supported(opt))
        and not (p == "refined_int4" and (estimated is None or not exact)))
    over_budget = ((total is not None and free_gb is not None and total > free_gb)
                   or host_fit is False or gpu_storage_fit is False)
    optimizer_inventory = (optimizer_components(desc, shapes, rank, opt, optimizer_args=args, exact=exact)
                           if include_adapter and str(network).lower()=="lora" else None)
    # Learning compares allocator-reserved observations to the uncorrected
    # reference, never to the previous learned estimate or launch margin.
    # For unmatched packed Standard use its conservative train phase; it is
    # not a measured physical peak and cannot justify lowering the budget.
    train_reference = None
    preview_reference = None
    if replay_anchor_model and phase_peaks is not None:
        # Learn against the actual corrected anchor so a later high-water
        # observation can raise this provisional launch estimate.
        train_reference = phase_peaks["train"]["gpu_gib"] - correction_value
    elif display_calibration and display_peak is not None:
        train_reference = display_peak - correction_value
    elif phase_peaks is not None:
        train_reference = phase_peaks["train"]["gpu_gib"] - correction_value
    elif base is not None:
        train_reference = base + extra + perf_reserve - reserve_gb(desc, card_gb) + 2*selector_block
    if phase_peaks is not None:
        preview_reference = phase_peaks["preview"]["gpu_gib"] - correction_value
    elif train_reference is not None:
        preview_reference = train_reference
    if measured_phases is not None:
        train_reference = measured_phases["allocator_train"]
        preview_reference = measured_phases["allocator_preview"] if previews else None
    # Absolute modeled tensor inventory, partitioned out of the existing
    # display peak by the UI. Never add these a second time to a peak.
    ema_storage = (ema_shadow_gb(shapes, rank) if ema and not (cpu_ema and measured_phases is not None) else 0.) if optimizer_inventory and exact else None
    from fizgig.families.hardware_plan import REPLAY_DEVICE_ALLOWANCE_GIB, REPLAY_HOST_ALLOWANCE_GIB
    # Keep portable observed allocation references separate from the current
    # device's conservative launch peak. A nominal source run is not a fit test.
    from fizgig.families.portable_memory import reference as portable_memory_reference
    portable_reference = (portable_memory_reference(desc.key, p, n, run, megapixels, pictures,
        previews=previews, card_gb=card_gb, free_gb=free_gb, margin_gb=safety)
        if include_adapter and not auto_requested and p == precision and n == swap else None)
    return dict(portable_memory_reference=portable_reference,
                measured_phase_reference=measured_phases,
                measured_hint_scope=(desc.key if desc.key in ("krea2","anima") and dec9.same_card(gpu, card_gb) else None),
                measured_gpu_allowance_gib=(max(dec9.TRAIN_ALLOWANCE, dec9.LOAD_ALLOWANCE) if measured_phases is not None and desc.key == "krea2" else .50 if measured_phases is not None else None),
                ema_storage_gib=ema_storage, ema_on_cpu=cpu_ema,
                ema_cpu_host_gib=ema_host_gib if cpu_ema and ema_host_gib else None,
                manual_vram_advisory=manual_vram_advisory,
                estimate_launch_allowed=estimate_launch_allowed, host_storage_fit=host_storage_fit,
                launch_budget_display=estimated is not None and desc.key == "krea2",
                runtime_allowance_gib=REPLAY_DEVICE_ALLOWANCE_GIB if estimated is not None else None,
                display_runtime_allowance_gib=(0. if display_calibration else
                    REPLAY_DEVICE_ALLOWANCE_GIB if estimated is not None else None),
                display_calibration=display_calibration,
                # Compatibility field; the obsolete exception no longer exists.
                matched_refined_replay_anchor=False,
                phase_estimate_source=("calibrated_phases" if measured_phases is not None else
                    "provisional_joint_phases" if estimated is not None else "family_reference"),
                replay_anchor_model=replay_anchor_model and estimated is not None,
                auto_no_fit=bool(auto_requested and over_budget), **host, host_peak_gib=(estimated.host_peak_gib + REPLAY_HOST_MARGIN_GIB
                if estimated is not None else None), host_fit=host_fit, gpu_storage_fit=gpu_storage_fit,
                provisional=estimated is not None, eligibility_reason=eligibility_reason,
                archive_download_required=(p == "refined_int4" and archive_missing),
                phase_peaks=phase_peaks, host_components=host_components, swap_memory=swap_memory,
                training_method=method, preview_enabled=bool(previews),
                host_margin_gib=REPLAY_HOST_MARGIN_GIB if estimated is not None else None,
                host_allowance_gib=REPLAY_HOST_ALLOWANCE_GIB if estimated is not None else None,
                native_load_mode=(estimated.candidate.native_load_mode if estimated is not None else None),
                display_peak_gb=display_peak, display_breakdown=display_breakdown,
                optimizer_unqualified=(p == "refined_int4" and not packed_optimizer_supported(opt)),
                storage_components=components,
                display_storage_components=display_storage,
                optimizer_components=optimizer_inventory,
                precision=p, swap=n, pictures=int(pictures), reason=reason, extra_gb=extra + perf_reserve, adapter_extra_gb=extra, performance_reserve_gb=perf_reserve, extra_why=why,
                batch_extra_gb=(batch_extra if split_batch and estimated is None else None),
                batch_memory_calibrated=(pictures <= 1 or (measured_phases is not None and pictures == 2) or (batch_extra > 0 and base is not None and estimated is None)),
                corrections={p: c for p, (c, _) in corr.items()},
                correction_notes=sorted({w for _, w in corr.values() if w}),
                history_correction_gib=correction_value,
                history_observation=(history_observation(keys.get(p), card_gb=card_gb, gpu=gpu)
                                     if desc.key == "krea2" and use_history else None),
                peak_gb=peak, total_gb=total, free_gb=free_gb, card_gb=card_gb,
                margin_gb=safety, breakdown=breakdown, census=census, exact_targets=exact,
                history_keys=keys, target_inventory=inventory,
                training_reference_gib=train_reference, preview_reference_gib=preview_reference,
                fits=bool(not eligibility_reason and exact and census and total is not None and free_gb is not None and total <= free_gb and host_fit is not False and gpu_storage_fit is not False and (estimated is None or estimated.status == "fits")))


def optimizer_workspace_reference(opt, rank, args):
    """Historical warm-allocation observations, not substituted for launch scratch.

    Matrix branch measurements use specific hardware, factor inventories and
    backends. Zero extra allocator allocation is not zero device workspace.
    """
    if opt == "muon_me" and rank == 64 and args.get("chunk_memory_mib",128) == 128:
        return "Matrix rank64 isolated CUDA: ~60 MiB warm scratch; 128 MiB is the estimated chunk ceiling."
    if opt == "lora_tsd" and args.get("research_r13") == "compact" and rank == 32:
        return "Matrix compact rank32 training: ~89.26 MiB warm extra allocation (264 pairs). Current workspace estimate is conservative."
    if rank != 64:
        return ""
    if opt == "adamw_me":
        return "Matrix rank64 foreach32: 32 MiB warm extra vs 907.72 MiB unbounded foreach; native fused measured 0 MiB."
    if opt == "lion_me":
        return "Matrix rank64 bounded Lion: 128 MiB gradient staging; 18.93 ms vs 42.07 ms native FP32 in isolated dispatch test."
    if opt == "ademamix_me":
        return "Matrix rank64 bounded AdEMAMix: 32 MiB staging and ~56 MiB extra moment pack; 27.60 ms vs 52.55 ms native FP32."
    if opt == "adamw8bit_me":
        return "Same native AdamW8bit: rank64 state 454.48 MiB, zero measured warm extra PyTorch allocation."
    if opt == "adamw":
        if args.get("fused") is not False and args.get("foreach") is not True:
            return "Matrix rank64 fused CUDA AdamW: 0 MiB warm extra PyTorch allocation."
        if args.get("foreach") is False:
            return "Matrix rank64 single-tensor AdamW: 18.06 MiB warm extra PyTorch allocation."
        return "Matrix rank64 foreach AdamW: 907.72 MiB warm extra PyTorch allocation."
    if opt in ("adamw8bit", "pagedadamw8bit", "ademamix8bit", "pagedademamix8bit", "lion8bit"):
        return "Matrix rank64 bitsandbytes 0.50.2: 0 MiB warm extra PyTorch allocation; paging does not guarantee lower device use."
    if opt == "adafactor":
        return "Matrix rank64 Adafactor: 19.02 MiB warm extra PyTorch allocation."
    return ""


def optimizer_components(desc, shapes, rank, optimizer, *, optimizer_args="", exact=False):
    """Absolute modeled LoRA tensor inventory, not an extra charge to peak VRAM.

    Reuse the same state and workspace formulas as extra_gb. Unverified
    header-wide shapes are indicative only, never an exact target count.
    """
    if not shapes:
        return None
    shapes = list(shapes)
    rank = int(rank)
    opt = str(optimizer or "").strip().lower()
    args = optimizer_args or ""
    if opt in ("automagic3", "automagic4") and getattr(desc, "automagic_sign_window", None) and "polarity_history" not in args:
        args = f"{args} polarity_history={desc.automagic_sign_window}".strip()
    # The family determines factor storage. Optimizer-specific state precision
    # is modeled separately; unqualified state and backend workspace stay conservative.
    factor_itemsize = factor_storage_bytes(desc, opt)
    weights = factor_itemsize * sum(a*b for a,b in _factor_shapes(shapes, rank)) / 2**30
    resident = adapter_gb(shapes, rank, opt, optimizer_args=args, factor_itemsize=factor_itemsize)
    workspace = step_gb(shapes, rank, opt, optimizer_args=args, factor_itemsize=factor_itemsize)
    compile_gb = (_peak_weights(shapes, rank, "group") * COMPILE_BYTES[opt] / 2**30 + COMPILE_FIXED_GB
                  if optimizer_compiles(opt, args) else 0.0)
    reference = optimizer_workspace_reference(opt, rank, _args(args))
    if factor_itemsize == 2 and reference:
        reference = "Historical FP32 reference (not a BF16 measurement): " + reference
    return dict(optimizer=opt, rank=rank, exact_targets=bool(exact),
                factor_storage_bytes=factor_itemsize, ema_shadow_gib=ema_shadow_gb(shapes, rank),
                weights_gib=weights, gradients_gib=weights,
                state_gib=max(0., resident-2*weights), workspace_gib=workspace,
                compile_gib=compile_gb, resident_gib=resident,
                optimizer_variant=("Vesper-ME" if opt == "lora_tsd" and
                    _args(args).get("research_r13") == "compact" else None),
                workspace_reference=reference,
                generic_optimizer=opt not in STATE_BYTES)

def reserve_gb(desc, card_gb) -> float:
    """SMALL_CARD_RESERVE_GB on a card under SMALL_CARD_GB planned from the big-card table, else 0 - the part of
    extra_gb() a learned correction never takes away."""
    small = bool(getattr(desc, "train_memory_small", None)) and _uses_small_table(desc)
    if card_gb and 0 < float(card_gb) < SMALL_CARD_GB and not small:
        return SMALL_CARD_RESERVE_GB
    return 0.0


def _uses_small_table(desc) -> bool:
    try:
        from fizgig.families import quant
        return quant.small_card_figures(desc)
    except Exception:
        return False


# ---- learned corrections --------------------------------------------------------------------------------------
def key(desc_key, precision, network_type, optimizer) -> str:
    opt = str(optimizer or "").lower()
    if opt == "adamw8bit_me":  # native alias: share the same measured memory history
        opt = "adamw8bit"
    return f"{desc_key}|{precision}|{str(network_type or 'lora').lower()}|{opt}"


def _read(path=None):
    try:
        with open(path or _history_path(), encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def record(k, run, predicted_gb, measured_gb, *, path=None, info=None) -> None:
    """This run's measured peak against the plan's prediction (one entry per run, the latest kept). For learning,
    info carries what correction() recomputes the prediction from: "base" (quant.predicted_gb's figure), "extra" (this
    run's own terms past the figures, without the small card's reserve), "swap", "mp", "batch", and "preview" (the
    previews' peak, GB) / "previews" (whether the run renders them)."""
    path = path or _history_path()
    d = _read(path)
    runs = d.setdefault(k, {})
    runs[str(run)] = {"predicted": round(float(predicted_gb), 3), "measured": round(float(measured_gb), 3),
                      "t": int(time.time()), "v": LEARN_VERSION, **(info or {})}
    for old in sorted(runs, key=lambda r: runs[r].get("t", 0))[:-KEEP_RUNS]:
        runs.pop(old, None)
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1)
        os.replace(path + ".tmp", path)
    except OSError:
        logger.warning("[vram] couldn't save this run's measured peak", exc_info=True)


def _offset(r, precision, desc, previews):
    """GB one history entry says the figures are off by for a run like it (measured - predicted), or None when it
    can't say. With desc the prediction is today's figures for that run's own precision, swap and size; with
    previews on, only an entry whose previews were measured, at the larger of the two peaks."""
    if "measured" not in r or int(r.get("v", 1) or 1) < LEARN_VERSION:
        return None
    peak = float(r["measured"])
    if "training_reference_gib" in r:
        # New joint-plan entries use their frozen uncorrected phase references.
        # Do not recompute them from an unrelated legacy precision table.
        try:
            reference = float(r["training_reference_gib"])
            if not math.isfinite(peak) or not math.isfinite(reference) or reference < 0:
                return None
            offset = peak - reference
            if previews and r.get("preview") is not None and r.get("preview_reference_gib") is not None:
                pr, pv = float(r["preview_reference_gib"]), float(r["preview"])
                if math.isfinite(pr) and math.isfinite(pv) and pr >= 0:
                    offset = max(offset, pv-pr)
            # Phase-reference history is upward-only, including explicit callers.
            return max(0., offset)
        except (TypeError, ValueError, OverflowError):
            return None
    unseen = previews and not r.get("preview")   # a run without measured previews can only raise the plan
    if previews and not unseen:
        peak = max(peak, float(r["preview"]))
    pred = None
    if desc is not None and "extra" in r and "swap" in r:
        try:
            from fizgig.families import quant
            base = quant.predicted_gb(desc, precision, int(r.get("swap") or 0), float(r.get("mp") or 1.0),
                                      int(r.get("batch") or 1))
        except Exception:
            base = None
        if base is not None:
            pred = base + float(r["extra"])
    if pred is None and "base" in r and "extra" in r:
        pred = float(r["base"]) + float(r["extra"])
    if pred is None:
        return None
    o = peak - pred
    return None if unseen and o <= 0 else o


SAME_CARD_GB = 0.3                           # a recorded run within this much of this card's total is the same card


def same_card(r, card_gb=None, gpu=None) -> bool:
    """Whether a history entry was measured on this card: the same total VRAM (its "card", GB) and, when both are
    known, the same GPU name ("gpu")."""
    if not card_gb or not isinstance(r, dict) or not r.get("card"):
        return False
    try:
        if abs(float(r["card"]) - float(card_gb)) > SAME_CARD_GB:
            return False
    except (TypeError, ValueError):
        return False
    return not (gpu and r.get("gpu") and str(r["gpu"]) != str(gpu))


def learned(k, *, path=None, desc=None, previews=False, card_gb=None, gpu=None, allow_lower=False) -> tuple:
    """(GB, why, on_this_card) to add to the figures for runs like `k` (key()): the largest recent offset (_offset)
    among runs like this one, else runs of the same model and precision, else of the same model at another precision
    (a lowering counted at OTHER_PRECISION_SHARE). A lowering keeps LEARN_HEADROOM_GB above the highest measured peak
    and goes at most CORRECTION_DOWN_GB; upward offsets (a run held more) count in full. on_this_card: a run the
    correction learned from was measured on this card (same_card) - its peak already holds what the small card's
    reserve stands in for, so the caller drops reserve_gb(). (0, "", False) with nothing to learn from."""
    d = _read(path)
    parts = k.split("|")
    fam, prec = parts[0], (parts[1] if len(parts) > 1 else "")
    # Never import a correction from another precision, optimizer or recipe.
    tiers = (("past runs like this one", lambda kk: kk == k, 1.0),)
    for where, match, share in tiers:
        deltas, here = [], False
        for kk, v in d.items():
            if not match(kk) or not isinstance(v, dict):
                continue
            p = kk.split("|")[1] if "|" in kk else prec
            for r in v.values():
                if not isinstance(r, dict) or r.get("advisory_only"):
                    continue
                # Real fingerprinted recipes only use observations on matching
                # hardware. Keep the explicit legacy diagnostic API compatible.
                if len(parts) >= 5 and card_gb and not same_card(r, card_gb, gpu):
                    continue
                o = _offset(r, p, desc, previews)
                # Downward correction is opt-in and exact-key only. The trainer
                # leaves it disabled until recipe/target identity is complete.
                if o is not None and (o >= 0 or (allow_lower and kk == k)):
                    deltas.append(o)
                    here = here or same_card(r, card_gb, gpu)
        if not deltas:
            continue
        c = max(deltas)
        if c < 0:
            c = min(0.0, c + LEARN_HEADROOM_GB) * share
            c = max(-CORRECTION_DOWN_GB, c)
        n = len(deltas)
        return c, (f"{'+' if c >= 0 else ''}{c:.2f} GB learned from {n} of {where}"
                   + (" (their previews counted)" if previews else "")), here
    return 0.0, "", False


def stage_history_key(k, stage, **recipe):
    """Separate stage recipes even when they share a primary cache and stage number."""
    suffix = hashlib.sha256(json.dumps(recipe, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return f"{k}|stage:{int(stage)}:{suffix}"


def history_observation(k, *, path=None, card_gb=None, gpu=None):
    """Matched reserved/allocated observations, not dedicated-memory predictions.

    Signed deltas are visible in both directions. They remain advisory because
    allocator peaks and physical device/launch budgets are different metrics.
    Staged records are intentionally reported separately.
    """
    if not k:
        return None
    history = _read(path)
    def rows_for(key):
        rows = history.get(key, {})
        if not isinstance(rows, dict):
            return []
        return [r for r in rows.values() if isinstance(r, dict)
                and (not card_gb or same_card(r, card_gb, gpu))]
    def summary(rows):
        def numbers(name):
            return [float(r[name]) for r in rows if isinstance(r.get(name), (int, float))
                    and not isinstance(r[name], bool) and math.isfinite(r[name]) and r[name] >= 0]
        reserved = numbers("measured")
        if not reserved:
            return None
        allocated = numbers("allocated_peak_gib")
        device = numbers("device_used_snapshot_gib")
        deltas = [r["measured"]-r["training_reference_gib"] for r in rows
                  if all(isinstance(r.get(name), (int, float)) and math.isfinite(r[name])
                         for name in ("measured", "training_reference_gib"))]
        return dict(runs=len(reserved), reserved_peak_gib=max(reserved),
                    allocated_peak_gib=max(allocated) if allocated else None,
                    device_used_snapshot_gib=max(device) if device else None,
                    reference_delta_gib=max(deltas) if deltas else None)
    ordinary = summary(rows_for(k))
    staged = []
    for key in sorted(history):
        if key.startswith(k + "|stage:"):
            rows = rows_for(key)
            info = summary(rows)
            if info:
                # Only the observed range, never the primary cache resolution.
                mps = [r.get("stage_nominal_mp") for r in rows if isinstance(r.get("stage_nominal_mp"), (int, float))]
                lo = [r["observed_min_mp"] for r in rows if isinstance(r.get("observed_min_mp"), (int, float))]
                hi = [r["mp"] for r in rows if isinstance(r.get("mp"), (int, float))]
                info.update(stage=key.split("|stage:", 1)[1].split(":", 1)[0],
                            nominal_mp=mps[-1] if mps else None,
                            observed_min_mp=min(lo) if lo else None,
                            observed_max_mp=max(hi) if hi else None)
                staged.append(info)
    return dict(ordinary=ordinary, staged=staged) if ordinary or staged else None


def correction(k, *, path=None, desc=None, previews=False, allow_lower=False) -> tuple:
    """(GB, why): learned() without the card check."""
    c, why, _here = learned(k, path=path, desc=desc, previews=previews, allow_lower=allow_lower)
    return c, why


def margin(value) -> float:
    """The Preferences margin as GB (0-8), DEFAULT_MARGIN_GB when blank or unreadable."""
    try:
        v = float(str(value).strip())
    except (TypeError, ValueError):
        return DEFAULT_MARGIN_GB
    return min(8.0, max(0.0, v)) if math.isfinite(v) else DEFAULT_MARGIN_GB


__all__ = ["DEFAULT_MARGIN_GB", "STATE_BYTES", "file_weights_gb", "frozen_file_term", "inspect_frozen_lora", "learned", "optimizer_compiles", "same_card", "reserve_gb", "step_gb", "TRAIN_MEMORY_RECIPE", "adapter_gb", "correction", "extra_gb", "key",
           "linear_shapes", "margin", "record", "state_bytes"]
