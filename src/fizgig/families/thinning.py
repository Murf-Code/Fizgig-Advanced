"""Select mask-protected image tokens for experimental Standard LoRA training.

Adapted from Peter Neill / shootthesound's Fizgig v9.9.3 implementation
(Krea 2 integration: 768f9c55763c4abf4a7d0a0f57525b928fda463f; Apache-2.0).
"""

import math

RING, ROUND, ROUND_SMALL, SMALL = 2, 64, 16, 512


def parse_background_kept(value):
    """A finite share in [0, 1]; absent is disabled. No torch dependency."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return 1.0
    try:
        share = float(value) if not isinstance(value, bool) else None
    except (TypeError, ValueError, OverflowError):
        share = None
    if share is None or not math.isfinite(share) or not 0.0 <= share <= 1.0:
        raise ValueError("Background kept must be a number from 0 to 1.")
    return share


def select_tokens(mask, patch, text_len, generator, keep_frac):
    """Sorted row-major indices for a single image, or None for the full sequence.

    Pool mask weights on the same patch grid as the model. Protect the subject
    and a two-token ring; sample the rest without replacement using the trainer's
    generator's current state (so resume restores the same choices). Sample
    on a clone so later diffusion draws stay matched to the All baseline.
    Full, uniform, or empty masks retain the original path.
    """
    import torch
    import torch.nn.functional as F

    mask = mask.detach().float()
    if mask.ndim != 4 or mask.shape[:2] != (1, 1):
        raise ValueError("Background thinning needs one single-channel image mask.")
    h, w = mask.shape[-2:]
    if patch < 1 or h < patch or w < patch or h % patch or w % patch:
        raise ValueError("Background thinning mask does not align with the image patch grid.")
    weights = F.avg_pool2d(mask, patch) if patch > 1 else mask
    # One small transfer avoids multiple GPU synchronization points from
    # nonzero/count and scalar reads. Normal training uses a CPU RNG.
    grid = weights[0, 0].cpu()
    tokens = grid.numel()
    floor, high = map(float, torch.aminmax(grid))
    if not (math.isfinite(floor) and math.isfinite(high)) or floor >= .999 or high - floor <= 1e-6:
        return None, tokens
    # Preserve even soft/antialiased foreground, not just mostly filled
    # tokens. Only tokens still at the image's background floor are sampled.
    subject = grid > floor + 1e-6
    if not subject.any():
        return None, tokens
    core = F.max_pool2d(subject[None, None].float(), 2 * RING + 1, stride=1, padding=RING).flatten().bool()
    inside = core.nonzero(as_tuple=True)[0]
    background = (~core).nonzero(as_tuple=True)[0]
    want = inside.numel() + round(keep_frac * background.numel())
    multiple = ROUND if tokens >= SMALL else ROUND_SMALL
    rounded = (want + text_len + multiple - 1) // multiple * multiple - text_len
    count = max(inside.numel(), min(tokens, rounded))
    if count >= tokens:
        return None, tokens
    count_bg = count - inside.numel()
    if count_bg:
        if generator is None:
            raise ValueError("Background thinning requires the checkpointed training generator.")
        picker = generator.clone_state()
        picked = torch.randperm(background.numel(), generator=picker,
                                device=generator.device)[:count_bg].cpu()
        inside = torch.cat((inside, background[picked])).sort().values
    return inside.to(mask.device), tokens


def gather_tokens(tensor, keep):
    """Gather shared or per-picture indices along the image-token dimension."""
    if keep.ndim == 1:
        return tensor.index_select(1, keep)
    if keep.ndim != 2 or keep.shape[0] != tensor.shape[0]:
        raise ValueError("Per-picture token indices must match the batch.")
    index = keep.reshape(*keep.shape, *([1] * (tensor.ndim - 2)))
    return tensor.gather(1, index.expand(-1, -1, *tensor.shape[2:]))


def equalize_token_counts(selections, total, device):
    """Pad shorter selections with real background tokens, never fake tokens.

    All selected foreground survives. If any picture needs the complete
    sequence, retain the full batch. Extra tokens are chosen in stable grid
    order; the requested background fraction is a minimum in batched mode.
    """
    import torch
    if not selections or any(s is None for s in selections):
        return None
    count = max(s.numel() for s in selections)
    if count >= total:
        return None
    rows = []
    for s in selections:
        if s.numel() < count:
            unused = torch.ones(total, dtype=torch.bool, device=s.device)
            unused[s] = False
            extra = unused.nonzero(as_tuple=True)[0][:count - s.numel()]
            s = torch.cat((s, extra)).sort().values
        rows.append(s.to(device))
    return torch.stack(rows)


def thinned_batch_loss(driver, dit, latents, cond, generator, *, min_t=0.0, max_t=1.0,
                       loss_mask=None, thinning_mask=None, prior=None):
    """Exact per-picture thinning in one logical optimizer batch.

    Different captions and protected image regions need not share a token
    count or positional layout. Keep each model's proven single-picture
    forward, stack its differentiable losses, and let the existing trainer
    apply per-image weights and accumulation before one optimizer update.
    This is not a fused forward; all forward graphs remain live until backward.
    """
    import torch

    n = latents.shape[0]
    if n < 1:
        raise ValueError("Background thinning needs a nonempty batch.")
    for mask in (loss_mask, thinning_mask):
        if mask is not None and (not torch.is_tensor(mask) or mask.ndim < 1 or mask.shape[0] != n):
            raise ValueError("Background thinning masks must match the training batch.")
    items = cond.get("items")
    if items is None:
        # Direct driver callers may supply ordinary stacked conditioning.
        # The trainer instead passes the original dicts, before padding.
        if any(not torch.is_tensor(v) or v.ndim < 1 or v.shape[0] != n for v in cond.values()):
            raise ValueError("Background thinning conditioning must match the training batch.")
        items = [{k: v[i:i+1] for k, v in cond.items()} for i in range(n)]
        # Qwen stack_conds pads caption rows. Its single-picture path must
        # receive the original text, not batch-only padding.
        if "hidden_states" in cond and "mask" in cond:
            items = [{"hidden_states": c["hidden_states"][:, c["mask"][0].bool()]} for c in items]
    if len(items) != n:
        raise ValueError("Background thinning conditioning must match the training batch.")
    losses, ts = [], []
    for i, c in enumerate(items):
        weights = None if loss_mask is None else loss_mask[i:i+1]
        coverage = None if thinning_mask is None else thinning_mask[i:i+1]
        loss, info = driver.training_loss(dit, latents[i:i+1], c, generator,
                                         min_t=min_t, max_t=max_t, loss_mask=weights,
                                         thinning_mask=coverage, prior=prior)
        losses.append(loss.reshape(()))
        ts.append(float(info["t"]))
    per = torch.stack(losses)
    return per.mean(), {"t": sum(ts) / n, "per": per, "ts": ts}
