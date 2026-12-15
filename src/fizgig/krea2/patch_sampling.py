"""Offline matched Krea 2 experiments. No registration in production training."""
from dataclasses import dataclass
import hashlib
import json
import random

import numpy as np
from PIL import Image
import torch

from fizgig.krea2.driver import Krea2Driver


def seed_for(*parts):
    data = json.dumps(parts, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big") >> 1


@dataclass(frozen=True)
class Visit:
    source: str
    epoch: int
    sigma: float
    raw_normal: float
    noise_seed: int
    mixed_native: bool
    static_detail: bool
    dynamic_detail: bool

    def view(self, arm):
        return {"A": "native", "B": "small", "M": "native" if self.mixed_native else "small",
                "C": "detail" if self.static_detail else "small",
                "D": "detail" if self.dynamic_detail else "small"}[arm]


def shuffle_epoch(rows, seed, epoch):
    """Keep cache selection and actual visit order identical without sampling noise twice."""
    cycle, i = divmod(epoch, 8)
    random.Random(seed_for(seed, cycle, "order", i)).shuffle(rows)


def schedule(sources, seed, cycles=1, tokens=4096):
    """One exposure per source per epoch. Indexing a saved plan needs no RNG replay."""
    ids = sorted(sources)
    if not ids or len(set(ids)) != len(ids) or cycles < 1 or (not isinstance(tokens, dict) and tokens < 1):
        raise ValueError("expected unique sources, positive cycles and native token count")
    for cycle in range(cycles):
        rows = [[] for _ in range(8)]
        for source in ids:
            def stream(name):
                return random.Random(seed_for(seed, cycle, source, name))

            static = stream("static").sample(range(8), 4)
            mixed = stream("mixed").sample(range(8), 2)
            count = tokens[source] if isinstance(tokens, dict) else tokens
            times = []
            for i in range(8):
                g = torch.Generator().manual_seed(seed_for(seed, cycle, source, "time", i))
                raw = torch.randn(1, generator=g.clone_state()).item()
                times.append((Krea2Driver._sample_t(count, g).item(), raw))
            tie = stream("ties")
            detail = sorted(range(8), key=lambda i: (times[i][0], tie.random()))[:4]
            for i, (sigma, raw) in enumerate(times):
                rows[i].append(Visit(source, cycle * 8 + i, sigma, raw,
                                     seed_for(seed, cycle, source, "noise", i),
                                     i in mixed, i in static, i in detail))
        for i, row in enumerate(rows):
            shuffle_epoch(row, seed, cycle * 8 + i)
            yield from row


def aligned_noise(field, view, origin):
    """Shared Gaussian field, exact 2:1 grids. Origin is (x, y) in latent cells."""
    h, w = field.shape[-2:]
    if field.ndim != 4 or min(h, w) < 2 or h % 2 or w % 2 or not field.is_floating_point():
        raise ValueError("expected an even floating BCHW field")
    if view == "native":
        return field
    if view == "small":
        return field.reshape(*field.shape[:2], h // 2, 2, w // 2, 2).sum((3, 5)) * .5
    x, y = origin
    if view != "detail" or not (0 <= x <= w // 2 and 0 <= y <= h // 2):
        raise ValueError("invalid view or crop origin")
    return field[..., y:y + h // 2, x:x + w // 2].contiguous()


def pixel_views(image, origin, mask=None, *, bucket=False):
    """Exact native 1024 square field, with reviewed detail origin in pixels."""
    x, y = origin
    w, h = image.size
    if ((not bucket and image.size != (1024, 1024)) or w % 32 or h % 32
            or any(type(i) is not int or not 0 <= i <= n // 2 or i % 16 for i, n in zip(origin, image.size))):
        raise ValueError("need 1024 square pixels and aligned detail origin in 0..512")
    if mask is not None and mask.size != image.size:
        raise ValueError("mask and image sizes differ")
    box = (x, y, x + w // 2, y + h // 2)
    for view in ("native", "small", "detail"):
        region = box if view == "detail" else (0, 0, w, h)
        target = (w, h) if view == "native" else (w // 2, h // 2)
        pixels = image.crop(region).convert("RGB").resize(target, Image.Resampling.LANCZOS)
        weight = None
        if mask is not None:
            size = tuple(n // 8 for n in target)
            gray = mask.crop(region).convert("L").resize(size, Image.Resampling.BOX)
            weight = torch.from_numpy(np.array(gray)).float()[None, None] / 255
            if not weight.any():
                raise ValueError(f"empty mask in {view}")
        yield view, np.array(pixels), weight


def visit_loss(driver, model, visit, arm, latent, cond, origin, mask=None, *, full_hw=(128, 128), seed=None):
    """Batch one, shared caption. Caller performs ordinary or replay backward."""
    if driver.selective_global_replay or getattr(driver, "_background_kept", 1) < 1:
        raise ValueError("pilot excludes selective replay and background thinning")
    view = ratio_view(visit, seed, arm) if arm.startswith("C") and arm != "C" else visit.view(arm)
    expected = full_hw if view == "native" else tuple(n // 2 for n in full_hw)
    if latent.ndim != 4 or latent.shape[0] != 1 or latent.shape[-2:] != tuple(expected):
        raise ValueError("wrong cached view shape")
    g = torch.Generator().manual_seed(visit.noise_seed)
    field = torch.randn(1, latent.shape[1], *full_hw, generator=g)
    noise = aligned_noise(field, view, (origin[0] // 8, origin[1] // 8))
    t = torch.tensor([visit.sigma], dtype=torch.float32)
    loss_fn = driver._block_local_training_loss if driver.global_replay else driver.loss_at
    return loss_fn(model, latent, noise, t, cond, loss_mask=mask)


def ratio_view(visit, seed, arm):
    """Extend the original four-draw static schedule without changing its first four entries."""
    cycle, epoch = divmod(visit.epoch, 8)
    order = random.Random(seed_for(seed, cycle, visit.source, "static")).sample(range(8), 8)
    if (epoch in order[:4]) != visit.static_detail:
        raise ValueError("Static crop schedule differs from the original C50 run")
    count = {"C25": 2, "C50": 4, "C75": 6, "C100": 8}[arm]
    return "detail" if epoch in order[:count] else "small"
