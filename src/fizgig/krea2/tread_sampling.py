"""Matched full-image visits for the isolated Krea 2 TREAD pilot."""
from dataclasses import dataclass
import hashlib
import json
import random

import torch

from fizgig.krea2.driver import Krea2Driver
from fizgig.krea2.tread import make_route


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
    route_seed: int

    def route(self, arm, tokens, depth):
        if arm == "A":
            return None
        active = {"B": 3, "C": 2, "D": 1, "E": 2}[arm]
        margin = max(1, depth // (8 if arm == "E" else 4))
        route = make_route(start=margin, end=depth-margin, image_tokens=tokens,
                           keep_count=max(1, tokens*active//4), seed=self.route_seed)
        route.validate(depth, tokens)
        return route


def schedule(sources, seed, cycles=1, tokens=4096):
    ids = sorted(sources)
    if not ids or len(set(ids)) != len(ids) or cycles < 1:
        raise ValueError("need unique sources and positive cycles")
    for epoch in range(8 * cycles):
        order = ids.copy()
        random.Random(seed_for(seed, epoch, "order")).shuffle(order)
        for source in order:
            count = tokens[source] if isinstance(tokens, dict) else tokens
            g = torch.Generator().manual_seed(seed_for(seed, epoch, source, "time"))
            raw = torch.randn(1, generator=g.clone_state()).item()
            sigma = Krea2Driver._sample_t(count, g).item()
            yield Visit(source, epoch, sigma, raw, seed_for(seed, epoch, source, "noise"),
                        seed_for(seed, epoch, source, "route"))


def visit_loss(driver, model, visit, route, latent, cond, mask=None):
    if driver.selective_global_replay or getattr(driver, "_background_kept", 1) < 1:
        raise ValueError("TREAD pilot excludes selective replay and background thinning")
    if latent.ndim != 4 or latent.shape[0] != 1 or any(n % model.config.patch for n in latent.shape[-2:]):
        raise ValueError("expected one patch-aligned latent")
    g = torch.Generator().manual_seed(visit.noise_seed)
    noise = torch.randn(latent.shape, generator=g)
    t = torch.tensor([visit.sigma], dtype=torch.float32)
    loss_fn = driver._block_local_training_loss if driver.global_replay else driver.loss_at
    return loss_fn(model, latent, noise, t, cond, loss_mask=mask, tread_route=route)
