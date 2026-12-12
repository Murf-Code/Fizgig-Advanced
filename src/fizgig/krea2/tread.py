"""Explicit, immutable image-token routes for experimental Krea 2 training."""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class TokenRoute:
    start: int
    end: int
    image_tokens: int
    keep: tuple

    def validate(self, nblocks, image_tokens):
        if not (1 <= self.start < self.end < nblocks):
            raise ValueError("route must leave a full block at both ends")
        if self.image_tokens != image_tokens:
            raise ValueError("route token grid mismatch")
        if (not self.keep or tuple(sorted(set(self.keep))) != self.keep
                or self.keep[0] < 0 or self.keep[-1] >= image_tokens):
            raise ValueError("route indices must be unique, sorted and in range")

    def joint_indices(self, text_tokens, device):
        # Image tokens first, every original text position retained (including its mask).
        return torch.tensor(self.keep + tuple(range(self.image_tokens, self.image_tokens + text_tokens)),
                            device=device, dtype=torch.long)


def make_route(*, start, end, image_tokens, keep_count, seed):
    if not 1 <= keep_count <= image_tokens:
        raise ValueError("invalid route keep count")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    indices = torch.randperm(image_tokens, generator=generator)[:keep_count].sort().values.tolist()
    return TokenRoute(start, end, image_tokens, tuple(indices))


def restore_rows(original, updated, indices):
    """Functional scatter: skipped rows keep their direct autograd path."""
    if original.ndim != 3 or updated.ndim != 3:
        raise ValueError("expected B x sequence x features")
    if updated.shape != (original.shape[0], indices.numel(), original.shape[2]):
        raise ValueError("route restoration shape mismatch")
    ix = indices.view(1, -1, 1).expand_as(updated)
    return original.scatter(1, ix, updated)


class ReplayRoute:
    """Single-span replay geometry. Keep full-grid positions and restore the bypass gradient."""

    def __init__(self, route, full, positions, text_mask, full_freqs, full_attention):
        self.route = route
        self.indices = route.joint_indices(text_mask.shape[1], full.device)
        self.full_len = positions.shape[1]
        self.full_padded = full.shape[1]
        self.full_geometry = full_freqs, full_attention
        self.text_mask = text_mask
        self.positions = positions.index_select(1, self.indices)

    def enter(self, model, full):
        self.bypass = full[:, :self.full_len]
        active = self.bypass.index_select(1, self.indices)
        active, pos, attention = model._prepare_main_attention(
            active, self.positions, len(self.route.keep), self.text_mask)
        self.active_geometry = model.posemb(pos), attention
        self.active_padded = active.shape[1]
        return active

    def leave(self, active):
        full = restore_rows(self.bypass, active[:, :self.indices.numel()], self.indices)
        del self.bypass
        return torch.nn.functional.pad(full, (0, 0, 0, self.full_padded - self.full_len))

    def geometry(self, index):
        return self.active_geometry if self.route.start <= index < self.route.end else self.full_geometry

    def backward_input(self, index, grad):
        if index == self.route.end - 1:
            # The full suffix supplied dL/d(restored). Only selected rows enter the span.
            self.bypass_grad = grad
            active = grad.index_select(1, self.indices)
            return torch.nn.functional.pad(active, (0, 0, 0, self.active_padded - self.indices.numel()))
        if index == self.route.start - 1:
            # Selected rows have no identity edge through the scatter. Replace, never add.
            full = restore_rows(self.bypass_grad[:, :self.full_len], grad[:, :self.indices.numel()], self.indices)
            del self.bypass_grad
            return torch.nn.functional.pad(full, (0, 0, 0, self.full_padded - self.full_len))
        return grad
