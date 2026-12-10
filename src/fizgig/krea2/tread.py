"""Explicit, immutable image-token routes for experimental Krea 2 Standard training."""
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
