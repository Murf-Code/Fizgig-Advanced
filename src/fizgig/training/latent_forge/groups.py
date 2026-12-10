"""Named multi-projection edit groups for the existing Latent Forge solver.

One group packs same-dtype LoRA A/B factors, never base matrices. Mixed
precision groups are rejected rather than silently casting native factors.
Group size is bounded and must be chosen by a memory-aware caller.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class FactorGroup:
    names: tuple
    shapes: tuple
    sizes: tuple
    dtype: torch.dtype

    @classmethod
    def create(cls, backend, names, *, max_elements=1_000_000):
        names = tuple(names)
        if not names or len(set(names)) != len(names):
            raise ValueError("nonempty unique factor names required")
        if not isinstance(max_elements, int) or max_elements <= 0:
            raise ValueError("invalid group element budget")
        catalog = {t.name: t for t in backend.targets(include_down=True)}
        if any(n not in catalog for n in names):
            raise ValueError("unsupported factor in group")
        targets = tuple(catalog[n] for n in names)
        dtype = targets[0].dtype
        if any(t.dtype != dtype for t in targets):
            raise ValueError("mixed native factor dtypes require separate groups")
        shapes = tuple(t.shape for t in targets)
        sizes = tuple(s[0]*s[1] for s in shapes)
        if sum(sizes) > max_elements:
            raise MemoryError("factor group exceeds configured element budget")
        return cls(names, shapes, sizes, dtype)

    @classmethod
    def both(cls, backend, paths, *, max_elements=1_000_000):
        """Explicit joint A/B groups, ordered A then B per module."""
        return cls.create(backend, ((key) for path in paths for key in ((path,"A"),path)),
                          max_elements=max_elements)

    def pack(self, backend):
        parts = []
        for name, shape in zip(self.names, self.shapes):
            b = backend.read_factor(name)
            if b.shape != shape or b.dtype != self.dtype:
                raise ValueError("factor group layout changed")
            parts.append(b.reshape(-1))
        return torch.cat(parts)

    def unpack(self, packed):
        if (not isinstance(packed, torch.Tensor) or packed.ndim != 1
                or packed.numel() != sum(self.sizes) or packed.dtype != self.dtype
                or not torch.isfinite(packed).all()):
            raise ValueError("invalid native packed factor group")
        return {n: b.reshape(shape) for n,b,shape in
                zip(self.names, packed.split(self.sizes), self.shapes)}

    def predictor(self, backend):
        return lambda packed, case: backend.predict_many(case, self.unpack(packed))


    @contextmanager
    def prefix_predictor(self, backend, *, max_cache_bytes=64*1024*1024,
                         validation_source_major=True):
        """Scoped packed-factor predictor with the earliest safe group boundary."""
        from .prefix import PrefixPredictor
        with PrefixPredictor(backend,self.names,max_cache_bytes=max_cache_bytes,
                             validation_source_major=validation_source_major) as prefix:
            def predict(packed,case):
                return prefix.predict_edits(self.unpack(packed),case)
            predict.validation_source_major=prefix.validation_source_major
            predict.prefix=prefix
            yield predict
