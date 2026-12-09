"""Pure scheduling primitives for Balance Buckets (no cache or torch dependency)."""
from collections import Counter
import random
import hashlib
from dataclasses import dataclass
from fractions import Fraction


def selected_mode(enable_bucket=True, smart_bucketing=False, balance_buckets=False):
    """Legacy Smart Bucketing saved both enable_bucket and smart_bucketing."""
    if smart_bucketing and balance_buckets:
        raise ValueError("Smart Bucketing and Balance Buckets are mutually exclusive")
    if balance_buckets:
        return "balance"
    if smart_bucketing:
        return "smart"
    return "standard" if enable_bucket else "off"


@dataclass(frozen=True)
class ExposureBudget:
    """Accounting for logical training epochs over physical padded cycles."""
    original: int
    padded: int
    batch_size: int
    requested_epochs: int
    full_epochs: int
    final_batches: int

    @property
    def batches_per_epoch(self):
        """Number of batches in a full physical padded cycle."""
        return self.padded // self.batch_size

    @property
    def batches_per_logical_epoch(self):
        return logical_batches((self.original,), self.batch_size)

    @property
    def total_batches(self):
        return self.full_epochs * self.batches_per_epoch + self.final_batches

    @property
    def effective_epochs(self):
        return Fraction(self.total_batches, self.batches_per_epoch)

    @property
    def extra_slots(self):
        return self.total_batches * self.batch_size - self.original * self.requested_epochs


def logical_batches(counts, batch_size):
    """Logical epochs use a fixed step count, rounding the original budget up once per epoch."""
    if batch_size < 1:
        raise ValueError("Positive batch size required")
    return (sum(counts) + batch_size - 1) // batch_size


def balanced_window(buckets, batch_size, epoch, seed, *, key):
    """A deterministic window into successive full padded cycles.

    Every cycle visits every original occurrence before it ends. Logical
    epochs consume ceil(original / batch_size) full batches, without restarting
    the physical cycle at an epoch boundary. A short run can finish partway
    through a cycle. Cached originals are never mutated.
    """
    if batch_size < 1 or epoch < 0:
        raise ValueError("Invalid batch size or epoch")
    resos = sorted((r for r, b in buckets.items() if b), key=lambda r: tuple(map(str, r)))
    counts = [len(buckets[r]) for r in resos]
    n = sum(counts)
    if not n:
        return []
    budget = exposure_budget(counts, batch_size, 1)
    steps = budget.batches_per_logical_epoch
    physical, padded = budget.batches_per_epoch, budget.padded
    start = epoch * steps
    result = []
    while len(result) < steps:
        cycle, offset = divmod(start + len(result), physical)
        rng = random.Random(int.from_bytes(hashlib.sha256(
            f"fizgig-balance-v1:{seed}:{cycle}".encode()).digest()[:8], "little"))
        rows = []
        for reso in resos:
            original = buckets[reso]
            items = padded_epoch(original, batch_size, cycle, key=key)
            rng.shuffle(items)
            weights = exposure_weights(original, items, key=key,
                                       global_original=n, global_padded=padded)
            for i in range(0, len(items), batch_size):
                rows.append((reso, items, i, [float(w) for w in weights[i:i + batch_size]]))
        rng.shuffle(rows)
        result.extend(rows[offset:offset + steps - len(result)])
    return result


def exposure_budget(counts, batch_size, epochs):
    """Count the same full batches the live sampler uses.

    Counts include configured repeats and exclude holdouts. Only compatible
    still-image buckets belong here; media with other batch sizes is separate.
    Rounding costs at most batch_size - 1 slots **per logical epoch**, not once
    per run. Fixed logical lengths preserve checkpoint offsets and scheduling.
    """
    counts = tuple(counts)
    if batch_size < 1 or epochs < 1 or not counts or any(n < 1 for n in counts):
        raise ValueError("Positive bucket counts, batch size and epochs required")
    original = sum(counts)
    batches = sum((n + batch_size - 1) // batch_size for n in counts)
    total = logical_batches(counts, batch_size) * epochs
    full, tail = divmod(total, batches)
    return ExposureBudget(original, batches * batch_size, batch_size, epochs, full, tail)


def padded_epoch(items, batch_size, epoch, *, key):
    """Return a new padded list; rotate extra occurrences across a stable order.

    Configured repeats remain intact. The caller shuffles this result using
    the epoch RNG, and must keep the original inventory separate.
    """
    if batch_size < 1 or epoch < 0:
        raise ValueError("Positive batch size and nonnegative epoch required")
    ordered = sorted(items, key=key)
    if not ordered:
        return []
    extra = (-len(ordered)) % batch_size
    start = epoch * extra % len(ordered)
    return ordered + [ordered[(start + i) % len(ordered)] for i in range(extra)]


def exposure_weights(original, padded, *, key, global_original, global_padded):
    """Per-occurrence coefficients before batch averaging, for a FULL padded epoch.

    Each key's total weight is proportional to its configured repeat count,
    even when bucket padding ratios differ. This does not make optimizer
    trajectories identical or guarantee exact key coverage in a partial epoch.
    """
    if not 0 < global_original <= global_padded:
        raise ValueError("Invalid global exposure counts")
    before, after = Counter(map(key, original)), Counter(map(key, padded))
    if before.keys() != after.keys() or any(after[k] < n for k, n in before.items()):
        raise ValueError("Padding must preserve all original occurrences")
    scale = Fraction(global_padded, global_original)
    return [scale * before[key(item)] / after[key(item)] for item in padded]
