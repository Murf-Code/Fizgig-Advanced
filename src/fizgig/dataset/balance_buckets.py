"""Pure scheduling primitives for Balance Buckets (no cache or torch dependency)."""
from collections import Counter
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
    original: int
    padded: int
    batch_size: int
    requested_epochs: int
    full_epochs: int
    final_batches: int

    @property
    def batches_per_epoch(self):
        return self.padded // self.batch_size

    @property
    def total_batches(self):
        return self.full_epochs * self.batches_per_epoch + self.final_batches

    @property
    def effective_epochs(self):
        return Fraction(self.total_batches, self.batches_per_epoch)


def exposure_budget(counts, batch_size, epochs):
    """Round the target exposure budget up by at most batch_size - 1 slots.

    Counts include configured repeats and exclude holdouts. Only compatible
    still-image buckets belong here; media with other batch sizes is separate.
    """
    counts = tuple(counts)
    if batch_size < 1 or epochs < 1 or not counts or any(n < 1 for n in counts):
        raise ValueError("Positive bucket counts, batch size and epochs required")
    original = sum(counts)
    batches = sum((n + batch_size - 1) // batch_size for n in counts)
    total = (original * epochs + batch_size - 1) // batch_size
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
