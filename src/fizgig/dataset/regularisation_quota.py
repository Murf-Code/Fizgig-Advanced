"""Version 3 capped regularisation: exact quota and constant batch count.

Floor each proportional share using integer arithmetic. A fractional extra
either creates one new batch or fills an existing batch. Choose a fixed
number from each class, near the expected count, then sample within those
classes. This avoids v2's biased fallback to the same largest-remainder
allocation when a random draw changes the number of batches.

Constraints can still make a bucket's ideal exposure unattainable: e.g.
a cap below the number of buckets with a fixed one-batch epoch. The policy
does not claim exact proportional marginal probabilities.
"""
from fractions import Fraction


class FixedStepQuota:
    def __init__(self, counts, batch_sizes, cap):
        total = sum(counts.values())
        if not 0 < cap < total or set(counts) != set(batch_sizes):
            raise ValueError("Invalid capped regularisation inventory")
        self.base = {}
        self.remainder = {}
        self.groups = [[], []]
        for r, n in counts.items():
            bs = batch_sizes[r]
            if n <= 0 or bs <= 0:
                raise ValueError("Invalid bucket count or batch size")
            floor, rem = divmod(n*cap,total)
            self.base[r] = floor
            self.remainder[r] = rem
            if rem:
                self.groups[int(floor % bs == 0)].append(r)
        extra = cap - sum(self.base.values())
        # Round the expected count of new batches (ties upward), while
        # respecting the number of available fractional choices.
        expected = Fraction(sum(self.remainder[r] for r in self.groups[1]), total)
        nearest = (2*expected.numerator + expected.denominator)//(2*expected.denominator)
        new = max(extra-len(self.groups[0]), min(extra,len(self.groups[1]),nearest))
        self.take = (extra-new,new)

    def initial(self):
        quota = dict(self.base)
        for group,n in zip(self.groups,self.take):
            for r in sorted(group,key=self.remainder.__getitem__,reverse=True)[:n]:
                quota[r] += 1
        return quota

    def draw(self,rng):
        quota = dict(self.base)
        for group,n in zip(self.groups,self.take):
            available = list(group)
            for _ in range(n):
                # Integer weighted sampling without replacement; preserve
                # a deterministic trajectory with the dataset's epoch RNG.
                pick = rng.randrange(sum(self.remainder[r] for r in available))
                for i,r in enumerate(available):
                    pick -= self.remainder[r]
                    if pick < 0:
                        quota[r] += 1
                        available.pop(i)
                        break
        return quota


class RotatingStepQuota(FixedStepQuota):
    """V4: give statically excluded buckets a chance via a whole-step exchange.

    Start with the v3 draw to preserve exact cap and scheduler length. When
    there is an excluded bucket, a donor can move its final batch into one
    new batch in that bucket. Prefer the smallest such transfer and bias
    donors toward surplus exposure. There is no claim of exact marginals or
    of resolving all layouts: a layout that requires coordinated changes
    across multiple steps is outside the sampler's local exchange policy.
    """

    def __init__(self, counts, batch_sizes, cap):
        super().__init__(counts, batch_sizes, cap)
        self.counts = dict(counts)
        self.batch_sizes = dict(batch_sizes)
        self.cap = cap
        self.total = sum(counts.values())
        # A zero floor is in the new-batch class. If that class draws
        # anything, every member with a remainder already has a chance.
        self.excluded = ([r for r in self.groups[1] if self.base[r] == 0]
                         if not self.take[1] else [])

    def draw(self, rng):
        quota = super().draw(rng)
        if not self.excluded:
            return quota
        final_batch = {r: (n - 1) % self.batch_sizes[r] + 1 for r, n in quota.items() if n}
        amount = min(final_batch.values())
        eligible = [r for r in self.excluded if amount <= min(self.counts[r], self.batch_sizes[r])]
        total_weight = sum(self.remainder[r] for r in eligible)
        if not total_weight:
            return quota
        # Each eligible bucket has a sub-one ideal exposure; opening a
        # larger batch should be proportionately less frequent.
        pick = rng.randrange(max(self.total * amount, total_weight))
        if pick >= total_weight:
            return quota
        for receiver in eligible:
            pick -= self.remainder[receiver]
            if pick < 0:
                break
        donors = [(r, max(1, quota[r] * self.total - self.counts[r] * self.cap))
                  for r, size in final_batch.items() if size == amount]
        pick = rng.randrange(sum(w for _, w in donors))
        for donor, weight in donors:
            pick -= weight
            if pick < 0:
                quota[donor] -= amount
                quota[receiver] += amount
                break
        return quota
