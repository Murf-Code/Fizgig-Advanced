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
