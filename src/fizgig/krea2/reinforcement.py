"""FaPS reinforcement sweep. Keep the schedule and queue metadata CPU-only."""
import random

RATES = {"Full16": 100, "R00": 0, "R05": 5, "R10": 10, "R20": 20}
RETENTION = {"Whole0": "R00", "Whole10": "R10", "Detail10": "R10"}
FORK = 10
END = 16


def views(arm, count, seed):
    """Nest correction bursts at epochs 12 and 16. Keep all unaffected views identical."""
    if arm in RETENTION:
        low = "detail" if arm == "Detail10" else "small"
        return ["native" if v == "native" else low for v in views(RETENTION[arm], count, seed)]
    rate = RATES[arm]
    if count < 1:
        raise ValueError("No sources for reinforcement")
    if rate == 100:
        return ["native"] * (END * count)
    rng = random.Random(seed)
    result = []
    for start, end in ((FORK, 12), (12, END)):
        # Round cumulative budgets to pairs so every arm preserves C50 exactly.
        def burst(percent):
            def pairs(epoch):
                return ((epoch - FORK) * count * percent + 100) // 200
            return 2 * (pairs(end) - pairs(start))

        length = (end - start) * count
        boundaries = sorted({0, length, *(burst(p) for p in RATES.values())}, reverse=True)
        for left, right in zip(boundaries, boundaries[1:]):
            segment = ["detail", "small"] * ((left - right) // 2)
            rng.shuffle(segment)
            result.extend(segment if left > burst(rate) else ["native"] * len(segment))
    return result
