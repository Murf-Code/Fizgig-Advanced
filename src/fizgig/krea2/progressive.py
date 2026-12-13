"""Progressive Krea 2 schedules. The queue can validate these without importing Torch."""
import math
import random


def normalize(raw):
    def number(value, label, low, high):
        if type(value) not in (int, float) or not low <= value <= high or round(value, 2) != value:
            raise ValueError(f"{label} must be {low}–{high} with up to two decimals.")
        return value

    if not isinstance(raw, dict) or not isinstance(raw.get("stages"), list) or len(raw["stages"]) < 2:
        raise ValueError("Choose at least two resolution stages.")
    stages = []
    for i, row in enumerate(raw["stages"]):
        if not isinstance(row, dict) or type(row.get("epochs")) is not int or row["epochs"] < 1:
            raise ValueError(f"Enter a whole number of epochs for stage {i+1}.")
        mp = number(row.get("mp"), "Resolution (MP)", .1, 4)
        rate = number(row.get("rate", 0), "Reinforcement (%)", 0, 100)
        stages.append(dict(mp=mp, epochs=row["epochs"], rate=rate))
    epochs = sum(s["epochs"] for s in stages)
    if epochs > 10000:
        raise ValueError("Choose at most 10000 total epochs.")
    peak = max(s["mp"] for s in stages)
    reinforce = number(raw.get("reinforce", peak), "Reinforcement (MP)", .1, 4)
    if any(s["rate"] and s["mp"] >= reinforce for s in stages):
        raise ValueError("Choose a higher reinforcement MP or set the rate to zero for stages at or above it.")
    if any(s["rate"] for s in stages):
        peak = max(peak, reinforce)
    crops = number(raw.get("crops", 50), "Detail crops (%)", 0, 100)
    adaptive = raw.get("adaptive", True)
    if type(adaptive) is not bool:
        raise ValueError("Invalid adaptive swap setting.")
    return dict(stages=stages, epochs=epochs, peak=peak, crops=crops, adaptive=adaptive, reinforce=reinforce)


def grid(mp):
    return int(round(mp*100))


def size_for(size, mp, peak):
    return tuple(max(16, round(n * math.sqrt(mp/peak) / 16)*16) for n in size)


def assignments(plan, count, seed):
    """A burst every two epochs and at each stage end. Carry rounding across bursts."""
    result = []
    for i, stage in enumerate(plan["stages"], 1):
        rng = random.Random(f"{seed}/stage/{i}")
        used = native = crops = 0
        while used < count * stage["epochs"]:
            end = min(used + 2*count, count*stage["epochs"])
            target = round(end * stage["rate"] / 100)
            burst = target - native
            detail = round((end-target) * plan["crops"] / 100) if stage["mp"] < plan["peak"] else 0
            n = detail - crops
            views = ["detail"] * n + ["whole"] * (end-used-burst-n)
            rng.shuffle(views)
            result.extend((i, f"{kind}{grid(stage['mp'])}") for kind in views)
            result.extend([(i, f"whole{grid(plan['reinforce'])}")] * burst)
            used, native, crops = end, target, detail
    return result


class Placement:
    """Probe one more resident block after stable headroom. Reset for every MP increase."""
    def __init__(self):
        self.mp = None
        self.stable = 0
        self.floor = 14

    def target(self, mp, swapped, free):
        if self.mp != mp:
            self.mp, self.stable, self.floor = mp, 0, 14
            return 26
        if free < 768 * 1024**2:
            self.stable = 0
            self.floor = min(26, swapped+1)
            return self.floor
        self.stable = self.stable+1 if free > 1536 * 1024**2 else 0
        if self.stable >= 8 and swapped > self.floor:
            self.stable = 0
            return swapped-1
        return swapped
