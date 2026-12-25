"""Six-run experiment. A positive score means the last displacement still points downhill."""
import logging
import math
from copy import deepcopy
from .polaris_policy import PolarisPolicy


def product_norm(left, right):
    # Frobenius norm via small rank-space Gram matrices, never materialize BA.
    return (((left.T @ left) * (right @ right.T)).sum()).clip(min=0) ** .5


def movement(cat, a, b, da, db):
    # (B+dB)(A+dA)-BA = dB A + (B+dB)dA
    return product_norm(cat((db, b + db), 1), cat((a, da), 0))


class UpdatePolicy(PolarisPolicy):
    def __init__(self, momentum, beta):
        super().__init__(True, momentum, beta)
        self.bands = {}
        self.pending = {}
        self.times = []

    def note(self, info):
        ts = info.get("ts")
        for value in (ts if ts is not None else [info.get("t")]):
            self.times.append(float(value) if value is not None else -1.)

    def finish(self, step, times, dot, gn, dn, old, change):
        bands = {min(2, int(t * 3)) if 0 <= t <= 1 else -1 for t in times}
        band = "unknown" if not bands or -1 in bands else "mixed" if len(bands) > 1 else str(next(iter(bands)))
        if not all(map(math.isfinite, (dot, gn, dn, old, change))):
            raise FloatingPointError("Non-finite Polaris probe")
        if gn and dn and old > 1e-12:
            self.decide(step, band, -dot / math.sqrt(gn * dn), change / old)

    def decide(self, step, band, score, ratio):
        if not math.isfinite(score) or not math.isfinite(ratio) or ratio < 0:
            raise FloatingPointError("Invalid Polaris update diagnostic")
        history = self.bands.setdefault(band, [])
        history.append(score)
        del history[:-4]
        spread = 0.
        if len(history) == 4:
            mean = sum(history) / 4
            spread = math.sqrt(sum((x - mean)**2 for x in history) / 4)
            # D vetoes increases above 5% relative motion. C uses within-band
            # directional variability as a noise proxy, not a variance oracle.
            if mean < -.01:
                self.factor = max(.5, self.factor * .90)
            elif mean > .01 and ratio <= .05:
                self.factor = min(1.25, self.factor * 1.03)
            if self.momentum:
                target = self.base
                if mean < -.01:
                    target = max(0., self.base - .1)
                elif spread > max(.02, abs(mean)):
                    target = self.upper_beta()
                self.beta += max(-.01, min(.01, target - self.beta))
            history.clear()
        logging.getLogger("fizgig.polora").info(
            "[Polaris ABD] step=%d band=%s descent=%.6g movement=%.6g spread=%.6g lr_factor=%.5f beta1=%.5f C=%s",
            step, band, score, ratio, spread, self.factor, self.beta, self.momentum)

    def probe(self, step, pairs, active):
        import torch
        times, self.times = self.times, []
        if self.due(step + 1):
            ids = [i for i, on in enumerate(active) if on]
            # Rotate across active pairs, retaining at most two pairs for one update.
            for j in range(min(2, len(ids))):
                i = ids[(step // 10 + j * ((len(ids) + 1) // 2)) % len(ids)]
                self.pending[i] = tuple(p.detach().clone() for p in pairs[i])
            return
        if not self.due(step):
            return
        prior, self.pending = self.pending, {}
        rows = []
        for i, (a, b) in prior.items():
            if not active[i]:
                continue
            A, B = pairs[i]
            a, b = a.to(A.device).float(), b.to(B.device).float()
            da, db = A.float() - a, B.float() - b
            ga, gb = A.grad.float(), B.grad.float()
            dot = (ga * da).sum() + (gb * db).sum()
            gn = ga.square().sum() + gb.square().sum()
            dn = da.square().sum() + db.square().sum()
            rows.append(torch.stack((dot, gn, dn, product_norm(b, a), movement(torch.cat, a, b, da, db))).cpu())
        if not rows:
            return
        self.finish(step, times, *torch.stack(rows).double().sum(0).tolist())

    def snapshot(self):
        return {**vars(self), "bands": deepcopy(self.bands), "times": list(self.times),
                "pending": {i: tuple(x.cpu().clone() for x in pair) for i, pair in self.pending.items()}}

    def restore(self, saved):
        if "bands" not in saved:
            raise ValueError("Resume with the same Polaris ABD configuration")
        for band, scores in saved["bands"].items():
            if band not in ("0", "1", "2", "mixed", "unknown") or len(scores) > 3 or not all(
                    math.isfinite(x) and abs(x) <= 1.001 for x in scores):
                raise ValueError("Invalid Polaris noise history")
        super().restore(saved)
        self.bands, self.pending = deepcopy(saved["bands"]), dict(saved["pending"])
        self.times = list(saved["times"])
