"""Experimental Polaris-ME feedback. One observation per ten optimizer steps."""
import logging
import math


class PolarisPolicy:
    def __init__(self, lr, momentum, beta):
        if type(lr) is not bool or type(momentum) is not bool or not 0 <= beta < 1:
            raise ValueError("Use boolean Polaris switches and 0 <= beta1 < 1")
        self.lr, self.momentum, self.base = lr, momentum, beta
        self.factor, self.beta = 1., beta
        self.direction = self.streak = 0

    @staticmethod
    def due(step):
        # One per ten updates. Cycle through every phase, independent of RNG and resume.
        block, phase = divmod(step - 1, 10)
        return phase == (3 + 3 * block) % 10

    def upper_beta(self):
        return min(math.nextafter(1., 0.), self.base + .5 * (1 - self.base))

    def observe(self, step, cosine):
        if not math.isfinite(cosine):
            raise FloatingPointError("Non-finite Polaris gradient alignment")
        sign = 1 if cosine > .05 else -1 if cosine < -.05 else 0
        self.streak = self.streak + 1 if sign == self.direction else 1
        self.direction = sign
        # Three consecutive aligned/conflicting observations. Same evidence
        # for both arms so the factorial comparison includes their interaction.
        if sign and self.streak >= 3:
            if self.lr:
                self.factor = min(1.25, max(.5, self.factor * (1.03 if sign > 0 else .9)))
            if self.momentum:
                self.beta = min(self.upper_beta(),
                                max(0., self.base - .1, self.beta + (.01 if sign > 0 else -.02)))
            self.streak = 0
        logging.getLogger("fizgig.polora").info(
            "[Polaris trial] step=%d alignment=%.5f lr_factor=%.5f beta1=%.5f",
            step, cosine, self.factor, self.beta)

    def restore(self, saved):
        if any(saved.get(k) != getattr(self, k) for k in ("lr", "momentum", "base")):
            raise ValueError("Polaris trial settings changed since checkpoint")
        f, b, d, n = (saved.get(k) for k in ("factor", "beta", "direction", "streak"))
        if (type(f) not in (int, float) or not .5 <= f <= 1.25
                or type(b) not in (int, float) or not max(0., self.base - .1) <= b <= self.upper_beta()
                or (not self.lr and f != 1.) or (not self.momentum and b != self.base)
                or type(d) is not int or d not in (-1, 0, 1)
                or type(n) is not int or n < 0 or (d and n >= 3)):
            raise ValueError("Invalid stored Polaris trial state")
        self.factor, self.beta, self.direction, self.streak = f, b, d, n
