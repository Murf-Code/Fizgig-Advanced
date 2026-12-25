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
                self.beta = min(self.base + .5 * (1 - self.base),
                                max(0., self.base - .1, self.beta + (.01 if sign > 0 else -.02)))
            self.streak = 0
        logging.getLogger("fizgig.polora").info(
            "[Polaris trial] step=%d alignment=%.5f lr_factor=%.5f beta1=%.5f",
            step, cosine, self.factor, self.beta)

    def restore(self, saved):
        if any(saved.get(k) != getattr(self, k) for k in ("lr", "momentum", "base")):
            raise ValueError("Polaris trial settings changed since checkpoint")
        for key in ("factor", "beta", "direction", "streak"):
            setattr(self, key, saved[key])
