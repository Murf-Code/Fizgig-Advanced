"""Optimizer-boundary validation scheduling, independent of CUDA and model family."""


class ValidationCadence:
    """Keep a due check pending until the next ready, completed update.

    Several elapsed intervals coalesce into one check of the current weights;
    the interval grid itself does not drift. Save the pending threshold on resume.
    """

    def __init__(self, interval, step=0, saved=None):
        self.interval = max(0, int(interval or 0))
        step = max(0, int(step))
        self.next_step = (step // self.interval + 1) * self.interval if self.interval else None
        if isinstance(saved, dict) and saved.get("interval") == self.interval and self.interval:
            nxt = saved.get("next_step")
            if type(nxt) is int and nxt > 0 and nxt % self.interval == 0 and nxt <= self.next_step:
                self.next_step = nxt

    def due(self, step, ready=True):
        return self.next_step is not None and ready and step >= self.next_step

    def served(self, step):
        if self.next_step is not None and step >= self.next_step:
            self.next_step = (step // self.interval + 1) * self.interval

    def snapshot(self):
        return {"interval": self.interval, "next_step": self.next_step}


def short_ema_schedule(steps_per_epoch, accumulation, epochs):
    """Plan in completed updates, including the partial window in each epoch."""
    accumulation = max(1, int(accumulation))
    steps = max(0, int(steps_per_epoch))
    updates = max(1, ((steps + accumulation - 1) // accumulation) * max(1, int(epochs)))
    return updates, min(0.995, max(0.5, 1.0 - 4.0 / updates))


def restored_short_ema(state):
    """Old short-run checkpoints used ramp=2 but did not serialize it."""
    import math
    decay = float(state["decay"])
    ramp = state.get("ramp", 2)
    if not math.isfinite(decay) or not 0 <= decay < 1 or type(ramp) is not int or ramp < 1:
        raise ValueError("Invalid saved short-run EMA schedule")
    return decay, ramp
