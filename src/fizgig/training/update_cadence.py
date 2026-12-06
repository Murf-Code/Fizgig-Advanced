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
