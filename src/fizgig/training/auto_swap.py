"""Feedback for Auto block swapping at completed training update boundaries."""
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from statistics import median
import time

import torch

from fizgig import user_data

MARGIN = 512 * 1024**2
WINDOW = 5
RECLAIM_SETTLE = 3
COOLDOWN = 32


@dataclass
class Search:
    count: int
    maximum: int
    hint: int = 0
    best: int = 0
    seconds: float = 0.
    wait: int = 2
    samples: list = field(default_factory=list)
    settled: bool = False
    floor: int = 1
    minimum_free: int = 0
    blocked_at: int = 0

    def move(self, count, wait=1):
        self.count = count
        self.wait = wait
        self.samples.clear()
        self.minimum_free = 0

    def observe(self, seconds, free, block):
        """Return a reason for each decision. Check pressure even during cooldown."""
        severe = self.seconds > 0 and seconds > 3 * self.seconds and free < MARGIN + block
        if free < MARGIN or severe:
            self.floor = min(self.maximum, self.count + 1)
            self.best = 0
            self.seconds = 0.
            self.settled = False
            self.hint = 0
            self.blocked_at = free
            if self.count < self.maximum:
                self.move(self.count + 1, COOLDOWN)
                return "slow step under memory pressure" if severe else "low headroom"
            self.move(self.maximum, COOLDOWN)
            return
        if self.wait:
            self.wait -= 1
            return
        self.minimum_free = min(free, self.minimum_free) if self.samples else free
        self.samples.append(seconds)
        if len(self.samples) < WINDOW:
            return
        elapsed = median(self.samples)
        free = self.minimum_free
        self.samples.clear()
        if self.best and self.count != self.best and elapsed >= self.seconds * .98:
            if self.best - self.count > 1:
                self.floor = self.count + 1
                self.move(self.count + 1)
                return "checking intermediate placement"
            self.blocked_at = free + (self.best - self.count) * block
            self.move(self.best, COOLDOWN)
            self.settled = True
            return "restoring faster placement"
        if self.best == self.count and elapsed > self.seconds * 1.5 and self.count < self.maximum:
            self.best = 0
            self.seconds = 0.
            self.settled = False
            self.move(self.count + 1, COOLDOWN)
            return "sustained slowdown"
        self.best, self.seconds = self.count, elapsed
        # Use the lowest free reading over the window and reserve the full margin.
        room = max(0, (free - MARGIN) // block)
        if self.settled:
            if room < 1 or free < self.blocked_at + block:
                return
            self.settled = False
            self.floor = 1
        stride = 2
        if 0 < self.hint < self.count:
            stride = min(4, self.count - self.hint)
        target = max(self.floor, self.count - min(room, stride))
        if target < self.count:
            self.move(target)
            return "testing more resident blocks"
        self.blocked_at = free if room else MARGIN
        self.settled = True
        self.wait = COOLDOWN
        return "stable"


def place(driver, model, params, count, device):
    if model.blocks_to_swap == count:
        return
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    driver.enable_block_swap(model, count, device, send_only=True)
    off = model.offloader
    if getattr(off, "copier", None) is None or off.S - off.B != count:
        raise RuntimeError("Auto VRAM could not restore H2D-only placement")
    live = {id(p) for p in model.parameters()}
    if any(id(p) not in live or p.device != device for p in params):
        raise RuntimeError("Auto VRAM detected an adapter parameter change")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()


class AutoSwap:
    def __init__(self, driver, model, params, recipe, log):
        self.driver, self.model, self.params = driver, model, params
        self.device = params[0].device
        self.log = log
        self.start = model.blocks_to_swap
        self.maximum = driver.max_blocks_to_swap(model)
        self.changed = False
        self.searches = {}
        self.active = None
        self.block = max(t.numel() * t.element_size() for t in model.offloader.cpu_flat.values())
        gpu = torch.cuda.get_device_properties(self.device)
        key = [gpu.name, str(getattr(gpu, "uuid", "")), gpu.total_memory, str(torch.__version__),
               torch.version.cuda, model.offloader.B, self.block, recipe]
        digest = hashlib.sha256(json.dumps(key, default=str).encode()).hexdigest()
        self.path = Path(user_data.USER_DATA) / "auto_swap" / (digest + ".json")
        try:
            self.saved = user_data.read_json(self.path, default={})
        except OSError:
            self.saved = {}
        log(f"Auto VRAM · monitoring {self.start} swapped blocks · target 512 MiB free")

    def _place(self, count):
        if count == self.model.blocks_to_swap:
            return
        place(self.driver, self.model, self.params, count, self.device)
        self.changed = True

    def reclaimed(self):
        # Discard pending probes and pre-reclaim timings. Other grids start
        # conservatively when next seen, even if the current grid is small.
        for key, search in self.searches.items():
            count = self.model.blocks_to_swap if search is self.active else max(self.start, search.count)
            self.searches[key] = Search(count, self.maximum, wait=RECLAIM_SETTLE)
        self.active = None
        self.log(f"Auto VRAM · reclaimed · settling for {RECLAIM_SETTLE} updates before retesting placement")

    def preview(self):
        self._place(max(self.start, self.model.blocks_to_swap))
        self.active = None

    def begin(self, shape):
        # Group nearby aspect buckets, keeping different batch sizes separate.
        key = f"{shape[0]}x{round(shape[-1] * shape[-2] / 1024)}"
        if key not in self.searches:
            hint = self.saved.get(key)
            if type(hint) is not int or not 1 <= hint <= self.maximum:
                hint = 0
            self.searches[key] = Search(max(self.start, hint), self.maximum, hint)
        search = self.searches[key]
        current = self.model.blocks_to_swap
        if current > search.count:
            free = torch.cuda.mem_get_info(self.device)[0]
            if free < MARGIN + (current - search.count) * self.block:
                search = self.searches[key] = Search(current, self.maximum)
        self.active = search
        self.key = key
        self._place(search.count)
        if current != search.count:
            self.log(f"Auto VRAM · {search.count} blocks swapped · {shape[-1]*8} × {shape[-2]*8}")
        torch.cuda.synchronize(self.device)
        self.started = time.perf_counter()

    def finish(self):
        torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - self.started
        free = torch.cuda.mem_get_info(self.device)[0]
        search = self.active
        before = search.count
        reason = search.observe(elapsed, free, self.block)
        if not reason:
            return
        self.log(f"Auto VRAM · {before} blocks swapped · {free / 2**30:.2f} GiB free · {reason}")
        if search.settled and self.saved.get(self.key) != search.best:
            self.saved[self.key] = search.best
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                user_data.write_json(self.path, self.saved)
            except OSError as exc:
                self.log(f"Auto VRAM could not save placement history: {exc}")
