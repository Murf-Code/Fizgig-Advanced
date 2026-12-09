"""Opt-in exact live graph transport; old clients still receive the full graph.

Revision tokens cover the entire graph, including best-checkpoint metadata.
Deltas replace tails of the already rendered/downsampled arrays; they do not
assume that the underlying log is append-only. No client state is required
on the server beyond a small bounded snapshot cache.
"""
from collections import OrderedDict
from hashlib import sha256
import json
import threading

MAX_SNAPSHOTS = 4
MAX_BYTES = 4 * 1024 * 1024
_SERIES = ("points", "epochs", "epoch_mean", "running_avg", "val", "val_groups", "polora")


def _encode(data):
    return json.dumps(data, default=str, separators=(",", ":"), sort_keys=True).encode("utf-8")


class LossTransport:
    def __init__(self):
        self.lock = threading.Lock()
        self.snapshots = OrderedDict()
        self.bytes = 0

    def response(self, scope, data, previous=""):
        raw = _encode(data)
        scope_hash = sha256(_encode(scope)).hexdigest()
        revision = sha256(scope_hash.encode("ascii") + raw).hexdigest()
        if previous == revision:
            return {"loss_protocol": 1, "revision": revision, "unchanged": True}
        old = None
        with self.lock:
            # Never look up a base snapshot belonging to another live run.
            if isinstance(previous, str) and len(previous) == 64:
                entry = self.snapshots.get((scope_hash, previous))
                if entry is not None:
                    old = entry
                    self.snapshots.move_to_end((scope_hash, previous))
            key = (scope_hash, revision)
            if len(raw) <= MAX_BYTES:
                if key not in self.snapshots:
                    self.snapshots[key] = raw
                    self.bytes += len(raw)
                self.snapshots.move_to_end(key)
                while len(self.snapshots) > MAX_SNAPSHOTS or self.bytes > MAX_BYTES:
                    _, evicted = self.snapshots.popitem(last=False)
                    self.bytes -= len(evicted)
        full = {"loss_protocol": 1, "revision": revision, "data": data}
        if old is None:
            return full
        before = json.loads(old)
        # Only known graph arrays are patched; every other value, including
        # newly absent metadata, is carried exactly in the new metadata map.
        tails = {}
        for name in _SERIES:
            a, b = before.get(name), data.get(name)
            if not isinstance(b, list):
                continue
            prefix = 0
            if isinstance(a, list):
                for x, y in zip(a, b):
                    if x != y:
                        break
                    prefix += 1
                # Compare the candidate prefix once, not two serializations
                # per point. Numeric equality alone conflates true/1 and -0/0.
                if prefix and _encode(a[:prefix]) != _encode(b[:prefix]):
                    prefix = 0
            tails[name] = [prefix, b[prefix:]]
        patch = {"loss_protocol": 1, "revision": revision, "base": previous,
                 "tails": tails, "meta": {k:v for k,v in data.items() if k not in tails}}
        # A stride change can invalidate most of the previous graph. Never
        # send a larger delta than the ordinary full response.
        return patch if len(_encode(patch)) < len(_encode(full)) else full


def encode_response(response):
    return _encode(response)


live_loss_transport = LossTransport()
