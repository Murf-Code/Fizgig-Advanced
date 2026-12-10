"""One family-driver integration boundary for Latent Forge.

The solver does not import model families. Drivers implement latent_forge_case
and their existing predict() method. The bridge uses the shared FamilyLoRA
module map, not architecture-specific paths. Initial scope: isolated,
uncompiled eval models with explicitly qualified stream protocols and standard two-factor linear LoRA.
"""
from dataclasses import dataclass, field
import copy
import math
import threading

import torch
from torch import nn


def _tree(value, device):
    # Opaque nested conditioning/state: clone even on the same device so
    # an in-place forward cannot corrupt the challenge bank.
    if torch.is_tensor(value):
        return value.detach().to(device=device, copy=True)
    if isinstance(value, dict):
        return {k: _tree(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [_tree(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(_tree(v, device) for v in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported challenge state value: {type(value).__name__}")


def factor_address(key):
    """A plain module path denotes B; (path, "A") explicitly denotes A.

    Keep the established B-only API and avoid two spellings for the same
    factor, so a transaction cannot inadvertently edit one factor twice.
    """
    if isinstance(key, str) and key:
        return key, 1
    if (isinstance(key, tuple) and len(key) == 2
            and isinstance(key[0], str) and key[0] and key[1] == "A"):
        return key[0], 0
    raise ValueError("invalid factor address: use module path for B or (path, 'A')")


@dataclass(frozen=True)
class FamilyChallenge:
    source_id: str
    seed: int
    state: dict
    conditioning: dict
    target: torch.Tensor
    objective: str
    loss_weight: float
    _owner: object = field(repr=False, compare=False)


@dataclass(frozen=True)
class FactorTarget:
    name: str | tuple
    shape: tuple
    dtype: torch.dtype
    block: str | None
    scale: float


class FamilyBackend:
    """Model-bound research session, not a persistent cache or live trainer.

    Caller must own the isolated model for the session's lifetime; no external
    mutation, concurrent inference, active optimizer or EMA. The lock only
    serializes calls through this instance. Factor writes are transactional.
    """
    def __init__(self, network, *, device, adapter_name="lora"):
        self.network = network
        self.model = network.dit
        self.driver = network.driver
        self.device = torch.device(device)
        self.adapter_name = adapter_name
        self._owner = object()
        self._lock = threading.RLock()
        self._options = copy.deepcopy(self.driver.options)
        self._assert_ready()

    def _assert_ready(self):
        if self.driver.options != self._options:
            raise ValueError("driver options changed during Latent Forge session")
        if any(m.training for m in self.model.modules()):
            raise ValueError("Latent Forge requires an isolated eval model")
        if getattr(self.driver, "global_replay", False):
            raise ValueError("Latent Forge requires Standard forward, not Global Replay")
        self.driver.latent_forge_validate_stream(self.model, self.device)
        if any(getattr(m, "_handles_checkpointing", False) or getattr(m, "_refined_compiled_math", None) is not None
               or hasattr(m, "_orig_mod") for m in self.model.modules()):
            raise ValueError("compiled model is not qualified")
        if any(p.grad is not None for p in self.model.parameters()):
            raise ValueError("existing gradients: use an isolated model")

    def _factor(self, name):
        from fizgig.families.lora import LoRALinear
        path, slot = factor_address(name)
        module = self.network.wrapped.get(path)
        if not isinstance(module, LoRALinear) or self.adapter_name not in module.adapters:
            raise ValueError(f"missing standard linear adapter at {name}")
        adapter = module.adapters[self.adapter_name]
        if not isinstance(adapter, nn.Sequential) or len(adapter) != 2 or not all(isinstance(m, nn.Linear) for m in adapter):
            raise ValueError(f"not a two-factor linear LoRA: {name}")
        scale = float(module.scales.get(self.adapter_name, 0))
        if not math.isfinite(scale) or scale == 0:
            raise ValueError(f"inactive or invalid adapter scale: {name}")
        b = adapter[1].weight
        if b.device != self.device or adapter[0].weight.device != self.device:
            raise ValueError(f"factor is not resident on research device: {name}")
        return adapter[slot].weight, scale

    def targets(self, *, include_down=False):
        """Discover ordinary linear adapters from the existing family module map.

        Unsupported adapter kinds are omitted from this catalog; explicit
        requests for those names raise an error rather than silently falling back.
        """
        with self._lock:
            self._assert_ready()
            result = []
            for path in sorted(self.network.wrapped):
                keys = (path, (path, "A")) if include_down else (path,)
                for name in keys:
                    try:
                        factor, scale = self._factor(name)
                    except ValueError:
                        continue
                    result.append(FactorTarget(name, tuple(factor.shape), factor.dtype,
                                               self.driver.block_of(path), scale))
            return tuple(result)

    @torch.no_grad()
    def make_case(self, clean, conditioning, *, source_id, seed, min_t=0., max_t=1.):
        with self._lock:
            self._assert_ready()
            if not isinstance(source_id, str) or not source_id:
                raise ValueError("source ID required")
            if not isinstance(clean, torch.Tensor) or clean.ndim not in (4, 5) or clean.shape[0] != 1 or not clean.numel():
                raise ValueError("expected one batched image latent")
            if not clean.is_floating_point() or not torch.isfinite(clean).all():
                raise ValueError("invalid latent")
            if not math.isfinite(min_t) or not math.isfinite(max_t) or not 0 <= min_t <= max_t <= 1:
                raise ValueError("invalid timestep bounds")
            if not isinstance(conditioning, dict):
                raise ValueError("expected family conditioning dict")
            g = torch.Generator(device="cpu").manual_seed(int(seed))
            state, target, objective, weight = self.driver.latent_forge_case(
                self.model, clean.detach().to("cpu", copy=True), g, min_t=min_t, max_t=max_t)
            if not isinstance(state, dict) or not isinstance(target, torch.Tensor) or not target.is_floating_point() or not target.numel() or not torch.isfinite(target).all():
                raise ValueError("invalid family challenge")
            if not isinstance(objective, str) or not objective or not math.isfinite(weight) or weight <= 0:
                raise ValueError("invalid objective metadata")
            return FamilyChallenge(source_id, int(seed), _tree(state, "cpu"),
                                   _tree(conditioning, "cpu"), _tree(target, "cpu"),
                                   objective, float(weight), self._owner)

    @torch.no_grad()
    def read_factor(self, name):
        with self._lock:
            self._assert_ready()
            b, _ = self._factor(name)
            return b.detach().to("cpu", copy=True)

    @torch.no_grad()
    def predict(self, case, *, target_name=None, candidate=None):
        if (target_name is None) != (candidate is None):
            raise ValueError("candidate and target name must be supplied together")
        edits = {} if target_name is None else {target_name: candidate}
        return self.predict_many(case, edits)

    @torch.no_grad()
    def predict_many(self, case, edits, *, _prefix=None):
        """Atomically evaluate a set of native A/B factor edits.

        Validate all edits before writing any factor. Restore every factor
        even if a later write or the model forward raises. As elsewhere,
        the session must exclusively own the model; not a live trainer.
        """
        with self._lock:
            self._assert_ready()
            if not isinstance(case, FamilyChallenge) or case._owner is not self._owner:
                raise ValueError("challenge belongs to another model session")
            if not isinstance(edits, dict):
                raise ValueError("expected named factor edits")
            pending = []
            seen = set()
            for name, candidate in edits.items():
                b, _ = self._factor(name)
                if id(b) in seen:
                    raise ValueError("aliased adapter factors cannot be edited twice")
                seen.add(id(b))
                if not isinstance(candidate, torch.Tensor) or candidate.shape != b.shape or candidate.dtype != b.dtype or not torch.isfinite(candidate).all():
                    raise ValueError("candidate must preserve native factor shape and dtype")
                # Snapshot candidate as well: a caller must not alias a model
                # tensor whose contents change during another edit.
                pending.append((b, b.detach().to("cpu", copy=True), candidate.detach().to("cpu", copy=True)))
            try:
                for b, _, candidate in pending:
                    b.copy_(candidate)
                if _prefix is None:
                    prediction = self.driver.latent_forge_predict(self.model, _tree(case.state, self.device),
                                                     _tree(case.conditioning, "cpu"))
                else:
                    prediction = _prefix._forward(case, edits)
                if not isinstance(prediction, torch.Tensor) or prediction.shape != case.target.shape or not torch.isfinite(prediction).all():
                    raise ValueError("invalid family prediction")
                return prediction.detach().to("cpu", copy=True)
            finally:
                for b, old, _ in pending:
                    b.copy_(old)

    @torch.no_grad()
    def projection_sample(self, name, factor, case):
        """Capture one projection's low-rank inputs and output in native arithmetic.

        This includes all local rows (e.g. image and text where applicable);
        these are local activations, not aligned final latent errors.
        Scoped hook, CPU copies, one forward and exact factor restoration.
        """
        with self._lock:
            self._assert_ready()
            if not isinstance(name, str):
                raise ValueError("projection sampling requires a B factor path")
            self._factor(name)
            module = self.network.wrapped[name]
            down = module.adapters[self.adapter_name][0]
            captured = []

            def observe(_module, args, output):
                if captured or len(args) != 1 or not torch.is_tensor(output):
                    raise ValueError("sampled projection must execute once as a linear projection")
                x = args[0]
                if (down.weight.requires_grad and down.weight.dtype != x.dtype
                        and x.dtype in (torch.bfloat16, torch.float16)):
                    q = torch.nn.functional.linear(x, down.weight.to(x.dtype))
                else:
                    q = down(x.to(down.weight.dtype))
                captured.append((q.detach().to("cpu", copy=True),
                                 output.detach().to("cpu", copy=True)))

            handle = module.register_forward_hook(observe)
            try:
                prediction = self.predict(case, target_name=name, candidate=factor)
            finally:
                handle.remove()
            if len(captured) != 1:
                raise ValueError("sampled projection was not executed")
            return captured[0][0], captured[0][1], prediction

    @torch.no_grad()
    def readout_sample(self, name, factor, case):
        """Align a declared direct linear head with its actual prediction."""
        with self._lock:
            features, raw_output, prediction = self.projection_sample(name, factor, case)
            q, output = self.driver.latent_forge_readout_rows(
                self.model, name, features, raw_output, prediction)
            if output.shape != prediction.shape or not torch.equal(output, prediction):
                raise ValueError("projection output is not the actual prediction")
            if q.shape[:-1] != output.shape[:-1] or q.shape[-1] != factor.shape[1]:
                raise ValueError("direct readout feature layout mismatch")
            return q.reshape(-1, q.shape[-1]), prediction

    def predictor(self, name):
        """Bind a native factor to the generic solve_cycle predictor signature."""
        self._factor(name)
        return lambda factor, case: self.predict(case, target_name=name, candidate=factor)


    def prefix_predictor(self, name, *, max_cache_bytes=64*1024*1024, validation_source_major=True):
        """A one-case cache for one target, owned by a single correction cycle.

        No persistent cache across cycles. Unsupported families use ordinary
        native forwards. The caller must close the predictor after use.
        """
        from .prefix import PrefixPredictor
        return PrefixPredictor(self, (name,), max_cache_bytes=max_cache_bytes,
                               validation_source_major=validation_source_major)
