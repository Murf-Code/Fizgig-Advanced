"""Conservative H2D-only frozen Linear streaming for heterogeneous block graphs.

Unlike an exchange/ring, each execution has its own temporary device tensors.
Non-reentrant checkpointing re-materializes those tensors for backward, so
multiple forward graphs, repeated calls and different shapes do not alias
a subsequently reused GPU slot. CPU masters remain registered under the
original names; biases, scales, norms and LoRA/LoKr parameters stay resident.
This is a synchronous baseline, not the asynchronous Krea 2 ring.
"""
import logging
import torch
from torch import nn
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint

logger = logging.getLogger(__name__)


def frozen_linears(block):
    return [m for m in block.modules()
            if isinstance(m, nn.Linear) and m.weight is not None
            and not m.weight.requires_grad and type(m.weight.data) is torch.Tensor
            and m.weight.numel() > 0 and not m.weight.is_meta
            and not getattr(m, "_is_nf4", False)]


class _Call(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block
        self.original = block.forward

    def forward(self, *args, **kwargs):
        # Anima normally checkpoints inside its block. The streamed block
        # checkpoints outside materialization instead: inner recompute must
        # never bypass the CPU->device load.
        gc = getattr(self.block, "gradient_checkpointing", None)
        if gc is not None:
            self.block.gradient_checkpointing = False
        try:
            return self.original(*args, **kwargs)
        finally:
            if gc is not None:
                self.block.gradient_checkpointing = gc


class FrozenBlockStream:
    def __init__(self, model, blocks, count, device, *, supports_backward=True):
        self.model = model
        self.device = torch.device(device)
        self.supports_backward = supports_backward
        self.forward_only = not supports_backward
        # Forward-only diagnostic counters: logical base-weight materializations.
        # CPU tests exercise the same copies but do not measure PCIe traffic.
        self.forward_transfers = {"blocks": 0, "copies": 0, "bytes": 0}
        blocks = list(blocks)
        if not 0 < int(count) <= len(blocks) - 2:
            raise ValueError(f"Blocks Swap must be 1..{len(blocks)-2}")
        self.count = int(count)
        # A count is the net blocks' worth of released storage: one extra
        # CPU-master block accounts for the transient device materialization.
        selected = blocks[-(self.count + 1):]
        inventories = [(b, frozen_linears(b)) for b in selected]
        if any(not ms for _, ms in inventories):
            raise ValueError("Frozen block streaming requires nonempty frozen Linear weights")
        self.modules = [m for _, ms in inventories for m in ms]
        if len({id(m) for m in self.modules}) != len(self.modules):
            raise ValueError("Frozen block streaming cannot own shared Linear modules")
        for m in self.modules:
            m.weight.data = m.weight.detach().to("cpu")
        self.place(self.device)
        for block, ms in inventories:
            self._install(block, ms)
        from fizgig.families.swap_memory import tensor_storage_bytes
        self.host_bytes = tensor_storage_bytes(m.weight for m in self.modules)["cpu_bytes"]
        self.transfer_bytes = max(tensor_storage_bytes(m.weight for m in ms)["cpu_bytes"] for _, ms in inventories)
        logger.info("[block swap] H2D-only synchronous: %d CPU-master blocks, %d net swapped, %.2f GB host weights",
                    len(selected), self.count, self.host_bytes / 1e9)

    def place(self, device):
        """Move resident tensors without ever allocating the CPU masters on GPU."""
        saved = [(m, m.weight) for m in self.modules]
        try:
            for m, _ in saved:
                m.weight = None
            self.model.to(device)
        finally:
            for m, w in saved:
                m.weight = w

    def _install(self, block, modules):
        proxy = _Call(block)
        wanted = {id(m) for m in modules}

        def materialized(*args, **kwargs):
            # Resolve the paths after LoRA attachment: a Linear may now
            # be under wrapper.base. Keep the original Parameter identity.
            weights = {}
            for name, module in block.named_modules():
                if id(module) not in wanted:
                    continue
                w = module.weight
                if w is None or w.requires_grad or w.device.type != "cpu":
                    raise RuntimeError("Frozen stream master changed; restart with an unstreamed trainable base")
                weights["block." + (name + "." if name else "") + "weight"] = w.detach().to(self.device, copy=True)
            if len(weights) != len(wanted):
                raise RuntimeError("Frozen stream block layout changed")
            if self.forward_only and not torch.is_grad_enabled():
                self.forward_transfers["blocks"] += 1
                self.forward_transfers["copies"] += len(weights)
                self.forward_transfers["bytes"] += sum(w.numel() * w.element_size() for w in weights.values())
            return functional_call(proxy, weights, args, kwargs, tie_weights=False, strict=False)

        def forward(*args, **kwargs):
            if torch.is_grad_enabled() and not self.forward_only:
                return checkpoint(materialized, *args, use_reentrant=False, **kwargs)
            if torch.is_grad_enabled():
                raise RuntimeError("Frozen stream inference mode cannot run a gradient-enabled forward")
            return materialized(*args, **kwargs)

        # No wrapper module is registered on the model, preserving the
        # checkpoint names and the family's block/LoRA mappings.
        block.forward = forward


class FrozenBlockStreamDriver:
    """Mixin for the two drivers using the synchronous frozen-base path."""
    synchronous_frozen_swap = True

    def enable_block_swap(self, dit, num_blocks, device, supports_backward=True):
        if getattr(dit, "_frozen_block_stream", None) is not None:
            raise RuntimeError("Cannot replace a live frozen block stream")
        dit._frozen_block_stream = FrozenBlockStream(
            dit, self.stream_blocks(dit), num_blocks, device, supports_backward=supports_backward)
        dit.blocks_to_swap = int(num_blocks)

    def block_swap_mode(self, dit, inference):
        stream = getattr(dit, "_frozen_block_stream", None)
        if stream is not None:
            stream.forward_only = bool(inference) or not stream.supports_backward

    def park_for(self, dit, device, need_gb, purpose):
        stream = getattr(dit, "_frozen_block_stream", None)
        if stream is None:
            return super().park_for(dit, device, need_gb, purpose)
        stream.place("cpu")
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
        return stream

    def unpark(self, dit, device, token):
        if isinstance(token, FrozenBlockStream):
            token.place(device)
        else:
            super().unpark(dit, device, token)
