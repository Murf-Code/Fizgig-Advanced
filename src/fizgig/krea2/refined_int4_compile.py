"""Opt-in compiled tensor math around, never inside, Refined INT4's packed operators.

Keeping the packed projections eager preserves the replay budget, rotation cache,
and offloader's ownership of weights and streams. No CUDA-graph capture.
"""

import logging

import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)


def _modulate(x, norm_scale, eps, scale, shift):
    norm = F.rms_norm(x.float(), (x.shape[-1],), eps=eps, weight=norm_scale.float() + 1.0).to(x.dtype)
    return (1 + scale) * norm + shift


def _residual(x, gate, out):
    return x + gate * out


def _compile_math(fn, state=None):
    from fizgig.families.compile import EXACT_POINTWISE_COMPILE_OPTIONS, compiler_graph_errors, is_compiler_oom
    graph_errors = compiler_graph_errors()
    state = {"active": True, "ran": False} if state is None else state
    compiled = torch.compile(fn, fullgraph=True, options=EXACT_POINTWISE_COMPILE_OPTIONS)

    def run(*args):
        if state["active"] and torch.is_grad_enabled():
            try:
                result = compiled(*args)
            except graph_errors as exc:
                # Only the first miss may fall back. After compiled math ran,
                # a replay recompute must not mix compiler and eager rounding.
                if is_compiler_oom(exc):
                    raise
                if state["ran"]:
                    raise RuntimeError("[compile] Refined INT4 tensor compilation failed. Restart with "
                                       "Compile Blocks Off or Auto.") from exc
                log.warning("[compile] Refined INT4 %s fell back to eager (%s).", fn.__name__, type(exc).__name__)
                state["active"] = False
            else:
                state["ran"] = True
                return result
        return fn(*args)
    run.compile_state = state
    return run


def active(dit):
    blocks = getattr(dit, "blocks", ())
    helpers = getattr(blocks[0], "_refined_compiled_math", ()) if len(blocks) else ()
    return any(fn.compile_state["active"] for fn in helpers)


def enable(dit):
    """Compile pure modulation and residual functions shared by the main blocks."""
    if not getattr(dit, "_refined_int4", False):
        return False
    from fizgig.families.compile import ready_to_compile, supports_replay_precision_casts
    from fizgig.krea2.model import SingleStreamBlock
    blocks = tuple(dit.blocks)
    if not blocks or not all(isinstance(block, SingleStreamBlock) for block in blocks):
        return False
    if not supports_replay_precision_casts() or not ready_to_compile():
        return False
    state = {"active": True, "ran": False}
    helpers = (_compile_math(_modulate, state), _compile_math(_residual, state))
    for block in blocks:
        block._refined_compiled_math = helpers
    log.info("[compile] Refined INT4: compiling modulation and residual math only; "
             "packed projections, caches and block swapping stay eager.")
    return True
