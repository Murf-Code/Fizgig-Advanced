"""Krea 2 Refined INT4 transpose action for directional editing research.

Caller supplies the immutable CPU packed payload, not a live GPU ring slot.
Decode BF16 rows in bounded chunks, contract in FP64, then undo H64 rotation
in original input coordinates. This is the real-arithmetic effective matrix,
not a claim of bitwise equality to the native BF16 forward.
"""
import torch
from . import refined_int4_runtime as runtime


@torch.no_grad()
def effective_transpose_action(payload, spec, directions, *, chunk_rows=64):
    if payload.device.type != "cpu":
        raise ValueError("use authoritative CPU packed payload, never a GPU ring slot")
    runtime.parts(payload, spec)
    m, n = spec["shape"]
    if not isinstance(chunk_rows, int) or chunk_rows < 1:
        raise ValueError("invalid row chunk size")
    u = directions.detach().to(device="cpu", dtype=torch.float64)
    if u.ndim != 2 or u.shape[0] != m or not u.shape[1] or not torch.isfinite(u).all():
        raise ValueError("invalid output direction matrix")
    result = torch.zeros(u.shape[1], n, dtype=torch.float64)
    for i in range(0, m, chunk_rows):
        j = min(i+chunk_rows, m)
        decoded = runtime.decode(payload, spec, i, j).double()
        result.addmm_(u[i:j].T, decoded)
    # Runtime computes linear(x H, W_rot); W_eff = W_rot H^T.
    h = runtime.matrices(torch.device("cpu"))[0].double()
    return (result.reshape(-1,64) @ h.T).reshape(result.shape).contiguous()
