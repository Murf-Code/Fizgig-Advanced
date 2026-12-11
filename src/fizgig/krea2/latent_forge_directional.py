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


def write_sites(model):
    """Pre-residual-gate writes at every main block; no layer shortlist assumed."""
    return {f"blocks.{i}.{name}": module
            for i,block in enumerate(model.blocks)
            for name,module in (("attn.wo",block.attn.wo),("mlp.down",block.mlp.down))}


def write_masks(image_tokens, text_mask, *, subject=None):
    """Image-first joint sequence, gathered valid text, optional aligned subject mask.

    The caller supplies the actual gathered text mask, not raw tokenizer mask.
    Trailing main-stack padding is handled by capture_writes (up to 255 rows).
    """
    if not isinstance(image_tokens,int) or image_tokens<=0:
        raise ValueError("positive image token count required")
    if text_mask.dtype!=torch.bool or text_mask.ndim!=2 or text_mask.shape[0]!=1 or not text_mask.any():
        raise ValueError("expected gathered batch-one text mask")
    text_mask=text_mask.cpu()
    prefix=torch.arange(text_mask.shape[1])[None,:]<int(text_mask.sum())
    if not torch.equal(prefix,text_mask):
        raise ValueError("text mask is not gathered contiguous prefix")
    img=torch.ones(1,image_tokens,dtype=torch.bool)
    regions={"image":torch.cat((img,torch.zeros_like(text_mask)),1),
             "text":torch.cat((torch.zeros_like(img),text_mask),1)}
    if subject is not None:
        if subject.dtype!=torch.bool or subject.shape!=img.shape or not subject.any() or subject.all():
            raise ValueError("subject and background must both be nonempty and aligned")
        subject=subject.cpu()
        regions["subject"]=torch.cat((subject,torch.zeros_like(text_mask)),1)
        regions["background"]=torch.cat((~subject,torch.zeros_like(text_mask)),1)
    return regions


@torch.no_grad()
def profile_case(backend, case, *, subject=None, max_summary_bytes=32*1024*1024):
    """Capture all main writes during ONE ordinary native research forward.

    The family backend enforces isolated eval and exact stream protocol.
    No permanent hooks, no factor changes. Subject mask must already align
    with image patches; no inferred semantic mask or tokenizer alignment.
    """
    from fizgig.training.latent_forge.representation import capture_writes
    sites=write_sites(backend.model)
    _,mask=backend.driver._text(case.conditioning,torch.device("cpu"))
    regions=write_masks(case.target.shape[1],mask,subject=subject)
    with capture_writes(sites,{name:regions for name in sites},
                        max_summary_bytes=max_summary_bytes,max_trailing_padding=255) as summaries:
        prediction=backend.predict(case)
    return prediction,summaries
