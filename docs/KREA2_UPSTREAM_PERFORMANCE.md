# Krea 2 upstream performance experiments

These are three independent, opt-in experiments in Fizgig Advanced. Upstream measurements establish what is worth testing, not expected results on another card. Do not add the upstream percentages together.

| Experiment | Where to select it | First benchmark |
| --- | --- | --- |
| Attention without padding | Krea 2 → Memory & Precision | Use the same Refined INT4 + Global Replay run at batch 1 with attention off/on, Compile Blocks Off. Try the same swap count first; repeat with Auto only if the manual comparison fits. |
| Compile Blocks with Faster block swap | Krea 2 → Memory & Precision → Compile Blocks On | Compare Off/On with Standard LoRA, Faster block swap enabled, and every block checkpointed. Start with Native INT8; do not compare a different swap layout. Auto and classic swap do not enable this path. |
| Compiled replay blocks | Compile Blocks On with Native INT8 / BF16 Krea 2 Global Replay | Check ordinary replay first, then Selective. Measure the forward and replay separately, and verify transfer waits, gradients, optimizer updates and a real saved-state continuation. |
| Partial Refined INT4 compile | Compile Blocks On with Refined INT4 | Only pure RMS normalization/modulation and residual tensor math are compiled. Packed projections, rotation and replay caches, and swap scheduling stay eager in both Standard and Global Replay. Compare Off/On separately from Native. |
| Background sent through the model | Krea 2 → Masked training → All / Half / Quarter | Use Standard LoRA, fixed batch 1, a dataset with genuine subject masks, and no Face Boost or Isolation. Compare All, Half and Quarter with attention/compilation off. Full validation and unmasked examples stay full. |

Record GPU/PyTorch/driver, precision, swap count, batch, rank, optimizer, resolution and the seed. Record startup and compile warm-up separately from the median seconds per update. Include peak dedicated, allocated and reserved VRAM; system RAM and Windows shared GPU memory; and any recompiles, extra swaps or out-of-memory failures. For clipping and overlays, keep fixed preview seeds, compare subject fidelity and edge blending, and check full-image validation. Resume an interrupted candidate from a real saved state and check the next update. For native GQA confirm the actual fused kernel in a CUDA trace; unsupported cases can use ordinary attention. Check for stale weights in backward recomputation when testing Compile Blocks + Faster swap on a real GPU.

Hard memory limits matter more than isolated step timing on a 12 GB RTX 4070 Ti: the provisional shared planner reserves 0.9 GiB for unpadded attention and 1 GiB for thinning. Neither is a measured Advanced peak or a claim about the user's card. Mask thinning changes visual context and therefore the training objective; it is not interchangeable with unpadded attention.

## Compatibility audit

A tiny two-block CPU AOTAutograd pilot matched eager Global Replay loss and gradients bit for bit. Trying to compile the packed projection and rotation cache as one full graph failed in TorchDynamo with an escaping intermediate tensor; this is why the Refined INT4 experiment compiles only the surrounding tensor math. The scoped CPU test uses an actual packed projection and exercises ordinary training and manual replay. A separate CPU Inductor fixture exposed a BF16 rounding difference with default fusion; the eager-precision-casts option eliminated it on that fixture and is required for these new compile modes. These tests do not establish CUDA Inductor parity, peak memory, or speedup. The shared planner labels the compile peak uncalibrated, rather than assuming a memory saving.

Remaining cross-feature work:

- Krea 2 background thinning currently accepts Standard batch 1. Global/Selective Replay can carry the same immutable token selection through forward and backward, but needs gradient and resume tests. Multi-image batches need a separate per-image mask and padding contract; SDXL's U-Net cannot reuse sparse image-token gathering.
- Unpadded attention and compile together can still produce different shapes for different caption lengths; measure recompiles and short-run wall time independently.
- CAME is selectable for adapters, not full fine-tuning. The latter needs a window-size/state budget and rotation, gradient-release and resume tests. Vimoo's Auto launch uses its own clip-aware planner, which does not include the shared adapter optimizer adjustment; fix that before relying on graph changes as evidence that large optimizer choices fit.
- Remaining compatibility tests for other ports: AVIF-only folder stats/bulk caption writes and ancillary format checks; a Vimoo preview whose tiled decode fits but whose GPU float output conversion does not; Qwen video captioning with unknown frame count; Studio nudging a saved value off the 0.05 grid.

## Credit

- Unpadded native GQA attention: [knoic, upstream Fizgig PR #427](https://github.com/shootthesound/Fizgig/pull/427), with Peter Neill’s upstream integration.
- Compile Blocks with Faster block swap: [knoic, upstream Fizgig PR #426](https://github.com/shootthesound/Fizgig/pull/426). Advanced keeps its eager residency checks and existing module identity around the compiled forward.
- Background thinning: [Peter Neill / shootthesound, Fizgig v9.9.3](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.3) and [Krea 2 port source](https://github.com/shootthesound/Fizgig/commit/768f9c55763c4abf4a7d0a0f57525b928fda463f). The original Apache-2.0 license and notice are retained.
