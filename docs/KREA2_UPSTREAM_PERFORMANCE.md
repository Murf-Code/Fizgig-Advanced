# Krea 2 upstream performance experiments

These are three independent, opt-in experiments in Fizgig Advanced. Upstream measurements establish what is worth testing, not expected results on another card. Do not add the upstream percentages together.

| Experiment | Where to select it | First benchmark |
| --- | --- | --- |
| Attention without padding | Krea 2 → Memory & Precision | Use the same Refined INT4 + Global Replay run at batch 1 with attention off/on, Compile Blocks Off. Try the same swap count first; repeat with Auto only if the manual comparison fits. |
| Compile Blocks with Faster block swap | Krea 2 → Memory & Precision → Compile Blocks On | Compare Off/On with Standard LoRA, Faster block swap enabled, and every block checkpointed. Start with Native INT8; do not compare a different swap layout. Auto and classic swap do not enable this path. Global Replay and Refined INT4 stay eager. |
| Background sent through the model | Krea 2 → Masked training → All / Half / Quarter | Use Standard LoRA, fixed batch 1, a dataset with genuine subject masks, and no Face Boost or Isolation. Compare All, Half and Quarter with attention/compilation off. Full validation and unmasked examples stay full. |

Record GPU/PyTorch/driver, precision, swap count, batch, rank, optimizer, resolution and the seed. Record startup and compile warm-up separately from the median seconds per update. Include peak dedicated, allocated and reserved VRAM; system RAM and Windows shared GPU memory; and any recompiles, extra swaps or out-of-memory failures. For clipping and overlays, keep fixed preview seeds, compare subject fidelity and edge blending, and check full-image validation. Resume an interrupted candidate from a real saved state and check the next update. For native GQA confirm the actual fused kernel in a CUDA trace; unsupported cases can use ordinary attention. Check for stale weights in backward recomputation when testing Compile Blocks + Faster swap on a real GPU.

Hard memory limits matter more than isolated step timing on a 12 GB RTX 4070 Ti: the provisional shared planner reserves 0.9 GiB for unpadded attention and 1 GiB for thinning. Neither is a measured Advanced peak or a claim about the user's card. Mask thinning changes visual context and therefore the training objective; it is not interchangeable with unpadded attention.

## Credit

- Unpadded native GQA attention: [knoic, upstream Fizgig PR #427](https://github.com/shootthesound/Fizgig/pull/427), with Peter Neill’s upstream integration.
- Compile Blocks with Faster block swap: [knoic, upstream Fizgig PR #426](https://github.com/shootthesound/Fizgig/pull/426). Advanced keeps its eager residency checks and existing module identity around the compiled forward.
- Background thinning: [Peter Neill / shootthesound, Fizgig v9.9.3](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.3) and [Krea 2 port source](https://github.com/shootthesound/Fizgig/commit/768f9c55763c4abf4a7d0a0f57525b928fda463f). The original Apache-2.0 license and notice are retained.
