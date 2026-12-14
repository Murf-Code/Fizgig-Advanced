# Staged Krea 2 LoRA — qualification and scope

The normal Setup form captures MP, epochs, optimizer, LR, optimizer arguments, rank, alpha, EMA/storage and fixed batch in each locked stage. Shared settings (model, precision, seed, accumulation, data and other options) remain run-wide. Stage 1 owns the initial settings.

- The Run summary edits only upcoming stages, at an epoch boundary, with constant LR and Adaptive LR off. The total epoch count is fixed during live editing. The child acknowledges the edit before the web runner changes its stored recipe.
- Web runs prepare only the next required resolution view. At a boundary requiring a different cache, EMA, rank or batch, a complete native checkpoint is written, the training subprocess releases its GPU, and the same run launches the next cache/training subprocesses. A failed handoff must retain the checkpoint.
- A change of rank or alpha freezes the previous **raw** LoRA contribution and initializes a new zero-output residual. The export concatenates factors with scales folded into B; its rank is cumulative. The prior prefix is resident as a frozen BF16 runtime adapter with an FP32 CPU master in the sealed checkpoint. This preserves the real-arithmetic delta, not bitwise BF16 output equivalence. Optimizer state starts fresh for the new residual. The EMA is reset when the rank or decay changes; storage-only changes retain its shadow.
- Rank transitions currently require Standard LoRA, fixed constant LR, Adaptive LR off, non-Vesper. Global Replay/Selective replay are not rank-transition-qualified.
- Batch above one uses the native same-size bucket sampler for the active whole-image cache. Supported initial scope: Standard explicit BF16 or INT8, no warmup, adaptive LR, validation/holdout, mixed-resolution crops/reinforcement or single-image-only features. Refined INT4/Global Replay batch transitions remain unqualified; existing trainer guards are retained. The step counter is cumulative; the remaining step total is provisional until the next stage's buckets are known.
- Time estimates are **training-only** median seconds per complete epoch from matching observations in the current run (MP, optimizer/LR/args, EMA, rank, frozen rank, batch, swap and reinforcement). No invented estimate for an unseen recipe. Pixel workload reduction is not wall-clock savings. Cache, previews, save and other inter-epoch time are excluded; no pre-run historical calibration claim.

## CPU

The branch workflow `.github/workflows/faps-staged-training-cpu.yml` runs stage planning, request/timing contracts, miniature CPU training/checkpoint/continuation tests, cache handling and the UI lifecycle. Inspect the run for the exact commit being tested. A pass at an older revision does not qualify later changes.

## GPU acceptance checklist (not yet executed)

Use a disposable small captioned dataset with multiple same-sized images and the normal Training Setup, not a special test button. Select Standard, native INT8 or BF16, constant LR, no warmup, Adaptive LR off, validation/holdout off, and no detail cropping/reinforcement for the batch trial. Use conservative rank and resolution settings suitable for the available card.

1. Lock stages of 2 epochs each: 1 MP, rank 8/alpha 8, batch 1, EMA off; 0.5 MP, rank 4/alpha 4, batch 2, EMA .98; 0.25 MP, rank 4/alpha 4, batch 1, EMA off. Use a supported optimizer, or exercise Polaris-ME to Muon-ME at the first boundary.
2. Before Stage 2 starts, edit Stage 3 to an uncached lower resolution within the allowed range. Confirm acknowledgement, locked active stages, and the same total epoch count and history identity.
3. Confirm that subsequent grids are prepared only as needed, training exits before GPU cache processes start, and every handoff publishes a complete state. Verify no competing trainer/cache process, no missing latent/text cache, and no silent precision/optimizer fallback.
4. Check cumulative loss steps/epoch labels and per-stage batch, rank, EMA, LR, swap and timing in logs. Check that unseen timing recipes are unknown, and that estimates update from measured epochs.
5. Inspect the checkpoint after the first rank change: frozen factors are sealed and current residual factors have rank 4. Export rank is 12 (8+4). Check all tensors finite, and reload the exported adapter with the normal Krea 2 sampler. Compare a fixed-seed sample before/after the transition and account for BF16 rounding.
6. Pause/save and resume inside a stage, then at a transition. Verify exact matching recipe and continuation, no duplicated/missing batches, no loss-history truncation. Also test cancellation or deliberate cache failure at a handoff and recovery from the retained native state.
7. Separately test batch-1 crop/reinforcement staging and ordinary no-staging LoRA as regression controls. Record GPU/model/driver/PyTorch version, precision, resolution, per-stage iteration rate, VRAM peak, cache time, output checkpoints and logs. Compare time estimates against observed training time; do not claim matched-quality speedup from pixel count alone.

Full real-model GPU qualification requires CUDA hardware and the model/data files. Neither a CPU toy model nor a workflow queued on GitHub is evidence of GPU success.
