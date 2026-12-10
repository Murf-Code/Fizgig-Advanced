# Research: frozen LoRA stages across resolution changes

Status: planning only; no trainer behavior changed.
Base: fizgig-wip at bbc6c66b7bb2def12a2769a88f0459a1892fe993.

## Objective
Investigate whether progressively cheaper training as LR declines can retain high-resolution learning. Freeze completed adapter stages and train additive residual adapters at subsequent resolutions. Frozen weights do not guarantee functional retention: later residuals can cancel earlier outputs. Establish retention with fixed full-resolution tests, not parameter immutability alone.

## Research leads
- Continual Diffusion: Continual Customization with C-LoRA — https://arxiv.org/abs/2304.06027
- O-LoRA — https://arxiv.org/abs/2310.14152
- When Does Training on Downscaled Images Yield the Same Gradients? — https://arxiv.org/abs/2608.04448
These are related methods, not evidence for the proposed descending-resolution schedule itself. Verify exact methods before borrowing constraints.

## Phase 1: Existing code audit
Locate existing progressive-resolution schedule, adaptive LR and cosine scheduler, LoRA module creation, optimizer groups, EMA, sampling, Global Replay, Selective, block residency, export and resume. Establish how multiple active/frozen adapters can be applied without changing base quantization or silently merging into INT4/INT8 weights.

## Phase 2: Baselines
Run constant 1 MP, ascending resolution, descending resolution with one continuously trainable LoRA, and descending with periodic full-resolution reinforcement. Match dataset, seed, examples and optimizer update budget; separately compare equal wall time. Use an illustrative 1 → 0.75 → 0.5 → 0.25 MP schedule; actual transition points and ranks are experimental, not defaults. Preserve global LR trajectory; distinguish LR-triggered transitions from epoch-triggered transitions and avoid oscillation under adaptive LR.

## Phase 3: Frozen residual stages
At each resolution boundary, freeze all completed stage factors and their optimizer/EMA state as appropriate, then add a zero-output residual adapter with fresh optimizer state. Preserve previous adapters in forward and gradient-to-input paths; do not detach their input. Verify bitwise frozen parameters and stable stage-boundary outputs. Compare equal total rank (e.g. 16+8+4+4 vs rank 32) as well as expanded total rank (32+8+4+4 vs rank 48 and rank 32). Separate capacity gains from freezing gains. Test strength scaling and removal of the latest stage. Export additive linear LoRA updates by correctly scaled factor concatenation for matching modules; verify numerical parity against stacked adapters. SVD compression is optional and lossy, requiring separate quality tests. Preserve alpha, target keys and format compatibility.

## Phase 4: Protect functional retention
Use fixed 1 MP held-out denoising probes and fixed-seed full-resolution previews before/after each stage. Measure high-resolution loss and frequency-sensitive detail retention, subject identity, style, and global composition; compare to the frozen prior stage and constant-resolution baseline. Investigate high-resolution replay, teacher-output anchoring, and update-direction conflict constraints separately. For conflict projection evaluate actual proposed optimizer updates in the same active coordinates; a raw gradient is not the Muon/Vesper/PureSOAP update. A projection is local and first-order, not a guarantee of no forgetting. Measure extra compute and optimizer-state implications.

## Acceptance gates
- Completed factors immutable; zero-output stage initialization; exact stacked/exported forward parity within dtype tolerance.
- Stage metadata and active optimizer/EMA state resume deterministically, including queue/pause/resume.
- No hidden rank/capacity confound, silent reset of global LR or unexpected precision changes.
- Retention demonstrated on fixed 1 MP validation and blinded detail/identity previews, with predeclared tolerances and multiple seeds.
- Report end-to-end speed, frozen-stage overhead, peak VRAM, host RAM, cache and export sizes.
- Initially qualify Krea 2 at batch 1 on 12 GiB VRAM; then Anima and other families, ME optimizers, Selective and Global Replay. No default integration without evidence.
- Keep this branch independent from FaPS/dynamic patch sampling and the VRAM calibration branch.
