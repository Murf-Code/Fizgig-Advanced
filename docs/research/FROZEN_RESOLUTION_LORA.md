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


## Consolidated review addendum — 2026-12-09
Canonical roadmap: https://github.com/Murf-Code/Fizgig-Advanced/blob/4c923e52dd26855dd96491fb83ce44be0092e592/docs/memory-bank/MULTISTAGE_LORA_RESEARCH.md
Stage 1 candidate: Polaris-ME at 1 MP ~10 epochs, freeze original native precision, Muon-ME fresh residuals. Polaris is Fizgig PoLoRA, not unrelated omnimuon Polaris. Compare both optimizer orders, constant optimizers, same-optimizer reset, tuned LR, same total rank and active rank controls. Match single-adapter mixed/descending resolution exposure distribution before crediting staging. Compare no constraint, soft/data-adapted orthogonality and hard fixed factor; test actual predictions and effective update overlap; fixed-factor optimizers need qualification (Polaris coupled factors). Use periodic 1 MP rehearsal before complex teacher or SLICE. Cached teacher saves teacher forward, not student full-resolution backward. Keep exact conditioning/noise inputs, fresh holdout; sweep density. No quantized base absorption; test SLICE-inspired zero-output init and any PiSSA/LoftQ variants independently. Correct diffusion DyRA https://arxiv.org/abs/2610.28567 ; Orthogonal Adaptation https://arxiv.org/abs/2312.02432 ; spectrum-aware distillation https://arxiv.org/abs/2211.17106 ; Min-SNR must be flow-objective-specific. Export all stages with correct scaling; native checkpoints, bitwise freeze, resume, no dense EMA. No new GPU results.

## Gradient-free LoRA refinement — Fan et al. (2026), added 2026-12-09

Primary source: https://arxiv.org/html/2611.21885v3 (sections 2–3 and E.4–E.9). The reported edit weakens a direction estimated from successful vs unsuccessful hidden states in two output projections. Most attempted edits did not help; the second protocol uses reserved practice data and a separately held-out evaluation. LLM self-rewriting results do not establish diffusion efficacy or a universal scale threshold.

Prototype: src/fizgig/training/lora_edit.py and src/fizgig/krea2/lora_edit_probe.py. Krea 2 block hidden states are pooled over image tokens only; matched good/bad discovery pairs (same latent grid and actual sigma) estimate a contrast direction. For each selected block, trial edit B'=B-alpha*u*(u^T B) on the attn.wo and mlp.down LoRA output factors, not their dense base matrices. This retains factor rank, scale and native dtype. It is not the same as editing the full block mapping: residual gates and base contributions are unchanged. Search is external deterministic forward-only editing, not the DiT autonomously rewriting itself.

No second model, optimizer, backward pass or active frozen teacher required. Input cases use cached CPU latents, fixed exact noise/timestep and conditioning. Require disjoint source IDs for discovery, candidate selection and confirmation. Selection uses paired full-resolution proxy losses and per-source regression limit; confirm only the chosen candidate once. If confirmation fails, reject rather than reuse it to choose another candidate. All trial weights restored on success/failure; return accepted CPU factors, do not modify the original file. Proxy loss is not image quality; final fixed-seed render and independent subject/style/detail validation are mandatory before adopting edits. Add no-op and random direction controls, compare ordinary refinement at equal wall time, and predeclare edit count, strength grid, source splits and loss/visual margins. Starting strength .05 mirrors the paper; .10 is an exploratory arm; cap .25 for initial research. Discovery labels must be meaningful, matched for sigma/content/caption/grid, not assumed causal. Also test same-input reference vs degraded current LoRA activation contrast when a 1 MP reference exists.

Next steps: qualify actual CPU tests; wire cached dataset and automatic matched loss-based discovery (including per-image loss, independent prompt/seed sets), native standard LoRA export with source-checkpoint verification, measured peak VRAM and swap/quantization support, then real 1 MP Krea 2 A/B trials. Compare no-edit checkpoint, random direction, rank-one edit, additional Muon-ME training, descending one-adapter with periodic edits, frozen residual protection. Compare all preprocessing, forward trials and validation cost; no claims of speed or retention yet. Initial probe requires isolated eval model, no block swap or compiled blocks: cannot yet claim fit for full Krea 2 on 12 GB. Do not use live training optimizer state or overwrite source checkpoints. If edits are inserted into ongoing training, fresh or correctly reconciled optimizer/EMA state and deterministic resume need separate qualification. No GUI integration or production default changes.
