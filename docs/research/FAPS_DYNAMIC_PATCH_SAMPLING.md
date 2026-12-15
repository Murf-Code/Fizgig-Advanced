# Research: FaPS + dynamic patch sampling

Status: isolated gradient tools and [independent review](FAPS_INDEPENDENT_REVIEW.md) available. [Opt-in five-arm pilot](FAPS_PILOT.md) implemented. GPU qualification pending. Trainer defaults unchanged.
Base: fizgig-wip at bbc6c66b7bb2def12a2769a88f0459a1892fe993.

## Objective
Reduce diffusion-transformer training compute and VRAM while retaining global composition and native-resolution details. Investigate timestep-conditioned spatial coverage and frequency-aware patch selection as independent interventions before combining them. Do not assume their speedups multiply.

## Research leads
- FaPS: A General and Fast Training Method for Diffusion Models — https://proceedings.mlr.press/v306/wang26bq.html
- Memory-Efficient Fine-Tuning Diffusion Transformers via Dynamic Patch Sampling and Block Skipping — https://arxiv.org/abs/2603.20755
- When Does Training on Downscaled Images Yield the Same Gradients? — https://arxiv.org/abs/2608.04448
- MOSS-Image technical report (timestep distribution lead; exact schedule requires verification) — https://arxiv.org/abs/2610.23374

Verify paper algorithms, assumptions, reported baselines and code availability before reproducing. FaPS spatial patch selection is distinct from changing timestep sampling; do not conflate them.

## Phase 1: Existing code audit
Locate Image Prep target-MP crop geometry, subject-aware crop selection if present, image/mask transforms, caption handling, bucket alignment, latent caching and per-image timestep sampling. Reuse tested pure crop primitives where appropriate rather than coupling training to the UI. Examine Krea 2 and Anima first; document other families separately. Identify positional encoding, latent boundaries, VAE receptive field, and attention masking requirements.

## Phase 2: Controlled baseline
Compare constant 1 MP full images, constant 0.25/0.5 MP full-image downsizing, and fixed-size native-detail crops. Use matched examples, captions, noise/timestep bins, seeds, optimizer updates, and actual bucket dimensions. Crop original pixels before VAE encoding; do not assume cropping cached full-image latents is equivalent. Measure gradient/update alignment in matched adapter coordinates, per-timestep loss, wall time, cache costs, reserved and whole-device memory. Retain fixed 1 MP validation and fixed-seed previews. Measure local texture and global composition separately.

## Phase 3: Dynamic crop policy
Select spatial coverage by actual noise/SNR, not a presumed timestep orientation. High noise: larger coverage; low noise: investigate native-detail crops. Test intermediate coverage. Choose a small deterministic set of cached views per image first; benchmark cache growth and recache latency. Track source image identity, coordinates, masks, crop geometry, VAE version and seed in cache/checkpoint keys. Maintain caption validity; reject or correct crops that omit important tagged features. Avoid changing exposure counts or validation membership silently. Keep full-image reinforcement as a separate ablation.

## Phase 4: FaPS
Reproduce frequency-aware patch selection alone against an equal-token random-selection control. Verify whether the particular architecture requires token gathering, positional indices, masks, reconstruction or additional policy training. Measure real speed after selection overhead. Investigate timestep distribution separately; compare against uniform/current schedule and matched noise histograms. Only combine interventions after their independent effects are measured. Block skipping is a separate approximation, not assumed equivalent to exact Global Replay.

## Acceptance gates
- Deterministic view selection and checkpoint continuation; no silent loss of masks, tags, or source-image exposure accounting.
- No NaNs, unintended optimizer substitutions or silent changes to normal training.
- Matched full-resolution validation and blinded preview quality checks, including detail retention and composition.
- Report equal-update and equal-wall-time comparisons, actual speed, VRAM, cache storage and preprocessing overhead.
- Start with batch 1; qualify batch >1, Global Replay, Selective, ME optimizers, Refined INT4 and other families independently.
- No default/UI integration until results justify it. Keep research isolated from the frozen-resolution LoRA branch and ongoing VRAM calibration.


## Consolidated review addendum — 2026-12-09
Canonical roadmap: https://github.com/Murf-Code/Fizgig-Advanced/blob/4c923e52dd26855dd96491fb83ce44be0092e592/docs/memory-bank/MULTISTAGE_LORA_RESEARCH.md
Use shared paired gradient profiler before selecting safe resolution/noise routes. Record actual token grid, raw/shifted sigma and noise mapping; isolate resolution shift from resolution itself. Compare constant full resolution, mixed resolution with matched distribution, descending and ascending+polish on one adapter; freeze-stage comparisons belong to the separate branch. Do not assume published Anima windows transfer to Krea 2. Reuse detail-crop geometry/caption/mask code with deterministic cache keys and original-pixel VAE encoding. FaPS, timestep weighting, and approximate residual block skipping remain separate experiments. No additional claims of validated performance.
