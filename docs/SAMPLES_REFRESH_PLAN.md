# Samples refresh / comparison gallery

Status: planned (2026-12-03); plan preserved in the development history on 2026-12-05, now canonical `fizgig-wip`. The documentation-only `test/sample-refresh` branch was retired after preservation; no feature code was merged. User requested a separate sample refresh/update branch inspired by the LittleBit comparison HTML. Create a fresh feature branch when implementation is authorized. Do not divert the current compression release into this feature.

## Intended workflow
- Preserve existing Fizgig native family preview generation, sampling defaults, Turbo handling, low-memory safeguards and queue ownership; avoid a separate sampler.
- In Samples, select training/holdout reference images and their captions directly from the dataset gallery; optionally add custom prompts. Label the reference role accurately; never silently alter the training split.
- Display a comparison gallery organized by prompt and seed, with the original reference (when available), optional no-trained-adapter baseline, and selected epoch checkpoints or saved LoRAs in adjacent columns. Show full prompt, epoch/checkpoint, seed, resolution, steps, CFG, sampler/scheduler, LoRA strength and base/preview recipe. Click to enlarge; make comparison usable at narrow widths.
- Refresh all or selected samples from existing saved checkpoints without retraining or overwriting earlier samples. Keep fixed seed/prompt/settings across comparisons unless user deliberately changes them. Allow choosing a new seed separately.
- Support live epoch previews and after-training review; use the native queue for GPU jobs, progress, cancellation and safe restart. Reuse prompt encodings when compatible, retain per-image provenance, and report incomplete cells rather than silently substituting results.
- Offer optional base-only and guided RAW comparison where supported; use normal family-specific preview recipe by default. Turbo is not the trained adapter and must be labeled separately.
- Export a self-contained comparison folder/HTML (relative image paths) and optional ZIP, without private source paths in exported metadata by default. No manual JSON download/copy for ordinary UI use.
- Generalize beyond Krea 2 through family interfaces, while validating Krea 2 first. Keep current simple sample workflow available; do not require a large comparison panel for normal training.

## Reference implementation
LittleBit branch at 153d0432b81e046c2ca024a3c2cd3e34973db691:
- scripts/research/krea2_littlebit/fizgig_quality_visual.py (native renderer and fixed comparison recipe)
- scripts/research/krea2_littlebit/final_quality_visual.py (comparison HTML)
- scripts/research/krea2_littlebit/caption_panel.py (reference/caption selection)
Phase16 completed 56 native previews on common BF16 RAW, with Turbo strength .7, Euler/simple mu1.15, 10 steps, CFG1, 768 square, two seeds. The gallery pairs reference and four variants. Reuse the concepts, not the compression-only hard-coded manifests, experiment paths, or optimizer guards.

## Acceptance
CPU coverage for gallery grouping, recipe and checkpoint provenance, escaping/path safety, refresh deduplication, preserving previous samples, cancellation and legacy compatibility. A small GPU smoke test must verify native sampling and low-memory behavior. Review UI design with user before implementation. No feature code yet; no training defaults modified.
