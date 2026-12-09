# Caption Workbench — dataset balancing design proposal (not implemented)

The user explicitly wants UI planning only until placement is agreed. Inspected existing
Caption Workbench markup in src/fizgig/web/static/index.html (captionInitialState, captionsGrid,
captionImageWorkspace, captionLossReviewContext, Dataset options) and existing tag/selection/viz
modules. Do not change existing UI, Constellation, Waterfall, card/table views, per-image loss
review, autosave, or current tag edit/delete semantics.

Recommended first candidate: a single **Dataset balance…** action near All Tags / dataset-level
tag statistics, opening a dedicated preview workspace or drawer. Do not place sliders on every
image or inside the Constellation graph. Alternative: a separate Dataset preparation subview
reachable from the Workbench. User to choose after seeing mockups. Both use existing theme
tokens, preserve selection/scroll state, and remain out of training-loss review until qualified.

Draft flow:
1. Analyze current dataset index, read-only. Tag counts, distinct source groups, conditional
   concurrence, eligible candidates, missing captions and exclusions. Never infer optional
   tag permissions from mere rarity. Use existing selection for target/suppression tags
   only via explicit Add to targets / Suppress actions; no changed DEL or double-click behavior.
2. Preview: Repetition strength 0–100%, Suppression strength 0–100%, selected suppress tags,
   existing Variants per caption and Max caption variants per picture (reuse, not new cache
   knobs). Show before/after explicit and visual-proxy distributions separately, projected
   additions, skipped candidates, shortfalls, protected tags and disk/encoding estimates.
   Preview uses deterministic recipe seed and planned epochs; no file writes.
3. Review: original and proposed caption/image variants, per-tag reasoning, augmentation
   approval, detected text polygons, automatically proposed target/subject regions, source
   and duplicate groups. Negative OCR never equals guaranteed text-free. Review geometry
   and mirror-safety explicitly. Full-frame fallback/no transform for unresolved regions.
4. Export new separate prepared folder; summary of originals, variants, holdouts, READY hash,
   and immutable contract. Select prepared dataset explicitly at Start; never silently
   overwrite source captions or alter original training settings. Exact live pilot is headless
   only and Anima-only until qualified; UI should report unsupported exact modes instead of
   silently changing settings. No controls added to Start tab yet.

Performance: reuse existing FolderIndex/worker snapshots, incremental tag counts and cached
image hashes, off-thread planning, cancellation/single-flight scans, lazy preview thumbnails,
virtualized rows at 15k images, stale plan invalidation on caption/image edits. No synchronous
full model scans during interactive filtering. Use text and shape, not color alone; existing
theme and focus/keyboard semantics. All new UI requires user placement approval.
