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

## First Workbench UI (research branch only)

User approved a simplified right-side popup overlapping the unchanged Workbench, including the existing tag panel. Use a scale icon for Dataset Balance. Image Tags and All Tags context menus have Boost Tag, Suppress Tag and Reset Balance (not Clear Balance); reset only removes a balancing assignment, never a tag or caption. Markers are separate from existing tag frequency/loss colors. Assignments are dataset-scoped and session-local; original source data stays unchanged. The native dialog is attached to document.body and shown in the top layer, with no Workbench grid insertion. Configure/Preview/Review views use the actual planner in a worker. Explicit targetTags restrict candidate targets; empty list means no targeted repetitions in this UI (legacy callers with no targetTags retain automatic targets). Reviewed manifest import is required before calculation; blank review template never grants eligibility. Export recipe invokes the existing research preparation CLI:
```powershell
node scripts/research/tcr/prepare_cli.mjs prepare-recipe "C:\Downloads\tcr-preparation-recipe.json" "C:\prepared-balanced"
```
This first UI does not materialize datasets directly or auto-launch training. Only control and approved photometric modes are exposed; geometry/flip remain separate research commands with review. Cache slot and epoch controls in Advanced Options are planning values and must match the existing native training cache settings. Browser and Windows desktop visual qualification pending. No changes to fizgig-wip.
