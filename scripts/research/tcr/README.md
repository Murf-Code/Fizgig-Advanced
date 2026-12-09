# TCR standalone dataset-preparation prototype

**Scope: offline pre-training dataset preparation only.** No changes to Fizgig's training loop, optimizer, sampling, loss, text caching, or runtime settings. This first CPU milestone produces a JSON review plan, not a prepared dataset. Actual image generation, mask handling, export and review UI are future steps.

Run with Node.js:
```powershell
node scripts/research/tcr/test.mjs
node scripts/research/tcr/cli.mjs reviewed-input.json new-plan.json 30
```
Output must not exist. Input is a reviewed manifest, not raw sidecar text:
```json
{"images":[{"id":"image1.png","tags":["trigger","wolf","feral","forest"],"optionalTags":["wolf","forest"],"eligible":true,"group":"image1"}],"conjunctions":[["wolf","feral"]]}
```
Supply all training sources, mark holdouts with split=holdout and excluded images with split=excluded. IDs must be unique. Use a common group for known duplicates; no duplicate detector is built in. Tags must already be reviewed as atomic tags, not natural-language captions. All tags are required by default; optionalTags are explicit, reviewed omission permissions. The first tag is always retained. eligible must be true for any added exposure. The manifest must not authorize omission of required identity, descriptive or artifact tags. No text detection is implemented; all flip/augmentation plans are disabled. Input never changes. This fixture alone has insufficient support to allocate repeats.

Provisional defaults: maximum extra entries 20% of baseline, strength selects a deterministic prefix of that budget, group cap 2, minimum 3 distinct groups, rare target global or bounded one-tag cohort prevalence <=20%, no discretionary targets at >=80%. Each tag's extra cap is min(maxBudget, max(floor(maxBudget*p), floor(0.5*support*(1-p)) if p<0.5 else 0)). It applies both to explicit caption occurrences and full-source tag visual proxies. This is a heuristic, not a calibrated safety guarantee. Common tags can bind the entire plan, particularly with small cohorts; unused budget is allowed. Relative exposure can still increase if actual allocation is below the max budget. Conjunction caps cover user-listed 2–4 tag groups and automatically registered target/context pairs only. Dynamic lazy-heap greedy scores prioritize residual target deficits, penalize common co-tags and source concentration. Candidates bounded to four targets and two forms per source. Not a global optimum; conditional contrast inference and exact small-fixture optimization comparison remain pending.

Measured in the tool's JS CPU isolate on synthetic fixtures (no GPU or real dataset):
```json
{
  "small": {
    "baseline": 300,
    "requested": 60,
    "allocated": 38,
    "halfAllocated": 30,
    "candidates": 147,
    "tags": [
      {
        "tag": "blue eyes",
        "baseline": 34,
        "distinctGroups": 34,
        "cap": 15,
        "captionAdded": 14,
        "visualProxyAdded": 15,
        "beforeFraction": 0.11333333333333333,
        "afterCaptionFraction": 0.14201183431952663,
        "afterVisualProxyFraction": 0.14497041420118342
      },
      {
        "tag": "feral",
        "baseline": 12,
        "distinctGroups": 12,
        "cap": 5,
        "captionAdded": 5,
        "visualProxyAdded": 5,
        "beforeFraction": 0.04,
        "afterCaptionFraction": 0.05029585798816568,
        "afterVisualProxyFraction": 0.05029585798816568
      },
      {
        "tag": "red fur",
        "baseline": 24,
        "distinctGroups": 24,
        "cap": 11,
        "captionAdded": 11,
        "visualProxyAdded": 11,
        "beforeFraction": 0.08,
        "afterCaptionFraction": 0.10355029585798817,
        "afterVisualProxyFraction": 0.10355029585798817
      },
      {
        "tag": "wolf",
        "baseline": 240,
        "distinctGroups": 240,
        "cap": 48,
        "captionAdded": 0,
        "visualProxyAdded": 14,
        "beforeFraction": 0.8,
        "afterCaptionFraction": 0.7100591715976331,
        "afterVisualProxyFraction": 0.7514792899408284
      }
    ]
  },
  "large": {
    "baseline": 15000,
    "requested": 3000,
    "allocated": 1986,
    "candidates": 7195,
    "elapsedMs": 15029
  },
  "checks": "Invariant suite passed: zero, accounting, strength prefix, determinism, no mutation, singleton, review eligibility, holdout, duplicate group, duplicate id, large bounds"
}
```
Pure planner and invariant tests ran; Node filesystem CLI wrapper and application integration have not run here. No image export, automatic tag omission, OCR, or trainer changes. Next: application-native manifest adapter/export with explicit review, qualified concept-preserving transformations, ordinary image+caption files in a separate folder, and unchanged trainer compatibility tests. Evaluate raw vs targeted prepared datasets through existing training paths; do not modify training to implement TCR.

## Offline export and between-epoch caption research (2026-12-09)

The fixed-image caption schedule and reviewed standalone exporter now exist. **No trainer modifications.** Prepare an ordinary dataset in a NEW, separate folder:
```powershell
node scripts/research/tcr/prepare_cli.mjs prepare "C:\dataset" reviewed-input.json "C:\prepared-tcr" 30 12 photometric
node scripts/research/tcr/prepare_cli.mjs preview-refresh "C:\prepared-tcr" 1 epoch2-review.json
```
Requires Node and Python with Pillow (set TCR_PYTHON to the Python executable if needed). The manifest must account for every supported image in a flat input folder, including excluded and holdout rows; use exact image filenames as IDs, reviewed ordered tags matching UTF-8 .txt files, group IDs for known near duplicates, explicit eligibility and explicit optional tags. Add photometricApproved=true ONLY after verifying minor brightness/contrast changes preserve the concept and retained caption. Unapproved images cannot receive photometric extras. Existing source images/captions and recognized -masklabel.png files remain unchanged, with holdouts separate. No nested source folders, symlinks, external masks or paired/reference datasets in this prototype. No automatic OCR, tagger, optional-tag approval or near-duplicate detection. Group overlap across train/holdout now fails closed.

The export contains train/, optional holdout/, tcr/ metadata and READY.json. Use train/ as an ordinary dataset only after inspection. No special runtime schedule or metadata is required to train. Photometric variants are limited to reviewed single-frame RGB images, normal EXIF orientation, unchanged dimensions, mild deterministic brightness/contrast and a saturation-count increase bound; no flipping, rotation, crop or jitter. Fail if no acceptable nonidentity variation is found. These image checks are not evidence of semantic safety, and actual user review remains necessary. Explicit control mode exports byte-identical repeated pixels for experiments; never silently falls back to control. Existing masks copy unchanged for photometric variations. Failed export removes its newly created output directory; existing destination is never overwritten. Source must remain quiescent during preparation. Unsupported dataset features and non-UTF-8 captions need a future adapter.

The schedule fixes image IDs, primary targets, required tags and initial co-targets. At each proposed boundary, it rotates reviewed optional supporting tags under the same per-tag and tracked conjunction ceilings. This is a deterministic offline preview, not a live updater. Each proposed caption snapshot preserves all original captions and image identities. Use preview-refresh to emit a review-only patch outside the dataset for a single boundary. It validates metadata hashes and expected current derivative captions. **It does not apply edits**, initiate recaching, or acknowledge a trainer boundary. Live integration requires explicit safe handoff, transaction/recovery, exact checkpoint-epoch agreement, and tests of the existing recaching path. New images cannot be live-admitted as additional fixed epoch slots under the current trainer.

Pure schedule test (300 synthetic sources): 42 extra entries, 12 snapshots, 462 caption changes across 11 transitions; exact tag/conjunction counts and ceilings, source/target/required and co-target retention, deterministic replay, zero-strength and cross-holdout group rejection passed in the JS isolate. Filesystem/Pillow end-to-end checks are provided in test_prepare.mjs and the scoped research workflow; run results are not yet available at authoring time. No real dataset/GPU/desktop verification.

### Verified offline CI — 2026-12-09

Source commit a03a49600bafbc8afeb8a5d64b35cb91fc316131; [research workflow 48308061067](https://github.com/Murf-Code/Fizgig-Advanced/actions/runs/48308061067/job/148317580228), Ubuntu, Node 22, Python 3.12/Pillow. All three test programs completed successfully. Planner: 38/60 additions on 300 sources; 1,986/3,000 on 15,000 synthetic sources (2,237 ms in CI, planner only). Schedule: 42 fixed additions, 12 snapshots, 462 changes, invariant suite passed. Filesystem fixture: 100 originals + 12 derived images, 1 separate holdout, 12 proposed epoch-2 caption changes, 12 control duplicates; source preservation, masks, photometric output, preview-only behavior, stale-caption rejection, no overwrite, zero strength, approval gating and control verified. These are synthetic CPU tests, not training-quality evidence. No actual trainer, real dataset, Windows desktop or live epoch handoff tested. Next: manifest/review UI adapter and conservative augmentation qualification; independently audit constrained allocation and add safe boundary protocol before any live writes. Preserve pretraining scope and existing trainer behavior.
