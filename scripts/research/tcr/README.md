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

## Second-pass rebuilt CPU prototype — 2026-12-09

Implementation commits bdb77bb7f03a5be83f1805d8ce6ee608502fb7e9 and 506a4b7cb615d7a1c85cb79fc2096ae62898bf66. All four CPU programs passed [research workflow 48311597426](https://github.com/Murf-Code/Fizgig-Advanced/actions/runs/48311597426/job/148329903164): original allocation invariants (including 15k fixture), fixed-image caption schedule, actual offline filesystem/Pillow export, and new adversarial/scoring/suppression tests. Pure JS checks were also executed before commits. No GPU, actual user dataset, real trainer, native desktop or live cache testing.

- Implemented published raw SCUMBLE (log-domain imbalance-ratio mean ratio) plus a separately named experimental distinct-source/ubiquitous-tag-adjusted concurrence diagnostic. Added legacy, CABS-inspired bounded marginal deficit and hybrid concurrence scoring options. Original planner retained verbatim in planner_v1.mjs as comparator. No claim of exact CABS implementation or learned concept measurement.
- Added conservative realized-denominator guard: baseline prevalence >=50% tags and tracked conjunctions must not increase in relative explicit or source-tag-proxy exposure. Choose longest safe prefix of greedy selection and reduce dominant caps for subsequent derivative-caption rotation. This experimental threshold is not empirically calibrated. Prefix choice can discard a feasible non-prefix solution; exact small-instance optimizer comparison and conditional exception policy remain outstanding.
- Three synthetic 300-source scenarios, four strengths, four scoring/comparator modes (48 comparisons). Dominant-only eligible fixture: original planner adds 15 at full strength, raising wolf proxy prevalence from 80% (240/300) to 80.95% (255/315); revised guard rejects all 15, preserves 80%. Overlap fixture: all methods 37 additions, five covered targets, 72 explicit target occurrences, 37 distinct sources. Homogeneous fixture: all methods 21 additions, two covered targets, 24 target occurrences. No measured gain from new scores on these fixtures; retain all as research ablations, no claim of superiority. Original common fixture still 38/60 additions; 15k fixture still 1,986/3,000. Additional distributions and exact constrained optimum needed.
- Bounded supporting-tag rotation pools: 37 fixed derivative entries over 24 snapshots, max four distinct variants per entry, under tag/conjunction ceilings. Existing exporter uses bounded schedule but does not encode variants. 
- New standalone suppression.mjs and suppression_cli.mjs: fixed prepared captions, reviewed optional tags, protected first tags/global tags and derivative targets/co-targets, seeded epoch-specific quota allocation prioritizing balanced long-term coverage. Default scope derivative entries only; explicit prepared-all scope permits previewing original entries in the separate prepared dataset, never source writes. 337 entries (300 originals + 37 extras), anthro 270 eligible, 30% suppression = 81 omissions each epoch; 20 distinct epoch assignments, 1,620 total omissions, zero shortfall. 607 distinct per-entry caption slots including bases vs 6,740 naive entry-epoch slots (91.0% fewer slots in this fixture; not measured text encoder time or disk). Three-tag case with four-slot cap including reserved empty slot had zero quota shortfall in this fixture; one-slot conflict reports omissions not attained. Verified actual quotas, caps, protected tags, source/order determinism, independent suppression at zero repetition, 0/100%, default original preservation. Shortfalls remain possible and are reported. No actual encoder/cache writes.
- This is a separate suppression arm on fixed initial prepared captions; supporting-tag rotation and suppression are not jointly optimized within one epoch pool yet. It is not an existing VariantPicker adapter and pool indices are not existing cache indices. Prototype cap counts the base caption (and optionally empty); qualify exact existing cache budget semantics, text preprocessing, cache identity, existing shuffle/dropout interactions and resume before integration. No new trainer/cache implementation. Fixed planning limits and heuristics are research-only; no release thresholds chosen. Augmentation remains approved photometric only, all flips disabled. No rotation/crop/jitter or text detector added.

Run `node scripts/research/tcr/test_research.mjs` for adversarial comparisons. Preview independently using:
```powershell
node scripts/research/tcr/suppression_cli.mjs reviewed-input.json suppression-options.json new-preview.json
```
Example options: `{"plan":{"strength":30,"scoring":"hybrid"},"suppression":{"tags":["anthro"],"strength":30,"scope":"prepared-all","epochs":20,"maxVariants":4,"seed":42}}`. Output is review-only JSON. Original files unchanged. No training integration or PR authorized. Next: exact small optimizer and broader fixture comparisons; joint rotation/suppression pool with existing cache identity, independently audit and test prior to normal unchanged GPU training comparisons.

## Exact allocation, unified pool, native cache bridge and reviewed geometry — 2026-12-09

Source commit 12d9752efe1a4d38a5fef95115ec0fdbc8f7341c. All seven CPU test programs passed [workflow 48313950879](https://github.com/Murf-Code/Fizgig-Advanced/actions/runs/48313950879/job/148338207996). Earlier failures were test infrastructure (missing NumPy dependency) and an incorrect test call to the native writer (missing caption argument); both fixed without weakening assertions. No GPU, actual model encoder, real dataset, full trainer, desktop or live schedule integration tested.

- Exact audit: planner can emit its bounded candidate universe (exactAudit=true); exact.mjs exhaustively enumerates candidate multisets, applying identical absolute tag/conjunction/source caps and final relative guards. Lexicographic comparison is covered targets, explicit target occurrences, distinct groups, total additions. Certified only when enumeration completes (<=30 candidates, <=6 additions, node guard). Twelve small 30-source fixtures: greedy optimum in 6/12; remaining six greedy allocated zero vs exact feasible two additions, 1 target, 2 distinct groups. Explicit complementary-candidate counterexample also passes. This is a reference for the restricted generated candidate universe, not proof of global semantic optimality. Next priority: deterministic scalable complementary group/repair search against exact oracle and monotonic strength/constraint regressions. Do not weaken relative guards to improve allocation counts.
- Unified schedule (unified.mjs): combines suppression quota assignment and supporting-tag rotation in one bounded per-entry variant pool. Selected-tag membership fixed after suppression, protected tags and original target/co-targets retained; derivative tag and tracked conjunction caps enforced on every snapshot. 300 sources + 37 derivatives, 20 epochs, two selected suppression tags, max 4 slots incl reserved empty, 68 distinct derivative variants reintroducing a reviewed supporting tag, 915 per-entry slots vs 6,740 naive slots, 20 distinct epoch assignments, zero quota shortfall. Slot counts are not measured cache bytes. Pool budgets/quotas can be infeasible; report shortfalls. Prepared-all scope is explicit preview, original source captions never edited. Unified CLI is review only. Optional exporter attaches hash-bound unified-pool.json and READY metadata, exact base caption agreement; noncanonical input captions may fail closed. Existing separate schedule files remain for legacy preview; do not apply both mechanisms concurrently.
- Native cache integration (research bridge, not live trainer wiring): explicit optional planned_captions and plan_recipe arguments in existing src/fizgig/dataset/tag_variants.py writer; normal callers unchanged except planned files are not reused or selected by ordinary random picker. Reuses existing _tags.safetensors writer/reader, compact text, base slot deduplication, encoder fingerprints and existing TagSettings cap. PlannedCache maps one-based epochs to fixed variants; from_schedule and prepared_adapters provide explicit bindings. Isolated cache required, rejects ordinary cache overwrite, stale fingerprint/caption/recipe, missing variant, out-of-range epoch. Actual CPU safetensors round-trip with synthetic conditioning for Anima, SDXL, Krea 2 (actual validated shape), MiniMax: 6 epochs per family, 2 new encodings, 0 repeat encodings, exact tensor read/replay and invalidation tests pass. Not actual encoder or all-family runtime qualification; real family fingerprint metadata availability and cache/launch integration must be checked. Exact pilot disallows independent existing shuffle/tag dropout/caption dropout and reserved empty slots, rather than silently breaking quotas. Prepared-adapter file binding exists; full bridge from real prepared export through actual trainer and checkpoint restore is unverified. Current ordinary non-Krea batch path can fall back to original caption on variant load failure; a future exact planned picker must fail closed instead. No optimizer, loss, sampler or training-loop modifications; no parallel cache format.
- Geometric preparation (augment.py, prepare.mjs): opt-in content-hash-bound reviewer regions and crop/rotation/jitter approvals, single affine resampling, zoom 1.045–1.12, rotation 0.7–5 degrees when approved, jitter up to 2.5% axis, conservative valid-content corner check and every reviewed region retained. Same affine on aligned grayscale masks, nearest for binary, bilinear for soft. Source bytes unchanged, exact dimensions and ICC retained, provenance saved, stale/missing review or impossible transform aborts export. Synthetic 20 variants verify determinism, distinct outputs, valid content and >95% image/mask overlap; crop, rotation, jitter ablations and no-flip/stale-review rejection. End-to-end geometric export test passes with masks and unified pool hash. These limits are provisional, region retention is not semantic proof. Flipping remains completely disabled until qualified text detection and asymmetry safety; automatic region detection and real-image/learning quality qualification remain outstanding.
- Next: improve allocator using complementary feasible groups, validate exact native cache integration with actual family encoder/metadata and safe selection adapter (including resume and existing settings interaction), qualify text detector and safe flip, and evaluate training-quality/novel composition/memorization on reviewed real data. Keep research branch separate from fizgig-wip; no PR.

## Complementary group allocation — 2026-12-09

Implementation db5fa9f1539fe48441bff8c168ab0922c67730ec; regression suite 74e57a2954ccaca97c6fd13cbd4142b508b8e154. Preserve pre-repair planner as planner_v2.mjs (prefixPlanTCR). The revised default research allocator first retains the longest safe greedy prefix, then searches complementary candidate multisets with a deterministic bounded beam. Shortlist 32 (diverse dominant caption/source-tag/conjunction signatures then highest marginal scores), beam width 16, depth up to six, at most 32 repair groups. All absolute tag, conjunction, source and total budgets apply during search; relative exposure debt is evaluated jointly and zero is required before committing a group. Rank feasible groups by newly covered targets, target occurrences, distinct new groups, additions, then conditional prevalence tie-break. No relaxing dominant-tag protections. The full-strength canonical allocation is planned once per invocation, then truncated only at safe prefix boundaries for the requested strength. Zero strength performs no selection. Consequently counts are monotonic and allocations nested across strength for unchanged inputs/options; low strength may leave some budget unused rather than split an unsafe group. Planning at low nonzero strength can cost as much as full strength. Repair limits are provisional computational bounds, not a guarantee of global optimum.

CPU isolate comparison: 12 original 30-source exact fixtures, previous 6/12 optimal, new 12/12. Additional 60 seeded randomized 30-source fixtures, previous 57/60 optimal, new 60/60. Total 63/72 vs 72/72; nine improvements, no observed objective regression. The original six failures now recover two valid repetitions each. These optima apply only to the enumerated candidate universe and lexicographic objective, not semantic or training quality. Wolf-only adversarial fixture: all 15 proposed additions rejected, 80% baseline prevalence unchanged. Existing overlap/homogeneous fixture counts 37/21 unchanged. Same-isolate 15,000-source comparison: 1,986 additions in both planners, previous 13,846 ms vs revised 13,317 ms; single timing comparison, not evidence of speedup, no repair needed on that fixture. This does not measure worst-case repair-heavy scaling. Existing invariants and suppression research tests passed in JS isolate; new regression suite tests exact comparison, accounting and relative guards at eight strengths, monotonicity, nesting and reversed input order. Scoped CI [run 48315914735](https://github.com/Murf-Code/Fizgig-Advanced/actions/runs/48315914735) is the integrated verification; consult its actual result rather than assume success.

Remaining limitations: append-only repair cannot exchange committed choices; shortlist/beam/depth bounds can miss valid larger groups; full-strength safe prefix may be suboptimal at a smaller budget. Need broader repair-heavy scalability and adversarial exact audits before release qualification. No trainer/cache/augmentation implementation modified by this milestone. No real dataset/GPU or learning-quality evidence. Continue existing native cache integration qualification, Preflight text detector reuse, automatic region protection, UI and real-dataset experiments on research branch only.

## Remaining research milestones: live pilot, text/region protection, experiment controls and UI plan — 2026-12-09

User requested remaining items and explicitly asked to PLAN the UI only (placement in Caption Workbench undecided). All work on research/caption-uniqueness; no PR or changes to fizgig-wip. Commits d385efbb9651276fc2e0dd1a56b1acbfafa26153, cf62353eb9e68cb688fa6c606098148db5409847, 3d2d513dacf5610fe0b77d359ca971f73116f8a0, ae71c6c4aed1577796bf4fd2a1014d26886dc00f, eff947a1e4cee0ec05053a14d71e75e7b168cd5a and 8e5cede31840f9b7851f9d5ad3bb3015c01fb1eb.

- Live research pilot: moved native bridge to src/fizgig/dataset/planned_captions.py (standalone compatibility import retained), integrated explicitly with native family cache stage and existing batch picker. Opt-in only via FIZGIG_TCR_PREPARED (absolute prepared export root) and FIZGIG_TCR_READY_SHA256 (SHA-256 of READY.json). Anima ordinary still images only for the initial pilot; single prepared train/ folder, cache/ separate within same export, repeats 1, normal buckets, unchanged .txt captions, no independent shuffle/dropout, no paired/control/staged/regularisation/shared/fine-tune/auto-recaption/per-image-LR/dynamic live data options, no built-in validation holdout mode in this first pilot (exported holdout stays physically separate for evaluation). Exact picker selects one pre-encoded native variant per image and epoch; no optimizer/loss/sampler changes. Explicit contract binds prepared metadata/files, encoder file fingerprint, cache recipes, epoch count and batch size; resume must match saved checkpoint contract. Planned cache error cannot silently fall back to original text. Revalidate source inventory and content hashes before epochs and at boundary; prevent normal live-admission/recache edits for immutable planned mode. Ordinary mode unchanged. This is experimental wiring, not all-family release qualification; actual Anima encoder/tokenizer identity beyond encoder-file fingerprint, GPU model training, full cache-stage execution and full checkpoint trajectory replay remain unverified. Repeated hashing overhead on large real datasets not benchmarked.
- Native CPU evidence: workflow 48318140246 job 148353040515 passed all eleven research test programs plus syntax check. Actual BucketBatchManager with synthetic Anima-shaped qwen/t5 tensors: two entries, 3 epoch assignments, 2 new encodings then 0 reuse, matching epoch-2 picker recreation, checkpoint contract mismatch, added/changed source rejection, repeated source restriction and strict read failure passed. This is not actual GPU resume. Later workflow 48318500587 job 148354336924 also green with matched ordinary dataset controls. Final integrated scan/export gate workflow 48319088539 is the newer qualification; check actual status.
- PP-OCRv5 Mobile: native CPU ONNX Runtime, exact pinned 4,826,518 bytes / SHA256 from Dataset Preflight; explicit local model path or explicit download command; 960 and 1536 long-edge scans, white transparency composite, BGR normalization, OpenCV DB-like regions. This is not claimed browser numerical parity. Any accepted region blocks flip; raw peak >=.15 without region is uncertain and also blocks; model missing/invalid/failure blocks. Explicit hash-bound reviewed text-free and mirror-safe approvals also required. Source caption text/directional/asymmetry tags block candidates, mask hashes bound. Recheck selected image with actual model before mirroring and transform mask identically. Scan before allocation so text-positive sources are excluded rather than counted as eligible; save review report/hash. Source with text can still train normally and can receive other explicitly reviewed non-flip augmentations.
- Real pinned detector inference (CI, synthetic image inputs): large text 4.885% union coverage; rotated 3.931%; small signature 0.553%; lower-contrast text 1.966%, all positive; clean shape false positive 42.081%. Important limitation: four text successes on synthetic samples are not sufficient recall qualification; the clean negative failure prevents claiming good specificity. Retain strict gate, do not lower sensitivity just to increase flips. Stub tests exercise exact successful mirroring and mask alignment; actual model tests verify rejection, not real-art safe acceptance. Broad real-art audit, small/stylized/low-contrast/partial text recall and clean artwork false positives still outstanding.
- Automatic target-region protection: derive padded foreground mask bounds and detected text polygons; optional existing SAM 3.1 segmenter prompted with explicit target phrases, every prompt must produce valid nonempty mask. Missing/uncertain detection or absent foreground evidence protects full frame and abstains. Automatic proposals never remove manually reviewed regions; geometry autoProtect unions them before allocation/affine validation. User review remains required for semantic preservation, and masks do not prove all features protected. SAM interface exercised using synthetic masks; actual SAM model and real artwork target recall unverified. Explicit autoProtect path and model path needed; no automatic activation of geometric operations or download.
- UI: WORKBENCH_DESIGN.md proposes a single Dataset balance action from All Tags / dataset-level stats, separate preview/review/export workspace, independent strength settings, existing cache caps, protected tags and text/region review, no edits to Constellation/Waterfall or current Workbench. Alternative separate prep subview; wait for user approval. No actual UI changes.
- Experiment: EXPERIMENT_PROTOCOL.md and experiment_controls.py produce matched A baseline, B full-caption repeats, C targeted repeats, D augmented targeted ordinary controls from one verified prepared export. Additional E/F use same image identities and exact cached schedules without/with suppression; requires verifying identical derivative selection and augmentation hashes. Synthetic filesystem test passes 100 originals, 12 matched additions, no mutation, correct original vs targeted captions and pixel copies. Match optimizer-update milestones (and separately matched epochs), base/encoder/optimizer/settings/seeds, holdout groups, paired majority/minority prompts, multiple generation seeds, blinded adherence/copy/artifact evaluation. No actual dataset/model weights or GPU available in this environment, no real-dataset learning runs executed; do not mark learning validation complete. Existing user's dataset must be supplied/reviewed and run on suitable hardware. No automatic production release.

### Headless research commands (reviewed inputs only)

```powershell
# Obtain or reuse exact Preflight detector, no automatic download in export
python scripts/research/tcr/text_detector.py download "C:\models\ppocr-v5-mobile.onnx"
$env:TCR_TEXT_MODEL = "C:\models\ppocr-v5-mobile.onnx"
# Optional existing SAM model: $env:TCR_SAM_MODEL = "C:\models\sam-model.safetensors"
$env:TCR_AUTO_PROTECT = "1"
# geometryApproved requires hash-bound reviewed regions, optional targetPrompts and mask hash.
# flipApproved requires hash-bound text-free and mirror-safe review and mask hash if present.
# Input must have explicit reviewed optional tags, eligibility and known source groups.
node scripts/research/tcr/prepare_cli.mjs prepare "C:\dataset" reviewed.json "C:\prepared-tcr" 30 20 geometric suppression-options.json
# For initial learning pilot use photometric mode instead of geometry/flip until real-art qualification.
python scripts/research/tcr/experiment_controls.py "C:\prepared-tcr" "C:\tcr-controls"
# Exact mode only for the prepared export, use normal existing Anima CLI commands/config
$env:FIZGIG_TCR_PREPARED = "C:\prepared-tcr"
$env:FIZGIG_TCR_READY_SHA256 = (Get-FileHash "$env:FIZGIG_TCR_PREPARED\READY.json" -Algorithm SHA256).Hash.ToLowerInvariant()
# Dataset config: image_directory = prepared/train, cache_directory = prepared/cache,
# repeats = 1, ordinary buckets, no independent caption/tag shuffle/dropout.
# suppression-options.json must reserveEmpty=false and fit existing variant cap.
# Run normal Anima family cache + trainer commands with those settings; no special optimizer.
# Ordinary experiment arms:
Remove-Item Env:FIZGIG_TCR_PREPARED, Env:FIZGIG_TCR_READY_SHA256 -ErrorAction SilentlyContinue
```

Exact pilot is not yet GPU-qualified. See EXPERIMENT_PROTOCOL.md and WORKBENCH_DESIGN.md. Do not use the original dataset directory as the export or cache target.
