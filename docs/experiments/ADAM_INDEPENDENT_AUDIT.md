# Independent Adam-family release audit — CPU-first

Repository: https://github.com/Murf-Code/Fizgig-Advanced
Branch: research/polora-kernel-efficiency
Pinned implementation and test revision: e39910977c7cd2e3c60695bc143ac33623d04633
Previous fully green code revision: f0b63c1da5f5bf9b9b3e37079d80f93a0b281327

## Request

Independently review for defects, not new optimizer research. Do not modify branches or require the user's GPU. Use a disposable CPU checkout, execute existing tests and add independent failure reproductions. Separate verified CPU findings, static findings, and unverified CUDA assumptions. Return a go/no-go for the eight-arm GPU research queue, not production release.

## Controls and prior evidence

Native bitsandbytes 0.50.2 FP32 Lion and AdEMAMix are immutable mathematical controls. Native fused AdamW remains the preferred AdamW path; no new AdamW wrapper. Bounded Lion uses 128 MiB gradient scratch and bounded AdEMAMix 32 MiB, with partial moment packing. Synthetic 4070 Ti rank64 results: Lion 2.22x and AdEMAMix 1.90x optimizer-only speedup; 15/15 exact endpoint comparisons. CPU workflows at f0b63c1 all passed: Adam [46963267334](https://github.com/Murf-Code/Fizgig-Advanced/actions/runs/46963267334) (job 143756971743; 34 queue/batch regression tests, 8 actual disk save/resume cases, 6 autograd trajectories, 6 live memory/suspension cases); general 46963267252, Vesper 46963267324, SOAP 46963267463. New nonfinite clipping guard 21a7045 and regression e399109 are not yet verified at time of writing. No actual Krea2 GPU training proof.

## Review targets and independent tests

1. src/fizgig/training/adam_bounded_optimizer.py: compare real parameters and gradients to pinned native kernels over multiple groups, heterogeneous factor sizes, noncontiguous gradients, missing versus explicit zero gradients, per-factor ages, LR changes, suspension/reactivation and AdEMAMix partial moment views. Check constructor alias detection, storage rebinding before first forward, fixed group membership, malformed config/state, and whether state replacement or invalid age can corrupt hidden slab views. Validate clipping/nonfinite behavior before update and identify synchronization costs.
2. src/fizgig/families/train.py and src/fizgig/training/state_safety.py: inspect actual initialization, checkpoint load and save, EMA, H2D block swap, preview/validation transitions, device placement and exception cleanup. Test failure before/after EMA swap and VAE move, no resumed training with stale slab pointers, no weights-only fallback for matched research. Check save/stop and paused run semantics, not just direct helper calls. Review the research-only gradient clipping guard.
3. src/fizgig/families/vram_plan.py and quant.py: independently recompute rank64 234,611,520 trainable elements across 528 factors; FP32 moment bytes Lion 938,446,080, AdEMAMix 2,815,338,240. Persistent scratch caps 128/32 MiB; AdEMAMix partial pack upper bound 64 MiB vs measured 56 MiB. Check initialization copies, allocator fragmentation, oversized matrices, exact target inventory versus header approximation, EMA and unit conversions. Confirm UI and trainer use the same research payload helper and do not imply guaranteed fit.
4. src/fizgig/web/geometry_benchmark.py, server.py, geometry_report.py, static/index.html: exercise actual form-to-launch commands for all eight cases, flags, pinned bnb version, complete holdout, actual 1 MP buckets, 26 swaps, EMA .98, fixed seeds, native/ME within-family LR equality, no fallback. Verify dataset identity and initialization checks, queue immutability, log throttle, failed/OOM and missing telemetry handling, report bundle and UI button. Look for edits to live sample settings, changed source contents with unchanged manifest, incomplete samples, falsely accepted evidence, or unsafe continuation. Eight jobs x three epochs; no separate CUDA capacity gate. Recommend a fail-closed preflight only if necessary.
5. Review regression impact on nonresearch training, especially the standard preview VAE parking path. Check that measured timing excludes diagnostic overhead or clearly describes instrumentation. Distinguish kernel speed from whole-job speed, and do not infer quality from CPU parity.

## Required output

- Blocking defects with severity, exact file/line and executable reproduction where possible.
- Nonblocking issues and narrowly scoped fixes.
- Commands executed, exact test counts, runtime versions and pinned commit.
- Go/no-go for GPU queue; separately list production/WIP blockers.
- No CUDA claims without CUDA evidence, no branch changes, no new optimizer proposals.

After fixes and CPU reruns, the eight-arm training queue will measure actual speed, memory fit, holdout loss and previews. Production promotion remains gated on GPU evidence and review.


## Corrective review request — December 2, 2026

Review pinned code revision f82a8fe5a424c108b160914dcd5c03aecef2bfd2 against Sol's original no-go at e399109. All current Adam and general CPU checks passed: [Adam 46968019368](https://github.com/Murf-Code/Fizgig-Advanced/actions/runs/46968019368), job 143774392916 (50 focused pytest passed, 2 warnings, eight disk round trips and six live storage/suspension checks); [General 46968019297](https://github.com/Murf-Code/Fizgig-Advanced/actions/runs/46968019297), both jobs successful.

Independently rerun the original fault injections and report exploits. Verify that the eight fresh-start research arms use strict transactional EMA and fenced restoration, that preview/validation/export exceptions cannot be swallowed before another update, and that the report refuses corrupt/missing samples, invalid timing, duplicated validation, missing identity, or a different realized batch digest. Inspect the full queue creation and actual trainer start paths, not just helper tests: frozen source/model/holdout hashes, pinned dependency, actual cache data, launch recipe, sample cadence, source and cache changes mid-run, no ad hoc preview or helper override. Verify negative second moment and age rejection in the native FSDP-wrapped checkpoint format as well as bounded format, and replaced live moment metadata detection. Check that strict preview guards do not accidentally change native optimizer math. Distinguish ordinary-trainer safety issues and production blockers from the eight-arm queue decision. No GPU, branch modification or new optimizer research.

Known scope: ordinary nonresearch preview path remains unhardened; source/cache mapping and CUDA restoration need independent verification; hashing adds setup and training instrumentation overhead; the queue is fresh-start only and paused arms require a fresh comparison. Do not claim whole-device fit or training quality from CPU checks. Return exact reproductions, remaining blockers and explicit go/no-go for the eight-arm GPU queue.

## Third independent review — launch and retained validation correction

Sol's second audit at f82a8fe established two genuine GPU queue blockers: all eight commands omitted --validation_holdout and the actual trainer refused startup; validation batches differed despite equal holdout keys and the report accepted both arms as matched. His additional 24 native/ME updates remained bitwise equal, and the strict EMA rollback and checkpoint protections were independently verified.

Pinned corrective revision: 601329c750006f4371ddfcfc84b31d95f4f98802. [Adam CPU gate 46971683971](https://github.com/Murf-Code/Fizgig-Advanced/actions/runs/46971683971), job 143787811502, passed 53 focused tests (2 warnings), dispatch, all eight disk round trips, six autograd and six storage/lifecycle tests, compile; [general checks 46971684026](https://github.com/Murf-Code/Fizgig-Advanced/actions/runs/46971684026) both passed.

Please independently rerun the supplied startup and validation-cache exploit against this revision. Actual generated CLI commands must pass the pre-model-load guards without manual flag repair, and altered validation seed/timesteps/groups or preview seed/cadence/size/settings must fail. Exercise changed captions with otherwise valid arguments. Verify that actual FixedValidation batches, evaluation order, groups, seed and timesteps contribute to the digest; both arms must be rejected when the retained validation payload differs (loss 1 versus 4 fixture). Require baseline and three epoch digest records and failure if the retained data changes during a validation call. Check effective parsed recipe and report provenance. Distinguish CPU startup proof from GPU/cache provenance and continuous disk immutability. Return explicit go/no-go for the original eight arms. Do not modify branches or use the user's GPU.

Separate subsequent ordinary-family hardening at 0dfe86d097cab5b62856250f273f5996da321844 is not part of the above verified code revision. It makes cleanup restoration errors fatal rather than recoverable, uses TransactionalEMA for ordinary family trainer, and fences H2D previews/validation. Its tests are pending; independently review this separately for existing family regressions, preview checkpoint/helper/override paths and boundary cost before production promotion. Do not conflate the research queue with production release.
