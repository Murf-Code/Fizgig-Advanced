# FP16 compatibility research

Branch: FP16-Test-Branch, forked from the public fizgig-advanced branch.
Status: Phase 2 CPU reference integration. **No end-to-end training mode is enabled.**
Do not remove existing admission/qualification checks until real runs pass.

## Architecture contract

* Base precision (INT8, Refined INT4, NF4, etc.) is independent of execution precision.
* One per-run execution policy, inherited by every family. No global dtype mutation.
* Keep existing BF16 behavior unchanged; FP16 is a portable compatibility path.
* Use FP32 master adapters, unscaled optimizer gradients and sensitive reductions.
* Store the resolved execution policy and scaler state in resume metadata; queues
  capture the selected preference at enqueue. Do not silently change on resume.
* One global Preferences dropdown: Auto (recommended), BF16, FP16 (compatibility).
  Auto selects native BF16 first, FP16 only after actual workload qualification.
* Do not copy copyleft code or add a downgraded dependency stack.

## Phase 1

Shared capability/qualification resolver, FP32 output GEMM and safe accumulator
rescaling, exact BF16 bit interpretation, experimental FP16 packed INT4 reference
backend, FP16 adapter gradient protection and CPU reference tests. The loader
still selects the original backend. Neither an FP16 run nor Turing is qualified.

## Gates before enabling the preference

1. CPU tests and BF16 unchanged regression; CUDA projection/gradient tests on SM89.
2. Integrate one execution policy into family drivers and text/latent/preview
   cache identity. Preserve model-specific safe precision choices, FP32 VAE
   where required, existing artifact dtypes, and packed payload bytes.
3. Integrate PyTorch AMP at the shared optimizer transaction boundary.
   Scale once across an accumulation window; unscale before clipping, scoring,
   or optimizer-specific updates. Overflow skips optimizer, EMA, scheduler and
   committed update counters together. Serialize scale state; test cancellation
   and fused optimizer hooks. Global Replay propagates the same scaled gradient.
4. Qualify Standard Krea 2, then Global/Selective Replay, H2D swaps and all
   optimizers. Compare losses, gradients, image acquisition, peak memory, time,
   and interrupted/resumed runs. Keep BF16 controls matched.
5. Audit all family drivers: Krea 2, Anima, SDXL, FLUX variants, Z-Image,
   MOSS-Image, Qwen-Image, Fibo, MiniMax, Vimoo, ACE-Step and registry additions.
   Include each supported network/training type, sampling and auxiliary paths.
6. Actual SM75 CUDA/PyTorch build, FP16 GEMM, attention and optimizer tests on
   Windows/Linux. Do not claim compatibility from forced FP16 on Ampere/Ada.
7. Wire preferences, queue/resume/CLI, planner and reporting after qualification.
   Hardware-specific compilation may use eager fallback rather than duplicate
   optimized kernels. Expand the regression matrix for future systems.

## Prior art

AcademiaSD LoRAlab Krea 2 precision selector:
https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/commit/a8844b7
(MIT; reference for precision policy and AMP; no code copied).
PyTorch AMP: https://docs.pytorch.org/docs/stable/notes/amp_examples.html
bitsandbytes frozen INT4 autograd (MIT):
https://github.com/bitsandbytes-foundation/bitsandbytes
CUTLASS (BSD): https://github.com/NVIDIA/cutlass
Fast Hadamard Transform (BSD):
https://github.com/Dao-AILab/fast-hadamard-transform

No GPU results or full trainer support are asserted here. Do not merge until
the qualification matrix is complete and maintenance review is satisfied.


## Phase 2 — CPU reference integration

The shared family driver now accepts an immutable per-instance execution policy;
Krea 2 opts into the reference policy and routes its forward, loss, replay, text
and sampling precision through it. FP16 VAE uses FP32. Other families still
retain their previous default behavior and reject unadapted FP16; a reference
opt-in is not production qualification. The common training entry is not yet
enabled. Shared adapter creation chooses FP32 master weights and compatible
frozen adapter dtypes in FP16. INT8 scale creation and reconstruction avoid
premature FP16 scale rounding.

A shared GradScaler transaction supports ordinary and replay loss scaling,
accumulation, overflow skipping before optimizer mutation and checkpointing only
at settled boundaries. CPU checks exercise real optimizers, interrupted/resumed
trajectories and miniature Krea 2 Standard/Global Replay with masks. Tests are
not a substitute for integration into every live trainer path. Full existing
CPU CI, optimizer and PureSOAP regressions are additionally triggered on this
branch. Initial phase-1 CI: 12 passed (run 49101414299).

Do not enable the live preference until trainer transaction integration, cache
identity, queue snapshot/resume and the remaining family policies are qualified.

## Verified CPU evidence — revision 11034a6

* FP16 research workflow 49102694923: 25 precision/transaction/runtime tests and
  115 Krea 2 replay tests passed. The latter includes 4 new FP16 cases.
* Checks workflow 49102694897: all jobs passed, including core, stream,
  remaining regressions and Windows WebView2 smoke.
* ME optimizer workflow 49102694943: 392 passed, 1 skipped (overlaps replay).
* PureSOAP workflow 49102694928: 164 passed.
* These results qualify CPU reference paths and existing regressions, not a
  CUDA FP16 training run. Subsequent added cases require their own CI result.

## Remaining model-family audit

The registry currently contains 15 family entries. Krea 2 has an explicit
reference policy. The following families remain unqualified and must reject
FP16 until the actual affected paths are adapted and tested:

| Family entries | Precision-sensitive paths |
| --- | --- |
| Anima, Anima 2.9B | DiT loading, text cache, VAE, static helpers, FP32 residual path |
| SDXL | UNet, CLIP/cache, existing FP32 VAE |
| FLUX Klein, FLUX 3 | BF16 autocast, FP8/native checkpoint loading, reference latents |
| Z-Image, Z-Image Base | DiT, text encoder and conditioning, shared INT8 encoder |
| MOSS-Image | Delegated model/encoder loaders and kernels |
| Qwen-Image 2.1 | Conditioning, timestep/latent casts and delegated loaders |
| Fibo 2 | Qwen encoder, reference latents and delegated loaders |
| MiniMax H3, MiniMax H3 Image | Native quantized compute, distillation, reference inputs, video/preview paths |
| Vimoo | Video latent anchors and hardcoded BF16 casts |
| ACE-Step | Model, text encoder, guide cache |

The next CPU matrix extends existing packed LoRA + Muon-ME replay tests to
FP16, including selective replay, batches 1/2/4/8, and reclaim; existing
H2D ring simulations likewise exercise FP16. EMA and scheduler tests exercise
the reference caller's overflow contract, not a claim that the live trainer
already invokes that contract. Actual trainer integration, family adaptation,
metadata/preferences and CUDA qualification remain open.

## Phase 3 — shared live backward/update wiring (admission still disabled)

All ordinary, replay, slider and DOP backwards in the common trainer now call the
family driver's shared loss-scaling hooks. The actual update closure unscales
before clipping/scoring, skips optimizer/EMA/scheduler on overflow and does
not observe a skipped update as a completed update. The FP16 CLI selector is
fail-closed for real runs pending cache identity, resume, distributed/fused
updates and actual device qualification. BF16 execution remains the default.
SDXL and Z-Image family entries now have reference precision policies; native
FP8 and NF4 source dequantization have FP16 reference paths. CPU tests exercise
these primitives, not full model training. Other models remain unqualified.

## Phase 4 — preference and run identity wiring

The branch exposes a single Execution Precision preference (Auto, BF16, FP16
research). The preference is validated in a torch-free shared module. Fresh
launches capture it, queue edits and resume preserve the original pin, and
legacy resumes default to BF16. Launch plans and direct CLI reject unqualified
FP16 rather than silently substituting BF16. The trainer records requested and
resolved execution in logs, saves resolved precision and scaler state in its
resume metadata, and validates the saved precision before loading. The actual
update closure has an overflow regression test. SDXL conditioning and Z-Image
miniature graph tests are added. Real FP16 live admission remains disabled.

## Phase 5 — additional family reference paths

Anima variants, FLUX Klein, FLUX 3, MOSS-Image, Qwen-Image 2.1 and Fibo 2 now
route their reference model load/compute/conditioning through the per-driver
precision policy. Native ConvRot INT8 avoids overflow in the unscaled
FP16 dot product; its FP16 backward uses a correctness-first FP32 path, not
an optimized SM75 kernel. FLUX 3 packing and sampling accept explicit dtype.
Tests include reference dispatch for these seven entries and miniature MOSS,
Qwen, Fibo graphs. Initial Z-Image test overflowed at scale 4096, so its test
now requires real recovery from overflow with bounded scale backoff, not a
forced passing scale. New results must be reviewed before claiming success.
MiniMax H3 / H3 Image, Vimoo and ACE-Step still require adaptation. The live
admission guard stays in place; cache, full training and GPU qualification
remain separate from these CPU reference paths.


## Phase 6 — release-readiness contract (not qualified)

At revision 143d6518 all 15 registry entries have explicit reference-policy
dispatch tests. The shared cache CLI and launch path now propagate explicit
precision, FLUX 3 preserves outer autocast, and Refined INT4 selects an FP16
reference backend on NVIDIA SM75+. The live FP16 admission guard still rejects
training and caching. These changes do not constitute full model qualification.
Revision aff730a5 additionally exercises overflow rejection, finite-update
recovery and BF16 driver isolation for every registered entry; results pending.

### Required internal qualification before external handoff

| Gate | Required evidence |
| --- | --- |
| CPU and regression CI | All workflows green on the exact candidate SHA; no unreviewed skips or failures. |
| Model coverage | Full checkpoint load, text and latent cache, real backward/update, preview, adapter export/reload and resume for each registry entry. |
| Quantization | Every applicable storage precision, native quantized checkpoint and Refined INT4 path tested with FP16 compute; no unexpected BF16 CUDA dependency. |
| Training features | Supported methods, network types, optimizers, accumulation, masks, prior/slider/DOP, EMA, swapping, compile and attention combinations; explicitly identify genuinely inapplicable cells. |
| Identity and lifecycle | Precision-keyed caches, pinned queues, restart/cancel, scaler restore, legacy resume and stale-cache invalidation. |
| UI and planner | Single Preferences control, accurate resolved-mode logging, hardware detection, realistic memory estimates, usable error messages; no silent precision or optimizer substitution. |
| GPU validation | Actual NVIDIA SM75 and native BF16-capable control hardware, Windows and Linux; compare matched loss/gradient behavior, held-out image acquisition, memory and speed. |
| Stability | Sustained real runs, overflow recovery and exact committed-update accounting; no unexplained NaNs, deadlocks, or silent fallback. |
| Maintainability | Shared policy and transaction hooks; no duplicate trainer or family-specific ad hoc scaler implementations. |

The final internal report must identify hardware, software versions, model and
dataset fingerprints, candidate SHA, config, test result and artifact locations.
Use small smoke runs first and sustained real datasets for the final acceptance.
A CPU reference test or forced FP16 on a newer GPU is not evidence of SM75
compatibility. Keep the admission guard until the required real-run evidence
exists. Do not merge to the public branch or recruit outside testers merely
because reference CI is green.


### Precision-isolated dataset cache paths

Revisions 83c76777 through c4c83536 implement a shared cache directory
namespace at the dataset blueprint boundary. Native BF16 and legacy callers
retain their exact existing paths. Resolved FP16 uses a versioned
`_fizgig_fp16_v1` subdirectory of each dataset's explicit or implicit cache
root. The ordinary cache CLI, trainer, hold-out and smaller-resolution
training stage pass the resolved policy; dataset-local variant and auxiliary
cache paths inherit the namespace. This avoids cross-precision cache reuse
without changing the underlying storage format or destroying BF16 caches.
Blueprint tests cover explicit and implicit roots, hold-out parameters,
unresolved precision rejection, and BF16 compatibility.

Still required: run the new CPU tests and full regression CI, audit the
launcher/UI cache progress and cleanup paths, all family-specific cache
writers, preview encoder caches, and distributed cache sharing. Verify
actual FP16 encode/load/resume on CUDA. No live admission change is made.


## Phase 7 — internal qualification entry and audit

Implementation through revision 5269d2e8 adds the following:
- FP16 INT8 fallback and rotated backward protect intended FP32 math from
  enclosing FP16 autocast; regression cases reproduce small-weight underflow
  and unscaled integer accumulator overflow.
- All three trainer Refined INT4 device checks use the resolved compute dtype.
- Training and cache CLIs share the explicit, internal-only
  `--execution_precision fp16 --fp16_qualification_run` entry on NVIDIA
  SM75+. Normal UI, queued and direct launches still reject FP16 without
  this research-only flag. Full fine-tune and distributed sharing remain
  excluded from the internal qualification route until their update
  semantics are adapted and tested.
- Per-run export/metadata reflects resolved compute precision. Loss-scale
  state tracks committed optimizer updates and skipped overflows independently
  of the data step, including checkpoint restore.
- The form preserves the pinned execution precision of queued/paused runs
  across model families. The VRAM preview explicitly reports the absence
  of FP16 calibration instead of claiming that BF16 measurements apply.
- `checks/fp16_cuda_qualification.py` exercises CUDA projection, attention,
  packed INT4, INT8 and loss scaling primitives, recording a JSON report
  with actual GPU capability, installed software, revision and peak memory.
- `checks/fp16_training_qualification.py` runs real-model cache, train,
  sample, export and resume smoke cases from an explicit local manifest.
  Cache roots are isolated, state must record positive committed FP16
  updates, export tensors must be finite and change after resume, and
  preview media must exist. Reports include input file hashes and missing
  model-family coverage. Passing the supplied cases is not a release gate.
- CPU harness tests and package-wide compilation are included in the FP16
  workflow.

### Evidence and limitations at audit

Revision 143d6518: all four push workflows passed, including the FP16
reference CPU suite, main checks, ME optimizer and PureSOAP CPU checks.
Revision c6bf3b5b: the FP16 reference workflow passed. At 169f35c4 and
6b81cd50 the numerical primitive stage passed, but the replay and complete
workflow conclusions were not yet available. Latest 5269d2e8 workflow
results were queued at inspection. Do not transfer earlier green results
to a newer revision.

Remaining release blockers: complete family-specific model/cache/sampling
audit, full fine-tune and distributed update semantics, actual full-model
and feature-matrix CUDA qualification, native exported adapter reload
verification, genuine SM75 Windows/Linux coverage, FP16 VRAM calibration,
qualified Auto selection and normal UI admission. The new harness covers
a smoke subset; it does not yet test hold-out or staged training, compare
matched BF16 trajectories, or certify sustained training quality. No actual
GPU reports were available. Production admission must remain closed.


## Krea 2 focused qualification — all LoRA features, no full fine-tune

Scope narrowed by request to Krea 2, including LoRA and LoKR, excluding
full fine-tuning. The existing production FP16 admission gate remains;
internal desktop/CLI qualification is available under the existing opt-in.

Changes in this pass:
- Muon and Muon-ME: use FP32 normalization followed by bounded FP16
  Newton-Schulz on NVIDIA CUDA devices below SM80. Native BF16 and
  CPU-reference paths retain their historical arithmetic.
- Trainable LoKR: FP32 Kronecker computations under FP16 execution, so
  factor-gradient reductions cannot overflow before reaching FP32 masters.
  This correctness path needs memory/throughput measurement.
- Krea 2 native FP8 DiT and Qwen3-VL text encoder: keep FP8 codes, retain
  scales in FP32 and convert otherwise BF16 weights to FP16. The FP16
  projection reconstructs from FP32 before casting; avoid FP8 scaled-mm.
- Text-fusion calibration uses the same run's precision-configured driver
  for text encoding and optional renders (calibration fitting stays FP32).
- On pre-Ampere CUDA the internal Krea 2 FP16 run explicitly logs an eager
  fallback for unqualified compilation, instead of attempting unsupported
  Triton compilation.

CPU coverage added/expanded:
- Standard and Global Replay real-graph updates for the CPU-compatible
  built-in optimizer set, including paired ME variants, SOAP and Prodigy.
- Selective ME optimizer continuation with serialized scaler, batches
  1/2/4/8; masked prior and soft/hard masks, background thinning,
  checkpoint recompute, training maps and weighted batched loss.
- Actual FamilyLoRA native FP32 state and exported adapter reload,
  LoRA/LoKR continuation, raw and guided miniature sampling.
- Prompt and image-pair slider gradients, anchors, DOP, masked prior.
- Turing Newton-Schulz reference and FP16 native FP8 small-scale regression.

The CUDA primitive report now includes native Krea 2 FP8/NF4 projections
and a case for every entry in the built-in optimizer catalog. Missing
dependencies or unsupported kernels are recorded as failures; a small
projection/optimizer test does not establish full-model compatibility or
paging under memory pressure.

Evidence: both the main Checks workflow (49110470148) and FP16 CPU workflow
(49110470133) passed at f79a0a4f. The expanded Krea 2 suite was still running
at audit; all later changes require fresh results. No real CUDA run was
executed in this environment.

Outstanding before claiming all Krea 2 user features qualified: real
checkpoint and text/latent cache/preview loading on SM75 and BF16-capable
control hardware; all base precision paths, ranks, optimizer recipes,
training methods and batch sizes; actual block swap, H2D, reclaim,
checkpointing and compilation; slider practice-bank, DOP, validation,
text-fusion calibration, recaption, live sample overrides, queue/pause
and resume, EMA, adaptive and scheduled LR, tag variants, staged
resolutions, sharing (currently excluded from internal FP16 admission),
and FP16 VRAM calibration/Auto selection. Run sustained quality and
memory comparisons, on both Windows and Linux. The CPU suite covers
miniature graphs and contracts, not the entirety of this full-model
matrix. No full fine-tune work is required for this focused phase.


## Dedicated branch tester admission

FP16-Test-Branch itself is now the opt-in boundary for desktop testing.
No environment variable or special launcher is required. Open Fizgig
normally and select Preferences > Execution Precision > FP16
(Compatibility — experimental). Desktop, queue and cache commands
automatically forward the existing internal qualification flag.
Auto retains BF16 behavior; explicit FP16 remains experimental.
NVIDIA CUDA SM75+ checks and exclusions for full fine-tuning and
distributed training remain in force. Direct low-level CLI invocations
still use the existing qualification flag. This supersedes previous
desktop opt-in instructions; do not merge this branch admission change
into the public release as a qualification claim.

The FP16 CPU workflow at f0baab82 passed 105 shared tests and 242 Krea 2
tests. This is CPU evidence, not CUDA or VRAM calibration evidence.
