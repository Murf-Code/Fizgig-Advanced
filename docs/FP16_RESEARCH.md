# FP16 compatibility research

Branch: FP16-Test-Branch, forked from the public fizgig-advanced branch.
Status: Phase 1 reference primitives only. **No end-to-end training mode is enabled.**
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
