# PureSOAP transport research

Fresh PureSOAP jobs on this research branch use centered permutation and skip
the redundant momentum round trip on non-refresh steps. No public optimizer
settings, learning-rate rules, preconditioner caps, rank choices or EMA rules
are changed. Native SOAP remains unchanged. This is experimental, not a
qualified release default for other branches.

The original equal-beta denominator guard remains active in every PureSOAP
mode. Centered transport does not reset the mean or variance. At a QR refresh
it computes D=max(V-M²/(1-beta^t),0), transports D, then reconstructs
V'=D'+M'²/(1-beta^t). Permutation reuses the existing QR sorting operations.
Overlap applies squared transition coefficients in tiles of 128, retaining
the original unpermuted D. Neither mode adds persistent tensor state.

## Internal switches (not user-facing controls)

Set these in the environment of the launcher/training process before starting
a **fresh** run. Existing saved optimizer state resumes its recorded policy,
including legacy guard-only state; a new run from known-good adapter weights
is required to change the policy. The effective policy is logged on restore
and exported as fizgig_puresoap_policy in LoRA metadata.

- FIZGIG_PURESOAP_TRANSPORT=permutation (research default), guard, or overlap.
- FIZGIG_PURESOAP_SKIP_ROUNDTRIP=0 or 1; default 1 for centered modes, 0 for guard.
- FIZGIG_PURESOAP_TELEMETRY=1 enables per-update guard ratios, exact/material
  hit counts, native/guarded projected energy and refresh negative variance
  mass. It is off by default to avoid instrumenting clean performance tests.

Telemetry aggregates across factors by device. Energy is measured in
projected LR units, not actual parameter space or effective BA. The diagnostic
path allocates temporary factor-sized FP64 buffers and synchronizes; do not
use instrumented timing as production performance. No automatic rollback
or migration of already corrupt factors is provided.

## Standalone exact-history probe

From the repository root in PowerShell, with the same Python environment as
the trainer:

    $env:PYTHONPATH = "src"
    python checks/probe_puresoap_transport.py --width 128 --rank 8 --cap 128 --steps 40 --telemetry
    python checks/probe_puresoap_transport.py --device cuda --width 1536 --rank 8 --cap 3072 --steps 40 --seeds 19 23 37

The probe compares guard, guard-skip, permutation, permutation-roundtrip and
overlap using identical fixed gradient traces and exact FP64 gradient-history
replay in each arm's current basis. It reports JSON lines with projected
update error, cosine, norm ratio, guard statistics and synchronized step
timings. Native unguarded is an optional disposable FP32 control. The probe
does not train a diffusion model or establish acquisition quality; its
diagnostic CUDA peak includes probe allocations, not a clean trainer peak.

## Full qualification

Regression coverage: skipped/one/both active axes, repeated and zero
gradients, energy and mean preservation, no-roundtrip ablation, FP32/BF16
checkpoint continuation, cap recipe acceptance and legacy policy restore.
Small shapes exercise recipe compatibility; this is not full-sized GPU
qualification.

Before promotion, run the known-good epoch-10 Bubblewolf prefix with fresh
rank-8 PureSOAP stages at 0.5 and 0.25 MP. Compare guard, permutation,
permutation-roundtrip and overlap with paired seeds and identical image,
noise, timestep and LR streams. Check actual Krea 2 forward/export parity,
full-resolution identity and detail, validation loss, wall time and VRAM.
A guard hit reduction alone does not prove better acquisition. If early
failure precedes the first QR refresh, investigate other mechanisms.
