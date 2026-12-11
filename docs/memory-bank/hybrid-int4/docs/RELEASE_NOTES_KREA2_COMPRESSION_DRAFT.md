# Krea2 compression — provisional patch notes

**Research draft, not a shipped feature or version assignment.** Keep until independent confirmation, runtime and portable-LoRA gates pass. Do not merge as a release claim prematurely.

## Candidate user-facing feature entry (conditional on qualification)

**Teacher-guided compression for Krea 2 LoRA training.** Uses the original BF16 model as an offline reference when preparing compact Q4 and three-bit hybrid training bases. Rather than optimizing weight similarity alone, preparation also targets the model's forward computations and backward learning signals. The goal is to preserve the behavior that matters for LoRA training while retaining the existing compressed model size and execution path. The full-precision teacher is not required alongside the compressed model during normal training.

## Technical detail for eventual research/release notes

- Frozen raw BF16 teacher; matched latent, caption, noise and timestep; Global Replay supplies aligned activation and output-cotangent samples. No teacher or adapter updates during capture.
- Fixed-format H64 Q4 and Q2/Q4 hybrid refit: legal codes and BF16 group scales only; fixed hybrid precision mask; scale fitting followed by guarded discrete refinement.
- Experimental reconstruction objective: 20% weight, 40% forward, 40% backward input-gradient normalized squared error.
- Shared teacher captures; source-disjoint fit, selection and sealed confirmation. Independent portable-LoRA evaluation on the same raw BF16 base, with stock INT8 as secondary check.
- Existing archives remain immutable; no intended change in payload size, layout, or training-time operations. Any speed/VRAM or portable-quality claim must be backed by matched measurements. Keep Q4 and hybrid qualification separate.

## Evidence to fill before release

- Confirmed objective improvement and confidence interval; component gates.
- Actual execution action fidelity; paired training step time and VRAM non-regression.
- Same-base LoRA transfer and sample quality.
- Exact archive sizes and supported hardware, limitations and final candidate hashes.

Current status (2026-12-01): research-only implementation, prior targeted CPU suites passed, real BF16 capture and full-sized fitting not yet validated. First pilot stopped before model loading on an indexed CUDA allocator argument; corrected in 4c7f2e4. No measured teacher-guided accuracy improvement established. No release version chosen.

### Pilot evidence (not a release claim)

Real frozen BF16 pilot completed at 4c7f2e4: four fit-only captures, 64 rows, full-sized block 27 MLP down. Two scale iterations reduced local fitted objective 5.44% Q4 and 4.43% hybrid; forward and backward squared errors also fell on those same inputs. No selection or independent confirmation, full-model quality, speed/VRAM non-regression or portable-adapter evidence. Reported original archive checks passed. Preserve the conditional wording above; no release promotion.

### Scale-selection evidence (development only)

Completed 12 projections per format: fixed-code scale fitting lowered combined local squared reconstruction error on disjoint selection inputs by 6.65% Q4 and 7.92% hybrid, with forward/backward error reductions of 28.15%/10.08% and 30.67%/13.24%. Both component gates passed. The pilot dataset was reused, so this is not independent fresh-source confirmation. No release claim or LoRA quality/performance claim. Formal confirmation and runtime/portable-LoRA qualification outstanding.

### Code + scale refinement evidence (development only)

One legal-code sweep plus scale refit improved combined local reconstruction objective by 8.02% Q4 and 9.92% hybrid vs original controls, meeting the additional 1% selection threshold (1.47%/2.17%). Both original-control component gates passed; incremental component gates failed, including attention K forward regressions vs scales alone. No new storage or execution layout. These are provisional 12-projection winners; fresh confirmation and runtime/LoRA gates required. No release claim.

### Independent numerical confirmation (research only)

Frozen code+scale candidates tested on 16 new source clusters (zero exact source/latent overlap with development), 64 BF16 teacher captures, no fitting. Q4 passes: 5.74% J reduction, 95% CI 3.96–6.56%, forward/backward error reductions 11.25%/22.96%. Hybrid 4.70% gain, CI 3.83–5.31%, misses fixed 5% point threshold despite positive component improvements. Both family/timestep gates pass. Only Q4 qualifies for next-stage testing; 12 projections, not whole-model release proof. Runtime and portable LoRA gates pending.

### Q4 runtime qualification — 2026-12-01

12 locked Q4 projections pass actual BF16 runtime numerical screen (5.7375% combined error reduction, CI 3.9570–6.5591%), bitwise decode and zero oracle error in both directions; paired wall ratio 1.0000224 (upper CI 1.0009996), identical workspace and payload bytes. CPU and general checks passed. Same held-out bank, no new independent sources. Full model expansion, fresh confirmation, whole-model speed/memory and portable LoRA qualification outstanding; hybrid held; no release promotion.
