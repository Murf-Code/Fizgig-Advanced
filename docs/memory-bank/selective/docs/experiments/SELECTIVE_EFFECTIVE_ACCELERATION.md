# Astra effective score — CPU acceleration candidate

Decision: retain exact existing selector and original reference. Candidate is research-only, not wired into trainer. Prior GPU probe cost ~5.8–6 s. User considers Astra the preferred candidate if speed can be improved; comparative validation remains optimizer-dependent.

## Algebra

D = s L R, with L=[B-B0,B], R=[A0; A-A0]. Then ||D||^2=s^2 sum((L^T L) elementwise (R R^T)). Preserve original rank-revealing basis SVD, gradient reconstruction, overlap check and null-space residuals. Let U,V be current factor bases, HP,KP,M the three orthogonal gradient pieces. Compute DV and U^T D as thin products. Dot = <HP,DV>+<KP,U^T D>+<M,U^T D V>. Visible displacement squared = ||U^T D||^2 + ||DV-U(U^T DV)||^2. Thus no union-span QR is needed. The identities are exact in real arithmetic, not bitwise identical in FP64. Guard Gram cancellation, tiny or poorly observable displacement, nonfinite terms, near-zero dot and compatibility boundary with original reference. Thresholds conservative experimental choices, not formal error bounds. No dense m-by-n matrix, retain FP64 CPU scratch and original rank cutoff. No extra persistent buffers.

## Local evidence

Prototype CPU comparisons on PyTorch 2.10: 400 synthetic cases, all compatible classifications and signs matched, largest normalized score difference 4.44e-15 after stronger near-cancellation fallback. Rank-32 shape microbench with five repeats at 1,2,5 threads: 1.24–2.39x faster (individual shape median, sequential prototype timing); five-thread times 18.39→11.41, 27.07→16.21, 68.32→34.97, 89.28→55.38 ms for (1536,6144), (6144,6144), (6144,16384), (16384,6144). Prototype reference transcribed from current source, not exact Git blob execution. Committed benchmark alternates timing order; exact committed tests and actual Windows CPU timings remain to be verified. A Gram-eigendecomposition alternative for the current bases was inconsistent in timing and not adopted.

Next gate: run committed CPU regression/benchmark, then real probe shadow comparison using identical actual factors and gradients (both candidate and reference, separate timing including fallback), compare all terms, block scores, unknown classifications, EMA-smoothed masks and fallback counts. Real-probe cost includes transfer/anchor handling and may differ from microbenchmark. No full retraining required to check numerical parity; no speed or quality claim until actual measurements. Do not switch the default or alter compensation/selection rules.
