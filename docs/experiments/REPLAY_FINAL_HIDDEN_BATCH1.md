# Batch-1 Krea 2 Global Replay transfer experiment

Pinned baseline: 0b395fa8c20b0de4aee93516182ddeb09dca7c3b (fizgig-wip).
Research-only branch. Do not merge or lower memory allowances on these estimates.

## Prior result

Matrix Round 7, BACKWARD_PEAK_PROFILE_20261128.md: async checkpoint input offload saved 405 MiB of forward allocated memory, but both arms had 2.547 s warm median forward + backward. These were diagnostic timings, not clean throughput. This experiment measures the distinct Global Replay snapshot path; no overlapping all block copies until evidence supports it.

## Setup

Use a fresh output directory for every arm and exactly the same trainer command/config, cached dataset, fixed seed, starting adapter (or deterministic initialization), optimizer args, learning rate/schedule, EMA, clip and attention backend. RTX 4070 Ti 12 GB; Refined INT4; Muon-ME; rank/alpha32; ~1 MP; 26 actual H2D swaps; batch1 accumulation1; Selective off initially. Disable auto VRAM reclaim, general phase profiling and offloader debug timing; no previews or unrelated GPU activity during measured windows. Use an explicit seed and enough images in one epoch for 25 consecutive successful updates. No automatic change to resolution, precision or swaps. If a run is pressured or OOMs, do not silently compare different layouts.

Use the research checkout and the same Python environment as Fizgig. In PowerShell set these before starting the ordinary trainer (or launch the normal application from that environment, so its trainer inherits them):

    $env:FIZGIG_PHASE_TIMING = "0"
    $env:FIZGIG_REPLAY_WARMUP = "5"
    $env:FIZGIG_REPLAY_STEPS = "20"
    $env:FIZGIG_REPLAY_BENCH = "baseline"

Run baseline at least twice, then diagnostic in a separate fresh run:

    $env:FIZGIG_REPLAY_BENCH = "diagnostic"

Only if the diagnostic reveals meaningful activation-copy stalls, run keep-final:

    $env:FIZGIG_REPLAY_BENCH = "keep-final"

Repeat matched baseline/candidate runs in alternating order to estimate timing variability. All modes except diagnostic have transfer event profiling off. Synchronized step boundaries measure actual trainer work from pre-forward preparation through optimizer/EMA; this excludes dataset iterator wait, inter-epoch work and ordinary trailing logging. Synchronization is identical in both speed arms, not identical to the normal asynchronous end-to-end trainer. Warmup excluded; report both warm median and ordinary training-log speed. Per-step peaks reset in the benchmark window, so don't use the ordinary epoch peak log from these runs.

In another PowerShell with the same Python environment, start the external sampler before training:

    python -m fizgig.scripts.replay_bench_report sample --gpu 0 --output H:\replay-baseline-telemetry.jsonl

Check that the sampled GPU name is the 4070 Ti. Stop sampler with Ctrl+C after the measured window. Use unique telemetry filename for each run. System RAM = total minus available; WDDM shared memory is system-wide, not necessarily this adapter/process. NVIDIA-SMI and WDDM polling are sampled, not exact extrema; missing data stays null. Dedicated free CUDA at step boundaries is reported separately. Sampling overhead applies equally across arms.

The trainer writes replay-baseline.json, replay-diagnostic.json or replay-keep-final.json in the output directory after 25 successful updates. Report:

    python -m fizgig.scripts.replay_bench_report report <output-dir>/replay-baseline.json --telemetry H:\replay-baseline-telemetry.jsonl

Diagnostic totals distinguish block D2H, block H2D, final D2H/H2D and forward/backward weight waits. Host time and compute-stream brackets overlap; event intervals can include host submission gaps, not pure DMA time. Do not add them. No extra synchronization per transfer. Check bytes and calls; resident block waits can be no-ops.

For numerical parity, use separate fresh identical runs and output directories:

    $env:FIZGIG_REPLAY_BENCH = "parity-baseline"
    $env:FIZGIG_REPLAY_PARITY_AT = "1"

Then parity-keep-final. Each emits a .pt artifact with hashes of initial adapter and effective input (latent, noise, timestep, text, mask, prior), raw loss and complete pre-clip trainable gradients. Each run still performs its ordinary optimizer step. These artifacts are large; do not include them in timing arms. Compare:

    python -m fizgig.scripts.replay_bench_report compare <baseline-dir>/replay-parity-baseline.pt <candidate-dir>/replay-parity-keep-final.pt

Compare repeated baseline artifacts for numerical variability; no claim of exact BF16 determinism. Reject different hashes or missing gradient mismatches. For Selective, compare full probe and reactivation schedule from before/after states; separate parity at a selected update using FIZGIG_REPLAY_PARITY_AT requires identical starting factor and input hashes (otherwise use a matched restore point). Keep the same effective batch, updates, seed and swap count. If initial results are faster and safe, repeat both arms Native INT8 and Selective on, including an actual full probe and reactivation. No assumption that all blocks will be suspended in a short window: extend both runs if needed.

## Status

Source changes and tests prepared; actual CUDA measurements not obtained in the authoring environment. CPU reference test and CUDA tiny-model test added. No measured new performance or memory claim. Candidate keeps only the final hidden tensor on GPU and releases its retained reference after readout backward; other snapshots and optimizer math unchanged. At BF16 4608 x 6144, one tensor is 54 MiB; avoided round trip is 108 MiB, not a measured speedup. Profiling defaults off. Unset FIZGIG_REPLAY_BENCH and FIZGIG_REPLAY_PARITY_AT after testing.
