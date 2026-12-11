# Krea 2 Global Replay transfer optimization closeout — 2026-12-05 (local)

**Disposition: closed; neither optimization demonstrated a worthwhile throughput gain. Do not merge PR #18 or the two additional test/research branches into fizgig-wip.** Do not reopen these hypotheses without materially changed hardware, transfer path or new evidence. This is a negative performance result, not a proof of numerical equivalence or a universal finding across models and GPUs.

## Evidence provenance and source pins

The figures below transcribe the earlier analyses of the user's completed RTX 4070 Ti benchmark exports (2026-12-05 local / 2026-12-06 UTC). The original Replay-Results.zip archives were not accessible to re-open during this documentation pass; the summaries are not a fresh recomputation from raw measurements. Preserve the local archives and any available comparison manifests. The branch protocol documents were re-read; they describe planned settings, not independent proof of completed execution. No new CUDA tests were executed here.

| Source branch | Final source pin | Disposition |
| --- | --- | --- |
| research/replay-final-hidden-batch1 | [60338bdc](https://github.com/Murf-Code/Fizgig-Advanced/tree/60338bdc1b2b2656e2dc43c90971769e1b89fb00) | PR #18; opt-in final-hidden retention; close without merge |
| test/replay-final-hidden-4070ti | [12db4505](https://github.com/Murf-Code/Fizgig-Advanced/tree/12db45056c29b38fcc2f2467e8ede291295b5070) | Eight-arm automated queue, telemetry, compact ZIP export; retire after archiving |
| research/replay-block-residency-4070ti | [311a1b12](https://github.com/Murf-Code/Fizgig-Advanced/tree/311a1b12a2eae695c3255fdf0185e41fdcfcff91) | Seven-arm bounded block-input residency follow-up; retire after archiving |

Original protocols: [final-hidden experiment](https://github.com/Murf-Code/Fizgig-Advanced/blob/60338bdc1b2b2656e2dc43c90971769e1b89fb00/docs/experiments/REPLAY_FINAL_HIDDEN_BATCH1.md), [4070 Ti queue](https://github.com/Murf-Code/Fizgig-Advanced/blob/12db45056c29b38fcc2f2467e8ede291295b5070/docs/experiments/REPLAY_QUEUE_4070TI.md), [eight-block residency](https://github.com/Murf-Code/Fizgig-Advanced/blob/311a1b12a2eae695c3255fdf0185e41fdcfcff91/docs/experiments/REPLAY_BLOCK_RESIDENCY_4070TI.md). Preserve these three source tips with archival tags before deleting their branch refs; raw gradient tensors, private data and model weights remain local. Commit links alone are not a durable substitute for refs.

## Experiment A — retain only the final hidden state on GPU

Hypothesis: avoid the final activation snapshot D2H and reload H2D prior to readout backward, without altering the remaining per-block snapshots or optimizer. Original PR #18 baseline 0b395fa8; actual automated test recipe was 0.75 MP rather than the initial ~1 MP proposal. Queue protocol: RTX 4070 Ti 12 GB, Refined INT4, Muon-ME, rank/alpha 32, batch and accumulation 1, 26 requested H2D swaps, Selective off, fixed seed 42, matched starting state and inputs, one epoch per arm, no previews/validation holdout/automatic reclaim; five warmup and twenty measured updates. Earlier review reported eight runs completed.

| Reported metric | Baseline | Keep final |
| --- | ---: | ---: |
| Average of warm median step times | 5.792 s | 5.794 s |
| PyTorch peak allocated (rounded) | 5.25 GiB | 5.25 GiB |
| PyTorch peak reserved (rounded) | 6.12 GiB | 6.13 GiB |
| Sampled dedicated GPU memory | 9.59 GiB | 9.98 GiB |

Approximately 0.04% slower, not a speed gain. Earlier summary reported ~0.5 MiB more allocated and 16 MiB more reserved; rounded GiB above cannot independently resolve these deltas. Sampled physical memory and allocator peaks are different metrics, not interchangeable.

Diagnostic arm: 6.76951 s/update (~17% slower than clean baseline); separately instrumented medians were block snapshot D2H 1,008 MiB / 661.80 ms, block reload H2D 1,008 MiB / 608.95 ms, final snapshot D2H 36 MiB / 5.52 ms and final reload H2D 36 MiB / 4.12 ms. These stream brackets may include submission gaps and overlap; do not sum them into an isolated stall or infer equivalent speedup. The actual final round trip was 72 MiB for this workload; the original theoretical 54 MiB retained / 108 MiB round trip at padded sequence 4,608 is a different shape, not measured here.

Numerical qualification: the earlier ZIP analysis explicitly found missing parity comparison/manifest evidence. Matched gradients and optimizer-update parity are not established by this report. No need to repair/extend this experiment merely to seek a release: the throughput gate already failed. Do not port keep-final to production or change planner allowances based on it.

## Experiment B — bounded residency of the final eight block inputs

Follow-up baseline c7d14d5d. Hypothesis: retain exact independent contiguous BF16 inputs of blocks 20–27 in CUDA memory (288 MiB cap), release each after its backward replay, and keep final-hidden CPU handling unchanged in both arms. Protocol: same 32-image captioned dataset, 0.75 MP, Refined INT4, Muon-ME LR 0.00045, rank/alpha 32, batch/accumulation 1, 26 requested swaps, H2D ring, Selective off. Seven arms: baseline/candidate/candidate/baseline, then baseline/repeat-baseline/candidate parity. Five warmup and twenty measured updates per speed arm. Earlier review reported all seven completed. Proceed only for a repeatable approximately 3% throughput gain (~0.17 s/update at this baseline) without materially worse headroom.

| Reported metric | Baseline | Eight-block residency |
| --- | ---: | ---: |
| Average median step time | 5.834 s | 5.836 s |
| Activation transfer total per update | 2,088 MiB | 1,512 MiB |
| Peak allocated | 5,375 MiB | 5,375 MiB |
| Peak reserved | 6,266 MiB | 6,474 MiB |
| Free dedicated CUDA memory (reported) | 2,553 MiB | 2,332 MiB |
| Host RAM (reported) | 21.94 GiB | 21.65 GiB |

Candidate retained 264–288 MiB; activation traffic fell by 576 MiB (27.6%). Peak reserved rose 208 MiB and reported free memory fell 221 MiB. Aggregate median time was effectively unchanged (~0.03% slower); earlier summary reported opposing paired changes (+1.65% and -1.75%), so the apparent direction was not repeatable. No meaningful improvement or basis to lower memory allowances. The compact result ZIP was reported at ~87 KiB; raw gradients were designed to stay local. Numerical/optimizer parity is not independently verified in this closeout; no exact parity claim is made.

## Engineering conclusion and reuse

Both experiments reduced a targeted transfer volume but did not accelerate this measured batch-1 Global Replay workload. Copy bytes are not a reliable proxy for wall-clock improvement; overlapping work, synchronization and allocation behavior matter. Keep existing CPU activation snapshots and the established H2D weight-swap path as production baseline. No new qualification of INT8, Selective, larger batches, other GPUs or alternative activation-offload designs follows from these results. Do not proceed to those additional arms solely on the basis of this failed gate.

The one-click matched queue, external telemetry, compact export, explicit missing-evidence manifest and local gradient/optimizer comparison are independently useful research tooling. Preserve their exact source via the archive tags; do not import the experiment-specific queue or altered driver into production merely to keep them. Future experiments may reuse the harness after review and adaptation. Keep the raw local result archives separate from Git. No code merge, branch deletion or new test execution was performed in this documentation pass.
