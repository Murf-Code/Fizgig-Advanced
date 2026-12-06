# Consolidated memory bank — 2026-12-05

Canonical repository and development branch: `Murf-Code/Fizgig-Advanced` / `fizgig-wip`. Historical WIP references denote the former name; do not create or target the generic WIP branch. Current instructions: [AGENTS.md](../../AGENTS.md). Current cross-branch decisions: [RESEARCH_STATUS.md](../../RESEARCH_STATUS.md). Current integration, maintenance and CI: [MAINTENANCE_STATUS.md](MAINTENANCE_STATUS.md).

**Standing user instruction (2026-12-05):** Make requested implementation changes, bug fixes, UI work, optimizations, maintenance, audit fixes and research work directly on `fizgig-wip` by default. Do not create a new branch or pull request unless the user explicitly requests that action. Size, complexity, risk, experimental scope, CI, review, prior workflows and previous branch/PR approvals are not permission to create another branch or PR. If the user explicitly specifies an existing branch, work there; do not create another branch or PR without a separate explicit request. Preserve appropriate testing, independent review, regression safeguards and production release approval. If direct work is blocked, report the blocker rather than silently substituting a branch/PR workflow. Historical research branch assignments and PR records are evidence, not standing authorization for new branches or PRs.

These are **documentation-only, immutable source snapshots** copied from the named commits before branch cleanup. They preserve experimental protocols, failed results, measured evidence, caveats, and design decisions; they do not indicate that the corresponding code, tools, manifests, datasets, or models were merged into WIP. Historical branch names, commands, old eligibility rules and release gates are evidence of their original revision, not current instructions. Read the current `fizgig-wip` implementation and ledger before applying them. Links in archived documents may refer to research-only files; use the pinned original tree for those files. Retain the live research branches and Constellation; no research implementation is imported here.

## Source snapshots

### research/krea2-hybrid-int4

Original commit: [b41c5be5](https://github.com/Murf-Code/Fizgig-Advanced/tree/b41c5be577067c599a74acaea84bd0f2c957b54f). 37 exact Markdown files copied.

- [RESEARCH_STATUS.md](hybrid-int4/RESEARCH_STATUS.md)
- [docs/RELEASE_NOTES_KREA2_COMPRESSION_DRAFT.md](hybrid-int4/docs/RELEASE_NOTES_KREA2_COMPRESSION_DRAFT.md)
- [scripts/research/krea2_littlebit/BINARY_JOINT_REVISIT.md](hybrid-int4/scripts/research/krea2_littlebit/BINARY_JOINT_REVISIT.md)
- [scripts/research/krea2_littlebit/BINARY_QAT_REVISIT.md](hybrid-int4/scripts/research/krea2_littlebit/BINARY_QAT_REVISIT.md)
- [scripts/research/krea2_littlebit/BINARY_RANK_REVISIT.md](hybrid-int4/scripts/research/krea2_littlebit/BINARY_RANK_REVISIT.md)
- [scripts/research/krea2_littlebit/COMPRESSION_CLOSEOUT.md](hybrid-int4/scripts/research/krea2_littlebit/COMPRESSION_CLOSEOUT.md)
- [scripts/research/krea2_littlebit/HETEROGENEOUS_COMPRESSION.md](hybrid-int4/scripts/research/krea2_littlebit/HETEROGENEOUS_COMPRESSION.md)
- [scripts/research/krea2_littlebit/LB2_BUDGET_SWEEP.md](hybrid-int4/scripts/research/krea2_littlebit/LB2_BUDGET_SWEEP.md)
- [scripts/research/krea2_littlebit/LB2_FIXED_BUDGET_CONTINUATION.md](hybrid-int4/scripts/research/krea2_littlebit/LB2_FIXED_BUDGET_CONTINUATION.md)
- [scripts/research/krea2_littlebit/LB_F_STABILIZATION.md](hybrid-int4/scripts/research/krea2_littlebit/LB_F_STABILIZATION.md)
- [scripts/research/krea2_littlebit/LB_G_HYBRID.md](hybrid-int4/scripts/research/krea2_littlebit/LB_G_HYBRID.md)
- [scripts/research/krea2_littlebit/LB_H10_PROGRESSIVE.md](hybrid-int4/scripts/research/krea2_littlebit/LB_H10_PROGRESSIVE.md)
- [scripts/research/krea2_littlebit/LB_H3_CALIBRATION.md](hybrid-int4/scripts/research/krea2_littlebit/LB_H3_CALIBRATION.md)
- [scripts/research/krea2_littlebit/LB_H4_REPRESENTATION.md](hybrid-int4/scripts/research/krea2_littlebit/LB_H4_REPRESENTATION.md)
- [scripts/research/krea2_littlebit/LB_H5_BINARY_GEOMETRY.md](hybrid-int4/scripts/research/krea2_littlebit/LB_H5_BINARY_GEOMETRY.md)
- [scripts/research/krea2_littlebit/LB_H6_LATENT_SCALE.md](hybrid-int4/scripts/research/krea2_littlebit/LB_H6_LATENT_SCALE.md)
- [scripts/research/krea2_littlebit/LB_H7_CPU_PILOT.md](hybrid-int4/scripts/research/krea2_littlebit/LB_H7_CPU_PILOT.md)
- [scripts/research/krea2_littlebit/LB_H81_BLOCK_SIGN.md](hybrid-int4/scripts/research/krea2_littlebit/LB_H81_BLOCK_SIGN.md)
- [scripts/research/krea2_littlebit/LB_H89_COMBINED.md](hybrid-int4/scripts/research/krea2_littlebit/LB_H89_COMBINED.md)
- [scripts/research/krea2_littlebit/LB_H8_CPU_PILOT.md](hybrid-int4/scripts/research/krea2_littlebit/LB_H8_CPU_PILOT.md)
- [scripts/research/krea2_littlebit/LB_H9_CPU_PILOT.md](hybrid-int4/scripts/research/krea2_littlebit/LB_H9_CPU_PILOT.md)
- [scripts/research/krea2_littlebit/LB_H_CONVERGENCE.md](hybrid-int4/scripts/research/krea2_littlebit/LB_H_CONVERGENCE.md)
- [scripts/research/krea2_littlebit/MIXED_FACTOR_REVISIT.md](hybrid-int4/scripts/research/krea2_littlebit/MIXED_FACTOR_REVISIT.md)
- [scripts/research/krea2_littlebit/PACKED_SPEED_SCREEN.md](hybrid-int4/scripts/research/krea2_littlebit/PACKED_SPEED_SCREEN.md)
- [scripts/research/krea2_littlebit/PEER_REVIEW_V4.md](hybrid-int4/scripts/research/krea2_littlebit/PEER_REVIEW_V4.md)
- [scripts/research/krea2_littlebit/Q4_EXECUTION.md](hybrid-int4/scripts/research/krea2_littlebit/Q4_EXECUTION.md)
- [scripts/research/krea2_littlebit/Q4_PORTABLE_LORA_PHASE11.md](hybrid-int4/scripts/research/krea2_littlebit/Q4_PORTABLE_LORA_PHASE11.md)
- [scripts/research/krea2_littlebit/QH_1_FIXED_CODE_SCALES.md](hybrid-int4/scripts/research/krea2_littlebit/QH_1_FIXED_CODE_SCALES.md)
- [scripts/research/krea2_littlebit/QH_ALLOCATION.md](hybrid-int4/scripts/research/krea2_littlebit/QH_ALLOCATION.md)
- [scripts/research/krea2_littlebit/QH_COMBINED.md](hybrid-int4/scripts/research/krea2_littlebit/QH_COMBINED.md)
- [scripts/research/krea2_littlebit/QH_FIXED_FORMAT_REFIT.md](hybrid-int4/scripts/research/krea2_littlebit/QH_FIXED_FORMAT_REFIT.md)
- [scripts/research/krea2_littlebit/QH_PACKED_RUNTIME.md](hybrid-int4/scripts/research/krea2_littlebit/QH_PACKED_RUNTIME.md)
- [scripts/research/krea2_littlebit/QH_Q4_OVERLAY.md](hybrid-int4/scripts/research/krea2_littlebit/QH_Q4_OVERLAY.md)
- [scripts/research/krea2_littlebit/README.md](hybrid-int4/scripts/research/krea2_littlebit/README.md)
- [scripts/research/krea2_littlebit/ROTATION_REUSE_CPU_FINDINGS.md](hybrid-int4/scripts/research/krea2_littlebit/ROTATION_REUSE_CPU_FINDINGS.md)
- [scripts/research/krea2_littlebit/SPEED_GATE.md](hybrid-int4/scripts/research/krea2_littlebit/SPEED_GATE.md)
- [scripts/research/krea2_littlebit/V6_KERNEL_BENCHMARK.md](hybrid-int4/scripts/research/krea2_littlebit/V6_KERNEL_BENCHMARK.md)

### research/polora-kernel-efficiency

Original commit: [7bb0dbfc](https://github.com/Murf-Code/Fizgig-Advanced/tree/7bb0dbfc02ae57be02420b11406efccfaeadd6e0). 22 exact Markdown files copied.

- [RESEARCH_STATUS.md](matrix/RESEARCH_STATUS.md)
- [docs/experiments/ADAM_INDEPENDENT_AUDIT.md](matrix/docs/experiments/ADAM_INDEPENDENT_AUDIT.md)
- [docs/experiments/ASYNC_ACTIVATION_OFFLOAD_20261127.md](matrix/docs/experiments/ASYNC_ACTIVATION_OFFLOAD_20261127.md)
- [docs/experiments/BACKWARD_OPTIMIZATION_SUITE_20261128.md](matrix/docs/experiments/BACKWARD_OPTIMIZATION_SUITE_20261128.md)
- [docs/experiments/BACKWARD_PEAK_PROFILE_20261128.md](matrix/docs/experiments/BACKWARD_PEAK_PROFILE_20261128.md)
- [docs/experiments/FIXED_BACKWARD_PROBE_20261127.md](matrix/docs/experiments/FIXED_BACKWARD_PROBE_20261127.md)
- [docs/experiments/LORA_MATRIX_GEOMETRY.md](matrix/docs/experiments/LORA_MATRIX_GEOMETRY.md)
- [docs/experiments/LOW_BIT_FACTOR_TRAINING.md](matrix/docs/experiments/LOW_BIT_FACTOR_TRAINING.md)
- [docs/experiments/MATRIX_GEOMETRY_REGISTER.md](matrix/docs/experiments/MATRIX_GEOMETRY_REGISTER.md)
- [docs/experiments/MATRIX_MEMORY_CPU_RESULTS_20261125.md](matrix/docs/experiments/MATRIX_MEMORY_CPU_RESULTS_20261125.md)
- [docs/experiments/MEMORY_ARCHITECTURE_GPU_PILOT_20261125.md](matrix/docs/experiments/MEMORY_ARCHITECTURE_GPU_PILOT_20261125.md)
- [docs/experiments/MEMORY_ARCHITECTURE_INTEGRATION.md](matrix/docs/experiments/MEMORY_ARCHITECTURE_INTEGRATION.md)
- [docs/experiments/MUON_ME_CUDA_GATE.md](matrix/docs/experiments/MUON_ME_CUDA_GATE.md)
- [docs/experiments/MUON_ME_CUDA_RESULTS_20261125.md](matrix/docs/experiments/MUON_ME_CUDA_RESULTS_20261125.md)
- [docs/experiments/MUON_ME_TRAINING_RESULTS_20261125.md](matrix/docs/experiments/MUON_ME_TRAINING_RESULTS_20261125.md)
- [docs/experiments/MUON_NUMERICAL_ISOLATION_CPU_20261127.md](matrix/docs/experiments/MUON_NUMERICAL_ISOLATION_CPU_20261127.md)
- [docs/experiments/MUON_SEVEN_RANK_CPU_20261127.md](matrix/docs/experiments/MUON_SEVEN_RANK_CPU_20261127.md)
- [docs/experiments/OPTIMIZER_ME_BRANCH_MAP.md](matrix/docs/experiments/OPTIMIZER_ME_BRANCH_MAP.md)
- [docs/experiments/POLORA_KERNEL_EFFICIENCY.md](matrix/docs/experiments/POLORA_KERNEL_EFFICIENCY.md)
- [docs/experiments/SOAP_CLOSEOUT.md](matrix/docs/experiments/SOAP_CLOSEOUT.md)
- [scripts/research/matrix_geometry/memory_cpu_stage1/README.md](matrix/scripts/research/matrix_geometry/memory_cpu_stage1/README.md)
- [scripts/research/matrix_geometry/memory_cpu_stage2/README.md](matrix/scripts/research/matrix_geometry/memory_cpu_stage2/README.md)

### research/selective-global-replay

Original commit: [9b21cfb1](https://github.com/Murf-Code/Fizgig-Advanced/tree/9b21cfb15767e87e6e3aecd842d297a1392a43c1). 25 exact Markdown files copied.

- [RESEARCH_STATUS.md](selective/RESEARCH_STATUS.md)
- [docs/SELECTIVE_COMPENSATION.md](selective/docs/SELECTIVE_COMPENSATION.md)
- [docs/experiments/GLOBAL_REPLAY_COMPARISON.md](selective/docs/experiments/GLOBAL_REPLAY_COMPARISON.md)
- [docs/experiments/GLOBAL_REPLAY_EXPERIMENT_5A.md](selective/docs/experiments/GLOBAL_REPLAY_EXPERIMENT_5A.md)
- [docs/experiments/GLOBAL_REPLAY_EXPERIMENT_5B.md](selective/docs/experiments/GLOBAL_REPLAY_EXPERIMENT_5B.md)
- [docs/experiments/GLOBAL_REPLAY_EXPERIMENT_5C.md](selective/docs/experiments/GLOBAL_REPLAY_EXPERIMENT_5C.md)
- [docs/experiments/GLOBAL_REPLAY_SHORT_RETEST.md](selective/docs/experiments/GLOBAL_REPLAY_SHORT_RETEST.md)
- [docs/experiments/SELECTIVE_CONSOLIDATION.md](selective/docs/experiments/SELECTIVE_CONSOLIDATION.md)
- [docs/experiments/SELECTIVE_DUAL_EVALUATION.md](selective/docs/experiments/SELECTIVE_DUAL_EVALUATION.md)
- [docs/experiments/SELECTIVE_DYNAMIC_7G1.md](selective/docs/experiments/SELECTIVE_DYNAMIC_7G1.md)
- [docs/experiments/SELECTIVE_EFFECTIVE_ACCELERATION.md](selective/docs/experiments/SELECTIVE_EFFECTIVE_ACCELERATION.md)
- [docs/experiments/SELECTIVE_EFFECTIVE_SCORE.md](selective/docs/experiments/SELECTIVE_EFFECTIVE_SCORE.md)
- [docs/experiments/SELECTIVE_EFFECTIVE_SPEED_SHADOW.md](selective/docs/experiments/SELECTIVE_EFFECTIVE_SPEED_SHADOW.md)
- [docs/experiments/SELECTIVE_FINAL_7G.md](selective/docs/experiments/SELECTIVE_FINAL_7G.md)
- [docs/experiments/SELECTIVE_HISTORICAL_REVERSION.md](selective/docs/experiments/SELECTIVE_HISTORICAL_REVERSION.md)
- [docs/experiments/SELECTIVE_JOINT_ATTENUATION.md](selective/docs/experiments/SELECTIVE_JOINT_ATTENUATION.md)
- [docs/experiments/SELECTIVE_MOVEMENT_FORKS.md](selective/docs/experiments/SELECTIVE_MOVEMENT_FORKS.md)
- [docs/experiments/SELECTIVE_MOVEMENT_PILOT.md](selective/docs/experiments/SELECTIVE_MOVEMENT_PILOT.md)
- [docs/experiments/SELECTIVE_MULTI_CHECKPOINT.md](selective/docs/experiments/SELECTIVE_MULTI_CHECKPOINT.md)
- [docs/experiments/SELECTIVE_NUMERICAL_ISOLATION.md](selective/docs/experiments/SELECTIVE_NUMERICAL_ISOLATION.md)
- [docs/experiments/SELECTIVE_PAIR_COMPENSATION.md](selective/docs/experiments/SELECTIVE_PAIR_COMPENSATION.md)
- [docs/experiments/SELECTIVE_PREDICTOR_VERIFICATION.md](selective/docs/experiments/SELECTIVE_PREDICTOR_VERIFICATION.md)
- [docs/experiments/SELECTIVE_RESEARCH_CLOSEOUT.md](selective/docs/experiments/SELECTIVE_RESEARCH_CLOSEOUT.md)
- [docs/experiments/SELECTIVE_SOL_RELEASE_GATE_20261130.md](selective/docs/experiments/SELECTIVE_SOL_RELEASE_GATE_20261130.md)
- [docs/experiments/VESPER_ME_INTEGRATION.md](selective/docs/experiments/VESPER_ME_INTEGRATION.md)

### fizgig-wip

Original commit: [196baaad](https://github.com/Murf-Code/Fizgig-Advanced/tree/196baaad123b88fa05f6f96537253e3f79beb27c). 1 exact Markdown files copied.

- [docs/OPTIMIZER_ME_UI.md](parallel-wip/docs/OPTIMIZER_ME_UI.md)

## Integration / branch-cleanup handoff

- `fix/wip-vram-audit`, `test/layered-training-ux`, `test/refined-int4-download`, and `audit/wip-conservative-maintenance` are ancestral to `fizgig-wip`. Their code and documentation remain in its history (PRs #10, #9, #8, #12).
- `test/adam-gpu-approved` is ancestral to `research/polora-kernel-efficiency`; preserve its approved research pin 601329c750006f4371ddfcfc84b31d95f4f98802.
- `test/sample-refresh`: the complete [Samples refresh plan](../SAMPLES_REFRESH_PLAN.md) was copied to WIP; its two Phase16/planning ledger paragraphs were already present in the development ledger. No sample refresh feature code was implemented. Preserve native previews, fixed comparisons, previous samples and user design review.
- `fizgig-wip` formerly contained eight unique commits. [PR #13](https://github.com/Murf-Code/Fizgig-Advanced/pull/13) reconciled them against WIP and merged at `85b2a936` after all four integrated PR workflows passed. The requested Vesper LR policy, waiting graph ASCII/pigeon, stop-dashboard continuity, faster history load and animation reversal are now in `fizgig-wip`. The exact historical source optimizer note is archived above. `fizgig-wip` is the canonical successor to the legacy `WIP` name, not a second development branch.
- `fix/wip-durable-settings`: [PR #11](https://github.com/Murf-Code/Fizgig-Advanced/pull/11) merged into WIP at [`163ee37e`](https://github.com/Murf-Code/Fizgig-Advanced/commit/163ee37e4c6ec802e75d44db00617e238b6f28b3) after resolving conflicts and passing all four integrated PR workflows. Durable JSON, recovery without UI notification, three rotating valid backups and regression coverage retained. [CI log](https://github.com/Murf-Code/Fizgig-Advanced/actions/runs/47564281303/job/145812391751) confirms 15/15 tests. Actual power-loss recovery on Windows remains unverified. All four WIP post-merge workflows subsequently passed.
- `fizgig-advanced` remains production/default; its research ledger sections were already present in WIP. `master` has no unique commits relative to `fizgig-wip` as of the migration audit. The initial documentation consolidation made no branch deletions or production changes. The user subsequently deleted `fix/wip-vram-audit`, `audit/wip-conservative-maintenance`, `test/layered-training-ux`, `test/refined-int4-download`, `test/adam-gpu-approved`, `test/sample-refresh`, `fix/wip-durable-settings`, and the obsolete `WIP` ref. Their preserved history and plans remain available.
- `experiment/constellation-revamp` is unfinished and stays isolated; comparison against WIP found no unique Markdown changes. Preserve its source, not a speculative feature merge.

- Canonical-name migration at `fb43ade` preserved the full old WIP history; all six migration CI workflows passed. The user subsequently removed the redundant `WIP` remote ref, verified absent in the GitHub branch list. Continue development solely on `Murf-Code/Fizgig-Advanced` / `fizgig-wip`; no new code was imported or rolled back during the rename. See [maintenance status](MAINTENANCE_STATUS.md#canonical-branch-migration--2026-12-05) for the comparison and audit evidence.

### Global Replay transfer research closeout — 2026-12-05

- [4070 Ti final-hidden and bounded eight-block residency results, source pins and limitations](REPLAY_TRANSFER_CLOSEOUT_20261205.md). Both experiments were throughput-neutral and are closed; no production merge. Preserve the three exact source tips via archival tags before retiring the branch refs. Raw result ZIPs remain local.
