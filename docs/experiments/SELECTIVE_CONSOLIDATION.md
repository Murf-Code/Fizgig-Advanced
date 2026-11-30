# Selective Global Replay — consolidation register

2026-11-30. Canonical active development branch: `research/selective-global-replay`. Started at the latest optimizer-support snapshot `caba6aee2e41840d37c6642f99518b9a45acc297`. This is a documentation and branch-ownership consolidation, not a validated runtime merge.

## Source refs

| Source | Frozen revision | Disposition |
|---|---|---|
| test/global-replay-comparison | a23844c4e73c0d18fbf5c7789cbe4f076d2a9767 | Historical baseline and 5A–5D protocols copied into this branch; old replay benchmark harness retained at source. |
| test/selective-movement-forks | 165ccabcd5343453197f6f70a50189aee450f0ab | Closed movement-matched research, all 11 Selective experiment documents copied; historical harness stays at source. |
| archive/selective-global-replay-7g1 | 165ccabcd5343453197f6f70a50189aee450f0ab | Identical to movement-forks at consolidation; keep frozen. |
| test/selective-optimizer-support | caba6aee2e41840d37c6642f99518b9a45acc297 | Base of new branch; preserves multi-optimizer compatibility, pair compensation, existing/Astra scoring and accelerated score shadow diagnostic. |

No old refs deleted or rewritten. Treat original test branches as historical sources rather than locations for new work. Preserve exact experiment commits and user-side evidence; no raw data imported.

## Reading order and decisions

- [Closed Muon research and negative findings](SELECTIVE_RESEARCH_CLOSEOUT.md), [7G.1](SELECTIVE_DYNAMIC_7G1.md), [5D short retest](GLOBAL_REPLAY_SHORT_RETEST.md).
- [Effective scoring](SELECTIVE_EFFECTIVE_SCORE.md), [paired compensation](SELECTIVE_PAIR_COMPENSATION.md), [acceleration](SELECTIVE_EFFECTIVE_ACCELERATION.md), [speed shadow](SELECTIVE_EFFECTIVE_SPEED_SHADOW.md).
- [Shared ledger](../../RESEARCH_STATUS.md) and [compensation implementation notes](../SELECTIVE_COMPENSATION.md).

Do not restart closed movement sweeps, static importance ranking, attenuation, or exact matching solvers absent materially new evidence. Existing and original Astra selectors remain finalists. Keep the original Astra path in control until accelerated shadow term/score/observability/mask parity and real cost have been verified. Original Astra already has GPU pilot evidence; acceleration does not yet have recovered real-gradient results. Keep native optimizer baselines and per-family compensation semantics; preserve inactive state and reactivation. Exclude Prodigy and defer Automagic from current testing as directed. Coordinate Vesper-ME (TSD-ME plus accelerated Astra candidate) with matrix/ME branch; do not import older SOAP variants over newer optimizer work. No default or production changes.

## Remaining integration gate

All three non-archived source branches diverged. Global comparison and movement-forks share an older ancestor and overlap in trainer, replay reporting, server and UI. Optimizer-support also diverges from WIP. Do not blindly merge or restore entire older trainer/UI files. Reconcile against current WIP, preserving validated newer code and optimizer semantics. Port only still-needed replay harness and test coverage after reviewing differences; retain obsolete experiments at their immutable commits. Run relevant CPU regression suites and JS checks; then targeted GPU state/reactivation, probe and resume validation. No runtime consolidation or new CPU/CUDA tests were performed in this documentation pass. Old refs remain recoverable until integration is confirmed.

## WIP source integration (2026-11-30)

The subsequent merge combines WIP f4856753ba573951db238b2d9cff7dd101083d7b with Selective 0b3631e3ab25cd971fceeff9d7987f1615df1d47. The earlier pending source-sync status above is superseded for this pinned revision. Current CPU checks: `.github/workflows/selective-consolidated-cpu.yml`. Historical reproduction: `.github/workflows/selective-historical-cpu.yml` (manual run; checks out exact original revisions in independent jobs). The old GPU/UI harness is deliberately not inserted into modern trainer paths. WIP's ME Global Replay restrictions remain. Active Vesper-ME testing belongs to the matrix branch per user correction. This is source integration, not runtime/GPU qualification.
