# Current WIP maintenance and integration status

Updated 2026-12-05 after PR #11 merge. Canonical development branch: `WIP`; production/default: `fizgig-advanced`. This is the current-status entry point, not a rewrite of historical research or an assertion of live CI state. Recheck GitHub before future changes. See [research ledger](../../RESEARCH_STATUS.md), [archive index](README.md), [agent policy](../../AGENTS.md) and [UI maintenance history](../LAYERED_TRAINING_UX.md).

## Current maintenance scope
The user clarified that the feature-preservation rule applies to current bug testing and optimization: do not remove existing capabilities or UI controls incidentally. Intentional, separately requested or approved design simplifications are still allowed. Keep behavior, compatibility and research decisions intact when performing maintenance. Small tested fixes may go directly to the active branch; substantial updates use PRs.

## Integrated work and evidence
| Work | WIP integration | Verified checks and limitations |
| --- | --- | --- |
| VRAM visualizer [PR #10](https://github.com/Murf-Code/Fizgig-Advanced/pull/10) | d3990646 | 4/4 PR workflows passed ([Checks](https://github.com/Murf-Code/Fizgig-Advanced/actions/runs/47560055308)); original reported 1,344 arithmetic + 360 synthetic optimizer scenarios, not independently rerun here. Live CUDA memory and browser visuals unverified. |
| Training form and metadata optimization | eaa17b41 | 2/2 observed push workflows passed ([Checks](https://github.com/Murf-Code/Fizgig-Advanced/actions/runs/47561565305)); original reported 1,024 JS differential cases and one rather than 128 group queries in a synthetic fixture. Bounded 4,096-entry cache. No measured end-to-end speedup. |
| Conservative maintenance [PR #12](https://github.com/Murf-Code/Fizgig-Advanced/pull/12) | daa2bc5a | 4/4 PR workflows passed ([Checks](https://github.com/Murf-Code/Fizgig-Advanced/actions/runs/47562515536)). Preserve async ordering/cancellation, GPU/file-aware planner keys, bounded caches, request-local history inventory, and resume compatibility. Desktop and CUDA verification pending. |
| Durable settings [PR #11](https://github.com/Murf-Code/Fizgig-Advanced/pull/11) | [163ee37e](https://github.com/Murf-Code/Fizgig-Advanced/commit/163ee37e4c6ec802e75d44db00617e238b6f28b3) | Head a7a3cc2d was synchronized with WIP 155c2a46; all four PR workflows passed. [Actual CI log](https://github.com/Murf-Code/Fizgig-Advanced/actions/runs/47564281303/job/145812391751): `python -m pytest -q checks/test_durable_user_data.py`, 15 passed in 0.23s. WIP post-merge workflows have been triggered; final results were not yet established at this documentation update. |

Durable persistence covers preferences, training settings and folder selection, last-used data, training presets, Repair Studio setups, queue, run history, legacy migration and model-download preference updates. Flush/fsync before atomic replace; retain three distinct validated backup generations, recover silently with console diagnostics, preserve corrupt bytes, and avoid consuming backups on unchanged saves. Queue restart-held policy retained. No UI recovery notification. Cannot restore previously overwritten data retroactively; physical Windows power-loss behavior remains unverified.

## Pending integrations and branch cleanup
- [PR #13](https://github.com/Murf-Code/Fizgig-Advanced/pull/13), source `fizgig-wip` at 196baaad: still open and conflicting; reconcile onto post-PR11 WIP and rerun integrated checks. Preserve configurable Vesper-ME starting LR (.005 recommended), optional epoch Adaptive LR and resume controller state, graph placeholder ASCII/pigeon design and direction, stop continuity and faster history loading. These are not yet canonical WIP features.
- Nine branches observed before this documentation update. Keep `WIP`, `fizgig-advanced`, `research/krea2-hybrid-int4`, `research/polora-kernel-efficiency`, `research/selective-global-replay` and unfinished `experiment/constellation-revamp`.
- `fix/wip-durable-settings` is merged and can be retired after confirming branch head ancestry. `fizgig-wip` stays until PR #13 is integrated. Check legacy automation dependencies before retiring `master`.
- Six already retired branches are listed in the archive index. Samples refresh is a [preserved plan](../SAMPLES_REFRESH_PLAN.md), not an implemented feature.
- Keep the 85 archived research snapshots immutable; historical references are not live feature status. Do not reopen settled research without evidence or approval.

## Deferred optimization proposals
Shared memory-planner scheduling, broader incremental DOM updates, persistent run-history indexing, cache-policy recalibration, training-kernel changes and major app.js/server.py decomposition require separate review/evidence rather than speculative maintenance edits. No new feature or research code is authorized by this note.
