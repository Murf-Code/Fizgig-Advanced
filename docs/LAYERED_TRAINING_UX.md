# Layered Training workspace — experimental UI

Base: WIP `9dac2c2b490ec8e3022483cf1b8e08d3244823ca`. Scope: Training tab only; existing right sidebar and backend are untouched.

## Control inventory / placement

| Existing schema section | Home |
|---|---|
| Model, output and presets | Settings, model/output cards |
| Training parameters, edit pairs, slider, fine-tune | Settings, expanded applicable cards |
| Memory & Precision | Settings, existing precision/swap controls and real VRAM / optimizer / system RAM estimator |
| Optimizer | Settings, expanded optimizer card with contextual advanced controls |
| Other Options | Settings, searchable card |
| Masked training, caption shuffle & dropout, Subjects, other model-specific extras | Settings, searchable cards; existing conditional visibility |
| Timestep spread | Settings, existing Training Step Distribution graph beside its control |
| Start, Add to queue, saved presets, preflight/download/warnings | Settings / shared status area |
| Existing run, loss, per-image loss, training maps, live slider prompts, run actions, queue, run summary, checkpoints, previews, console | Training leaf; original elements and handlers |

No schema row or value is replaced. The existing renderSections/renderRow/renderPlaced pipeline is retained; dynamic sections and placed controls keep their original ownership. Settings search respects server visibility and opens nested folds/advanced controls. Settings is initially forward; explicit launch success and existing sidebar Run shortcut bring Training forward. Both leaves stay mounted; inactive leaf is inert. Existing context and resume rules are authoritative. Reduced motion and small screens have non-overlapping fallback.

## Verification checklist

- [ ] Browser: Krea 2 and all model families, switch presets, compare every visible control and placed setting against WIP.
- [ ] Change rank/precision/swap/optimizer and timestep settings: real planner and distribution update.
- [ ] Ctrl+K, search, focus, nested folds, conditional controls, keyboard navigation, reduced motion, narrow desktop and mobile.
- [ ] Start failure/warning/download stays visible; successful start opens Training; pause/save/resume/stop/queue/continue, checkpoint and preview controls work.
- [ ] Settings retain values and scroll position when flipping leaves; job context lock still works; loss chart and live log continue polling.
- [ ] Right sidebar and other tabs are unchanged; test local WebView2 and browser.

Initial implementation validated by whole-file JavaScript parsing and static original-ID inventory. `checks/test_layered_training_workspace.cjs` verifies placement of all original IDs, initial leaf, focus, scroll restoration, and retention of state. A branch-specific Node-only workflow also runs the existing VRAM and timestep UI regressions. Interactive browser and trainer checks still required before merging.

## Information motion

Inspired by the supplied partnership-dashboard animation: visible-only staggered bar entrance, progressive loss reveal, compact circular run-progress indicator, eased VRAM geometry and progress updates, stable metric tiles and one-time summary/log entrances. The exact figures, chart axes, sampler distribution and memory planner remain authoritative. Numeric updates use a brief emphasis rather than inventing intermediate loss or memory measurements. The live chart avoids replacing focused/hovered controls and skips identical payloads; its old ResizeObserver is disconnected when replaced. Reduced motion disables motion. No sidebar styling or trainer code changed.

## Loss graph UX

Training leaf only: short clickable legend chips for all available series, a small anchored glass-style settings disclosure for smoothing/log scale/outlier clipping, and separate metric cards for latest step loss, smoothed loss, lowest epoch mean, validation and LR. Validation groups retain exact readouts and their existing offset trends. Raw/smoothed visibility is an additional presentation preference, not a change to axis mathematics. Existing historical chart layout and numerical calculations remain unchanged. Settings close on outside click or Escape; live redraw defers while options are open or controls are being used. No new popup elsewhere.

## Compact desktop workspace (Bento v2)
The actual schema controls are moved, never duplicated, into identity, parameters, learning, memory and timestep cards. Original section ownership is recorded for conditional visibility and search. Every remaining schema row lives in the expandable More settings area, including output directory, checkpoint cadence, advanced optimizer parameters, additional model options and extras. This targets a one-screen default view at typical desktop sizes without hiding planner warnings or forcing small text; more settings, large notices and narrow windows can scroll naturally. The complete exposed rear-leaf strip is a single native button. Search opens collapsed sections, scrolls to the original control, focuses it and pulses the outline three times. No training backend or sidebar changes.

Monitoring also keeps run controls and the live chart above a row of optional log, summary, checkpoint and preview disclosures. Opening a detail expands it in place; no pause/stop popup or new confirmation behavior. Non-warning duplicate memory readouts are available under the existing Launch & memory details; capacity, spill, planner selection and actual warnings remain visible. The one-screen target is responsive, not a fixed-height clip.

## Training & model popup
The remaining model-specific and advanced training controls move from the folder row into a native dialog launched from the Optimizer & learning rate card. Core fields, model selection and presets remain visible in Setup. Data & captions, Optimizer & memory, and Files & metadata remain file-folder disclosures. The dialog contains the original schema cards inside the Training form, so conditional visibility, value persistence, search reveal, and context locking retain their existing paths. Done, Escape and backdrop dismissal close the dialog without resetting edits. Browser/WebView2 visual verification remains required.

Expanded graph popups use a centered 65% viewport width and height on normal desktop windows, rather than nearly full-window coverage. A 520px width and 360px height floor (capped to the available viewport with 12px edge clearance) preserves usability on smaller windows. Graph layout and data are unchanged.

The Training & model dialog uses the same 65% viewport sizing policy with the small-window floors and edge clearance, additionally capped at 820px wide and 850px high. Its height follows its contents up to that limit; only the settings body scrolls, leaving Done visible. It does not expand merely to fill the available height.

Category graphs now use equal-width, equal-height 2-column tracks with a shared responsive plot height, falling back to one column in narrow windows. Validation switches live in the card heading rather than creating a wide card. All category SVGs redraw from measured plot dimensions on resize, including after a hidden disclosure becomes visible; observers are disconnected during graph replacement/disposal. Optional optimizer-specific graphs retain their own equally sized tile. The combined chart and popup sizing are unchanged.

The Training run header is compact: name and status share a line, the original flat progress bar has a percentage at its right, empty stage notes collapse, and the loss header has no separate instructional subtitle. The original run-bar status colors and width transitions remain; per-visit progress entrance now animates the flat fill without modifying its real width. Sidebar and historical chart layouts are unchanged.

The compact run header now places the name, flat progress bar, percentage, and run status on the same horizontal line; very narrow Training leaves place the progress bar on a second line for readability.

The combined training graph no longer displays idle instructional text; its step inspector appears only while inspecting data. Validation group values and sampling metadata share one wrapping horizontal summary row.

Start Training and Add to queue now live with Pause, Resume and Stop in the shared top control bar, outside both leaves. Existing IDs, click handlers, job-context checks and button-state logic are preserved; the former setup footer and redundant monitor subtitle are removed.

The shared sidebar Queue card uses a compact selected-run button, a single paused badge when the queue is empty, no empty list spacing, and a full-width Manage queue action. Selected menu rows are marked with a check; full run names and view status remain accessible. Polling avoids rebuilding an unchanged selector. Queue visibility, switching, editing and hold/start behavior remain unchanged.

Queue run names and dropdown labels remain single-line at every sidebar width, truncating with an ellipsis when necessary. Full run names remain accessible via hover titles and the underlying accessible button text.

System RAM now uses the authoritative additional launch budget and reconciles it against the physical available/usable RAM snapshot. Current unavailable RAM, modeled phase peak, separate safety margin and post-budget available memory are distinguished; individual phases and engineering allowances live in an optional detail disclosure. Partial storage estimates never claim a complete peak. No host launch policy or Auto selection math was changed; real incremental per-phase host measurements are still uncalibrated.

The colored VRAM / Optimizer / System RAM visualizer is mounted directly and exactly once in the core Memory & precision card, independently of the optimizer argument schema and folder visibility. On wide layouts it occupies the central column; on stacked layouts it precedes the optional text summary. The existing colored capacity bar, palette, legend, overflow and planner math are unchanged. The active memory view remains a user choice.

The Training & model launcher is now a prominent full-width settings entry at the top of Optimizer & learning rate, with a gear, navigation chevron, and count of applicable additional schema fields. The count follows model visibility. The existing native popup, compact size, search routing and context locks are unchanged.

## Fresh training feedback (WIP, 2026-12-05)
A fresh run opens the live console once and keeps the user's chosen detail tab thereafter. The console stays above the graphs so loading real data cannot move the log down the page. Scroll up to inspect older output; Jump to latest restores follow mode. The log tab signals live/new output and failed runs. Waiting graph shells use the original pigeon startup GIF, real trainer stage and progress notes, no fabricated values, and reduced-motion styling. The combined graph replaces its shell when the existing renderer has at least two valid points; empty validation/epoch panels remain labelled until measured values arrive. Optional per-image loss waits for its own recorded data. Loss polling is scoped to the run identity so a slow previous-run response cannot replace fresh graphs. CPU/JS and interactive browser checks remain distinct from native desktop verification.

The idle Training leaf now also reserves the combined and four category graph frames, with static Ready to train / No training data yet messages. The animated pigeon appears only while a run is preparing; no live status or simulated readings are shown when idle. Browser regression exercises idle, startup, failure and return to idle.


## Maintenance — 2026-12-05
Training form refresh now indexes schema rows once (first matching definition wins) and evaluates each DOM group's visibility once using the same hidden-key set. Isolated JavaScript differential checks cover 1,024 schema/group scenarios; a 128-row synthetic group needs one group query rather than 128. No change to planner estimates, force rules, disabled choices, saved values, optimizer or graph arithmetic. Output/checkpoint discovery now shares a bounded 4,096-entry metadata-only header cache keyed by file identity, size and nanosecond modification/change times; failures are not cached. Output listing resolves folders once and reuses its stat snapshots. Added CPU regressions for replacement, deletion, truncated headers and folder discovery; The two push workflows at eaa17b41 passed, and all four later integrated PR #12 workflows passed. Native desktop timing still requires verification. No claim of a measured end-to-end speedup.


## Conservative WIP maintenance audit — 2026-12-05
Base eaa17b41; audit branch `audit/wip-conservative-maintenance`. Retain existing features, settings, presets, checkpoint formats, training mathematics and UI layout. Fix out-of-order run/stats responses, stale checkpoint/gallery/output/history requests, overlapping scheduled run/stat polling (with abort after 30 seconds), same-name gallery folder identity, and redundant checkpoint redraws. Scheduled ticks may skip while the previous tick is in flight; explicit user-action refreshes are not coalesced. Batch/preview cache identity includes selected device, input-file revisions and run lifecycle; bounded completed cache and invalid numerical guards do not change planner formulas. Checkpoint header caching compares path snapshots separately from descriptor snapshots for Windows compatibility; invalid or changing headers are not cached. History shares output-directory listings only within one list request; actual Continue/Resume still discovers and validates fresh state, including .previous backups. Per-image loss ownership stats each distinct log once and tolerates disappearing logs. Added deterministic JavaScript ordering/cancellation tests (passed in isolated JS harness) and Python regressions for cache identity, metadata revision, malformed inputs, history scan parity and resume safety; mandatory CI now selects memory-preview regressions. All four PR #12 CI workflows passed at adf1cb54 before merge into WIP at daa2bc5a. Native interactive Windows/WebView2 and CUDA remain unverified. Do not claim wall-clock speedup. PR #11 was subsequently merged after all four integrated PR checks passed; its actual CI log confirms 15/15 durable settings regressions. See [current maintenance status](memory-bank/MAINTENANCE_STATUS.md). Higher-risk work (shared planner worker scheduling, broad DOM reconciliation, persistent cross-process history cache, fine-tune planner cache policy) requires further design and evidence; no features removed or research decisions reversed.

## VRAM visualizer audit — 2026-12-05 (PR #10)
Merged into WIP at [`d3990646`](https://github.com/Murf-Code/Fizgig-Advanced/commit/d3990646ff685ae70c4e83a67eb9e38c2393e). Correct contradictory telemetry, modeled peak fallback when breakdown is incomplete, stale post-run estimates, startup planner execution, obsolete reduction actions during recalculation, failed poll recovery, invalid/nonfinite megapixel settings, zero-rank fallback, header-only optimizer estimates without CUDA, and an undefined test variable. The original audit reported 1,344 capacity arithmetic cases and 360 synthetic optimizer rendering scenarios using repository JS functions with V8 adapters (1,704 total). Coverage included 8/12/16/24/48 GB and unknown capacities, ranks 4/16/32/64/128, 18 optimizer selections including custom, memory pressure, missing/contradictory telemetry, incomplete/signed breakdowns, pending/unavailable states, navigation, and lifecycle. These historical scenario counts are from the audit report, not a new reproduction or measured CUDA memory. All four [PR checks](https://github.com/Murf-Code/Fizgig-Advanced/actions/runs/47560055308) passed; no live CUDA memory or interactive desktop verification claimed. Preserve planner admission rules and optimizer/training mathematics.

## Canonical development branch and reconciliation — 2026-12-05
The historical WIP name refers to the same development line now maintained only as `fizgig-wip`. PR #13 integrated the parallel branch's original ASCII pigeon and signal fields, seamless graph placeholders, Stop acknowledgement and progressive history details alongside PRs #10–#12. All integrated PR and migration workflows passed. The original graph renderer and style.css were byte-identical at migration; see [maintenance status](memory-bank/MAINTENANCE_STATUS.md) for evidence and remaining native desktop/CUDA limitations.
