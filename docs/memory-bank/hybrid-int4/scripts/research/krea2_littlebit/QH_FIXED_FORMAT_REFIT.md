# QH fixed-format refit — phase 1 (2026-12-01)

User direction: lower error, keep current speed/VRAM/storage; Q4 and 3-bit Q2/Q4 hybrid travel together. Sol's independent fixed-format recommendation at acc40a2. No direct GEMM, W4A8, LittleBit-1/2, hybrid mask search, or execution layout changes in this phase.

## Immutable controls

Pin runtime acc40a2eb5f7348457b128687e53102e10c76a61, original raw BF16 and saved Q4 execution v2 / original overlay3 archives (record full file hashes before/after). Q4 execution SHA256 0be68c95bc2d1c89cc4ead92189dd62d2111f44c08cc6900bb14cde187b3164f, raw SHA256 f99bb0ff8e362b77342bc4994e0c50906fe7ef7074864b181b7d48d2fa6d03d7. Hybrid hash must be verified from its preparation sidecar, not inferred. Q4 26 swaps 8.656 s vs matched INT8 8.335; Q4 22 swaps 8.915, allocator savings 740 MiB vs INT8 22; INT8 22 timing confounded by transient pressure. Q4 26 near parity, not 8.12 s absolute target. Hybrid proxy 1.106x INT8 narrowly missed gate and lacks full-model qualification. Do not use Q4's qualification for hybrid.

## Prespecified design

Twelve projections: blocks 0,14,27 × attn.wk, attn.wo, mlp.up, mlp.down. Mark the three historically task-tuned hybrid matrices (K at 0/14, MLP up at 0); remaining nine weight-only controls. For each format: unchanged saved control; fixed-code BF16 scale-only; one deterministic legal code sweep after scale fit and one scale refit. Fit scales first, enable sweep only as a second arm. Fixed H64, group64, Q4 q-7 (15 reserved), Q2 2q-3, original hybrid 16x64 tile mask. No weights beyond codes/scales may change. Actual BF16 scale/product rounding guarded against direct objective. No new runtime code.

Use raw BF16 teacher Z=W*R, aligned raw BF16 teacher activation X*R and output cotangent G, E=D-Z, with D actual BF16 decoded. J = .20 relative squared weight error + .40 relative squared forward error + .40 relative squared input-gradient error. Weight source clusters equally, each predeclared timestep stratum equally, pool energy within stratum. For full source × stratum coverage normalize weighted row panels by per-stratum teacher energy; reject missing coverage. Fit, selection and sealed confirmation grouped by original image or near-duplicate cluster. Repeated crops/captions/noise draws cannot cross splits. Historical INT8 capture bank is not independent teacher data. Record source/caption/noise/timestep and provenance, capture hashes and split membership before fitting. Capture on actual raw BF16 path, no silent fallback to INT8. Fix prompts and seeds; no adapter update contaminating teacher trajectory.

## Promotion criteria (proposed pre-registration, no measured gain)

- Selection chooses one finalist per format; scale-only retained unless code sweep gives clear incremental selection benefit. Confirm on sealed bank only once; mean J improvement equally over 12 projections >=5%, paired 95% source-cluster bootstrap CI excludes zero. Forward and backward pooled errors no worse; reject >2% relative component regression in any projection family or timestep stratum. No retry/tuning on confirmation.
- Per-projection same tensor bytes/dtypes, same inventory and execution schema, exact hybrid mask, valid finite decode; final full archive unchanged byte count and metadata schema, unchanged payloads copied byte-for-byte, provenance in sidecar. Verify canonical vs execution decode and actual BF16 forward/backward on withheld inputs. Never overwrite a control.
- Alternating paired short matched-input runs, same swaps/execution, candidate/control step-time ratio upper CI <=1.02; no repeated peak allocated/reserved increase, no persistent bytes/workspace increase or new shared/dedicated pressure. Hybrid baseline separately established.
- Portable LoRA short training versus own control, same seed/schedule, evaluate both adapters on raw BF16 and secondary stock INT8 with fixed holdout and samples. No material degradation. No promotion until all gates pass; retain controls if no gain.

## Implementation status

Phase 1: isolated CPU-first core fixed_format_refit.py (archive payload unpack/pack, explicit signed codebooks, existing matrix-free PCG reuse, BF16 rounded guard, deterministic joint-delta sweep, equal-stratum row normalization). Tests cover synthetic Q4/hybrid exact byte roundtrip, fixed mask/bytes, fit objective, legal codes, zero-scale leverage and overflow, stratum weighting. CI wired into compression CPU gate. Phase 1 is not a runnable real-model queue: raw BF16 capture/cluster manifest and sealed split collector, selection/bootstrap runner, independent CUDA action and portable quality validation are outstanding. Do not run historical INT8 bank as if it were fresh BF16. Large FP64 CPU workspace/compute requires real-shape budgeting and chunking before enabling a real run; no offline preparation or speed/quality claims yet. Archive publication hardening and low-memory guard are separate tasks; current execution runtime remains untouched.


## Phase 2: standalone capture and numerical screen (2026-12-01)

Phase 1 CPU gate passed (run 46652199134: 41 compression/replay/refit tests passed, one skip; 113 safety tests passed; CPU preflight passed). Phase 2 adds separate research-only CLIs; CPU tests pending. No UI or production training change.

### Capture plan

Use a fresh diverse dataset with at least 32 manually reviewed original-source/near-duplicate clusters, one representative per cluster, not the historical calibration set. Prepare normal Krea2 caches first, verify correct source/caption/encoder/VAE pairing. Example manifest (repeat with 32+ distinct clusters):

```json
{"source_clusters_reviewed":true,"items":[
 {"cluster":"source-001","source":"images/photo.png",
  "latent":"cache/photo_0992x0992_krea2.safetensors",
  "text":"cache/photo_krea2_te.safetensors"}
]}
```

Paths relative to manifest or absolute. Actual cache filenames required. Plan hashes source and cache files, binds raw teacher hash, deterministic 50/25/25 split (minimum 16/8/8), four fixed timestep strata .125/.375/.625/.875 and deterministic source/stratum noise. Capture 16 aligned valid image/text rows. Hashes catch exact file/latent duplicates; they cannot certify near-duplicate independence or cache provenance. Frozen BF16 teacher uses Global Replay's process-local scope with no LoRA or optimizer, default 26 H2D swaps, 512 MiB sampled-free floor. Main weights compared to raw BF16 before swapping. Actual CUDA viability remains unverified; no INT8 fallback.

### Manual staged commands (not yet a UI queue)

Use Fizgig's Python environment from repository root. Replace placeholder paths and hashes with verified values.

```powershell
$lab = "scripts/research/krea2_littlebit"
python "$lab/fixed_refit_bank.py" plan --manifest reviewed-sources.json --raw RAW_BF16.safetensors --output refit-plan.json
python "$lab/fixed_refit_bank.py" capture --repo . --raw RAW_BF16.safetensors --plan refit-plan.json --split fit --out refit-fit
python "$lab/fixed_refit_bank.py" capture --repo . --raw RAW_BF16.safetensors --plan refit-plan.json --split selection --out refit-selection
python "$lab/fixed_refit_bank.py" capture --repo . --raw RAW_BF16.safetensors --plan refit-plan.json --split confirmation --out refit-sealed
```

Keep confirmation uninspected until one selection lock per format is frozen. Procedural sealing, not cryptographic access control. Minimum 128 frozen teacher backwards across splits. Failed capture lacks completed bank.json.

```powershell
$common = @("--raw","RAW_BF16.safetensors","--q4","q4-execution.safetensors","--q4-sha","VERIFIED_Q4_SHA","--hybrid","qh-overlay3.safetensors","--hybrid-sha","VERIFIED_HYBRID_SHA","--plan","refit-plan.json")
python "$lab/fixed_refit_screen.py" select @common --fit refit-fit --selection refit-selection --out refit-selected
```

Scale-only is default. If selection warrants code sweep, run select with --code-sweep in a new directory before unsealing; keep scale-only unless the code arm improves selection J by at least 1% relative to scale-only and passes component gates against control. Freeze exactly one lock file and its SHA256. Then:

```powershell
$lock = "refit-selected/selection-lock.json"
$hash = (Get-FileHash $lock -Algorithm SHA256).Hash.ToLower()
python "$lab/fixed_refit_screen.py" confirm @common --lock $lock --lock-sha $hash --confirmation refit-sealed --out refit-confirmation.json
```

Screen writes per-projection payloads only; no full archive publication. Default FP64 CPU workspace estimate limit 32 GiB and 2 GiB available-RAM cushion, not a measured peak. Confirm pairs entire source clusters with 2,000 bootstrap draws, enforces 5% mean J improvement and separate pooled forward/backward and family/stratum gates. Confirmation report path reserved before scoring; a failed run is not permission to retune. This is a local numerical screen, not actual runtime-action or portable-quality qualification. Full archive assembly and CUDA/non-regression gates remain outstanding.


## Phase 3: queue integration (2026-12-01)

Phase 2 CPU gate passed (46653630220: 45 passed/1 skipped, 113 safety passed, preflight passed). Add separate Run-bar "Q4 + Hybrid Accuracy" toggle with explicit "Reviewed 32+ distinct originals" attestation; not the Compression + Muon-ME speed mode. Use a fresh, diverse captioned plain image dataset, review for near duplicates and crops yourself. Queue freezes deterministic 32 source/caption hashes, rejects exact duplicates/colliding stems, rejects changed inputs at launch, reuses native cache stages at 1 MP, verifies native cache provenance, loads compact text caches via native expansion. No optimizer updates, no validation holdout manipulation. 26 H2D swaps, 16/8/8 sources, four fixed timesteps, 96 fit/selection teacher captures plus 32 confirmation captures only if a candidate is selected. Both arms fit scales first, then one guarded code sweep/refit; code must earn >=1% extra selection gain and component safety. Separate process per split and CPU fit; confirmation captured only after selection lock. Report-only ZIP excludes captures and candidate weights. 32 GiB conservative CPU workspace estimate; actual real shape throughput and BF16 CUDA headroom not verified. No full candidate archive publication or promotion. Source review is attestation, not automatic near-duplicate certification. Phase 3 CPU/real browser checks pending; do not start GPU testing until verified. Existing speed queue unchanged.


## Phase 4: bounded pilot (2026-12-01)

Phase 3 passed 50 compression/replay/refit/queue tests (one skip), 113 safety tests, CPU preflight and general/Windows checks. Run-bar accuracy queue now stops after a pilot, even on success. Selects one fit-only source of largest padded token count and captures its four timestep strata; no selection/confirmation data used. For each saved format, check full-size block 27 MLP down roundtrip, full planned panel workspace estimate, two scale iterations and a single code row block using actual pilot panels. GPU capture stage bounded to 900 seconds, CPU stage to 1200 seconds; failure produces diagnostic ZIP. Timing is limited-work smoke, not a prediction of full run time. No archive/payload publication. Full queue CLI remains available only with explicit --full, not enabled by the Run bar. Revisit after pilot results; retain current archives regardless. New pilot tests pending.

## Teacher-guided, training-aware quantization — explanation and release intent (2026-12-01)

The frozen raw BF16 Krea2 checkpoint acts as the teacher, not an additional model used during ordinary LoRA training. For fixed image latents, captions, noise and timesteps, capture the teacher's aligned projection inputs and output cotangents through full-loss Global Replay. The saved Q4 and three-bit Q2/Q4 hybrid representations are students in an explanatory sense: they approximate the same underlying architecture, not smaller separately trained neural networks. The local fit compares the actual BF16-decoded candidate against the teacher weight and its forward and transpose actions on teacher captures. The teacher is never updated; no optimizer or adapter update is applied while collecting calibration data.

A nearest-weight quantizer treats weight differences as the primary target. Teacher-guided fitting instead accounts for the directions that the model actually uses: a small error in an important input or gradient direction can matter more than a larger error elsewhere. This is particularly relevant to LoRA training, where matching forward predictions alone does not ensure matching backward learning signals or portable adapters. The prespecified normalized squared-error objective weights weight reconstruction 20%, forward action 40%, input-gradient action 40%. These are experimental choices, not proven optimal weights. Local action fidelity is a surrogate, not proof of whole-model gradient equivalence.

Preserve H64, group size, codebooks, archive schema, hybrid precision mask and execution layout. Only legal stored codes and BF16 scales may change: scales first, then one guarded code sweep and refit if selection supports it. The teacher is needed only for offline preparation, not during ordinary compressed-base training. The design adds no intended persistent storage or runtime operations. Actual speed, memory and portable LoRA quality still require independent matched validation; retain immutable original archives if any gate fails.

Preferred description: **training-aware, teacher-guided fixed-format quantization** (related to knowledge distillation, but not conventional student-network training). No claim of novelty, measured accuracy gain, full-model qualification or release readiness. See the provisional [patch-note draft](../../../docs/RELEASE_NOTES_KREA2_COMPRESSION_DRAFT.md).

## 2026-12-01 — Real BF16 teacher pilot passed (054032-c68061)

User result at 4c7f2e4b4c36065b67df06217b91e2f96ed77a9b: both capture-pilot and fit-pilot returned 0, suite 524.547 s. Uploaded report and ZIP pilot JSON agree, ZIP CRC checks pass, canonical plan digest and plan-file SHA256 agree with respective reports. 32 unique source IDs partitioned 16/8/8, one fit-only source, four timestep strata, 4096 padded tokens each (3844 image, 98 valid text, 154 padding), 8 image + 8 text samples per capture. No selection or confirmation captures. Raw BF16 hash f99bb0ff8e362b77342bc4994e0c50906fe7ef7074864b181b7d48d2fa6d03d7; Q4 hash 0be68c95bc2d1c89cc4ead92189dd62d2111f44c08cc6900bb14cde187b3164f; hybrid hash 1a8e6d61eda8f43f92e817879f51d014f43a7b5aeace381a68dfffe6ea56d13a. Control verification reported successful; actual weights/capture tensors not in report ZIP and not independently rehashed here. Raw BF16 frozen teacher 26 swaps, ring 2, all 28 streamed. Capture times 10.716/7.627/7.605/7.715 s, total 33.662 s; peak allocated 4.463 GiB, reserved 5.121 GiB, min capture-end free 5.607 GiB. Not a full-training VRAM measurement. Full-shaped block 27 MLP down 6144x16384, 64 captured rows, two PCG iterations each (both not converged), one 128-row code block. Q4 scale 8.480 s, sweep 2.710 s, full format stage 16.308 s; hybrid 7.949/2.636/17.808 s. 23.594 GiB full-fit workspace estimate, not measured peak; end RSS 2.32/2.63 GiB, not peak. Most suite time outside timed capture and format-stage scopes (~456.77 s); do not attribute it all to any particular cause without instrumentation.

| Format | Saved J | Scale J | Scale reduction | Forward error reduction | Backward error reduction | Single-block incremental sweep gain | Accepted codes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q4 | .0031618343 | .0029899406 | 5.4365% | 32.1994% | 17.5827% | .00417% | 11 |
| Hybrid | .0107129835 | .0102386047 | 4.4281% | 42.3018% | 19.2440% | .13604% | 713 |

All are fit-only relative squared-error reductions, not LoRA quality improvement. Final limited-sweep J .0029898159/.0102246762. One block cannot rule in/out a complete sweep. Same small dataset as earlier training tests; fresh BF16 captures do not establish historical-source independence or near-duplicate independence. Pilot feasibility passed, promotion remains false. Recommended next: stage the prespecified 12-projection scale-only screen first, record actual full-fit timing and peak host memory, decide whether full code sweep merits cost using selection only; keep confirmation sealed and apply unchanged 5%+CI/component gates. No runtime/format changes or full candidate archive publication. Do not claim independent accuracy or release improvement yet.


## Phase 5: full scale-only selection screen (2026-12-01)

Following the successful real pilot and user approval, the Run-bar Q4 + Hybrid Accuracy (scales) queue now runs 64 fit and 32 selection BF16 captures at 26 swaps, then all 12 projections for both formats with fixed codes and masks, at most 30 scale iterations. It stops even if selection succeeds; no code sweep and no confirmation capture. Use a new reviewed 32+ source dataset independent of pilot/historical calibration, not the previous small test folder. Freshness and near-duplicate review are user attestation; exact duplicate and changed cache/source checks remain. Save the full local output folder (capture banks, per-projection payloads and provisional selection lock) for a later code-sweep decision or final confirmation; upload report ZIP only. Per-stage wall time, per-projection time and OS process-lifetime peak RSS recorded, not per-projection peak delta. Standalone default pilot retained, explicit --selection-only used by UI; legacy explicit --full CLI still exists but not recommended for this stage. No candidate publication, no altered acceptance criteria, runtime or archive changes. New CPU tests pending.

## 2026-12-01 — Scale-only development selection complete (061313-4692c3)

Run revision 99f90caadbab48c7d5030361ab5c68f2a44d18e3; CPU gate 46662476400: 57 passed, 1 skip +113 safety passed, CPU replay preflight passed; general checks 46662476412 passed. Actual run completed all 96 frozen BF16 captures and 24 fits. ZIP CRC, reported plan-file and lock SHA256, lock's fit/selection bank manifest SHA256, internal plan identifier, and independently recomputed selection aggregate all agree. Plan-file SHA 0e86589ff7b75caa51dfec3dbf33aab3d8fadd40d8f32922764bcf5676c6b71a; provisional lock SHA b196b08af47af0cd0d1d5d53afe962c2bfa0df822f7bb74c6842b9c6555c9139. Report-only bundle omits actual tensors/payloads; archive checks reported successful but not independently rehashed. Preserve local run folder including banks and candidate payloads. Confirmation never captured. All 32 source IDs are identical to pilot plan (16/8/8 split unchanged), contrary to fresh-dataset request. This is disjoint within-run development selection evidence, NOT independent historical-source qualification.

| Format | Control J | Scale J | Relative J gain | Forward error reduction | Backward error reduction | Weight error increase |
|---|---:|---:|---:|---:|---:|---:|
| Q4 | .005041723418 | .004706529776 | 6.6484% | 28.1489% | 10.0777% | 5.4438% |
| Hybrid | .026270343440 | .024189535361 | 7.9207% | 30.6749% | 13.2419% | 6.6729% |

Both pass selection component gate, all 12 individual J values improve in each format (Q4 range .154–10.583%; hybrid 1.793–16.576%). Every projection family and timestep-stratum mean forward/backward error improves. Teacher-guided tradeoff: raw weight error increases modestly but action errors fall on held-out selection sources. No claim of full-model quality, gradient equivalence, or 96% LoRA retention. Both provisional choices scale_only. All 24 scale fits accepted full scale update; 23 reached 30-iteration cap without solver tolerance, one hybrid block27 output converged. This is bounded fitting, not an exact optimum. Do not change maxiter based on confirmation.

Wall time 3210.984s (53m31s): fit capture 626.313s, selection capture 374.297s, CPU selection stage 2023.531s, remaining overhead 186.844s. Timed capture work 738.561s / 96 = 7.69s/capture. Peak GPU allocated 4.464 GiB, reserved 5.123 GiB, minimum capture-end free 5.605 GiB. CPU selection OS lifetime peak RSS 7.476 GiB (not entire system RAM/commit charge); full-fit workspace estimate up to 23.594 GiB remains conservative. Locked 12 payloads/format, sums Q4 396066816 bytes, hybrid 279560832 bytes, not full archives.

Recommendation: retain these scale candidates as strong development baselines. Consider one predeclared optional legal-code sweep using existing fit/selection banks, no GPU recapture, and require >=1% incremental selection J improvement with existing component gates; no further exploratory tuning on the sealed split. Alternatively lock scale-only directly to reduce cost. For formal qualification use a genuinely new source-disjoint dataset (at least 8 fresh confirmation clusters, preferably more, checked against historical/pilot/development sources, with separately bound plan and unchanged candidates; do not mislabel current eight historical images as new). Numerical confirmation requires >=5% J gain and paired cluster bootstrap CI excludes zero plus component gate. Runtime and portable LoRA gates still outstanding. No promotion or format/runtime modification.


## Phase 6: CPU-only code continuation (2026-12-01)

User approved one guarded sweep from the exact saved scale-only winners of 061313-4692c3. New standalone fixed_refit_code_continue.py consumes the original run folder, explicitly pinned parent lock SHA, verified raw/Q4/hybrid files and new exclusive output directory. Rechecks control and capture hashes, parent scale payload hashes/size/layout/codes/mask, recomputes both parent selection metrics from actual tensors, performs one deterministic legal-code sweep and bounded 30-iteration scale refit, falls back if fit J worsens. Compare against original and saved scale arm on existing selection only; accept code only if >=1% incremental J gain and original component gates pass. No teacher GPU recapture, no confirmation read or creation, no overwrite, no full archive assembly. Output lock and report-only code-results.zip; preserve entire output folder. Fresh independent confirmation still required due to reused pilot dataset. CPU integration test exercises both formats with reduced matrices; real workload and duration unverified.

## 2026-12-01 — Phase 6 code continuation complete

Implementation 46eac30bbc67092d88a4ff1a26712ab9c5fc19bf; CPU workflow 46684318905 passed 57 tests/1 skip +113 safety tests, replay preflight passed; general Checks 46684319237 passed. Real CPU-only continuation completed all 24 projection fits without teacher recapture. Uploaded ZIP CRC clean; standalone report and 12 hybrid JSONs match archive; lock SHA256 4474b8a552f6792deda304e78babab34ad7344f7d84e600b338171085b2cc06b matches report, parent lock b196b08af47af0cd0d1d5d53afe962c2bfa0df822f7bb74c6842b9c6555c9139. All aggregate J and component energies independently recomputed from lock. Payloads/capture tensors excluded from report ZIP; their recorded hashes and checks are not independently verified. Original controls and scale-only selection scores reproduced by continuation.

| Format | Original J | Scale J | Code+scale J | Total relative gain | Increment vs scale |
|---|---:|---:|---:|---:|---:|
| Q4 | .005041723418 | .004706529776 | .004637366524 | 8.0202% | 1.4695% |
| Hybrid | .026270343440 | .024189535361 | .023664218055 | 9.9204% | 2.1717% |

Both select scale_code under preregistered rule (>=1% incremental J, component gate against original control). Do NOT state incremental component gate passed: it failed in both. Q4 forward/backward error reductions vs original 27.545%/20.923%; hybrid 31.909%/21.300%. Relative to scale-only, Q4 forward error increases .8405%, backward falls 12.061%; hybrid forward falls 1.781%, backward falls 9.288%. Weight error rises vs original 10.956% Q4 /8.443% hybrid. Attention K family forward error regresses 13.142% Q4 and 3.692% hybrid vs scale-only; Q4 MLP down forward regresses 2.073% vs scale. Q4 block0/14 K individual J is worse than original (3.849%/3.495%); hybrid all 12 J improve vs original. Both formats' 10/12 individual J improve vs scale, with K0/K14 exceptions. All original-control family/stratum component means improve. Do not retrospectively impose different selection gates or choose per-projection mixtures from confirmation. Retain scale-only as immutable alternate. No matched second scale-only 30-iteration continuation arm, so the additional gain is attributable to combined sweep+refit, not isolated code changes. One of 24 refits converged; all fits reduced fit J.

Elapsed 2937.485s (48m57.5s), summed per-projection 1409.860s Q4 +1461.845s hybrid, overhead 65.780s. Process peak RSS 7.608 GiB. Accepted sweep changes 1,380,649 Q4 /952,848 hybrid. Locked payload sums unchanged 396066816/279560832 bytes, not whole archives. Keep full local code-refinement folder, selected payloads, parent capture plan and banks. No new GPU work in phase 6.

Next recommendation: close exploratory refit selection; freeze these two code+scale winners and qualify on genuinely fresh independent sources, without refitting or tuning. Current 32-image development dataset reused pilot/historical sources. Existing confirmation routine binds original plan; a separate fresh-source qualification binding is needed, plus enforce source-disjointness and review near duplicates. 5% J improvement vs own original control, paired cluster CI excludes zero, component gate; runtime and portable LoRA gates still pending. No release promotion, no archive publication, no changes to training runtime. Original vs code+scale comparisons are local projection reconstruction, not whole-model training quality.


## Phase 7 — Independent fresh confirmation

LittleBit Test Mode > Q4 + Hybrid Accuracy > Independent confirmation > Reviewed fresh originals. Use 16 or more new diverse captioned images, no historical calibration sources/crops/near duplicates; deterministic subset of 16. Native cache stages retained, exact source and latent disjointness checked against pinned development plan, fresh plan bound to exact lock before teacher capture. Both fixed scale_code winners scored against their original controls, 64 captures, 12 projections per format, 2000 paired source bootstrap draws and existing >=5% J/component rules. No fitting or confirmation-based tuning; exclusive reservation prevents a second run even after stage failure (inspect failure before any recovery). Bundle remains accuracy-suite-results.zip, includes confirmation.json. No publication; CPU gate pending; CUDA and Windows full-scale execution unverified. Near-duplicates and historical sources outside pinned development plan require manual review.

## 2026-12-01 — Phase 7 independent confirmation completed

Run littlebit-20261201-113438-559891, revision 19ffee77c1c40dfa2e84993aa60415eda3b95ef4. 16 reviewed source clusters from new 100-image folder, all held for confirmation, 64 frozen BF16 captures at four timesteps, 12 projections per format, no fit/selection. Uploaded archive CRC clean; standalone confirmation and suite agree; exact prior plan SHA 0e86589ff7b75caa51dfec3dbf33aab3d8fadd40d8f32922764bcf5676c6b71a; actual pinned prior plan and current plan compared: zero source/latent hash overlap. Fresh file SHA 61ded34ce30ba73cf01fcce9f28b339d744f50d667be676baecc2c428637026f; canonical 94f9fa5f9019c0dfd67a73d1ba080cc315b3b8c701e4a7ebac2977387a3e3490. Prior uploaded lock SHA 4474b8a552f6792deda304e78babab34ad7344f7d84e600b338171085b2cc06b matches confirmation; bank file hash 10314403900787178fb8291241babc11831d208ab5f06aec1a808585cc87d026 matches. Independently recomputed J, 2000 paired cluster bootstrap draws (seed42), pooled/family/timestep component gates from saved energy arrays. Actual source images, capture tensors and packed payloads not included; near duplicate review and reported runtime hash verification not independently reproduced.

| Format | Control J | Candidate J | Gain | 95% CI | Numerical gate |
|---|---:|---:|---:|---|---|
| Q4 | .005060158364 | .004769684807 | 5.7404% | 3.9580–6.5634% | PASS |
| Hybrid | .025793086078 | .024581868477 | 4.6959% | 3.8336–5.3087% | FAIL (<5% point estimate) |

Both improve every pooled family and timestep forward/backward mean. Q4 F/B reductions 11.2520%/22.9590%, hybrid 15.3651%/17.1197%. Weight error increases 10.9561%/8.4428%. Both improve 10/12 individual J; regressions in block14 K (Q4 6.0111%, hybrid 2.4612%) and block14 MLP down (1.8479%/2.2707%). All 16 single-source diagnostic objectives improve individually, though pooling ratios makes their arithmetic mean distinct from preregistered aggregate. Development-to-confirmation gain falls from 8.0202 to 5.7404% Q4 and 9.9204 to 4.6959% hybrid. Gate requires point estimate >=5%, CI lower >0 (not lower >=5%), component pass. No threshold adjustment or adaptive rerun. Q4 qualifies for next-stage runtime/portable LoRA checks only; hybrid refinement not qualified, retain research artifacts/original control and pause promotion. Numerical local action evidence not whole-model proof. Do not use confirmation bank for fitting.

Suite wall 1329.188s (22m09s), capture stage 623.188s, score 502.454s, rest 203.546s, capture work 450.205s across64; peak CUDA allocated 4.560GiB reserved6.125GiB, minimum post-capture free4.602GiB. Native cache stages cached all100 images before suite (not included in reported suite wall). No additional code/scale fitting.

Recommended next: preserve lock and banks, use exact 12 qualified Q4 payloads for initial runtime qualification with unchanged archive layout/bytes; do not claim full-model refinements qualified or fit to confirmation. Decide full-model expansion on original development bank and qualify newly frozen expanded model on a separate untouched dataset. Runtime action parity, paired speed/memory and portable LoRA quality gates still pending. No production promotion.

## Phase 8 — Qualified Q4 runtime projection gate (2026-12-01)

Frozen 12 Q4 payloads only, pinned independent confirmation report/plan/bank and original development lock; no refitting, recapture, hybrid test, or full archive publication. Compare actual BF16 autograd actions on all 64 saved panels (concatenated per projection) against matching raw BF16 teacher actions and bitwise CPU/CUDA decoded weights, relative L2 oracle <=0.015. Reuse original confirmed weight-error terms, recompute actual action energies with same 5% objective and paired cluster/component gates. Pair 20 timings after four warmups at each of the two observed padded lengths (4096,4352); same existing reuse runtime, attention 256 MiB scope, MLP zero cache credit; two forwards plus input backward. Paired bootstrap upper 95% wall/event ratio <=1.02, no extra allocated peak increase, same payload bytes. Both payloads resident for paired test, report incremental allocator peak only; no block-swap or whole-training performance claim. Standalone fixed-path PowerShell runner fixed_refit_q4_runtime.py; runtime-results.zip report only. CPU gate pending; CUDA and full-scale Windows unverified. No release promotion.

## 2026-12-01 — Phase 8 Q4 runtime qualification complete

Implementation 7fb3849656023468b7a7e0abbe4bf4ed8555d7f1; compression CPU gate 46734352591 and Checks 46734352566 both passed. Uploaded runtime-report.json SHA256 db0353f9c5f6db84395a3044f510b3303394628441521e0e14ba34ffc76ab3cb; ZIP CRC clean and JSON byte-identical. Report lock 4474b8a552f6792deda304e78babab34ad7344f7d84e600b338171085b2cc06b and confirmation 4b25b395bd3a7dc4cdbcbd77e487d6e8368b2db1b56f1a23489892523466f596 match pinned identities. RTX 4070 Ti, Torch 2.15.0+cu134, 180.516s. All 12 projections and both payload arms report bitwise CPU/CUDA decode and zero relative L2 forward/backward oracle error on saved panels. Independently recomputed objective and bootstrap from reported energies: control .005067561836303465, refined .004776808275467334, relative reduction 5.7375434%, CI 3.95703–6.55909%; forward/backward gains 11.2124%/22.9259% (approximately); all family and timestep component gates pass; individual block14 K and MLP down regress 5.9853% and 1.8437% J. Weight-error term inherited from confirmed lock (+10.9561% relative), not recomputed by runtime runner. 24 timing strata x20 paired measurements: sum medians wall 536.946900 vs 536.958950 ms, ratio 1.0000224416, CI .99842935–1.00099964; CUDA event 535.584004 vs 535.471198 ms, ratio .9997893779, CI .99840380–1.00118669; both independently reproduced with same 2000 paired bootstrap draws. Every stratum reports identical peak allocated/reserved/extra allocated bytes across arms; max 1138909184/1293942784/834797568 respectively. Both payloads resident in timing, not end-to-end VRAM. Total tested payload bytes 396066816 unchanged. All numerical and speed gates pass. Report only; no independent tensor/device verification. No new fitting; reuses phase 7 confirmation bank for runtime validation, not a second independent source experiment. Next: expand fixed-format Q4 method to full eligible inventory on development sources only, preserve the 12 locked payloads, freeze expanded candidate and qualify on separate untouched sources, then matched whole-model speed/memory and portable LoRA training vs original Q4 and native INT8. No promotion; hybrid held.

## Phase 9 — Full Q4 expansion (2026-12-01)

Development-only resumable runner fixed_refit_q4_expand.py. Pinned Phase 8 report, prior lock, original raw BF16 and Q4 controls and original 32-source plan. Keep 12 qualified payloads exact. Capture remaining 212 projections on original 16 fit and 8 selection sources (64+32 captures); no confirmation tensors accessed. Same 30 PCG scale iterations, one legal code sweep, 30 scale refit; per-projection development selection declared before capture: retain control if no positive component-safe gain, scale if positive and safe, code+scale if positive/safe vs control and >=1% incremental J over scale. This differs from prior aggregate selection and is conservative by design; no confirmation-based tuning. Separate process for GPU capture; complete split checkpoints and atomic per-projection results bound to recipe/source/bank identities; interrupted split restarts in new attempt, interrupted projection restarts, no destructive overwrite. Save separate research-only safetensors with original format and tensor payload bytes, additional provenance metadata (header may grow), verify all 224 tensors and immutable controls. Disk headroom check includes bank estimate and two payload copies; actual prep duration unmeasured, likely much longer than 12-projection research. No live UI changes. CPU/independent review pending; Windows/GPU full expansion unverified. Full-model independent fresh qualification and actual portable LoRA training remain required. Hybrid held.
