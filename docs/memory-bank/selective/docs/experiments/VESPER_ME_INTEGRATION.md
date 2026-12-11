# Vesper-ME — focused integration validation (2026-11-30)

Status: implemented research queue, not a production optimizer. User approved finishing Vesper-ME after Muon-ME/Polaris-ME entered WIP. Core TSD geometry and the earlier Astra selector studies remain frozen. Do not conflate a selector with an optimizer or claim the new combined recipe is validated until actual training.

## Evidence and source identity

- Exact historical LoRA-TSD source blob 481f974d24df96354130683beda7c0e86daa4937 (original Astra finalist). Previous GPU studies: 1092 updates across all 14 arms, not all Astra; TSD Astra compensation off .180669 vs Existing compensation on .180730 in the final matched queue. One small dataset/seed; no universal quality superiority.
- Compact Round 13: locally supplied lora_tsd_r13_compact.py, SHA256 7cfe16e9ec3915813c9b16fed2a75e1d0629b066b42a62f4d4bdd0c670e2fe3c. Same source used in matrix closeout. Prior 48/48 CPU trajectories and 1440/1440 clipped updates bitwise equal to uncompressed R13. Rank32 1MP 58+145 updates completed; 11.05 GiB peak device on long arm, final held-out loss .14299 vs .14017 starting; matched original long arm capacity-blocked. Memory/feasibility evidence, not quality equivalence. The archive bytes are not committed and were not accessible in this integration session; the user's installed source must pass the SHA256 check. No substitute, reconstruction or silent fallback.
- Accelerated Astra source blob 994468ea39c394a4bf9c30c913cb62a3d8b4d901, historical CPU 400-case prototype max normalized score difference 4.44e-15, 1.24–2.39x isolated pair timing. No recovered GPU shadow report. Reuse exact guarded fast implementation with reference fallback on ill-conditioned or near-boundary inputs. Reference selection remains default elsewhere.

## Single focused queue

Active branch research/selective-global-replay, commits 59b889f55b75c67779552d02a7c3776726aac23a and 77c6c2fb5e302f6bcba00f82c7676f2ba4f0eada. Existing Test Mode modal and held-batch endpoint extended with **Test Mode · Vesper-ME**. Same original 15-image dataset (13 training batches plus two actual holdouts, seed42), rank/alpha32, .25MP, INT8, swap22, batch/accum1, EMA .98, constant .005 LR, fixed prompts/seed, six epochs/78 updates per arm (max 312 updates). This deliberately uses the validated Selective benchmark envelope, not the 32-image 1MP matrix dataset. No external LR compensation, Adaptive LR or per-image LR; no changes to old queues or defaults.

| Case | Optimizer | Replay mode |
|---|---|---|
| vesper-legacy-effective | Historical TSD, magnitude3, external factor clipping 1 | Reference Astra |
| vesper-compact-full | Compact R13, magnitude3, balance=False, ball_iters1, cap .1, tangent_lr_scale2, budget=snr_inv, internal tangent_clip1 only | All blocks |
| vesper-compact-effective | Identical compact R13 | Reference Astra, first 3 probes dual-scored |
| vesper-fast-effective | Identical compact R13 | Accelerated Astra only after gate |

Trainer requires exact recipe and local source identity; forwards actual adapter scales to R13; no double clipping; finite tangent norm and clip ratio required on every update. Legacy source unchanged. Reference Astra drives first three dual probes at updates 8,16,24; independent candidate EMA must match sign/classification, block masks and terms, with 224 pairs/probe, 28 blocks and valid scores. Fourth arm refuses to start unless prior compact/reference arm completed all 78 steps, inactive-state fingerprints unchanged and all three shadow probes pass. Candidate uses guarded reference fallback and logs count. Shadow timing not clean throughput; single-probe time/count logged separately. Keep unknown blocks active, do not override native TSD learning scale, existing full probes and gradient propagation preserved. No resume for this fixed fresh diagnostic; production resume remains separately gated.

Report paired initialization/input hashes, effective movement, per-update suspended-state fingerprints, active/reactivated blocks and movement, validation/preview sequence, CUDA allocated/reserved peaks, optimizer-only timing, single-probe timing and fallback rate. Compare actual training loop speed in logs, not dual shadow or audit overhead. A matched compact-reference versus fast comparison isolates selector execution; legacy vs compact differs mathematically; full vs selected tests selection. Require meaningful learning, stability, correct inactive state and reactivation, actual mask agreement and useful total speed; review fixed prompts alongside loss. If the accelerated version is not better, retain reference or unrestricted compact rather than force it. Next high-res 1MP capacity and application resume test only for selected finalist; no broad search or reopening finished Muon/Polaris. Credit LoRA-TSD authors and Astra/Grok independent review.

## Verification

Code pushed to research branch; new GitHub CPU workflow [run 46397103816](https://github.com/Murf-Code/Fizgig-Advanced/actions/runs/46397103816) started. Actual full compact source/GPU training unavailable to this environment. User's original compact file from ME closeout required on local checkout. No WIP or production runtime changes.

CPU workflow result: **14 passed, 4 skipped** (CUDA-only compatibility checks), 2.97 seconds. Python compile and JavaScript parse steps passed. Actual GitHub run 46397103816/job 141773795893, tested commit 77c6c2fb5e302f6bcba00f82c7676f2ba4f0eada. This verifies the new recipe, source absence guard, shadow gate, existing Astra math and CPU Selective tests; it does not execute the uncommitted compact R13 archive or the integrated GPU training loop.
