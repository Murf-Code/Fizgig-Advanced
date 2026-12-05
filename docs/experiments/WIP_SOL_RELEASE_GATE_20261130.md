# WIP promotion hold — Sol release gate (2026-11-30)

Status: **HOLD**. Fixes to the independently reproduced P0/P1 defects are on WIP only. Do not merge WIP to production until the remaining evidence is recorded and independently reviewed.

## 1. Windows process-interruption / recovery (CPU, real writer)

For current development follow-up use a clean `fizgig-wip` checkout and Fizgig's installed Python; for exact historical reproduction use the original pinned revision. The old WIP name is retired. From repository root:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m pytest -q checks/test_astra_release_regressions.py -k "process_kill_between_checkpoint_renames or corrupt_newest or corrupt_canonical or history_continue_backup or manual_resume_resolves or same_length_payload or missing_declared_ema"
```

These tests create disposable numbered training states using the trainer, deliberately kill a child before and after the stage-to-canonical rename, and exercise discovery, load and pruning. They are not a power-loss durability proof. Never interrupt or corrupt a valuable production run for this test.

## 2. Paired Windows Krea 2 GPU continuation

Use a small dedicated dataset, fixed holdout, frozen model and cache files, fixed seed and prompt, batch 1, rank 32/alpha 32, supported Standard training, FP32 optimizer momentum, EMA 0.98 and streaming block swap appropriate to the card. Use two resolutions (e.g. 0.25 MP and 1 MP) and a stage blend long enough to observe mixed-resolution steps. Use the same settings for both arms, including max epochs, scheduler, accumulation, background prefetch and the exact same initial LoRA. Do not live-edit captions/media/masks during this test. Record input/cache generations. Use disposable outputs with Keep states >= 2.

A: uninterrupted baseline through the mixed-resolution epoch and the next epoch.
B: same initial conditions; invoke Pause then Save & stop at an optimizer boundary within the mixed epoch, ideally after an all-full prefix and before a low batch. Verify state_integrity.json and all required files. Restart Fizgig and Resume the numbered restore point; train through the same next epoch.
If practical, repeat with a mixed-stage prefix and a low-loader wrap. Save logs, state manifests and raw/EMA/optimizer tensors at matching update boundaries. Compare realized batch keys (including resolution), generator/noise/timestep draws, actual LR, global step, parameter/optimizer state and EMA; report any divergence, not just final loss. If tracing requires extra instrumentation, keep it on a test branch and use identical tracing in both arms. Capture dedicated/shared VRAM, CPU RAM, save/restore wall time, first-update and preview memory. A visual comparison and a successful resume alone do not establish trajectory parity.

## 3. Native CUDA checkpoints

- AdamW8bit, then a paged variant if available: perform actual CUDA updates, save, restart, load and compare next-update weights/state with a matched uninterrupted arm. CPU tests exercised native serialization, not GPU kernels or physical paging.
- Fibo 2: train split rank 2 or 32 with alpha different from rank; save/resume, compare native factors, optimizer moments and next update. Confirm fused inference exports remain loadable in the inference workflow. Historical fused state cannot be used for exact optimizer continuation.
- Linux RTX 3090 smoke: supported Standard Muon-ME and Polaris-ME save/resume and next-update checks. Do not reopen their mathematical research.

## 4. Other mandatory promotion work

Targeted reconciliation of production Caption Workbench append/system prompt, caption token count, progressive SQLite/indexed file/mask scan and paired UI/HTTP/worker behavior. Re-run both branches' relevant tests plus interactive Windows edit-during-scan and mask update. Non-Krea EMA transactional swap verification, stochastic reference-read continuation, changed-data best-effort disclosure and integrity overhead profiling remain open. New checkpoint integrity hashes identify committed bytes, not arbitrary semantic validity or guaranteed power-loss durability.

Sol follow-up: audit fixes and the converted adversarial tests, independently challenge remaining destructive retention decisions, then assess real Windows/Linux GPU evidence. Keep research branches separate.