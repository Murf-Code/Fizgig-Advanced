# LB2 fixed-budget continuation — v1

User approved the next targeted scale-only versus sign-enabled experiment. Reuse both completed 100-step calibrated binary archives for each K projection (block0 and difficult block14). No new initialization, SVD, raw compression archive regeneration, hybrid, LittleBit1, optimizer research, or production runtime changes.

## Matched comparison

Eight local arms total: two keys x two budgets (matched512 .417480 bits, 075 .748572 bits) x two methods. Both start from identical packed rounded scales and signs from completed lb2-budget-v1 calibration; hash, raw source, bank partition, archive metadata, payload, selected step100, and starting development parity checked. Adam states are fresh; not an exact optimizer-state continuation. Both reset shadow magnitudes to .002 (previous .01), same seed43 row stream, same .001 scale LR and same .2/.4/.4 objective. A freezes signs throughout, B uses existing smooth-sign surrogate and sign LR .00005 after 20 scale-only updates. Smaller shadow magnitude reduces distance to sign boundary fivefold and changes surrogate derivative; no guarantee a sign crosses on real data. Both receive 300 updates. Prefix parity checked at0/20. A must have zero sign flips; B with no flips is explicitly inconclusive, not a failed queue or evidence of a sign benefit.

Evaluate at0/20/50/100/150/200/300 using prior BF16 development action evaluation, full pooled FP32 fit weight/forward/backward objective (not stochastic batch loss), weight error, per-plane net change counts and cumulative flip fractions. Save actual packed checkpoints at100/200/300 plus best development checkpoint including step0, exact same bytes, canonical existing archive format, hashes and roundtrip. Report CUDA allocation/reservation peaks (calibration scope only) and wall time including checkpoint work. One arm resident at a time. Best step selected by reused dev, not independent; no fresh confirmation scores. Compare matched final-step and best-checkpoint results separately. QH2/Q4 controls unchanged from CPU screen; no need to recompute. No claim of actual training fidelity, VRAM or speed until independent validation and runtime integration.

```powershell
Set-Location "H:\Stable_Diffusion\Fizgig"
git switch research/krea2-littlebit
git pull origin research/krea2-littlebit
.\venv\Scripts\python.exe scripts\research\krea2_littlebit\lb2_continue.py `
  --raw "H:\Stable_Diffusion\Data\Packages\sd-webui-forge-neo - Krea2\models\Stable-diffusion\krea2_raw_bf16.safetensors" `
  --stock "output_loras\littlebit_comparisons\littlebit-20261127-162827-376f37\stock" `
  --calibrated output_loras\lb2-budget-calibrated `
  --out output_loras\lb2-budget-continuation
```

Send report.json and keep packed checkpoints. Fresh output directory required. On error retain partial report; rerun to a new directory after diagnosis.

Verified before commit: exact core blob CPU-tested with independent dense fit objective, all four uploaded real archive sign restarts, and history/fixed-sign guards. Added repository regression checks for exact component restart, real optimizer toy sign crossings, prefix parity, and pooled metrics. Full repo checkout unavailable (DNS), so those integrated tests and actual CUDA runs remain unverified here. Previous completed CPU screen/calibration runners are unchanged.
