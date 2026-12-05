# LB2 compression-budget sweep — v1

User decision: LittleBit 1 is retired. No LB1 arm, hybrid residual, new optimizer or production code changes. This experiment screens our independent LittleBit-2-inspired binary geometry, not a reproduction of the published algorithm.

## Stage 1: CPU-only initial screen

Use the locked existing H3 80-image stock capture bank (64 fit, 8 reused development, 8 prior confirmation not scored). Verify raw BF16 and capture hashes. Default projections are block 0 and block 14 attention K, the same shape as the previous 28-K pilot; MLP and other families are deferred. Re-encode the native rank-512 LB2 control from raw BF16. Actual packed QH2 and Q4-Had controls use their existing runtime. For each of five binary budgets, initialize two scaled sign paths with equal ranks: weighted SVD using H5's original teacher backward metric, inverse transform and norm balance, bounded block128 Procrustes (8 iterations, rather than H5's global rotation), and weighted SVD of the actual packed primary residual. Share one primary SVD sketch across budgets, independent seeded residual sketches. Report per-capture BF16 forward and dX relative errors, balanced development objective (mean squared relative action errors), reconstruction error, exact packed bytes, decoded BF16 factor size and dense-equivalent MAC ratio. Each archive includes both sign planes and BF16 row, column and latent scales for each path; check byte counts, hashes and packed roundtrip. No calibration on the development panel.

| Cap | Ranks for 1536 x 6144 | Actual bits | Factor MACs / dense |
|---|---:|---:|---:|
| Match native rank512 payload | 240+240 | .417480 | .391 |
| .75 | 443+443 | .748572 | .721 |
| 1 | 597+597 | .999746 | .972 |
| 1.5 | 903+903 | 1.498830 | 1.470 |
| 2 | 1210+1210 | 1.999546 | 1.969 |

Each path rank <= min(m,n,2048), total rank may exceed min(m,n): an explicit overcomplete pure-binary residual extension, not the previous H5 total-rank restriction. The higher caps can require more MACs and decoded workspace than a dense matrix. Do not mistake packed savings for VRAM or speed. Same-budget binary control is slightly below the native payload due to discrete equal rank. Aliased ranks are reported but not rerun. Lock two common budget finalists by lowest average development objective across both keys, then payload bytes and name as tie-break. Selection can miss candidates that improve later under QAT. All archives are retained.

From repo root, use the H3 bank previously used for H5 (replace path only if moved). Choose a fresh output directory:

```powershell
.\venv\Scripts\python.exe scripts\research\krea2_littlebit\lb2_budget_sweep.py --raw "H:\Stable_Diffusion\Data\Packages\sd-webui-forge-neo - Krea2\models\Stable-diffusion\krea2_raw_bf16.safetensors" --stock "output_loras\littlebit_comparisons\littlebit-20261127-162827-376f37\stock" --out output_loras\lb2-budget-screen
```

Send report.json. Keep all local packed archives for calibration. Raw/activation tensors stay local. No GPU required.

## Stage 2: optional CUDA calibration

Use same raw, bank, max-rank and thread settings; add `--stage calibrate --screen output_loras\lb2-budget-screen --out output_loras\lb2-budget-calibrated` in place of the original --out. Verify completed screen, locked finalist choice, raw and bank hashes, archive metadata and payload, exact decoded components after restart, and development parity before updating. Reuse H5 task-aware optimizer (.2/.4/.4 weight/forward/backward, .00005 sign LR, .001 scale LR, 20 scale-only warmup, 100 steps, pooled 64 fit captures). Restart from exact packed signs/scales with fresh uniform .01 shadow magnitudes, not saved original continuous shadows. This is a changed QAT initialization, not H5 equivalence. Evaluate steps 0/20/50/100, preserve best development checkpoint with packed roundtrip; never score old confirmation. One GPU candidate resident at a time. Output report.json and selected packed artifacts. No automatic launch of GPU stage.

## Stage 3 (not implemented)

Fresh independent captures, native runtime support for the chosen scaled two-path format, correctness and actual performance gates, then longer matched LoRA training and stock transfer. Neither stage above proves learning quality, full-model VRAM, runtime speed, retention, or portable LoRAs. Existing native one-path format and historical experiment recipes untouched.

Verification before commit: exact budget-core blob CPU-tested with maximal rank enumeration across five shapes/four limits/four caps; real K ranks and rank512 native payload match prior report. Repository-level tests added for archive and restart, but full checkout unavailable in this environment (GitHub DNS failure), so integrated runner and CUDA not executed here. Inspect report status and exceptions; failed runs are preserved, use a fresh directory.
