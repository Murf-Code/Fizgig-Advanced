# Refined INT4 integration gate

Selected by the user on 2026-12-03. This branch starts from WIP, not the diverged LittleBit research tree. It is not ready to merge or expose in the UI.

## Implemented in this branch
- Exact selected archive identity, size and SHA256 check.
- Selected Q4 execution-v2 nibble decode, BF16 GEMM, shared forward H64 rotation and replay-local 256 MiB cache, unchanged FP32 backward rotation. No other research codec modes.
- Explicit loader, validates full manifest and raw source identity, requires unrestricted Global Replay and H2D ring for swaps. No normal trainer call site changed yet.
- Focused synthetic CPU tests and dedicated workflow.

## Required integration gates
1. Reconcile WIP replay and optimizer contracts without removing its safety guards. WIP families/train.py rejects Muon-ME and Polaris-ME under Global Replay; Phase16 used Muon-ME, unrestricted replay, rank32, 26 swaps. Audit the existing WIP compatibility path before selecting or permitting the tested configuration.
2. Bind replay_scope to the actual WIP per-block backward, not a class-wide monkeypatch; exercise ring lifecycle and native LoRA wrappers with real WIP code. Verify module/state loading, finite gradients, resume and preview behavior.
3. Define optional training-base selection in Krea 2 UI, default native INT8. Select a local archive from Preferences; no fake download URL. The locked archive contains only 224 projections, not a self-contained model; the exact RAW BF16 file remains required. A complete distributable archive is separate work. Validate source identity and mode in launch, queue, resume and trainer; persist the immutable archive identity. Ensure ordinary preview paths use the intended base and don't accidentally activate a second packed loader.
4. Match VRAM planning to Q4 measured residency and transient workspace, not generic NF4 or assumed half-VRAM savings. No automatic high-rank/resolution expansion; short 22-swap result is not a sustained recommendation.
5. Run focused CPU tests plus existing WIP safety, queue, resume, preview, LoRA and streaming regressions, independent defect audit, then short matched CUDA smoke (native and Q4, actual adapter export and standard sample pipeline). No lengthy quality repeat absent a material defect. Validate real selected archive and raw model bytes, which are on user's machine.
6. Merge only after executable integration gates pass; keep production untouched. No claim of independent refinement qualification: Phase10 2.3758% vs fixed 5% gate, Phase16 development overlap.

Sample refresh remains test/sample-refresh; Hybrid remains research/krea2-littlebit. No user-facing UI option or model distribution exists yet.
