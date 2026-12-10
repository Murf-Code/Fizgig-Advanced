# Latent Forge — research memory bank

Created 2026-12-09. Branch research/latent-forge, forked from research/frozen-resolution-lora at f2a3a2ff3cc471e903ccb6adced4f0b9aa0eca59. User approved dedicated research and recording findings after each step. Do not merge into fizgig-wip or change existing training defaults without approval.

## Purpose
Investigate forward-only, latent-guided LoRA learning. Four modes: repair, refinement, retention, independent training from a zero-output LoRA. No claim of superiority or autonomous self-rewriting. Global Replay still calculates exact gradients; Latent Forge estimates corrections with no conventional backward. Base weights stay frozen; ordinary LoRA export, exact rollback, INT8/Refined INT4, one base resident, RTX 4070 Ti 12 GiB/64 GiB RAM are target constraints.

## Sources and design decisions
- Fan et al., Language Models Can Rewrite Their Own Weights, https://arxiv.org/html/2611.21885v3: sparse activation-direction attenuation and independently tested edits; best +6.6 percentage points was a timestep-bias edit, not rank-one. LLM results do not demonstrate diffusion learning.
- Flow-matching targets are known per draw (v*=noise-clean), not uniquely inferable at inference. Single-step error is a proxy; independent multi-step sample quality mandatory.
- Grok review supports matched reference, reversible tests, low-rank least squares; internal layer error and output error differ in coordinates. Never substitute final latent residual directly for internal hidden error. Teacher optional; preserve improvements rather than blindly matching it.
- UCE https://arxiv.org/abs/2308.14761 ; ROME https://arxiv.org/abs/2202.05262 ; MeZO https://arxiv.org/abs/2305.17333 ; DFO-LS https://arxiv.org/abs/1804.00154 ; related approaches, not proof of this method. Use small directional response matrix and damped least squares. Exact direct regression possible only for final linear head or explicitly known local target.
- Reference controls: no edit, random direction, conventional continued Muon-ME at equal wall time, rank-matched and paired seeds. For true from-scratch experiment, A random B zero; B-only changes can start learning, A-only perturbations at B=0 cannot. Keep separate discovery, candidate selection, confirmation by source. Repeated cycles must use new evaluation banks and reserve untouched final test set. No second live base or quantized weight absorption.
- Architecture: deterministic latent challenge engine; diagnostic/residual interface; modular solver (rank-one, final linear ridge, directional least squares); reversible native factor editor; candidate acceptance; cycle controller; model adapters. CPU fixtures first, then real tiny DiT, controlled repair, teacher-free learning, repeated cycles, GPU swap/export/resume/visual quality.

## Step 0 — inherited evidence
GitHub Actions run 48467400917 on frozen-resolution branch: 16 passed, 1 failed. Failure in test_paper_projection_on_adapter_matches_dense_reference: dense equivalence, shape and original preservation passed, default numerical rank of result-minus-original returned 2. Need scale-aware tolerance and independent explicit outer-product comparison. No GPU data. Original prototype uses pooled block activations and two output-factor attenuations; no swap, no export, no same-input teacher cache. These remain limitations, not production features.

## Step 1 — numerical baseline correction
Commits 92bdd846 (test) and a69df9a6 (CI). Keep original dense equivalence and add explicit rank-one outer-product comparison; numerical rank threshold scales with original operand norms, not tiny difference. This addresses subtractive roundoff, not a relaxation of mathematical correctness. Dedicated workflow now triggers on research/latent-forge. Re-run pending; do not report green until checked.
