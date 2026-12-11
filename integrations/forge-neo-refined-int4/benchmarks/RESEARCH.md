# Shared H64 INT4 execution research

## 2026-12-11 — baseline and independent review

User's RTX 4070 Ti / Forge Neo 2.33, Python 3.13.13, Torch 2.11.0+cu130, Comfy-Kitchen 0.2.41 CUDA enabled, Triton unavailable. Actual Kroma INT8 ConvRot H256 checkpoint converted successfully to 6.813 GB (263 packed matrices). Forge reported 6497.25 MiB full DiT GPU residency, compared with 9247.28 MiB resident and 3620.86 MiB offloaded for the original. Three LoRAs loaded with zero skipped keys (224/224/264); repeated sampling and switching back completed. User reports comparable visual quality with minor pose/detail differences. Preliminary 32-step sequences: INT4 66–68 s vs INT8 59 s; generation settings not independently matched. No controlled quality or peak VRAM claim.

Keep both checkpoint formats unchanged. No new custom kernel until available CUDA backends are measured. Separate weight-only and activation-quantized experiments.

### Exact Kitchen 0.2.41 source findings

- [CUDA wrapper](https://github.com/Comfy-Org/comfy-kitchen/blob/v0.2.41/comfy_kitchen/backends/cuda/__init__.py#L4433): actual fused cutoff 256, despite stale 512 docstring; <=8 small-row GEMV, 9–256 fused MMA, >256 decode+matmul.
- [CUDA kernels](https://github.com/Comfy-Org/comfy-kitchen/blob/v0.2.41/comfy_kitchen/backends/cuda/ops/awq_w4a16.cu): small-row route uses FP32 decoded values; fused MMA route rounds the tile to compute dtype. Our code is q-7; Kitchen q-8 plus floating zero. Pass the same transposed contiguous scale as both scale and zero. No repacking of nibbles, no new zero storage. Separate BF16 multiply and add in dense route is not generally equivalent to native decoding. CPU counterexample reproduced: q=2, scale=.1259765625, native=-.62890625, separate=-.6328125. Mathematical single-round identity is not a proof of actual CUDA parity.
- Benchmark invokes installed CUDA wrapper explicitly, reports installed cutoff and optionally samples GPU kernel names via profiler. The benchmark uses real checkpoint matrix bytes, synthetic seeded BF16 activations, independent H64 timing, decode+GEMM and total timing, per-route output parity and CUDA allocator peaks. Not whole-model timing or WDDM dedicated VRAM. No production dispatch changes. Triton absence is recorded, not silently substituted.
- [Phase 14 replay results](https://github.com/Murf-Code/Fizgig-Advanced/blob/f39122b3c5fef190d6713959aa3d3f4a9b59c3fb/RESEARCH_STATUS.md#L758): shared rotations lowered median step 8.251->8.069 s; decode event sum ~185 ms (~2.3% of profiled step), backward rotation ~328 ms, backward GEMM ~1285 ms. Nested event sums are not additive. Prior CPU FWHT screen found small differences, so backward rotation requires qualification. Prioritize transpose-aware packed gradients and inverse H64, not decode-only training acceleration.

## Run the screen

Close Forge first; run from Forge root in its existing venv. No installation or checkpoint writes.

```powershell
Invoke-WebRequest -UseBasicParsing "https://raw.githubusercontent.com/Murf-Code/Fizgig-Advanced/fizgig-wip/integrations/forge-neo-refined-int4/benchmarks/compare_int4_cuda.py" -OutFile ".\compare_int4_cuda.py"
.\venv\Scripts\python.exe .\compare_int4_cuda.py --checkpoint ".\models\Stable-diffusion\furryE621NSFWKroma031_v20Int8Convrot-h64-int4-compact.safetensors" --trace --output ".\int4-cuda-comparison.json"
```

Existing extension is imported with FIZGIG_INT4_TEST_IMPORT=1, so no Forge loader/UI monkeypatch. The benchmark reports missing Triton and CUDA errors independently. GPU tracing is optional and outside timed intervals; the route label is source-derived, profiler names independent evidence if supported. --full expands rows on the same selected projections. Upload JSON. If interrupted, completed cases are retained. Select a fresh output filename for subsequent runs.

## Next gates

1. Actual installed CUDA backend route screen; no claim of GPU speed or parity until report.
2. Qualify compatible Triton separately in the existing environment, repeat on the identical checkpoint. No auto-install.
3. Independently test invocation-scoped H64 reuse, then matched full model A/B with same prompts, seeds, dimensions, sampler, steps, CFG, VAE/encoder, LoRAs, batch, warmups; compare denoising time, end-to-end latency and dedicated VRAM; match remeasured INT8 first.
4. Decide if high-token custom tiled W4A16 earns work. Prioritize transpose-aware packed backward and inverse H64 for trainer; preserve existing ring and resume identity.
5. 1.60 s/it and 10–15% training step reductions are stretch goals, not forecasts. Keep fallback and checkpoint identical; no automatic promotion based on microbenchmarks.

Local environment is CPU-only; counterexample verified, CPU CI requested; actual Forge GPU results outstanding.
