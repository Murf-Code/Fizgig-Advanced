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


## 2026-12-11 — format-native prototype (third review)

User's reviewed direction: keep q4-nibble-execution-v2 unchanged, independent forward and input-gradient tuning, compare cuBLAS slabs, qualify two-slot H2D lifetime before enabling. The original full-model INT8 baseline must be remeasured with matched attention, CFG batching, resolution, steps, seed, adapter and residency. Preliminary 2.14 -> 1.87 s/it needs 12.62% latency reduction; training promotion requires >=5% full-step improvement at matched configuration or measured capacity improvement with stable time and passing gradient/replay/swap tests.

New canonical research module [packed_bf16.py](../../../src/fizgig/krea2/packed_bf16.py). A single physical packed allocation feeds both directions. BF16 dequantization happens in tiles before FP32 dot accumulation; no global decoded weight allocation. Independently enumerate four tile shapes per direction; no autopromotion. Bounded BF16 slab reference partitions output features, not reduction, avoiding repeated BF16 partial-sum rounding. Slab budget bounds only BF16 decoded weight size, not unpack temporaries, outputs or allocator peak. Explicit frozen autograd adapter retains existing BF16 forward/FP32 inverse H64 semantics; base is frozen and LoRA factors remain in original coordinates. **Do not use this adapter with mutable offloader slots yet**: it assumes the saved payload is immutable through backward. Existing training ring/replay and Forge production dispatch remain unchanged.

Complement mapping for external kernels: v=15-u, s'=-s gives (v-8)s'=(u-7)s. CPU synthetic regression checks both endpoints and scale equality after BF16 rounding; no assumption that external kernels accept negative scales or our packing. No extra packed copy in native fused path.

[qualify_packed_bf16.py](qualify_packed_bf16.py) compares native full decode, existing Triton decoder, 32/128 MiB slabs and four fused tiles per direction using actual checkpoint projections. Synthetic CPU and optional CUDA tests cover partial output/reduction tiles, complement and frozen base/LoRA input and factor gradients. Report includes per-route relative L2, exact-match fraction, latency and allocator peaks; <=1% relative L2 is a provisional screening rule, not release tolerance. No GPU compilation or speed claims until run. The first existing Comfy-Kitchen screen remains the prerequisite. Use a cloned Forge environment to qualify Triton separately; do not update the working environment or install automatically.

From Forge root (first run existing compare_int4_cuda.py as documented above), download the research files:
```powershell
$base = "https://raw.githubusercontent.com/Murf-Code/Fizgig-Advanced/fizgig-wip"
Invoke-WebRequest -UseBasicParsing "$base/src/fizgig/krea2/packed_bf16.py" -OutFile ".\packed_bf16.py"
Invoke-WebRequest -UseBasicParsing "$base/integrations/forge-neo-refined-int4/benchmarks/qualify_packed_bf16.py" -OutFile ".\qualify_packed_bf16.py"
.\venv\Scripts\python.exe .\qualify_packed_bf16.py --self-test
# In a qualified Triton clone:
.\venv\Scripts\python.exe .\qualify_packed_bf16.py --cuda-self-test
.\venv\Scripts\python.exe .\qualify_packed_bf16.py --checkpoint ".\models\Stable-diffusion\furryE621NSFWKroma031_v20Int8Convrot-h64-int4-compact.safetensors"
```

The last command also works without Triton, reporting only dense/slabs. No full model speed, quality, ring safety or dedicated VRAM qualification follows from this isolated benchmark. Next: GPU results, qualify actual two-slot streaming with events and replay, direction-specific tuning, then measured dispatcher. W4A8/W4A4 remain separate experiments.


## 2026-12-11 — Astra implementation audit follow-up

Independent audit of a75d523 confirmed intended nibble/scale indexing, BF16 rounding, both orientations and frozen autograd mathematics by inspection and scalar index simulation, not actual CUDA execution. Primary risks: redundant reconstruction per token tile; weak cached baseline; fixed-dy LoRA test; delayed backward over overwritten ring storage. Retain original format and baseline; do not replace production runtime or modify loaders.

- Added a second Triton candidate: load each packed byte, compute both nibbles, explicitly broadcast group scales. Forward uses group-aligned BK=64 and transposed operand layout; backward uses group-aligned BN=64/128 and original row-contiguous packed layout. Added independent 64/128-row tile candidates, optional grouped scheduling, and a Triton rectangular decoder for bounded slabs. Original kernel remains control. CUDA compiler behavior and performance are unknown.
- Independent BF16 decoder/FP32 GEMM oracle, strict CUDA reference settings, structured one-contribution checks, zero scales, extreme codes, group boundaries and nonzero flat-buffer offsets. Added two-layer nonlinear output-dependent LoRA loss and three SGD updates vs independently differentiated dense reference, including zero-initialized and trained-style factors. CPU/CUDA smoke tolerances distinct from promotion gates.
- Default screen now three projections (Q/up/down), 1024 and 4096 rows, both directions; compare eager and Triton full decode, Triton slab, original fused and two paired candidates. Predecoded cuBLAS measured independently, storage accounted; decoded reference freed before packed routes. Projection-local replay pair compares cached (only if <=256 MiB), uncached and mixed forward/backward. This does not simulate block-wide cache decisions, LoRA/replay end-to-end or actual two-slot ring ownership.
- Cached FP32 H64 reference, 5 warmups/20 repeats, deterministic shuffled candidate order, first case invocation wall time (not necessarily uncached JIT since correctness gate compiles first), optional kernel traces, allocator baseline/deltas, cosine and localized row/channel error. Strict screening targets raw relative L2 <=0.003, full backward <=0.005 and cosine >=0.99999; investigate outliers. No production promotion. Finalists still need independently interleaved rounds, real activations, compiler resource/occupancy profiling and actual full workload.
- Minimal screen uses prior download instructions, now with optional --trace. --full expands shapes and tiles, including grouped scheduling. Run --cuda-self-test in a qualified cloned Forge environment before real-weight test. Existing Comfy-Kitchen comparison remains useful but not a dependency of every native experiment.

Continuation: >=5% improvement on a representative high-token op or within 5% of decode+GEMM with meaningful memory benefit. If all improved candidates remain >15% slower and no full-workload capacity benefit, abandon this kernel design, retain optimized dense execution. Actual trainer integration must use existing runtime's autocast, rotation scope, bias, bounded cache and offloader completion events; immutable experimental autograd adapter is not qualified for reused ring slots. Standalone inverse FP32 FWHT, actual Global Replay, shape-specific dispatch, matched Forge and training tests deferred until results. No GPU results yet.
