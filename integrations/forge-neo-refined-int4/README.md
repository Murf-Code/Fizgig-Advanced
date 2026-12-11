# Fizgig Refined INT4 for Forge Neo (experimental)

Phase 1: an opt-in, base-only inference prototype for the locked Krea 2 RAW Refined INT4 archive. This is separate from Fizgig's trainer and does not modify Forge's source files. Do not use it as a production extension yet.

## What is implemented

- Standalone safetensors exporter, binding the original RAW BF16 and locked Refined INT4 archive by SHA-256.
- All 224 packed projection payloads are copied without requantization; remaining RAW DiT tensors retain their original values and dtypes. The resulting DiT requires neither source file at inference time. Separate Forge-compatible VAE and text encoder files are still needed.
- Forge Neo model detection sees logical projection dimensions using meta tensors (no dense allocations).
- The original Krea 2 transformer is instantiated on meta, its 224 projections are replaced with packed modules, and the checkpoint is loaded strictly.
- Each projection uses the existing nibble offset (-7), BF16 group scales and normalized H64 input rotation. Only one projection is decoded for its matrix multiplication; no persistent dense projection cache.
- Ordinary models delegate to the original Forge loading path. Model patches/LoRAs are deliberately rejected for the experimental model until patch integration is qualified.

The archive's projection payload is about 6.46 decimal GB; the standalone file is larger because it includes the remaining DiT tensors. This prototype leaves those tensors in their RAW precision rather than reproducing Fizgig's INT8 treatment of some remaining linears. Full model numerical parity, GPU memory and inference throughput are unmeasured.

## Install on Windows

With Forge Neo closed, run this in PowerShell from its root (the directory containing webui-user.bat). Use the venv Python path appropriate to your Forge installation. No extra dependencies are installed by this extension.

```powershell
$ext = ".\extensions\fizgig-refined-int4"
New-Item -ItemType Directory -Force "$ext\scripts" | Out-Null
Invoke-WebRequest "https://raw.githubusercontent.com/Murf-Code/Fizgig-Advanced/fizgig-wip/integrations/forge-neo-refined-int4/scripts/fizgig_refined_int4.py" -OutFile "$ext\scripts\fizgig_refined_int4.py"
.\venv\Scripts\python.exe "$ext\scripts\fizgig_refined_int4.py" --self-test
```

Generate the standalone DiT using the original files downloaded for Fizgig. Replace the first two paths with the actual source locations. Use a local NTFS filesystem for the output (the exporter publishes a completed temporary file with a hard link and refuses to overwrite an existing checkpoint). The export requires additional disk space and may require substantial CPU RAM; it is not yet a streaming exporter.

```powershell
.\venv\Scripts\python.exe "$ext\scripts\fizgig_refined_int4.py" --raw "D:\models\krea2-raw.safetensors" --archive "D:\models\krea2-raw-refined-int4.safetensors" --output ".\models\Stable-diffusion\krea2-raw-refined-int4-standalone.safetensors"
```

Start Forge Neo normally. Look for the console message:
```
[Fizgig Refined INT4] Experimental Forge Neo loader installed (base only)
```
Select the new standalone checkpoint and your usual Krea 2 VAE/text encoder. Use automatic/default model dtype, disable model compilation and all LoRAs, and begin with a small image. Do not select the original projection-only archive as a checkpoint. If the loader fails, disable/remove the extension and restart Forge; the original source files are unchanged.

## Convert another Krea 2 fine-tune (experimental)

The extension now also accepts independently converted native Krea 2 DiT-only checkpoints. The original locked RAW exporter is unchanged. No RAW or existing INT4 archive is needed for a fine-tune conversion.

Update the extension script using the download command above. From Forge's root, first inspect your actual model:

```powershell
.\venv\Scripts\python.exe "$ext\scripts\fizgig_refined_int4.py" --inspect ".\models\Stable-diffusion\my-finetune.safetensors"
```

The inspector reports the number of compatible blocks and projections and an estimated standalone size. File size alone does not establish dtype: a 12 GB model might be a smaller FP16/BF16 model or a full-size FP8/mixed-quantized model. This version accepts only native FP16/BF16 projection tensors (remaining tensors may also be FP32). GGUF, FP8 and mixed-quantized input are not supported. Native bare or fully model.diffusion_model.-prefixed DiT-only safetensors are supported; bundled VAE/encoder files and Diffusers layouts are rejected.

If the inventory check passes:

```powershell
.\venv\Scripts\python.exe "$ext\scripts\fizgig_refined_int4.py" --convert ".\models\Stable-diffusion\my-finetune.safetensors" --output ".\models\Stable-diffusion\my-finetune-h64-int4.safetensors" --device cuda --rows 128
```

Use --device cpu if CUDA conversion is unavailable. The conversion processes projection rows in chunks on the compute device, but retains the packed output in system RAM and serialization can require additional RAM. The source remains untouched. Select the resulting model in Forge with the original compatible VAE/encoder and no LoRA. Strict loading verifies the entire native architecture, so passing inspection alone does not guarantee Forge can load a particular smaller variant.

The conversion uses H64 rotation, group-64 nibble packing, and a deterministic local BF16 reconstruction-MSE scale search. It is codec-compatible with the locked Refined INT4 archive, but is **not** a port of the activation-calibrated refinement used for that archive. Its distinct format metadata records the source SHA-256 and conversion method; it cannot masquerade as the original locked model. Quality and end-to-end GPU inference remain unqualified. CPU checks on a mirrored copy of the new quantizer passed for FP16/BF16, chunk-size invariance and zeros (roughly 9.4% relative L2 reconstruction error on one synthetic random matrix, not a real-model quality result). Run the committed script's --self-test locally as well.

## Qualification checklist

- [x] Implement codec, exporter, checkpoint detection and transformer integration hooks.
- [x] CPU synthetic mirrored-code check: nibble endpoints, BF16 scale, H64 orthogonality, projection output, meta assignment, malformed payload and patch rejection.
- [x] Add separate fine-tune conversion format, source inspection, chunked conversion and variable block inventory.
- [ ] Run the committed script's self-test in the actual Forge environment.
- [ ] Qualify a real 12 GB fine-tune input; verify architecture, dtype, output size and image quality.
- [ ] Export actual pinned 6.46 GB archive and verify all output payload bytes, remaining tensors, size and RAM peak.
- [ ] Load full DiT in Forge Neo and generate first image with no LoRA.
- [ ] Compare layer outputs and denoiser predictions against Fizgig, controlling remaining RAW/INT8 weights and runtime dtypes.
- [ ] Test ordinary checkpoints before/after loading Refined INT4; verify repeated loads and offload accounting.
- [ ] Test small and 1 MP images on RTX 4070 Ti 12 GB, measuring allocated/reserved/device memory, CPU RAM, latency.
- [ ] Port the existing Triton decoder and grouped rotation reuse if needed; qualify speed.
- [ ] Integrate Forge's LoRA system in original weight coordinates without destructive requantization or persistent full BF16 weight copies.
- [ ] Package a dedicated installable repository and evaluate upstream quantization registration.

## Design notes

This prototype uses narrow Python hooks because Forge Neo's mixed-precision loader currently hardcodes format-specific scale handling; registering a name alone is not sufficient. It deliberately avoids modifying existing native quantization formats. It uses PyTorch BF16 decode/GEMM, not the optimized Triton decoder from Fizgig. The packed parameter is a one-dimensional uint8 tensor, so Forge model patchers and memory accounting need real integration testing. The metadata identifies the expected source archive but does not authenticate arbitrary third-party standalone files; generate it yourself from the hash-verified sources.

Source references: [Fizgig runtime](../../src/fizgig/krea2/refined_int4_runtime.py), [Forge loader](https://github.com/Haoming02/sd-webui-forge-classic/blob/neo/backend/loader.py), [Forge mixed operations](https://github.com/Haoming02/sd-webui-forge-classic/blob/neo/backend/operations_mixed_precision.py).
