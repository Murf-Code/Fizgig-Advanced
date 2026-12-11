# Fizgig INT4 for Forge Neo — experimental

Goal: convert native Krea 2 fine-tunes into a complete standalone 6–7 GB DiT, without downloading RAW or making permanent changes to Forge. Separate compatible text encoder and VAE are still required.

## Install / update (Windows)

Close Forge. From its root directory, use PowerShell once to install the extension script:

```powershell
$ext = ".\extensions\fizgig-refined-int4"
New-Item -ItemType Directory -Force "$ext\scripts" | Out-Null
Invoke-WebRequest "https://raw.githubusercontent.com/Murf-Code/Fizgig-Advanced/fizgig-wip/integrations/forge-neo-refined-int4/scripts/fizgig_refined_int4.py" -OutFile "$ext\scripts\fizgig_refined_int4.py"
```

Restart Forge Neo. Look for the console message `[Fizgig Refined INT4] Experimental Forge Neo compact loader installed (online patches)`. Open the **Fizgig INT4** tab, choose the source model, leave Compact enabled, inspect the estimated size, then click **Convert to INT4**. The result is written next to the source as `<name>-h64-int4-compact.safetensors`. Refresh Forge's normal model dropdown and select it. Use the usual Krea 2 encoder and VAE. Start with a small image, no LoRA and compilation disabled. Only after base inference passes, test one ordinary LoRA at a time. Restart Forge to remove or disable the extension.

The extension does not change the source model, overwrite an existing output, or modify Forge's source files. Conversion is serialized against Forge's GPU work. It uses CUDA when available and CPU otherwise; chunked quantization limits GPU working memory, but CPU serialization is not streaming. Use a local filesystem supporting hard links for atomic no-overwrite publication.

## Source and output formats

- Native Krea 2 DiT-only safetensors with bare or fully model.diffusion_model.-prefixed keys.
- FP16, BF16, FP32; plain FP8 E4M3/E5M2 or explicit scalar/per-output-row scaled FP8; explicit scalar/per-output-row scaled INT8. Recognized Forge/Comfy metadata and legacy scale_weight are handled; INT8 ConvRot with explicit regular-Hadamard group metadata is now supported; unknown layouts, other rotated/packed formats, GGUF, and bundled pipelines are rejected. ConvRot is inverted in FP32 before applying Fizgig's distinct H64 transform. This does not recover the original unquantized model. A 12 GB file does not identify its precision; inspect your actual file.
- Compact mode compresses all main block projections plus eligible text fusion, time/text MLP, tproj, first and last linear matrices. Norms, modulation vectors, biases and unsupported group widths retain higher precision. Non-packed FP8/INT8 weights are reconstructed as BF16.
- Full-size Krea 2 architecture estimate: about 6.81 GB packed matrix payload, plus small remaining tensors and metadata. The UI computes actual per-file tensor payload. This is not measured Kroma file size or VRAM.
- Original locked RAW archive exporter remains supported. The exact archive payload and identity are preserved in that path; it does not apply compact compression to other matrices.
- New conversions use H64/group64 weight-only MSE scale search, not the activation/gradient-calibrated refinement that produced the original locked RAW archive. The two formats carry separate provenance. Full refinement research requires fresh teacher activation and gradient capture on the selected fine-tune; no quality equivalence is claimed.

## Optional CLI

```powershell
.\venv\Scripts\python.exe "$ext\scripts\fizgig_refined_int4.py" --self-test
.\venv\Scripts\python.exe "$ext\scripts\fizgig_refined_int4.py" --inspect ".\models\Stable-diffusion\my-finetune.safetensors"
.\venv\Scripts\python.exe "$ext\scripts\fizgig_refined_int4.py" --convert ".\models\Stable-diffusion\my-finetune.safetensors" --output ".\models\Stable-diffusion\my-finetune-h64-int4.safetensors" --device cuda
```

Use --projections-only to retain the extra matrices at higher precision. For the locked RAW-only exporter, use --raw RAW --archive ARCHIVE --output FILE.

## Runtime

Packed bytes remain uint8 during storage and transfer. One projection is decoded to BF16 at a time; CUDA uses the existing Triton nibble decode when available, otherwise PyTorch. Standard Forge Krea 2 architecture and sampler are retained. LoRAs are forced through Forge's online patch functions on this model. Standard rank-factor LoRAs use two small residual GEMMs in original activation coordinates, without reconstructing the dense base. Other patch forms fall back to one temporary dense matrix in original coordinates, never a permanent merge or requantization. Forge's activation memory estimate receives an additional conservative decode/patch workspace allowance. LoRA mapping, patch lifecycle, multiple adapters and removal need real Forge testing; do not assume support is qualified. Ordinary checkpoints delegate to Forge.

## Qualification

- [x] Standalone locked archive export, compact fine-tune conversion, supported source dtype/scale inspection.
- [x] Forge UI and loader hooks, optional Triton decoder, online patch implementation.
- [x] Synthetic CPU self-test code (codec, FP16/BF16, mixed FP8/INT8 file round trip, non-overwrite, online patch arithmetic).
- [x] CPU workflow passed for the compact converter and generic online patch implementation ([run 48730719357](https://github.com/Murf-Code/Fizgig-Advanced/actions/runs/48730719357)).
- [x] Rank-factor LoRA and workspace tests passed ([run 48731029938](https://github.com/Murf-Code/Fizgig-Advanced/actions/runs/48731029938)); reduced Forge integration and malformed input tests passed ([run 48732007384](https://github.com/Murf-Code/Fizgig-Advanced/actions/runs/48732007384)).
- [ ] Qualify the new INT8 ConvRot conversion with the actual Kroma v20 checkpoint; CPU tests cover rotation and metadata variants.
- [ ] Verify actual Kroma file metadata and convert; record bytes, RAM, time, reconstruction metrics.
- [ ] Generate base image on RTX 4070 Ti and validate repeated loading, unloading, ordinary checkpoints and offload behavior.
- [ ] Compare fixed-seed generation against source and measure peak dedicated VRAM at 1 MP.
- [ ] Verify portable LoRA matching, multiple adapters, disable/reload and VRAM.
- [ ] Port and qualify original activation/gradient-calibrated refinement for arbitrary models.
- [ ] Dedicated extension repository / install-from-URL packaging (current prototype is hosted in Fizgig-Advanced).

Research status: [fixed-format refit](../../docs/memory-bank/hybrid-int4/scripts/research/krea2_littlebit/QH_FIXED_FORMAT_REFIT.md). Forge source interfaces: [loader](https://github.com/Haoming02/sd-webui-forge-classic/blob/neo/backend/loader.py), [patcher](https://github.com/Haoming02/sd-webui-forge-classic/blob/neo/backend/patcher/base.py).
