# Validate Fizgig Advanced on this Mac

Use the source in this folder. It contains the experimental Apple Silicon port based on [fizgig-wip at 2ef3ae7](https://github.com/Murf-Code/Fizgig-Advanced/tree/2ef3ae73a40126af6a64c9280cae35dbaa78fadd). Keep existing datasets, models, runs and settings intact.

## Pick a model

On an Apple Silicon Mac with native arm64 Python 3.12 and macOS 14 or later, run `bash Fizgig.command --validate --family KEY` in the extracted folder. The first launch installs dependencies. Omitting weight paths then runs a miniature offline check. Run one model at a time. Use the [model table](docs/MACOS.md#image-models) for keys and matching components. Validation defaults to `PYTORCH_ENABLE_MPS_FALLBACK=0` unless you set it explicitly. Some drivers perform specific operations on CPU by design.

## Anima Base v1.0

1. Confirm native arm64 Python 3.12 and macOS 14 or later. See [Mac setup](docs/MACOS.md). Run the next command in the extracted folder. The first launch downloads dependencies into a project virtual environment. The miniature test then uses synthetic split weights, local Qwen and T5 tokenizers and a green square with a caption.

   ```bash
   bash Fizgig.command --validate --family anima
   ```

2. For a full run with the existing Anima files, check available memory and disk space, then supply the root containing the three weights and the tokenizer pair. See the [folder layout](docs/MACOS.md#use-your-existing-anima-models).

   ```bash
   bash Fizgig.command --validate --anima-root "$HOME/stable-diffusion/models"
   ```

   This uses Anima Base v1.0, Qwen3 0.6B and the Qwen-Image VAE. The full check uses a 704 × 704 synthetic image, BF16, rank 16, alpha 8, AdamW at 0.0001 and batch size 1. Previews use the Base model at 512 × 512. Model loading is offline. The full Anima check defaults to `PYTORCH_ENABLE_MPS_FALLBACK=0` and respects an explicit environment setting. For nonstandard filenames, pass all four paths directly.

   ```bash
   bash Fizgig.command --validate --family anima \
     --dit "/path/to/anima-base-v1.0.safetensors" \
     --text-encoder "/path/to/qwen_3_06b_base.safetensors" \
     --vae "/path/to/qwen_image_vae.safetensors" \
     --tokenizers "/path/to/training/anima-base-v1.0"
   ```

   The original Mac validation command used `--family anima --checkpoint` for the DiT. This spelling still works in place of `--family anima --dit`.

3. Verify the result before launching another job. Each run creates its own folder below `user_data/validation`. Use `--output "/path/to/results"` for a different parent folder. The path appears in Terminal.

## Anima 2.9B

Run `bash Fizgig.command --validate --family anima_29b` for the miniature 40-block check. For a full run, append `--anima-root "$HOME/stable-diffusion/models"`. It expects `diffusion_models/Anima-2.9B-preview-v1.safetensors` and the same encoder, VAE and tokenizers as Base. The four individual path flags above also work with `--family anima_29b`.

## SDXL

Run `bash Fizgig.command --validate --family sdxl` for the miniature SDXL check. The original `--validate` without further arguments still runs this test. If a full SDXL single-file checkpoint with embedded VAE and both CLIP encoders is available, use the following command. First use may fetch SDXL tokenizer and configuration files.

```bash
bash Fizgig.command --validate --checkpoint "/path/to/sdxl.safetensors"
```

The full SDXL run uses 704 × 704 training, rank 16, alpha 8, AdamW, batch size 1 and 512 × 512 previews.

## Z-Image Turbo and Base, Flux 3 Image Klein, Qwen Image 2.1 and MOSS-Image

Use `zimage`, `zimage_base`, `flux3`, `qwen_image21` or `moss_image` for the family. For example, run `bash Fizgig.command --validate --family flux3` to check Flux 3 with tiny models. The five miniature profiles use reduced diffusion models and VAEs, fixed text features and, where applicable, synthetic frozen training adapters. They exercise the actual training, sampling, adapter export and reload code. They skip full text encoder and checkpoint loading.

A full run takes the local diffusion model, text encoder and VAE files. First use may fetch tokenizer or configuration files. For example, with the default Flux 3 filenames in the current directory, run the following command.

```bash
bash Fizgig.command --validate --family flux3 \
  --dit ./flux3-image-klein-base-bf16.safetensors \
  --text-encoder ./qwen3vl_4b_bf16.safetensors \
  --vae ./flux2-vae.safetensors
```

For Z-Image Turbo and Qwen Image 2.1, also supply `--training-adapter` with the path to `fizgig_z_image_turbo_training_adapter.safetensors` or `fizgig_qwen_image_2.1_training_adapter_v2.safetensors`, respectively. Use the matching family key and replace all three model paths. The six additional profiles use 512 × 512 training and previews for full checks, rank 16, alpha 8, AdamW and batch size 1.

## Interpret the results

- The runner starts an isolated local HTTP server and checks both model menus, presets, command plans, rejection of CUDA-only settings and unified RAM reporting. It then exercises the selected training backend directly through caching, training, previews, save, resume and reloading the exported LoRA.
- Open `report.json`. Confirm the requested `family`, `target` of `mps`, `model` of `tiny` or `full`, the training settings and three training forwards. The runner checks the saved architecture and preview size, then compares full-precision final validation loss, native training weights, exported tensors, AdamW state and epoch-two preview pixels after two uninterrupted epochs and after restarting at the end of epoch one. Exit code 2 with `review_resume_differences` means the comparison found differences. Check their magnitude and reproducibility. An incomplete report identifies the last stage started.
- Inspect `base.png` and `adapted.png`. The reload check verifies fresh inference on the requested device, adapter module coverage, finite values and image dimensions. For Anima Base it uses CFG 3, matching the M1 Pro reference renders. Pixel differences show the effect of the adapter under a fixed seed. Two training steps are too few to evaluate learning quality.
- Record memory pressure and any CPU fallback warnings. Keep PyTorch's memory limits enabled. Peak process RSS in the report excludes subprocesses and is only one measure of unified memory use. Check the `mps_fallback` field. If an unsupported operation stops the strict run, record that failure before trying a separate run with `PYTORCH_ENABLE_MPS_FALLBACK=1`.

## Safari check

With the previous run finished, start a separate session using a temporary preferences folder.

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 FIZGIG_USER_DATA="$(mktemp -d)" bash Fizgig.command --anima-root "$HOME/stable-diffusion/models"
```

Visit the printed loopback URL in Safari. Check the file and folder pickers, the Anima Standard preset, SDXL selection and the Unified RAM display. Confirm the three Anima paths in Preferences. With full Anima files, run **Anima Standard** on the generated `sample images` folder with previews off, EMA 0.98 and a fresh output directory. Compare the displayed loss with the first step in the loss log, rounded to four decimal places. Check the export, open the LoRA in Studio and render an image. Stop the test server afterward.

Report hardware, macOS and PyTorch versions, results per family and model size, memory observations, failures, skipped checks and report locations. Keep all files local.

## Checks performed for this package

Linux CPU controls used miniature weights with simulated Mac browser settings. All eight profiles reproduced the final validation loss, native training weights, exported tensors, AdamW state and preview pixels after resuming. Each exported adapter loaded and affected the generated latents. The Anima fixtures write separate safetensors files, use small synthetic vocabularies and retain all 28 or 40 DiT blocks.

The live HTTP check exercises training plans with placeholder files for 26 Mac presets. Separate controls exercise the cache and training commands generated by the Anima browser form and a miniature Anima Studio render. For a Linux control with the project dependencies installed, run `python checks/macos_e2e.py --cpu-control --family KEY`. The control never loads full checkpoints.

An additional Linux CPU run used those miniature Anima weights with the 704 × 704 training settings and 512 × 512 previews. Validation loss, all 840 exported tensors, AdamW state and preview pixels matched after resume. The loader attached all 280 LoRA modules. This checks the training workflow at the reference image size. It does not measure full model memory use or Metal performance.

## Separate M1 Pro reference run

On 2026-12-26, a separately patched copy of the original validation ZIP ran on an M1 Pro with 32 GiB of unified memory, macOS 26.5, arm64 Python 3.12.16, PyTorch 2.15.0 and Safari 26.5. The following results summarize the seven reports from that copy. This revision still needs its own Metal and Safari checks, including the six newer profiles.

- Two full Anima Base v1.0 runs used the offline 704 × 704 settings above with EMA and MPS fallback disabled. Both reproduced the final validation loss of 0.000985686550848186 after resume. All 840 native tensors, 840 exported tensors, AdamW state for 560 parameters and epoch-two preview pixels matched. Reload attached all 280 modules. With seed 42 and four steps at 512 × 512, the adapter changed 247,460 pixels. Both renders looked blurry and green tinted.
- Safari file and folder selection worked with the in-page picker. A one-step Anima Standard job with EMA 0.98 and previews off initially displayed zero loss. The fix in this package updates the run card after recording the current step on MPS. The separate Safari retest displayed 0.0016 for a logged loss of 0.001633 and reproduced all 840 exported tensors.
- Three miniature SDXL runs matched all 144 exported tensors, AdamW state and preview pixels after resume. No complete SDXL checkpoint was available for a full-size test.
- With PyTorch memory limits enabled, neither full run ran out of memory. System-wide memory pressure reached warning levels on 9 of 113 samples in the first run and 1 of 104 in the second. Neither reached critical pressure. System swap peaked at 9.92 and 9.45 GiB respectively. Other apps contribute to these figures.
- The targeted Mac test suite passed 71 tests with three warnings. `pip check` also passed.
