# Fizgig Advanced for Apple Silicon

This experimental port runs the local browser interface and uses PyTorch's Metal Performance Shaders (MPS) backend for **standard image LoRA training**. The Mac version is based on [Fizgig Advanced's development branch](https://github.com/Murf-Code/Fizgig-Advanced/tree/2ef3ae73a40126af6a64c9280cae35dbaa78fadd). The public release and its Git update instructions do not include these local changes.

## Install and open

1. Use an Apple Silicon Mac running macOS 14 Sonoma or later. Use Terminal in native arm64 mode. Intel Macs and Rosetta are unsupported.
2. Install a native Python 3.12 interpreter. With Homebrew, run `brew install python@3.12`. A [Python.org macOS universal2 installer](https://www.python.org/downloads/macos/) for Python 3.12 also works. Check with `python3.12 -c 'import platform; print(platform.machine())'` and look for `arm64`.
3. Extract the ZIP to a writable folder where you want to keep the app. In Finder, right-click the folder and choose **New Terminal at Folder** under Services. Run the following command inside the folder containing `Fizgig.command`.

   ```bash
   bash Fizgig.command
   ```

The first launch creates `venv`, downloads dependencies and checks a BF16 forward and backward pass on Metal. It opens your default browser on the local address shown in Terminal, usually `http://127.0.0.1:8081/`. Keep Terminal open. To stop Fizgig, finish or pause any training job, then press Control-C in Terminal. Closing the browser tab alone leaves the server running.

On later launches, open **Fizgig.command** in Finder or repeat the Terminal command. For separate steps, use `python3.12 install_fizgig.py` and `./launch_fizgig_browser.sh`. Use `venv/bin/python fizgig.py --web` to serve without opening a tab.

## Image models

Use the matching **Model Paths** section in Preferences. The training and Studio menus offer these eight experimental profiles. The validation command accepts the keys in the second column.

| Model | Key | Weights to select |
|---|---|---|
| [Anima Base v1.0](ANIMA.md) | `anima` | Base DiT, Qwen3 0.6B and Qwen-Image VAE |
| [SDXL](SDXL.md) | `sdxl` | Single SDXL checkpoint with both CLIP encoders and VAE |
| [Anima 2.9B](ANIMA.md) | `anima_29b` | 40-block DiT, same encoder and VAE as Base |
| [Z-Image Turbo](ZIMAGE.md) | `zimage` | Turbo DiT, Qwen3 4B, FLUX.1 VAE and frozen Fizgig training adapter |
| [Z-Image Base](ZIMAGE.md) | `zimage_base` | Base DiT, Qwen3 4B and FLUX.1 VAE |
| [Flux 3 Image Klein](FLUX3.md) | `flux3` | Base DiT, Qwen3-VL 4B and FLUX.2 VAE |
| [Qwen Image 2.1](QWEN_IMAGE.md) | `qwen_image21` | BF16 DiT, Qwen3-VL 8B, 2.1 RGBA VAE and frozen Fizgig v2 training adapter |
| [MOSS-Image](MOSS_IMAGE.md) | `moss_image` | Base DiT, Qwen3.5 9B and FLUX.2 small VAE |

Use BF16 diffusion models and text encoders. The frozen adapters for Z-Image Turbo and Qwen Image 2.1 are active during training by default. They stay out of previews and exported LoRAs. Each model generates previews from its own training weights. An image LoRA needs its matching base.

**Validation status.** An earlier working copy passed full Anima Base and miniature SDXL checks on an M1 Pro. The six additional profiles have miniature Linux CPU results only. Full-size peak memory and speed on Metal remain unmeasured. Start with the [offline validation command](../LOCAL_VALIDATION.md) for your model.

## Use your existing Anima models

If your extracted Fizgig folder sits next to a `models` folder with the following layout, the browser can fill empty model paths automatically. It keeps your saved paths. Anima Base is first in the Mac picker. Existing sessions remember their selected family.

```text
models/
  diffusion_models/anima-base-v1.0.safetensors
  text_encoders/qwen_3_06b_base.safetensors
  vae/qwen_image_vae.safetensors
  training/anima-base-v1.0/
    tokenizer/tokenizer.json
    t5_tokenizer/tokenizer.json
```

Keep the rest of each tokenizer folder with its JSON file. A `split_files` directory containing the three weights folders also works. To choose another models directory, launch from the extracted Fizgig folder with the following command, replacing the path as needed.

```bash
bash Fizgig.command --anima-root "$HOME/stable-diffusion/models"
```

You can also set the three files individually under **Preferences → Model Paths (Anima Base v1.0)**. Fizgig checks next to the text encoder and under the models directory for the tokenizer pair. If they live elsewhere, set `FIZGIG_ANIMA_TOKENIZERS` to the directory containing both `tokenizer` and `t5_tokenizer` before launching. An explicit path must contain both JSON files. Without an explicit path or local pair, the app tries the Hugging Face cache and can download missing helpers. To keep model loading offline after installation, use the following commands.

```bash
export FIZGIG_ANIMA_TOKENIZERS="$HOME/stable-diffusion/models/training/anima-base-v1.0"
HF_HUB_OFFLINE=1 bash Fizgig.command --anima-root "$HOME/stable-diffusion/models"
```

For Anima 2.9B, put `Anima-2.9B-preview-v1.safetensors` in the same `diffusion_models` directory. Both versions can share the tokenizers. Each version has separate Preferences entries.

Anima Base's split weights total about 5.6 GB. See [Anima's license details](ANIMA.md) before using these non-commercial weights.

## Check your Mac before downloading a checkpoint

For an offline Anima run with miniature models and local tokenizers, run `bash Fizgig.command --validate --family anima`. For the equivalent SDXL test, use `bash Fizgig.command --validate --family sdxl`. Substitute any model key from the table above. The [local validation guide](../LOCAL_VALIDATION.md) covers full-size workflows. The following command runs the original shorter SDXL smoke test.

```bash
bash Fizgig.command --check
```

This also works as the first command after extraction. Once the dependencies are installed, the check runs offline with tiny, randomly initialized models. It exercises the VAE, two CLIP text encoders, a BF16 UNet with gradient checkpointing, a LoRA update, RNG restoration and a two-step preview. Look for **SDXL smoke test passed on mps**. This checks operation support. A full checkpoint needs much more memory.

## Try one epoch

1. Choose **Anima Base v1.0** and verify all three files in **Preferences**. For **SDXL**, set **SDXL checkpoint** to a single SDXL `.safetensors` file and leave the VAE and text encoder overrides blank. The first SDXL run may need internet access for configuration and tokenizer files.
2. On **Start**, choose a folder with a few images and matching caption files such as `photo.png` and `photo.txt`. Check them in Caption Workbench. Use a new output name.
3. In **Training**, choose **Anima Character** and set alpha to 8 to follow the [M1 Pro reference run](../LOCAL_VALIDATION.md#separate-m1-pro-reference-run). The Character preset defaults to alpha 16. Keep rank 16, learning rate 0.0001, batch size 1 and 0.5 megapixels. A square input gives 704 × 704 training. For SDXL use **SDXL Standard** at rank 16, alpha 8. Set one epoch for this check. Add one prompt on **Samples** and use 512 × 512.
4. For any of the six additional profiles, choose a matching Mac preset and start with one image per step at 0.25 megapixels. Keep the default frozen training adapter where offered.
5. Start training. Look for the Apple MPS message in the training log. After the epoch, check **Runs & outputs** for the exported LoRA. In Studio, select the same family and load that LoRA for a preview.

## Memory and supported features

- The CPU and GPU share physical memory. The sidebar reports system-wide unified RAM. A typical SDXL checkpoint alone occupies about 7 GB on disk. Keep additional space for Python packages, caches, checkpoints and saved states. Qwen Image 2.1 and MOSS-Image each require about 30–34 GB of model files on disk before optional downloads. Disk size alone cannot predict peak memory.
- If memory runs low, close other large apps, keep batch size at 1, try 0.25 megapixels and turn off sample generation. Leave PyTorch's memory limits in place. MPS can use CPU fallback for individual unsupported operations, which may be slower.
- Training uses BF16 base weights, FP32 LoRA parameters and AdamW. The Mac presets disable block swapping, compilation and automatic recaptioning. The CUDA memory planner and automatic retries are skipped. A saved CUDA preset may require choosing a Mac preset before starting.
- The text encoder normally runs before the diffusion model loads. New prompts during training or in Studio can need both models at once. For Z-Image, Flux 3 and Qwen Image 2.1, the app streams encoder weights from memory-mapped files when space is tight. MOSS-Image reads layers from disk by default and runs its triangular solves and high-precision timestep calculations on CPU. Keep weights on a fast local drive. These choices can slow prompt changes.
- Studio and training previews use MPS with the same base. Alternate preview checkpoints, preview acceleration LoRAs, edit pairs and reference images are unavailable. Caption editing and image preparation are available in the browser. Optional captioners can run on CPU. The LiteRT library for automatic photo masks targets macOS 15.2 or later. You can use existing masks or paint them manually if it fails to load.
- Flux 2 Klein 9B, Fibo 2, Krea 2, Vimoo, ACE-Step and both MiniMax profiles remain outside Mac training. LoKR, sliders, full fine-tuning, quantized bases, 8-bit optimizers, video Studio and multi-GPU training are also unavailable.

## Troubleshooting and updates

- If Metal is unavailable, check **About This Mac**, your macOS version and the Python architecture. Run `python3.12 install_fizgig.py` again. Keep the app and its virtual environment together.
- Standalone Python builds can import Tk even when its file dialog is inaccessible behind Safari. Fizgig uses the in-page file and folder picker automatically with non-framework Python on macOS.
- Keep your `user_data` folder, datasets, model files, output folders and saved runs when updating. The ZIP has no Git checkout. `./update_fizgig.sh` refreshes dependencies in this copy. Use an updated Mac source archive for code changes.
- This archive was checked on Linux with miniature weights, an isolated HTTP server, simulated Mac browser settings and Apple Silicon dependency inspection. The separate M1 Pro session used a different working copy. This archive still needs its own full-size Metal and Safari checks.
