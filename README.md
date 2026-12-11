# Fizgig Advanced

**Prepare a dataset, train an adapter, and compare checkpoints in one app.**

Fizgig Advanced connects image preparation, caption editing, training, and checkpoint review. Use **Caption Workbench** to see which images the model is struggling with, **LoRA Royale** to compare epochs on the same seed, and **Studio** to adjust a LoRA block by block and export the result.

Maintained by [Murf-Code](https://github.com/Murf-Code). Built on [Fizgig](https://github.com/shootthesound/Fizgig), created by [Peter Neill](https://github.com/shootthesound) and developed with its contributors.

[Install](#install) · [Your first run](#your-first-run) · [Caption Workbench](#caption-workbench) · [Training](#training) · [Supported models](#supported-models) · [1.8 development preview](#18-development-preview)

<p align="center">
  <a href="#install"><img src="https://img.shields.io/badge/Install%20Advanced-6B4EC4?style=for-the-badge&amp;logo=git&amp;logoColor=white" alt="Install Fizgig Advanced"></a>
  <a href="https://console.runpod.io/deploy?type=GPU&amp;gpu=RTX+5090&amp;count=1&amp;template=bdrdew7hxw&amp;ref=vkb387ep"><img src="https://img.shields.io/badge/Deploy%20on%20RunPod-42336C?style=for-the-badge&amp;logo=runpod&amp;logoColor=white" alt="Deploy the Fizgig template on RunPod"></a>
  <a href="https://buymeacoffee.com/lorasandlenses"><img src="https://img.shields.io/badge/Buy%20Peter%20a%20coffee-42336C?style=for-the-badge&amp;logo=buymeacoffee&amp;logoColor=white" alt="Buy Peter Neill a coffee"></a>
  <a href="https://github.com/sponsors/shootthesound"><img src="https://img.shields.io/badge/Sponsor%20Peter-42336C?style=for-the-badge&amp;logo=githubsponsors&amp;logoColor=white" alt="Sponsor Peter Neill on GitHub"></a>
</p>

<p align="center"><sub>
  New to RunPod? <a href="https://console.runpod.io/deploy?type=GPU&amp;gpu=RTX+5090&amp;count=1&amp;template=bdrdew7hxw&amp;ref=vkb387ep">Sign up with Google through Peter’s referral link</a> to support the original Fizgig.
  <br>Before deploying, <a href="docker/README.md#give-it-a-disk-on-runpods-deploy-page">add a 300 GB Volume disk</a> and <a href="#rent-a-gpu">configure the template for Advanced</a>.
</sub></p>

<p align="center">
  <a href="https://www.youtube.com/watch?v=yrz0l6URGGk"><img src="docs/assets/fizgig_v8.jpg" alt="Original Fizgig v8 splash artwork, linked to the full YouTube tutorial" width="700"></a>
</p>

<p align="center">
  <a href="https://www.youtube.com/watch?v=yrz0l6URGGk"><img src="https://img.shields.io/badge/Watch%20the%20full%20tutorial-6B4EC4?style=for-the-badge&amp;logo=youtube&amp;logoColor=white" alt="Watch Peter Neill’s full Fizgig tutorial on YouTube"></a>
  <br><sub>Peter Neill’s original Fizgig walkthrough covers installation, dataset prep, captioning, training, and the workbench. <a href="https://youtu.be/F8F-vuiZd88">Watch the shorter app tour</a>.</sub>
</p>

## Advanced release notes

- **1.7 · Current release** — Caption Workbench adds Tags, Waterfall, and Constellation, plus per-image loss colors and next-epoch cache refresh for supported edits. [Release notes](docs/RELEASE_NOTES_advanced-1.7.md) · [GitHub release](https://github.com/Murf-Code/Fizgig-Advanced/releases/tag/advanced-1.7)
- **1.6** — Added MiniMax H3 Image training and support for multiple Image Validation groups. [Release notes](https://github.com/Murf-Code/Fizgig-Advanced/releases/tag/advanced-1.6)
- **1.5.2** — Auto Blocks Swap can use observed VRAM peaks from prior runs to improve its estimate. [Release notes](docs/RELEASE_NOTES_advanced-1.5.2.md)

[All Advanced releases](https://github.com/Murf-Code/Fizgig-Advanced/releases) · [1.8 development preview](#18-development-preview)

## Install

For a local install, clone the public Advanced branch. The updater uses Git.

```bash
git clone -b fizgig-advanced https://github.com/Murf-Code/Fizgig-Advanced.git
cd Fizgig-Advanced
```

| Platform | Install | Launch |
| --- | --- | --- |
| Windows · NVIDIA | Run `install_fizgig.bat` | `Launch Fizgig.bat` or `Launch Fizgig in browser.bat` |
| Linux · NVIDIA | Run `python install_fizgig.py` | `./launch_fizgig.sh` or `./launch_fizgig_browser.sh` |
| Windows · AMD ROCm | Install Python 3.12 and run `install_fizgig_rocm.bat` | `Launch Fizgig AMD.bat` or `Launch Fizgig AMD in browser.bat` |
| Linux · AMD ROCm (experimental) | Run `chmod +x install_fizgig_rocm.sh`, then `./install_fizgig_rocm.sh` | `./launch_fizgig_amd.sh` |

Open **Preferences → Download models for me** to get the files for your model. Hardware, disk space, Python and driver requirements are in the [installation guide](docs/INSTALL.md). Check the guide for your [model](#supported-models) before choosing resolution, precision and batch size.

### Update an existing install

Close Fizgig first. On Windows, run `update_fizgig.bat` for NVIDIA or `update_fizgig_rocm.bat` for ROCm. On Linux, run `./update_fizgig.sh` for NVIDIA or rerun `./install_fizgig_rocm.sh` for ROCm. If you already use the original Fizgig, clone Advanced into its own folder to keep both installs available.

### Rent a GPU

The upstream RunPod and Vast.ai templates can run Advanced. Set these environment variables before deploying.

```text
FIZGIG_REPO=https://github.com/Murf-Code/Fizgig-Advanced.git
FIZGIG_REF=fizgig-advanced
```

On RunPod, add the **300 GB Volume disk** during deployment. Once the log says **Ready**, open **Connect → HTTP port 8081**, sign in with the password from the log, and get your model from **Preferences**. Upload the dataset on **Start**. A pod pinned to a release keeps that version until you change its pin. [RunPod quick start](docker/README.md#quick-start-nothing-installed-on-your-computer) · [Storage and version pinning](docker/README.md) · [Vast.ai](docs/VAST.md)

## Your first run

1. **Start** — choose your dataset folder. For images, use **Image Prep** to crop, resize, filter for visual consistency, or make training masks.
2. **Captions** — review the images and captions in **Caption Workbench**. Add the trigger words you intend to use and check that tags describe the differences you want the model to learn.
3. **Samples** — write a few prompts to render at saved epochs. Include at least one pose, angle or setting outside your dataset so you can see whether the checkpoint follows a new prompt.
4. **Training** — choose the model and a preset, review resolution and memory settings, and start or queue the run.
5. **Review** — inspect validation loss and sample previews together. Use **LoRA Royale** to compare checkpoints and **Studio** to adjust and save a LoRA.

[Training guide](docs/TRAINING.md) · [Masked training](docs/MASKED_TRAINING.md) · [Face backends](docs/FACE_BACKENDS.md)

## Caption Workbench

The **Captions** tab gives you three ways to inspect the same dataset. The screenshots show the 1.8 development UI. All three views are available in 1.7.

### Tags

Review an image and its tokens side by side. Edit individual tags, write a natural-language caption, search the dataset-wide tag index, or review duplicates. When a caption has tags on its first line and prose below, bulk tag edits preserve the prose.

![Caption Workbench Tags view with a selected image, its caption tags, and the All Tags index](docs/assets/screenshots/readme/caption-workbench.webp)

### Waterfall

Scan the dataset as a continuous gallery. With **Loss Status** enabled for a tracked run, the colored outlines show which images are easy, still learning, or worth investigating.

![Waterfall gallery displaying a mixed-aspect-ratio dataset](docs/assets/screenshots/readme/waterfall.webp)

### Constellation

Select a tag to explore the tags it occurs with and find the corresponding images. The shared tag palette helps you follow the same groups across the map and tag lists.

![Constellation map focused on the upper body tag, with related tags and images arranged around it](docs/assets/screenshots/readme/constellation.webp)

### Take action on images

- Crop or remove an object in place. In supported runs, saved changes to images and captions refresh the affected cache entries at the next epoch. Edited masks and paired references can also refresh where supported.
- Right-click pictures in Tags or Waterfall to use them for **Image Validation** or **Sample Images**. A sample pairing starts with the image’s caption as its preview prompt.
- Sort or filter by per-image loss to decide what to review. Examine the image and caption together before making changes.
- Add supported stills to a running dataset when their shape fits an existing training bucket. New bucket shapes and unsupported media changes can require a restart.

[Caption Workbench release notes](docs/RELEASE_NOTES_advanced-1.7.md#caption-workbench-in-pictures)

## Training

| Workflow | Controls |
| --- | --- |
| Choose what to train | Per-model presets for LoRA. Eligible models also support LoKR, slider or edit adapters, or experimental full fine-tuning. |
| Work within your hardware | Precision and block swap options vary by model. Use the model guide to balance resolution, batch size, VRAM and system RAM. |
| Tune the update | Choose from optimizers including Prodigy, Muon, Automagic v4 and PoLoRA where supported. Adaptive LR can follow validation loss on eligible recipes. |
| Control what the model learns | Use subject masks, regularisation datasets, tag shuffle, timestep presets, and LoRA Isolation on compatible model paths. A frozen Context LoRA can supply an existing style or subject during training. |
| Follow the run | Watch loss, validation and sample previews. Use early stopping or keep a rolling best checkpoint, including the optional mid-epoch save in 1.7. |
| Manage several jobs | Pause and resume from saved state, queue runs, and revisit graphs, previews and checkpoints from **Runs & outputs**. |

Advanced 1.7 also includes **Krea 2 Text-fusion calibration**. See the [training guide](docs/TRAINING.md), [Krea 2 guide](docs/KREA2.md), [training maps](docs/TRAINING_MAPS.md) and [LoRA Isolation](docs/LORA_ISOLATION.md).

### Image Prep and captioning

Make crops from text prompts, carry tags into the cropped images, and create masks for photos, drawn characters and watermarks. For captioning, choose a natural-language captioner or a tagger such as WD EVA02 or JTP-3 Hydra. Face detection, look consistency and likeness scoring offer options for photos, anime, furry and fursuit datasets. [Face backends and setup](docs/FACE_BACKENDS.md) · [Masked training](docs/MASKED_TRAINING.md)

## Compare, repair and export

| Tool | What you can do |
| --- | --- |
| **Samples** | Follow the same prompts across checkpoints and use the available likeness and style scores alongside your visual review. |
| **LoRA Royale** | Render saved epochs with a fixed seed to see what changed. Make comparison sheets or export progressions where supported. |
| **Studio** | Compare baseline and adjusted renders, change block strengths, try variations, blend compatible LoRAs, and save the result as a new `.safetensors` file. |
| **Profiler** | Inspect which blocks contribute to a LoRA and use that report in Studio. |
| **Extract** | Make a lower-rank copy of a LoRA. |

The tools can work on your own runs and compatible LoRAs from elsewhere. Advanced 1.7 also includes experimental same-family base-checkpoint blending for selected models. [Studio guide](docs/STUDIO.md) · [Experimental model mixing](docs/EXPERIMENTAL_MODEL_MIXING.md)

## Supported models

LoKR, slider and edit training, full fine-tuning, and preview tools vary by model. Use the individual guides to check the supported checkpoint variants, training modes and memory requirements for your workload.

| Model | Dataset and setup | LoKR | Slider / Edit | Full fine-tune |
| --- | --- | --- | --- | --- |
| [Krea 2](docs/KREA2.md) | Still images. See the RAW base, precision and adapter options. | Yes | Slider | Experimental |
| [Anima](docs/ANIMA.md) | Still images. See checkpoint and preview settings. | Yes | Slider | Experimental |
| [SDXL](docs/SDXL.md) | Still images. See compatible checkpoints, including Illustrious, and presets. | Yes | Slider | Experimental |
| [Flux 2 Klein 9B](docs/KLEIN.md) | Still images, including paired edit datasets. | Yes | Slider + edit | Experimental |
| [Flux 3 Image Klein](docs/FLUX3.md) | Still images, including paired edit datasets. See experimental paths. | Yes | Slider + edit | Experimental |
| [Fibo 2.0](docs/FIBO2.md) | Still images. See model file and edit-training requirements. | — | Slider + edit | Experimental |
| [Qwen Image 2.1](docs/QWEN_IMAGE.md) | Still images. Train on Base and preview on Qwen’s Turbo model. | Yes | Slider + edit | Experimental |
| [MOSS-Image](docs/MOSS_IMAGE.md) | Still images. See Base training and SFT previews. | Yes | Slider | Experimental |
| [Z-Image Turbo](docs/ZIMAGE.md) | Still images. The guide also covers Z-Image Base setup. | Yes | Slider | Experimental |
| [MiniMax H3 Image](docs/MINIMAX_IMAGE.md) | Still images, with its own training and preview setup. | Yes | Slider + edit | — |
| [MiniMax H3](docs/MINIMAX_H3.md) | Stills, video clips, audio and voice. Includes [RefMods](docs/REFMOD_HOWDOI.md). | Yes | Slider | Experimental |
| [Vimoo 1.0 Lite](docs/VIMOO.md) | Stills and video clips. See the clip and preview settings. | Yes | Slider | Experimental |
| [ACE-Step 1.5 XL](docs/ACESTEP.md) | Music. Studio and Extract are available. | — | Slider | Experimental |

All listed models support LoRA training.

## 1.8 development preview

These screenshots and features are from the upcoming 1.8 work. The install commands above follow the public Advanced branch.

![Full Advanced 1.8 Setup page showing Krea 2 model and preset selection, LoRA parameters, optimizer, timestep distribution, and memory and precision controls](docs/assets/screenshots/readme/training-setup.png)

*Training Setup in the 1.8 development build, showing custom settings and an example VRAM estimate.*

![Advanced 1.8 live Training workspace with progress, validation charts, and the Per-image loss button](docs/assets/screenshots/readme/training.webp)

- **Training and validation together.** Switch between Setup and the live monitor. Expand charts, inspect loss and learning rate, and see the retained best checkpoint marked on the epoch graph.
- **From loss to the dataset.** Open the run in Caption Workbench from **Per-image loss**. **All Tags** follows the image filter so you can see which tags are present in the images you’re reviewing.
- **See where memory goes.** Inspect estimated VRAM, optimizer memory and system RAM as you adjust the training recipe. Supported paths add Refined INT4 for Krea 2 RAW and optimizer choices such as Muon-ME, Polaris-ME, Vesper-ME, PureSOAP and CAME.
- **Fill batches more deliberately.** Smart Bucketing groups compatible shapes. Balance Buckets uses controlled repeats to fill partial batches.
- **Repeat sample settings and choose your export.** Add `--seed 77` to sample prompts to give them the same seed. Studio adds an optional compact export for eligible LoRA mixes alongside exact export.

<img src="docs/assets/screenshots/readme/memory-planner.webp" alt="Training Setup memory planner with Total VRAM, Optimizer, and System RAM views" width="503">

*Illustrative memory breakdown from the development preview.*

![Studio block controls with the optional compact LoRA mix export](docs/assets/screenshots/readme/studio.webp)

<img src="docs/assets/screenshots/readme/pigeon-coffee.gif" alt="Animated ASCII pigeon with a steaming coffee mug" width="320">

[Full 1.8 development notes and contributor credits](https://github.com/Murf-Code/Fizgig-Advanced/blob/2b43a5451fe7e34c423ccd0b7623df4445d41978/docs/RELEASE_NOTES_advanced-1.8.md)

## Documentation and help

| Where to start | Guides |
| --- | --- |
| Install or troubleshoot CUDA and ROCm | [Install and requirements](docs/INSTALL.md) |
| Use the desktop, local browser or another device | [The app and web UI](docs/WEB_UI.md) · [Command line](docs/CLI.md) |
| Train the base model itself | [Full fine-tuning](docs/FINETUNE.md) · [Fine-tuning how-to](docs/FINETUNE_HOWDOI.md) |
| Use a second GPU or remote machine | [Helpers](docs/HELPERS.md) · [Helper previews](docs/HELPER_PREVIEWS.md) · [Training share](docs/TRAINING_SHARE.md) · [Move a run](docs/MOVE_RUN.md) |
| Run on a rented GPU | [RunPod and storage](docker/README.md) · [Vast.ai](docs/VAST.md) |
| Report a problem | [Advanced issues](https://github.com/Murf-Code/Fizgig-Advanced/issues). Include your OS, GPU, Advanced version and the relevant error. Remove private paths and run names from shared logs. |

The [unofficial Korean UI translation](https://github.com/ssain3d-lgtm/Fizgig-Korean-Translated-Ver) is maintained by @ssain3d-lgtm. See its repository for version compatibility.

## Credits and support

Peter Neill created Fizgig. [Murf-Code](https://github.com/Murf-Code) maintains Fizgig Advanced. Thank you to **TagGUI** for helping inspire Caption Workbench and to [ZenTrainer](https://github.com/Nynxz/ZenTrainer) for ideas used in the original Fizgig. Thanks to [@spaghettified26](https://github.com/spaghettified26) for the Pillow and PNG-reading improvements adapted from upstream [#398](https://github.com/shootthesound/Fizgig/pull/398) and [#399](https://github.com/shootthesound/Fizgig/pull/399), and to Peter for [benchmarking the Advanced Auto VRAM planner](https://github.com/Murf-Code/Fizgig-Advanced/issues/2).

[Contributors](docs/CONTRIBUTORS.md) · [Support Fizgig Advanced](https://buymeacoffee.com/murf_) · [Support Peter’s original Fizgig](https://buymeacoffee.com/lorasandlenses) · [Sponsor Peter on GitHub](https://github.com/sponsors/shootthesound)

## License

Fizgig Advanced is available under the [Apache License 2.0](LICENSE). See the [original copyright and notices](NOTICE) and [third-party credits and licenses](docs/THIRD_PARTY_NOTICES.md). Model weights are licensed separately by their publishers.

Copyright © 2026 Peter Neill.

## Working with me

*Peter Neill, creator of the original Fizgig*

I'm available for consulting on local AI training pipelines, custom workflow tooling, and
private model work — the same engineering that's in Fizgig, applied to your studio's
hardware and IP. Get in touch: **peter@shootthesound.com**.
