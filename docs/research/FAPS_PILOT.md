# Krea 2 matched patch pilot

This isolated [experiment](../../scripts/krea2_patch_pilot.py) implements the first five arms of the [independent review](FAPS_INDEPENDENT_REVIEW.md). The research branch includes a queue button. Ordinary Start Training and the launcher are unchanged. Use the same code and cache for every arm. No full-model CUDA run or quality claim yet.

## Retired style trigger

The FaPS queue strips the exact comma-separated tag `Ferwildir` case-insensitively from training, crop, validation and preview captions. The same rule applies to the folder and form trigger. Sidecar edits are unnecessary. When the trigger drops out, each image uses its own remaining tags. An image with no remaining caption is skipped during pilot selection.

For this dataset, start a fresh pilot and tagged review before the next continuation. Previous epoch 8 weights and caches used trigger-only conditioning. A new review can still render older exports with cleaned prompts. Compare validation losses within the same pilot because changing captions changes the measurement. The wolf prompt explicitly requests a solo portrait. Score single-subject adherence accordingly.

## One-click queue

In **Training**, choose Krea 2 and a single character folder. With an idle trainer and empty queue, click **Start FaPS test** beside **Add to queue**. No JSON or command line is needed. The three local RAW DiT, VAE and text encoder paths come from Preferences. Previews use captions from the actual selected images. The Samples tab supplies the seed only.

The first usable caption comes from the reproducibly shuffled selection. The second comes from the image with the least tag overlap with the first, ignoring the shared trigger and tag order for selection. Each preview uses the image caption after applying the tag exclusion below. If all tag sets match, only one caption is used. Missing, empty and trigger-only files are skipped. If none qualify, the test stops before training. See `prompt-sources.json` for the image filenames and captions. These are training examples, so this checks response to familiar tags and does not measure generalization.

Five real queue entries run in A, B, M, C, D order. Each gets eight epochs and at most 192 updates. The settings are fixed for the comparison, including INT8, 26 swapped blocks, Global Replay, Muon-ME, rank/alpha 32, batch one, no EMA and seed 42. A prepares the shared cache. The other arms check the base hash, configuration and cache. A failure holds the queue. Stop ends the current item. Hold pauses advancement between items. A missing baseline requires a fresh comparison. Removing a pending item leaves a partial report without a complete blind package. Individual pilot items cannot be reordered or edited. Normal queue jobs remain separate.

The pilot deterministically selects up to 24 distinct top-level images. Keep validation images outside this folder. It uses the folder or form trigger, including a common inferred opening tag, as a shared short caption when available. Otherwise it uses image sidecars. Check that the trigger is correct before starting. Crops are random and may miss defining features. With masked training enabled the pilot uses matching masks at zero floor and seeks nonempty crops. There is no automatic semantic crop check.

Fizgig’s aspect-ratio buckets produce a common field near 1 MP aligned to 32 pixels. Half-width and half-height views use one quarter of the pixels. Each source uses its own full-grid noise shift. The manifest records any upscaling. Smaller than half the target dimensions or more extreme than 4:1 is skipped. One matched detail box is taken from the normalized field per source. This is a screen for a practical speedup. Upscaled sources cannot establish original 1 MP detail retention.

Look under the selected LoRA output folder for **FaPS-date-time-ID**. The project folder includes private source copies, cached tensors, captions and model paths. Each arm saves its own LoRA, logs, checkpoint and gallery previews. The runner reloads the final BF16 export and generates 1024-square RAW previews at 28 steps and CFG 4.5. A also renders the base. A separate VAE process decodes the previews after training exits.

- **images.zip** contains shuffled images and prompts only. Score it before opening **unblind-key.json**.
- **comparison.json** records shared preparation time, per-arm timing, allocator peaks and prompts. Each arm’s elapsed time ends at export and excludes previews. The shared timer starts after source selection and bucketing. Inspect system memory and paging separately.
- **sources.json** and **selection.json** describe the sample, skips and unused files. The cache and working files can occupy several GB.

This queue is an equal-update comparison only. It does not automate equal-wall-time extensions, enforce the proposed overall six-hour budget or judge whether A learned the character. Check A’s samples early and stop if it fails. No learned frequency gating is enabled.

## Manual CLI alternative

### Prepare once

Use a separate folder with 24 distinct, upright 1024×1024 RGB training images of a known character. Keep four unrelated views of the same character outside the source list for validation. For this first comparison the grid is deliberately exact. A pre-resized source only retains its own available detail. Do not stretch portraits to square. Each short caption must be valid for the full frame and detail. Optional grayscale masks must align to the same upright field, white for training. Empty detail masks are rejected. The pilot uses area-averaged coverage without a background floor.

Make a UTF-8 JSON list. Paths are relative to the JSON. Omit origin for a deterministic uniform choice on the 16-pixel grid, or provide the reviewed top-left pixel coordinates of the 512 square. The valid range is 0 through 512 inclusive on each axis. The existing detail-seeking fallback is intentionally bypassed.

```json
[
  {"image": "01.png", "caption": "mytrigger, fox"},
  {"image": "02.png", "caption": "mytrigger, fox", "origin": [256, 128], "mask": "02-mask.png"}
]
```

From the repository root using Fizgig's Python environment in PowerShell, substitute real paths. Every destination must be new to protect previous results.

```powershell
$pilot = "scripts\krea2_patch_pilot.py"
python $pilot prepare .\sources.json .\preview --preview --cycles 2
```

Inspect each numbered folder's native, small and detail PNGs. Correct crops that omit the subject or contradict the caption. Regenerate the preview to a fresh directory after any edits. This stage is CPU only. The next command uses the normal Krea VAE and text encoder on CUDA. The preview plan checks the source pixels, masks, geometry, captions and visit order. Omitting --reviewed skips that comparison.

```powershell
python $pilot prepare .\sources.json .\patch-cache --cycles 2 --reviewed .\preview\plan.json --vae "D:\models\vae.safetensors" --encoder "D:\models\encoder.safetensors"
```

The cache includes copies of training views and caption text. Keep it private. Each view uses a separate pixel encode. Only a completed build creates ready.json. Cache metadata includes model file hashes, individual tensor file hashes, timing, source IDs and the visit schedule. Rebuild in a new directory for changed inputs. Never add these view folders to the normal training dataset.

## Run one arm per process

The example assumes 24 sources, eight visits per source and two prepared cycles. Start with a smoke run and then a fresh A. Run the other arms only after A visibly acquires the character in ordinary 1 MP inference. Replace the example model with the Krea 2 checkpoint used by the INT8 loader.

```powershell
$dit = "D:\models\krea2.safetensors"
python $pilot train .\patch-cache $dit A .\smoke --steps 2
python $pilot train .\patch-cache $dit A .\A --steps 192
python $pilot train .\patch-cache $dit B .\B --steps 192
python $pilot train .\patch-cache $dit M .\M --steps 192
python $pilot train .\patch-cache $dit C .\C --steps 192
python $pilot train .\patch-cache $dit D .\D --steps 192
```

|Arm|Every eight visits to each source|
|---|---|
|A|8 native full frames|
|B|8 downscaled full frames|
|M|2 native and 6 downscaled full frames, shuffled|
|C|4 downscaled full frames and 4 native detail crops, shuffled independently of noise|
|D|Same counts as C, with the 4 lowest actual sigma draws assigned to detail|

All arms share source order, native 4096-token timestep shift and a CPU Gaussian field per visit. Downscaled noise sums disjoint 2×2 groups and divides by two. Detail noise slices the corresponding field. B controls spatial resolution under A's shift, so stock low-resolution defaults are a separate comparison. One cycle is eight epochs. The cap defaults to the entire prepared plan. Set --steps explicitly for shorter runs.

Defaults are batch one, INT8, Global Replay, 26 swapped blocks, main transformer LoRA only, rank and alpha 32, Muon-ME at constant 0.00045, weight decay 0.01, norm clip 1.0, no EMA. The alternatives --method standard, --swap, --rank and --lr must be kept identical across arms. No automatic fit checks, optimizer substitution, validation, previews, background thinning, Selective, Refined INT4 or arbitrary buckets. Keep a known fitting configuration. Check dedicated and shared GPU memory externally and stop if sustained paging occurs.

## Results and continuation

Every four epochs and at the requested endpoint the pilot exports ordinary BF16 LoRA safetensors and replaces its latest resume.pt with native factors, optimizer, RNG and committed visit cursor. Allow disk space for both the current and pending state. Use only trusted local checkpoints. Resume to a new output directory with the same configuration and a higher **total** step count.

```powershell
python $pilot train .\patch-cache $dit B .\B-extra --resume .\B\resume.pt --steps 288
```

The resumed log starts a new elapsed clock. Sum relevant segments and account separately for restart overhead. Compare equal updates first. For matched time, use actual saved checkpoints under a common budget. The runner does not enforce a six-hour total across processes. Stop manually if the review budget is reached. The first screen covers 192 A updates and at most 384 each for B/M/C/D with 24 sources.

steps.jsonl includes selected view, sigma, loss, gradient norm, synchronized step seconds, CUDA event intervals and allocator peaks. Forward includes noise preparation and transfers. These intervals cannot separate overlapped H2D stalls. Elapsed includes manifest checks, base hashing, loading and saves. Compare cold times with preparation charges and warm times separately. The shared cache builds all views even for A. Use the recorded per-view encoding times to disclose the cost of unused views, and benchmark a dedicated cold build before claiming production savings. Measure whole-device usage, RAM and paging separately. Judge blinded matched prompts and seeds per the review, not training loss.

## CPU coverage

The miniature test suite uses real FamilyLoRA factors, a tiny transformer, synthetic tensors, and Muon-ME. The continuation test replaces model loading, encoders and CUDA telemetry with CPU fixtures. It checks exact factor and export equality after interruption, not actual CUDA determinism. The diagnostic probe now requires the matching adapter keyword, exact trainable membership and detached inputs. It remains restricted to an isolated Standard model. Do not attach mutable third-party hooks or a live optimizer.

### Forced full-view parity check

An additional CPU check used seed 11, the two-block tiny fixture with patch 2, real rank/alpha 2/2 factors, a synthetic 1×2×128×128 latent and 4096 image tokens. We forced A's sigma to the stock draw after generating the same full noise field (first visit of source a, seed 42). Both Standard and Global Replay returned loss 2.4028050899505615 through both stock training_loss and visit_loss. The maximum absolute factor difference after clipping at 1 and one Muon-ME update was zero in both comparisons. This tests the explicit loss path. The experiment normally decouples the time RNG from noise, so complete stock and pilot trajectories need not match.

### Queue verification

The CPU integration check ran the generated commands through the argument parser, using a miniature transformer, real LoRA updates and synthetic encoder, generation, decoding and GPU telemetry fixtures. It checked a non-square masked source, shared cache, all five exports, gallery naming and the six-way blind ZIP. Other tests cover persistence, duplicate prevention, failed launch and queue hold. The browser check verified Krea-only visibility and the empty-folder error. No full-size GPU, visual learning, Windows launch or performance qualification is implied.

## Follow-up test with existing exports

The first user run (24 images, 192 updates per arm) took 1547 seconds of training for A, 614 for B, 853 for M, 616 for C and 609 for D, rounded from comparison.json. The two original samples could not establish a quality advantage for scheduling. B, C and D were within seven seconds of each other. The initial six-seed comparison used unrelated prompts and cannot establish dataset fidelity. Evaluate the same trained weights with dataset captions before ranking methods.

With Krea 2 selected and the queue empty, choose the original dataset and output folder. Click **Compare FaPS exports**. This selects the newest completed FaPS pilot for that dataset by timestamp in its folder name. To target a particular run, set the output folder to that FaPS directory itself. Keep the original cache, work folders, manifests, images.zip and model files in place.

One queue job reads the current caption files for the original selected images and encodes the tags in a fresh Review-* folder. Keep the dataset sidecars and text encoder available. This also works for older pilots that used unrelated prompts. It renders the base and final A, B, C and D exports at 1024 square, 28 steps, CFG 4.5 and three new deterministic seeds per prompt. M is excluded to focus on downsampling versus patch selection. A repeat on the same run reproduces the seed list. No training is performed.

Open the new Review-* subfolder inside the pilot. Score images.zip using its scores.csv before opening unblind-key.json. Each folder has one prompt and seed with five shuffled outputs. Use review.json for provenance and original training timings. Check whether A visibly improves the target style over base, whether C or D preserve more fine detail than B without losing composition, and whether D consistently improves on C. Allow ties. If A barely differs from base, treat that pair as inconclusive. These samples test sensitivity to generation seeds only. They cannot establish robustness across training seeds or datasets.

## Static patch ratio test

In the dataset-tag review, C was closest to A by mean absolute RGB difference on five of six matched pairs. This measures similarity to the full-resolution export. Independent quality judgments and generalization remain open questions.

Select Krea 2, the original image folder and the same output folder. Click **Test patch ratios** with an idle trainer and empty queue. To choose a particular pilot, select its FaPS directory as output. The queue finds the latest completed dataset-tag Review directory there. Keep the original cache, models, checkpoints and review files including the prompt embeddings. No new prompts or crops are selected.

| Label | Full image visits | Fixed detail visits | Source |
| --- | ---: | ---: | --- |
| A | 8 at about 1 MP | 0 | Original baseline |
| B | 8 at about 0.25 MP | 0 | Original small |
| C25 | 6 at about 0.25 MP | 2 | New |
| C50 | 4 at about 0.25 MP | 4 | Original C |
| C75 | 2 at about 0.25 MP | 6 | New |
| C100 | 0 | 8 | New |

Counts are per image. The original static draw order determines nested crop visits. All three new jobs start from the same base and use the pilot's original eight epochs, training captions, masks, noise fields, timesteps, crop coordinates and sample order. Each job reloads its exported adapter and renders six images at the two review captions and three seeds each. The results reuse 18 original images and add 18 renders. M, D and the untrained base are excluded.

Look in the original pilot's new **Ratios-*** directory for **images.zip**, **comparison.json**, **prompt-sources.json** and **unblind-key.json**. Score each of the six shuffled sets before opening the key. Compare detail, overall framing and prompt adherence separately. Timing savings use training elapsed relative to A and exclude rendering. A failed job holds the queue. A fresh click after clearing incomplete jobs creates a new directory.

## Crop captions for staged-resolution follow-up

Reuse Fizgig's existing Crop Tool when preparing detail crops for the later staged-resolution experiments. Before training, pass each exact crop and its source image's original tag list to the vision model. Keep tags that meet the configured confidence threshold for that crop. Save the filtered tags alongside the crop and keep the original captions for whole-image views. Record the crop coordinates, confidence threshold and retained tags so a run can be reproduced without rescoring during training.

To measure the effect of caption filtering, start both continuations from the same 1 MP checkpoint and match the resolution schedule, crop boxes and update count. Use inherited captions in one run and the prefiltered crop captions in the other. Compare both against the starting checkpoint for retention of identifying details and correct placement of those details. Record preprocessing time separately from training time.

## Epoch 8 retention experiment

Use **Test staged resolution** in Krea 2 Training with the same dataset and original pilot output selected and the queue empty. The latest completed two-caption dataset-tag review supplies the prompts and existing epoch 8 samples. Keep the original pilot cache, models, A/work/resume.pt, A/B/C exports, review embeddings and source folder. The ratio jobs are optional.

Each job restores the original epoch 8 A weights, Muon-ME state and RNG position. Each continues independently for eight more epochs using the second cycle of the original matched source order and noise schedule. The shared 1 MP timestep distribution isolates the change in image size. Whole images and crops use the original training conditioning, including the original common trigger where applicable.

| Continuation | Epochs 9–10 | Epochs 11–12 | Epochs 13–16 |
| --- | --- | --- | --- |
| Full | 1 MP | 1 MP | 1 MP |
| Descending | 0.75 MP | 0.5 MP | 0.25 MP |
| Crops | 0.75 MP | 0.5 MP | 0.25 MP |
| Reinforced | 0.75 MP | 0.5 MP | 0.25 MP |

Crops replaces half of each image's visits in each stage with fixed native-detail crops centered around the original detail region. Reinforced follows that same pattern with every tenth visit replaced by a full-resolution update starting at update five. Actual dimensions follow the aspect bucket rounded to a 16-pixel grid. C50 is provisional. The first matched tag review and available ratio samples favored it by mean pixel proximity to A. C100 had 192 updates in the supplied log but lacked a finished sample set.

In Stages-* each job exports checkpoints at epochs 10, 12 and 16. Each checkpoint renders the first matched seed of each dataset caption at 1024 square. The blind archive contains 24 new images plus two reused starting references. Compare traits visible at epoch 8 against the control at each boundary. Distinguish loss of existing markings from slower improvement. Check the original loss, texture and composition separately. The comparison report includes measured training time with and without the shared phase, excluding previews and cache preparation. Per-stage seconds are sums of timed steps. Per-image fixed-noise loss uses sigma 0.5 on up to four distinct unused images at approximately 1 MP using the shared training caption or each held-out image’s own cleaned sidecar when training uses per-image tags. An empty validation list means the comparison is visual only.

## Resolution-aware block swapping

Choose the same Krea 2 dataset and original pilot output folder, then click **Calibrate block swap** with an empty queue. The calibration needs the pilot cache, epoch 8 A optimizer checkpoint, RAW DiT and VAE. It uses disposable updates and writes a new Swap-* directory. After calibration finishes, **Test staged resolution** automatically uses the latest matching profile for that pilot, checkpoint, GPU, PyTorch/CUDA build, pin preference and transfer ring setting.

The benchmark selects a large real bucket and uses whole images at approximately 0.25, 0.5, 0.75 and 1 MP. Each process starts at 26 and tests one setting from 26 down to 14 in steps of two. Each resolution starts from the same checkpoint with two warmup updates and five timed updates. Counts refer to the UI setting. Streamed blocks include the transfer ring slots. The report records actual resolution, loss, gradient norm, synchronized step time, host-to-device bytes, peak allocator memory, sampled device free memory and placement time. Free memory is sampled between steps and can miss transient peaks.

A candidate needs at least 512 MiB of sampled free memory, matched loss and gradient norm, and a median time improvement above 3%. A CUDA out-of-memory failure during a candidate grid ends that worker and retains smaller completed grids. A final process checks the selected counts in descending resolution order and restores 26 for evaluation. The profile falls back to 26 for a grid if switching costs outweigh the projected savings over the original stage length. Results are in Swap-*/comparison.json. A baseline or verification failure stops calibration.

Descending and Crops change placement at resolution boundaries. Full and Reinforced use the measured 1 MP placement throughout because Reinforced can receive a 1 MP example in any stage. Stage timings include placement changes. The total includes restoring the preview placement. Calibration screens one bucket, so actual multi-bucket continuation runs remain the end-to-end test.

## Combined continuation and rare features

Select the original Krea 2 folder and completed FaPS pilot with its tagged review. Keep the pilot models, cache, A/work/resume.pt, exports and comma-separated sidecars for every selected image. Download JTP-3 Hydra or WD EVA02 in the Crop Tool. With an empty queue click **Run combined FaPS test**. Full runs calibration first, reusing a verified profile when the hardware, settings and checkpoint match. Fresh calibration writes a sibling Swap-* directory. A failure holds the queue. The original pilot and earlier Stages-* studies remain intact.

| Arm | Epochs 9–10 | Epochs 11–12 | Epochs 13–16 | Crop selection |
| --- | --- | --- | --- | --- |
| Full | 1 MP | 1 MP | 1 MP | Whole only |
| StageA | 0.75 MP | 0.5 MP | 0.25 MP | Original C50 regions |
| StageB | 0.5 MP | 0.5 MP | 0.25 MP | Original C50 regions |
| StageC | 0.25 MP | 0.25 MP | 0.25 MP | Original C50 regions |
| StageD | 0.5 MP | 0.5 MP | 0.25 MP | Rare-tag C50 |
| StageE | 0.25 MP | 0.25 MP | 0.25 MP | Rare-tag C50 |

All six restore A's epoch 8 weights, optimizer and RNG state. Each uses the same eight further epochs, source order, learning rate, noise seeds and timesteps. A–E reserve approximately 10% of updates for whole 1 MP reinforcement, grouped at the ends of epochs 10, 12 and 16 to limit placement changes. Cumulative counts round to even pairs. With 24 images that gives 4, 6 and 10 full updates, 86 crops and 86 resized whole images. Crop positions match across arms and are balanced per source to within one visit per interval. The GPU placement follows the actual grid, including reinforcement. Output sample dimensions remain 1024 square.

Before training, the installed Crop Tool tagger (JTP-3 preferred) checks original and candidate boxes with its default keep threshold and category rules. The trigger or first tag and unknown tags retain the Crop Tool protections. Whole views keep the pilot conditioning. All crop arms use the filtered sidecar conditioning. D and E consider the original, four corners and center at each lower scale, skipping empty masks. Each recognized surviving general, character or species tag seen on fewer than all pilot images contributes confidence divided by the number of pilot images with that tag. The original wins ties. This uses image-level confidence within a box, without object localization. It changes crop choice while keeping image exposure fixed. Compare D to B and E to C. Full versus A–E also includes the effect of crop caption changes.

Inspect these files under the pilot's new Combined-* directory.

- **comparison.json** records continuation and total training savings against Full, validation losses, placement overhead and peak memory. Total includes the shared original eight epochs. Preparation, calibration and sampling are separate from training time. Check whether later training saves at least 30% while retaining detail.
- **images.zip** compares the two original dataset-tag probes at epoch 8 and all six arms at 10, 12 and 16. **rare/images.zip** compares epoch 8 and each final export on two rare-tag probes. If only one qualifying caption is available, two seeds use that caption. Score before opening each directory's unblind-key.json.
- **crop-audit.json** gives source names, pilot frequencies, thresholds, boxes in pixels, scores, dropped tags and selected captions. Check that targeted crops actually changed and inspect uncertain tags. Cached latents and text tensors live in views. The source images and sidecars stay unchanged.
- Each arm's **work/steps.jsonl** records source, view, loss, dimensions, swap count and timings. Compare fixed-noise validation and blind samples for retention. Training losses across different resolutions alone cannot establish retention.

## Follow-up experiments after Combined

Keep the current six-arm queue as the fixed baseline. Test each change independently from the same epoch 8 checkpoint. The aim is to identify what still needs work, locate the relevant region and use the cheapest resolution that preserves learned detail.

1. **Identify underlearned features.** Track per-image loss trends on repeated fixed-noise probes at comparable timesteps and resolutions. Cross-check persistent errors against visible tags and matched samples. A rare tag may already be learned, and high loss can reflect a poor caption or mask.
2. **Select crops using learning progress.** Compare rarity alone with rarity plus persistent loss. Use Crop Tool confidence to verify the target inside each candidate. Keep image exposure and crop counts matched, and log which regions change.
3. **Adapt 1 MP reinforcement.** Compare fixed bursts with bursts triggered by sustained deterioration on the original retention probes. First match the full-resolution budget to isolate timing, then test changing the frequency.
4. **Adapt resolution transitions.** Try stepping down when progress plateaus and retention is stable. Test a return to higher resolution when detail deteriorates. Log each decision, placement cost and time saved.

Reserve independent images and seeds for final scoring so the controller cannot tune itself to the evaluation set. Compare blind detail and rare-feature scores, validation loss, elapsed training time and peak VRAM before combining successful changes.

### Recovering a 26-block repeat mismatch

The December 12 combined run stopped before epoch 9 when the 1 MP repeat differed from the 26-block reference. All four verification grids used 26. The log contains timings only, so the cause and magnitude of numerical drift require the measurements in Swap-*/26.json and verify.json.

If the checkpoint, configuration and GPU match, the combined queue can reuse a completed all-26 repeat with seven finite loss and gradient measurements per grid. When the repeat exceeds tolerance, it warns and runs every arm with the original 26-block setting. The report records fixed-baseline mode and maximum absolute deltas per affected grid. This run measures the resolution and crop strategies with fixed swapping. A repeat with changed placements still needs to pass verification. Keep the Swap-* folder, clear the interrupted queue and launch a fresh combined comparison.

## Reinforcement after ten native epochs

Select Krea 2, the tagged image folder and a normal output directory. With an idle trainer and empty queue, click **Test reinforcement**. This standalone queue needs the local Krea 2 RAW DiT, VAE, text encoder and Crop Tool tagger (JTP-3 preferred, WD EVA02 supported). It selects up to 24 training images and up to four distinct unused tagged images for validation. With no holdouts, use the blind previews only. Ferwildir is removed. Original images and sidecars stay untouched.

Full16 trains 16 epochs at 1 MP. Its epoch 10 checkpoint includes training weights, Muon-ME state and RNG state. Each other job restores that checkpoint and trains epochs 11–16 using the same visits, noise seeds and timesteps. Keep 26 swapped blocks, Global Replay, INT8, rank 32 and the original fixed detail boxes. The Crop Tool filters tags on each actual detail crop once. Whole images retain their tags. No rare-tag targeting or swap tuning in this comparison.

| Arm | Target native share after epoch 10 | Native steps with 24 sources | Whole 0.25 MP | Detail 0.25 MP |
| --- | ---: | ---: | ---: | ---: |
| Full16 | 100% | 144 | 0 | 0 |
| R00 | 0% | 0 | 72 | 72 |
| R05 | 5% | 8 | 68 | 68 |
| R10 | 10% | 14 | 65 | 65 |
| R20 | 20% | 28 | 58 | 58 |

Correction bursts end at epochs 12 and 16. Cumulative budgets round to the nearest even number to preserve an exact 50/50 split across remaining visits. Increasing the rate replaces matched visits with native steps. The study varies the number of correction steps and keeps the two burst locations fixed. Small datasets may produce identical rounded budgets.

In the new Reinforcement-* folder, score images.zip before opening unblind-key.json. Each prompt uses the same seed across the epoch 10 reference and five epoch 16 exports. Check fine detail, style, composition, artifacts and agreement with tags. Compare fixed-noise holdout losses and training times in comparison.json. Training totals include the shared ten epochs once per strategy and exclude preparation, process startup and rendering. Check actual_pct before interpreting small differences. Each result.json reports continuation memory peaks. Inspect crop-audit.json and work/steps.jsonl for caption changes and per-source exposure. No GPU quality conclusions until the new experiment runs.

## Configurable Progressive resolution

On the FaPS research branch, select Krea 2 and a local tagged image folder. With an empty queue, open **Progressive resolution**. This launches one new LoRA. The existing **Test reinforcement** button keeps its fixed comparison protocol. The progressive run uses all distinct eligible images in the selected folder, including more than 24. It skips duplicates and missing captions, can upscale small sources, and records exclusions in selection.json. Original images, masks and captions stay unchanged.

Edit the first row to set the starting MP and number of epochs. Add or remove later rows as needed. Rows execute from top to bottom, including increases in resolution. For example, try 1.5 MP for five epochs, 1 MP for five, 0.5 MP for ten and 0.25 MP for twenty. Set reinforcement MP to 1 and leave rates on Auto for 0%, 0%, 10% and 10%. Clear an optional numeric field to restore Auto. The last successfully launched schedule is stored locally in the browser.

- The initial schedule uses ten epochs at 1 MP followed by six at 0.25 MP. Auto uses the highest scheduled MP for reinforcement unless overridden. Rates must be zero at or above that target. Blank rates default to 0% at every resolution. **Load preset C** restores the initial schedule with 50% detail crops below peak MP and adaptive block swapping. Saved explicit rates override Auto. Earlier study launchers are under **Progressive resolution → FaPS research tests**.
- Bursts end every two epochs within each stage and at the stage end. Counts round cumulatively within a stage. A burst replaces scheduled steps with whole images at the chosen reinforcement resolution. The update count stays fixed. Small datasets can round a low rate to zero.
- The largest required grid determines the source field of view. 1 MP uses the pilot's 1024-square reference. Actual aspect buckets and aligned dimensions vary. The schedule uses peak-grid timestep sampling throughout. Auto uses 50% fixed detail crops among ordinary updates below the peak. At zero crops no vision model is required. Otherwise install JTP-3 or WD EVA02 in the Crop Tool. Each scheduled detail view uses the filtered sidecar tags. Whole views use the original tags with Ferwildir removed.
- The training recipe remains INT8, Global Replay, rank and alpha 32, Muon-ME at 0.00045, batch one, seed 42, no EMA. Adaptive swap starts each grid at 26, steps down one after eight consecutive checks above 1.5 GiB free, and steps back up below 768 MiB free. It stays within 14–26 and restores 26 for previews. Fixed mode keeps 26. Sampled free memory cannot guarantee a fit or detect every shared-memory spill.
- The timeline projects relative training time from approximate RTX 4070 Ti rates at 0.25, 0.5 and 1 MP. Estimates outside that range are extrapolations. VRAM estimates use the existing form planner at 26 swapped blocks and exclude dynamic placement changes. Neither estimate gates launch.
- Under Progressive-*, experiment.json records the schedule, cache/ready.json records actual view sizes, boxes and filtered tags, and result.json summarizes stage counts, placement and timing. Progressive/work contains the step log, stage-boundary LoRA exports and latest optimizer snapshot. The final LoRA and sample folder are under Progressive. The research UI starts fresh runs and does not expose mid-run resume.

### Queue both studies

With an idle trainer and empty queue, open **Progressive resolution**, configure the schedule and check **Run reinforcement test first**. **Start all 6 runs** queues Full16, R00, R05, R10, R20 and then the custom progressive run. Both use the selected dataset and output parent. The comparison keeps its own 24-image limit, fixed swap and epoch 10 checkpoint. The progressive run starts fresh in a separate folder using the schedule selected at launch. It does not select a winner from the comparison. A failed stage holds the queue. The checkbox resets when the dialog reopens.

After the last report, the log prints **FaPS review ZIP ready** and the path to FaPS-review-*.zip in the selected output directory. Only this file is needed for review. It contains the two reports, schedules, tagged prompt sources, crop audits, step logs, available run console logs, validation, blind samples with scoring sheet and key, and progressive previews. Check captions, filenames and local paths in logs before sharing. It excludes dataset images, cached tensors, model weights, optimizer state and nested archives. A standalone reinforcement or progressive run also produces its own review ZIP.

## Detail retention after reinforcement

The 2026-12-13 reinforcement archive from run 004923-9aeca9 showed similar four-image validation means for R00 (0.067791), R10 (0.067771) and R20 (0.067767). The two previews suggested changes in shading and markings across all three. This small sample cannot distinguish the effects of lower resolution, detail crops and their filtered captions.

Select Krea 2, the original dataset and the output parent or the specific Reinforcement-* folder. With the queue empty, click **Test detail retention**. Keep the original cache, normalized inputs, view embeddings, model files, step logs, exported weights and Full16/work/epoch10.pt. The review ZIP alone cannot resume training. The queue selects the latest complete matching study by default and checks the source before training. A mismatch stops the queue. The source study stays intact.

| Label | Low-resolution updates | Whole 1 MP | Source |
| --- | --- | --- | --- |
| Epoch10 | None | Initial ten epochs | Original checkpoint |
| Full16 | None | All | Original control |
| A | Whole only | 0% | New Whole0 |
| B | Whole only | About 10% | New Whole10 |
| C | Half detail | 0% | Original R00 |
| D | Half detail | About 10% | Original R10 |
| E | Detail only | About 10% | New Detail10 |

All continuations start from the same epoch 10 optimizer and weights. They keep the original 26 swaps, source order, noise schedule, masks and filtered detail conditioning. With 24 sources, each of the three new runs takes 144 updates. B, D and E share the same 14 native updates. Compare A/C and B/D/E for crop effects, and A/B and C/D for reinforcement effects. Crop effects include caption filtering. The experiment does not isolate the captions themselves.

The last job renders all seven exports with the same three seeds per original dataset caption, including the original seed. Only evaluation drops bara, character name and Ferwildir. In the output parent, FaPS-review-Retention-*.zip contains blind previews, scoring sheet, answer key, step logs, validation and timing data, and twofold enlarged center crops for inspecting linework. These are fixed windows, so features can move outside them. References are downsized versions of the normalized training inputs for the prompts. Check them and the caption data before sharing. No model weights or latent caches are included.

### Separate progressive placement update

The same review's 32-image progressive run spent 55.6 seconds changing placement. Only Progressive resolution uses the new timing memory. It compares median step times within a resolution after two settling steps per eight-step window. A slowdown above 3% triggers a return to the best observed setting. On a grid change or manual VRAM reclaim, first return to 26 and sample free memory for three steps before reusing the remembered count. Low free memory invalidates the selection. The memory lasts for one run. These heuristics need GPU verification.

### Training toolbar cleanup

When adding or replacing a FaPS experiment, review the existing training buttons and remove unused or superseded shortcuts. Keep Start Training, Add to queue and active experiments easy to reach. Verify that users can still resume earlier runs and review their results before retiring a shortcut.

## Preset C selection

The 2026-12-13 retention run 042342-9610d0 measured 2,358 seconds for C versus 3,032 for Full16, including shared training and excluding preparation and previews. Four-image validation means were 0.067791 for C, 0.067771 for D and 0.067477 for Full16. C saved 98 seconds over D. The comparison used fixed 26-block swap. Validate adaptive placement and full-dataset quality separately. The dragon prompt for image (170).png asks for a dragon. Its supplied reference differs from that description, so exclude this pair from source likeness scoring pending a sidecar check.
