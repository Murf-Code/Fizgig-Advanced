# Fizgig Advanced 1.8: More room to train

This is the update for anyone who’s watched a training step crawl and wondered what was eating their VRAM. Fizgig Advanced now shows where your VRAM and system RAM go across model families, gives you more ways to fit the run you actually want, and puts the controls you reach for most right beside the live results. There’s Refined INT4, a training-tuned 4-bit option for Krea 2, new optimizer options, and smarter batches. The **Per-image loss** button on Training now opens the Caption Workbench for that run, where you can review problem images and edit their captions. Then there are the little things: one seed per preview prompt, smaller Studio mix exports, a real Windows launcher, and an ASCII pigeon that brings its own coffee.

## The training desk got a rebuild

![Live Training dashboard with the log, Per-image loss button, and validation charts. Contributor capture with the run name anonymized; not a benchmark.](assets/screenshots/more-room-to-train/01-training.webp)

*Live Training dashboard with the log, Per-image loss button, and validation charts. Contributor capture with the run name anonymized; not a benchmark.*

- **Setup and Training are two sides of one workspace.** Set up a job, then flip to its live monitor without losing your place. The live indicator tells you when a run is actually active.
- **The common controls stay within reach.** Start, Queue and live run controls share the top area; the job selector lives with the queue. Empty queue space folds away instead of taking up the sidebar.
- **Settings have a home.** Search for a setting, open **Training & model** or **Data and captions** for the deeper options, and find the model output folder in Preferences. Familiar controls are still there, arranged around the job you’re setting up.
- **Combined or individual charts.** See training and validation together or give loss, learning rate and the other metrics their own views. The legend is clickable, charts can expand, and epoch-snapped hover is optional. A learning-rate chart tells you the rate, not just the epoch.
- **Best saves are easier to spot.** A star marks the retained best checkpoint in the epoch graph. Rolling-best filenames include the actual saved step, which is handy when the save lands mid-epoch.
- **The live ticker says what the trainer is doing.** Caching, training, validation, sampling, saving, restoring and reclaiming memory get distinct messages. Warnings use a softer gold, errors stay red, and live metrics update without making every number flash.
- **Previews right beside the run.** The Training monitor shows the latest samples and can take you to the full gallery. Switching to Samples scrolls to **Previews so far**, even if the gallery is still settling into place.
- **Easier to copy and troubleshoot.** Copy the full run spec or read the wrapped live console. Cache progress counts completed captions, and the log calls out cache finalization and trainer startup instead of going quiet between stages.
- **A little life while you wait.** Empty charts use ASCII signal, waterfall and waveform displays or a pigeon with a steaming number-one mug. Theme-aware controls and hover effects carry through the workspace.

## A VRAM planner for more than one model

![The Total VRAM, Optimizer and System RAM views. The example memory breakdown is for illustration only, not a measured or predicted fit.](assets/screenshots/more-room-to-train/02-vram.webp)

*The Total VRAM, Optimizer and System RAM views. The example memory breakdown is for illustration only, not a measured or predicted fit.*

- **A live memory budget for the model you picked.** On supported recipes, Total VRAM shows the estimated training footprint, existing GPU use, free space and overflow against your card’s dedicated memory. It’s a shared planner across families such as Krea 2, Anima and SDXL, with model-specific estimates and clear labels when a number isn’t available.
- **An optimizer budget of its own.** Planned adapter weights, gradients, optimizer state, temporary workspace and EMA are broken out where the model provides enough information. Rank, precision, batch, accumulation and the chosen optimizer can change the estimate.
- **See where the model lives.** The panel shows the resolved precision and swap count, what stays on the card, and what’s staged in system RAM. Host availability and the transfer buffers are accounted for separately from dedicated VRAM.
- **One planning path for the preview and launch.** Fresh form edits invalidate stale estimates; the graph distinguishes estimates, measured reference points and configurations it can’t fully size. It offers practical adjustments instead of showing an unexplained blank.
- **See which stage needs the most memory.** Where the planner has enough data, it separates loading, training and preview costs. It shows when it can reuse a matching measurement and when it falls back to an estimate. One model-specific fix: Krea 2 no longer adds an automatic 2 GiB cushion on top of the actual budget and configurable margin.
- **Warnings instead of a stop sign for an estimate.** An estimated memory shortfall or calibration pressure can warn without blocking a run by itself. Invalid configurations and real allocation errors still apply. Slow-step messages also flag possible Windows shared-memory spill.
- **A smaller default cushion.** The default training VRAM margin is **0.3 GiB**, still adjustable in Preferences. Leave more if other apps share the card.
- **See what Auto picked, and keep your overrides.** Where supported, Auto weighs precision and block swap against GPU and system RAM. It respects manual choices rather than changing your batch, rank or resolution to make a number fit. You can even estimate the optional Refined INT4 recipe before downloading its archive.
- **More than still-image LoRA.** The planner now includes fine-tune window estimates and reference estimates for MiniMax H3 and Vimoo video workloads, including clip length and the selected optimizer where supported. Reference estimates are not fit guarantees.
- **More useful local readings.** Measured phase peaks, matched prior runs and allocator-pressure notes help explain why a prediction differs from reality. Anima also has a portable reference for comparison, separately labeled so it isn’t mistaken for your card’s result.

## More ways to fit a run and tune performance

![Refined INT4 selected in Krea 2 Setup. Contributor capture with the LoRA name anonymized. The custom optimizer settings and VRAM estimate are from an earlier build, not release defaults or a fit guarantee.](assets/screenshots/more-room-to-train/03-performance.webp)

*Refined INT4 selected in Krea 2 Setup. Contributor capture with the LoRA name anonymized. The custom optimizer settings and VRAM estimate are from an earlier build, not release defaults or a fit guarantee.*

- **Faster block swap is better behaved.** Frozen weights can stream from RAM without copying them back on the fast path. Stream Sync work tightened backward recomputation, preview parking and VRAM reclaim; faster swapping and optional pinned host RAM have clearer preferences and buffer accounting.
- **Anima and SDXL/Illustrious get manual block streaming.** Supported frozen base blocks can stream host-to-device too. The existing Auto defaults don’t silently switch to this new path.
- **Refined INT4 is Krea 2 RAW quantized to 4-bit and tuned for training.** The refinement targets both forward outputs and backward gradients, not just weight compression. In a [matched 10-epoch LoRA comparison](https://github.com/Murf-Code/Fizgig-Advanced/blob/6403c909ccfd6f1ed59c0de7a8d901d59f3b756e/docs/memory-bank/hybrid-int4/RESEARCH_STATUS.md#L807-L813), its final held-out loss was close to native INT8 when both adapters were evaluated on the same RAW base. That’s one test, not a guarantee for every dataset. It’s a [6.46 GB projection archive](https://huggingface.co/Murf-Codes/Krea-2-RAW-Refined-INT4), not a standalone model. It needs the matching Krea 2 RAW base and an NVIDIA CUDA card with BF16 and Triton support. Download it through Preferences or on first use; if you swap blocks, use Faster block swap. The archive is distributed under the [Krea 2 Community License](https://huggingface.co/krea/Krea-2-Raw/blob/main/LICENSE.pdf). It targets lower weight storage; it doesn’t cut total training VRAM in half or guarantee higher throughput than native INT8.
- **Use the packed base with the ordinary workflow.** Supported NVIDIA CUDA LoRA paths include checkpointed Standard, Global Replay and Selective Replay. Queue and Resume remember the actual base/archive used so a saved run doesn’t silently resume on a different one. Legacy NF4 is no longer a fresh Krea 2 Auto fallback.
- **Real fixed multi-image Krea 2 batches.** Supported Standard and Replay recipes can do more than one image per batch, including eligible Refined INT4 jobs. Per-image noise, losses and masks are handled per example. This is fixed batching, not Auto batch sizing.
- **Krea 2 attention and compile options.** Unpadded grouped-query attention skips fake padding tokens. Explicit Compile Blocks expands to supported send-only Standard and native INT8/BF16 Replay paths; Refined INT4 compiles selected surrounding math, while packed projections and transfers stay eager. These are opt-in. [Upstream measured about 9% faster steps on an RTX 5090](https://github.com/shootthesound/Fizgig/pull/427) for unpadded attention; that’s not an Advanced result or a number to expect on every card.
- **Selective LR compensation.** Supported Krea 2 Selective recipes can compensate for updating fewer blocks. This changes the learning update, not which blocks are physically on the card. Existing runs keep their saved behavior.
- **Experimental CPU EMA.** Keep the averaged weights in system RAM rather than on the card in supported training paths. Preview, save and resume synchronize with those weights. The trade is host RAM and transfers, so benchmark it on your recipe.
- **Vimoo has a friendlier preview memory path.** Clip planning uses shared memory inputs, decoding can retry in tiles after an out-of-memory error, and final preview assembly can move to CPU rather than piling onto GPU memory.
- **ROCm is handled more deliberately.** Cache stages release allocator memory without invalidating good caches; device selection and host pinning are aware of HIP, and CUDA-only shortcuts aren’t assumed to work on AMD. This is compatibility work, not certification for every AMD card.

## New optimizers and controls

![Training Setup’s searchable optimizer picker showing additional optimizer options.](assets/screenshots/more-room-to-train/04-optimizers.webp)

*Training Setup’s searchable optimizer picker showing additional optimizer options.*

- **Muon-ME** brings a memory-conscious Muon update path as a selectable recipe. It cuts temporary optimizer work buffers rather than changing your model or resolution. In one [isolated rank-64 CUDA check](https://github.com/Murf-Code/Fizgig-Advanced/blob/6403c909ccfd6f1ed59c0de7a8d901d59f3b756e/docs/memory-bank/matrix/docs/experiments/MUON_ME_CUDA_RESULTS_20261125.md), temporary optimizer allocation went from about **1,358 MiB to 60 MiB**. That’s the optimizer step, not the whole run.
- **Polaris-ME** is the bounded-workspace PoLoRA option, with the paired-factor recipe and its Magnitude control kept alongside the normal optimizer settings.
- **Vesper-ME** brings the compact LoRA-TSD recipe out as its own optimizer choice. It isn’t tied to Selective Replay; supported paths have configurable starting LR, Adaptive LR, fixed or disabled EMA, and epoch-safe early stopping.
- **PureSOAP** adds a bounded SOAP option and puts the **512 default preconditioner cap** right in the main optimizer settings and memory plan. Legacy SOAP settings are handled separately rather than presenting an extra new-run choice.
- **AdamW-ME, Lion-ME and AdEMAMix-ME** are experimental bounded update variants. Bounded means their temporary grouping is controlled; it does not mean every one is leaner or faster than its native/fused counterpart. The redundant AdamW8bit-ME alias isn’t a second optimizer in the picker.
- **BF16 adapter support is broader.** Supported ME and PureSOAP recipes can train BF16 factors while retaining higher precision where the optimizer needs it. The planner budgets the actual storage instead of assuming every adapter and moment uses the same dtype.
- **CAME returns as an optional fixed-rate adapter optimizer.** It keeps full-precision resume state and doesn’t change preset defaults. It’s not advertised here as a full-fine-tune optimizer.
- **Prodigy + Schedule-Free joins the picker.** It adapts its rate without a separate LR schedule, and uses the appropriate averaged weights for evaluation and export while keeping the working weights for continuation. Ordinary Prodigy remains available.
- **Optimizer settings stick to the right optimizer.** Switching recipes or loading a preset doesn’t leak args from the previous choice. Bad or duplicate arguments get an explanation instead of quietly launching AdamW or another substitute.
- **Learning-rate controls are easier to read.** Adaptive LR starts from the chosen rate for supported recipes, Magnitude is available in the main panel where it applies, and a model-aware **Training Step Distribution** graph shows how the run is spread across noise levels.
- **Loss Watch isn’t an optimizer lockout.** Per-image tracking remains available when you change optimizer, and eligible per-image weighting and recaption workflows no longer disappear just because you picked a different update rule.

## Batches, masked training and validation

![Smart Bucketing and Balance Buckets alongside the original Enable Buckets setting.](assets/screenshots/more-room-to-train/05-batching-validation.webp)

*Smart Bucketing and Balance Buckets alongside the original Enable Buckets setting.*

- **Three explicit bucket modes.** Use **Enable Buckets** for ordinary shape grouping, **Smart Bucketing** to place compatible shapes together and fill more batches, or **Balance Buckets** to use controlled repeats to fill partial buckets. Pick one; exact plans and exposure rules are preserved when the job is queued or resumed.
- **Short batches still count correctly.** The final partial accumulation window uses the images it actually contains instead of being underweighted. Fixed multi-image batches use the same per-image loss accounting, and shared-training learning rate follows global update boundaries across uneven splits.
- **Regularisation gets a fairer turn.** Capped sets rotate underrepresented shapes without changing the planned epoch batch count; a new schedule avoids starving small buckets where a feasible exchange exists. Older checkpoints keep their saved schedule.
- **One caption for a regularisation set.** Give otherwise uncaptained regularisation pictures a shared default caption; individual captions can still take precedence.
- **Experimental masked background reduction.** Choose **All, Half or Quarter** of the background to process where supported, while the masked subject stays in. It’s separate from TREAD, and full validation still sees the whole image. It can change what the model learns about backgrounds, so compare previews.
- **Background reduction across more models.** Krea 2 supports the batched path in Standard and Global/Selective Replay; Standard LoRA gains supported paths for MOSS-Image, Anima/2.9B, Z-Image Base/Turbo, Qwen Image 2.1, Klein, Flux 3 Image Klein, Fibo 2 and MiniMax H3 Image. The variable-token family path can combine per-image losses into one logical batch; that doesn’t make it a fused forward or a verified speedup. SDXL isn’t included in this list.
- **Isolation masks and captions behave better.** Subject/stranger composites keep the intended subject region and use clearer split-screen captions, without throwing away Advanced’s caption variants.
- **Simpler Image Validation setup.** One visible switch, with two groups of two as the starting setup. Holdouts follow the original image through resized or detail-crop aliases, so an excluded image cannot sneak back into training through a derived copy; Resume keeps the saved split.
- **Validation, early stop and best saves agree.** Shared validation runs at settled updates. A saved best checkpoint belongs to its own run, and the bookkeeping survives a restart. A failed or interrupted write can’t publish an unfinished best as if it succeeded.
- **Less cache work, safer reuse.** Where live refresh is supported, edited captions, masks and paired inputs are checked against the current files. New stills use the existing next-epoch admission path where their bucket fits; unsupported changes get a message instead of silently using stale data. Krea 2 also gains stronger checks for reusing clean text and VAE caches.

## Caption Workbench upgrades and Image Prep

![Caption Workbench in Tags view, with Per-image Loss turned on, the image’s tags on the right, and the searchable All Tags index below. Contributor screenshot with the local path removed.](assets/screenshots/more-room-to-train/06-caption-workbench.webp)

*Caption Workbench in Tags view, with Per-image Loss turned on, the image’s tags on the right, and the searchable All Tags index below. Contributor screenshot with the local path removed.*

**Caption Workbench shipped in 1.7.** This update adds a quicker route from training loss to the images you want to review, better filtering, and a richer Constellation view.

- **Constellation got a second pass.** The updated map, Waterfall and Tags views work together with Advanced’s filters and styling. Tag relationships are easier to explore, and the map does less per-frame work on dense datasets.
- **Go straight from Loss Watch to the pictures.** The per-image loss action opens Caption Workbench with the correct run and image filters, with filename or relative-loss sorting available. The learning-state colors stay readable across themes.
- **All Tags follows the image filter.** If you’re looking at 22 “Worth a look” pictures, you see tags and counts for those pictures, not the whole folder. This applies across the image-filter dropdown. Removing a tag via the dataset-wide action still has dataset-wide scope.
- **Large folders feel lighter.** Caption listing can load progressively and cancel stale scans. The thumbnail cache and graph work are bounded, and edits, reviews and file actions follow the real file even in nested folders.
- **More control over the picture browser.** Waterfall remembers your image scale from **50–150%**; double-click to reset it. In desktop mode, **Open File Location** can take you to the selected original on disk.
- **See the whole caption’s token count.** Workbench uses the selected model’s tokenizer on the full caption. It highlights counts above 75 as a heads-up, not a hard cap.
- **Duplicate review is easier on the eyes.** Expand long captions, open full-size thumbnails, compare images side by side or with an overlay, and keep multiple images when they’re similar but useful. The caption and image panels are easier to resize and navigate.
- **AVIF works through the prep workflow.** Masking, detail crops, resizing and conversion can see AVIF files, alongside the supported formats already used for training. Bulk captioning and image discovery agree about media types, and a folder named like an image doesn’t hide a real original.
- **Thumbnail transparency is more faithful.** Uncommon 16-bit grayscale PNG transparency is honored in thumbnails, and the preview follows the model’s ordinary transparency treatment. This isn’t a change to what counts as a training mask.
- **RMBG-3.0 soft mattes.** Keep partly transparent hairs, fur and whiskers around a subject instead of forcing a hard edge. Bria’s model paints the matte in four steps; save the raw matte and fine-tune grow, feather or threshold on CPU without rerunning the model. This is an optional NVIDIA path with separate model downloads and **non-commercial weights**; see [mask setup and licensing](https://github.com/Murf-Code/Fizgig-Advanced/blob/6403c909ccfd6f1ed59c0de7a8d901d59f3b756e/docs/MASKED_TRAINING.md).
- **Cleaner masking and detector setup.** Subject-only and watermark-oriented choices are clearer. Install supported watermark detectors from Image Prep, or import a local YOLO `.pt` and convert it to ONNX. Conversion, downloads and picture processing show progress and actual outcomes.
- **Caption a clip from more than one frame.** Qwen3-VL can use **1, 4 or 8 frames** for a video caption. One stays the default; use more when the action matters more than the opening frame.

## Studio, Samples and models

![Studio’s block controls and opt-in compact LoRA mix export.](assets/screenshots/more-room-to-train/07-studio.webp)

*Studio’s block controls and opt-in compact LoRA mix export.*

- **Compact Studio LoRA mixes.** Export a smaller rank-compressed mix and see how much of the combined update was retained. **Exact export is still the default** when you need the uncompressed mix.
- **Nudge all block strengths together.** Make small global adjustments without defeating block locks, donor settings or Undo.
- **Less waiting on Studio handoffs.** Studio, Royale and other generation tools hand off worker ownership more reliably, cancel loading work cleanly, and can give the GPU back to training. Failed Studio saves surface a clear error instead of staying on “Saving…” forever.
- **LoRA Royale and Style Score fixes.** Epoch picks survive comparison-sheet rendering and stale style-reference caches are invalidated when they should be.
- **A fixed seed for any preview prompt.** Add `--seed 77` to a line to keep that prompt’s seed stable across epochs. Unmarked prompts keep their usual seed sequence. Use the same seed on two lines to compare prompt changes.
- **Paired likeness follows the actual reference.** Removing or repicking a reference refreshes the affected badge without wiping unrelated scores, and a late result won’t put the old match back.
- **Optional blur for generated stills.** Turn it on in Samples if you want uncertain or NSFW previews obscured until you reveal them. Classification runs locally on CPU; it doesn’t upload images, alter files or cover video/audio. It’s a visual aid, not moderation.
- **Anima 2.9B gets its own model entry.** Gazingstars123’s community expansion takes the base from **28 to 40 blocks**, shares the text encoder and VAE, and gets its own presets and memory recipe. Its LoRAs are for 2.9B and compatible merges, not standard Anima.
- **Official Anima Turbo previews.** Anima Base LoRAs can use CircleStone Labs’ **Turbo v1.2 or v1.2b** for supported previews. Training stays on Base; 2.9B keeps its own preview path rather than loading a 28-block Turbo file.
- **Model-specific updater downloads.** Choose the model families you want instead of pulling every optional set; ordinary update behavior and first-use downloads are still available.

## Launch, recovery and everyday reliability

![Animated loop of the ASCII pigeon and its steaming #1 mug while the Training graph waits for data.](assets/screenshots/more-room-to-train/08-pigeon-coffee.gif)

*The waiting pigeon and its steaming number-one mug in the Training graph placeholder.*

- **Native launch shortcuts.** Windows x64 gets `Fizgig.exe`; Linux x64 gets `./fizgig` (glibc 2.34+). They use the existing installed environment rather than bundling Python or CUDA. Desktop, browser and headless modes are available, and the old launch scripts still work.
- **The ASCII pigeon gets out of your way.** The picture is made from text frames, with a static reduced-motion fallback. No fixed wait before the menu, no little fallback bird flashing in, and the Windows splash doesn’t pin itself over your other apps.
- **Fewer chores on the startup path.** Startup overlaps independent reads, reuses GPU and settings information, and defers hidden views and heavy imports until needed.
- **Recover the interface without restarting training.** A stalled or reloaded desktop view can recover independently of the trainer. Recovery uses bounded retries, a matching ready signal and safe restoration of supported setup draft/view state. WebView2 failure can fall back to the browser. Linux recovery hooks and diagnostics are included; this is not a claim that every spontaneous black screen is fixed.
- **The live graph moves less data.** If history hasn’t changed, the server sends a tiny acknowledgment. If it has, it can send only the changed tail. Full snapshots still cover newer sessions and incompatible history, and a failed fetch leaves the last good graph visible. The serialized snapshot cache is capped at **4 MiB**.
- **Background tabs do less.** Hidden charts, preview requests, per-image history and checkpoint scans do less repeated work. Old replies can’t replace a newer view, and duplicate polling doesn’t pile up.
- **Your saved setup is harder to lose.** Preferences, presets, model paths, Studio setups, the queue and run history use durable saves and recovery from validated backups.
- **Resume points are safer.** State is validated before it’s written or restored, incomplete saves leave the last verified generation intact, and resume restores the relevant optimizer/scheduler/random state. Nonfinite values are checked at important boundaries instead of being silently published to a LoRA.
- **Pause and Stop are more reliable around early stages.** Stopping before the first subprocess prevents it from launching; pause/save feedback stays visible through transitions, and reopening the app doesn’t deliberately kill work already running.
- **Optional phone notifications.** Use **Preferences → Push Notifications** to send selected run, queue, cache and preview events to ntfy. It’s off by default; run names are opt-in and no images or training logs are sent. Use a private topic if you need access control.

## For people who like to kick the tires

![The LoKR factor control in Training Setup.](assets/screenshots/more-room-to-train/09-developer-options.webp)

*The LoKR factor control in Training Setup.*

- **Experimental GPU memory simulator.** An isolated developer tool can exercise allocation bookkeeping and modeled launch/training/preview paths with model headers instead of full weights. The CPU allocator tests and CUDA-enabled simulation harness are separate; neither predicts what a physical GPU is guaranteed to fit. [Developer guide](https://github.com/Murf-Code/Fizgig-Advanced/blob/6403c909ccfd6f1ed59c0de7a8d901d59f3b756e/docs/GPU_MEMORY_SIMULATOR.md).
- **Better diagnostics for the weird stuff.** Optional startup timing traces separate app boot, WebView and login/menu readiness. Desktop diagnostics distinguish renderer memory from GPU helper memory so a profiler’s own footprint isn’t mistaken for an app leak.
- **LoKR setup shows the right knob.** The run summary reports the selected factor so you can tell what the current recipe will use.

## Credits

![The in-app About panel credits Fizgig creator Peter Neill and the Advanced fork.](assets/screenshots/more-room-to-train/10-credits.webp)

*The in-app About panel credits Fizgig creator Peter Neill and the Advanced fork.*

Fizgig Advanced builds on [Fizgig](https://github.com/shootthesound/Fizgig) by **Peter Neill (@shootthesound)** and its contributors. Thanks to everyone who shared code, measurements, reports and ideas upstream. These are selective ports and adaptations, not a claim that Advanced includes every change from a given upstream version.

| Feature or contribution | Credit and source |
| --- | --- |
| Frozen streaming and preview parking | **@knoic** for [streaming and checkpoint recomputation #403](https://github.com/shootthesound/Fizgig/pull/403); **@shootthesound** for [parked preview adapters](https://github.com/shootthesound/Fizgig/commit/5b3b8e479183af6f2f24e6e4625336838d67ba5c), reported by **@spinolover**, and [optional pinned RAM](https://github.com/shootthesound/Fizgig/commit/bcd6333df). |
| Krea 2 attention, swap and compilation | **@knoic** for [unpadded attention #427](https://github.com/shootthesound/Fizgig/pull/427), [Compile Blocks with Faster swap #426](https://github.com/shootthesound/Fizgig/pull/426), and [ring-size work #428](https://github.com/shootthesound/Fizgig/pull/428); **@shootthesound** for upstream integration. Advanced extends and accounts for its own replay and packed paths separately. |
| Masked background reduction and Isolation | **@shootthesound** for [background thinning](https://github.com/shootthesound/Fizgig/commit/768f9c55763c4abf4a7d0a0f57525b928fda463f) and [Isolation mask/caption work #407](https://github.com/shootthesound/Fizgig/pull/407). Advanced added its own cross-family and batched integration. |
| Compact Studio exports, block nudges and AVIF | **@shootthesound**, with **@CognitiveDiffusion** for [compact export #411](https://github.com/shootthesound/Fizgig/issues/411) and **@DarkAlchy** for [block nudges #441](https://github.com/shootthesound/Fizgig/issues/441). AVIF sources: [masks](https://github.com/shootthesound/Fizgig/commit/74c337df), [crops](https://github.com/shootthesound/Fizgig/commit/05a73a51), [resize and convert](https://github.com/shootthesound/Fizgig/commit/3c3e95c8). |
| Preview seeds, default regularisation captions and multi-frame captions | **@shootthesound** and **@NiceDragon8066** for [seeds and shared captions #420](https://github.com/shootthesound/Fizgig/issues/420); **@shootthesound** and **@CognitiveDiffusion** for [multi-frame clip captioning](https://github.com/shootthesound/Fizgig/commit/b9bb03b5ae9aa34d72db3a79c801021a9754253f). |
| CAME | **Yang Luo** for the original MIT-licensed implementation; **@shootthesound** for the [Fizgig integration](https://github.com/shootthesound/Fizgig/commit/e647523be115cfb20f03f52f7472f43232f7be0a), requested by **@sam00778** in [#416](https://github.com/shootthesound/Fizgig/issues/416). |
| Prodigy + Schedule-Free | **Logan Booker** for [the Apache-2.0 optimizer](https://github.com/LoganBooker/prodigy-plus-schedule-free/tree/v2.0.1); **@shootthesound** for the [upstream integration](https://github.com/shootthesound/Fizgig/commit/0e932462), requested by **@DanPli** in [#429](https://github.com/shootthesound/Fizgig/issues/429). |
| Vimoo tiled previews | **@Hell-Bent-Fox** for [upstream tiled VAE decode #425](https://github.com/shootthesound/Fizgig/pull/425). The [Advanced port](https://github.com/Murf-Code/Fizgig-Advanced/commit/e4a23406) retains the separate ComfyUI-derived tiling module’s attribution and GPL-3.0-only terms. |
| ROCm cache memory | **@shootthesound** for the [latent-cache allocator fix](https://github.com/shootthesound/Fizgig/commit/79ffd963), adapted without invalidating Advanced’s caches. |
| Optimizer foundations | **Dmitrii Andriianov** and contributors for [LoRA-TSD](https://github.com/brain-lab-research/LoRA-TSD), the basis for Vesper-ME; **Nikhil Vyas** and contributors for [SOAP](https://github.com/nikhilvyas/SOAP), the basis for PureSOAP; **PyTorch contributors** for the [Muon implementation](https://github.com/pytorch/pytorch/blob/main/torch/optim/_muon.py), on which Muon-ME builds. |
| Anima 2.9B and official Turbo | **Gazingstars123** for [Anima 2.9B](https://huggingface.co/Gazingstars123/Anima-2.9B), **CircleStone Labs** for Anima and official Turbo, and **@xiaofange-hash** and **@shootthesound** for [upstream integration](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.2). |
| Soft mattes and local sample blur | **Bria** for [RMBG-3.0](https://huggingface.co/briaai/RMBG-3.0), **1038lab** for the single-file weights, and **Murf-Code** for [the Advanced integration](https://github.com/Murf-Code/Fizgig-Advanced/commit/f8881b04). **DeepGHS** for the [local rating model](https://huggingface.co/deepghs/anime_rating). |
| Smaller upstream fixes | **@shootthesound**, with **@mabseyuk** for the [Style Score cache](https://github.com/shootthesound/Fizgig/commit/00d58060) and [regularisation quota](https://github.com/shootthesound/Fizgig/commit/9b5cd30c) reports; **@axymeus** for [Royale epoch selection #401](https://github.com/shootthesound/Fizgig/pull/401); **@Elzoz92** for [model-specific updater downloads #430](https://github.com/shootthesound/Fizgig/issues/430). Thanks also to **@Aymenbayoss** for [Studio save #413](https://github.com/shootthesound/Fizgig/issues/413), **@rsccooperinc** and **@CoreyCorza** for [compiled masked training #414](https://github.com/shootthesound/Fizgig/issues/414), and **@tommyjohn81** for [LoKR factor #417](https://github.com/shootthesound/Fizgig/issues/417). |
| Allocator simulator | **@shootthesound** and the upstream Fizgig team for the [model-header fixtures and simulator foundation](https://github.com/shootthesound/Fizgig/tree/3c3e95c8cc74f5dc900489ebf9b6843356039efe); Advanced adds separate checks and an isolated runner. |
| Caption Workbench | **Murf-Code** for the Advanced workbench and [Constellation update](https://github.com/Murf-Code/Fizgig-Advanced/commit/c5942c4f), with thanks to **TagBench** and **TagGUI** for visual tagging, Waterfall, Constellation and duplicate-review inspiration. |

See the repository [LICENSE](https://github.com/Murf-Code/Fizgig-Advanced/blob/6403c909ccfd6f1ed59c0de7a8d901d59f3b756e/LICENSE) and [NOTICE](https://github.com/Murf-Code/Fizgig-Advanced/blob/6403c909ccfd6f1ed59c0de7a8d901d59f3b756e/NOTICE) and the [third-party notices](https://github.com/Murf-Code/Fizgig-Advanced/blob/6403c909ccfd6f1ed59c0de7a8d901d59f3b756e/docs/THIRD_PARTY_NOTICES.md) for code and component terms. Individual model weights have their own terms.

## Before trying the experimental options

![Training & model settings, where you can change one advanced option at a time.](assets/screenshots/more-room-to-train/11-experiment-controls.webp)

*Training & model settings, where you can change one advanced option at a time.*

Keep your known-good preset and change one setting at a time. Compare at the same resolution, batch and swap count before judging throughput. Then look at your actual preview images as well as peak VRAM and step time. If a setting saves memory without speeding up the step, it can still be a win if it lets the run you want fit.
