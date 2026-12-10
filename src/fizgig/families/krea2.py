"""Krea 2 through the standard layer. It replaced the original Krea 2 trainer (30 Sep 2026) once the two were shown
to train the same: the same model files and Preferences keys, ComfyUI-compatible kohya keys like the original, and
its own cache files (arch_id krea2drv - the cache layout differs from the original's, so its caches are rebuilt).
Facts are the original trainer's (src/fizgig/krea2/trainer.py - removed with the original family on 30 Sep 2026, in git history - utils.py, sampling.py), cited per value.
"""
from fizgig.training.optimizer_metadata import MUON_DEFAULT_ARGS
from fizgig.families.description import (
    GENERAL_NEGATIVE,
    FamilyDescription, FamilyOption, LoRAFormat, ModelFile, SamplingSettings, SpeedLoRA, TextEncoderBuild,
)
from fizgig.training import timestep_spread

from fizgig.krea2.refined_int4_archive import ARCHIVE_REPO, ARCHIVE_FILENAME, ARCHIVE_BYTES

_COMFY = "Comfy-Org/Krea-2"


def _preset(rank, lr=1e-4, adaptive=None, epochs=30, slider=False, mp="0.25"):
    """The original Krea 2 presets' values (lora_trainer_gui.py KREA2_BUILT_IN_PRESETS), in the standard layer's
    keys. adaptive=(min, max) turns Adaptive LR on."""
    lo, hi = adaptive or ("1e-4", "4e-4")
    return {
        "NETWORK_DIM": rank, "NETWORK_ALPHA": rank, "NETWORK_TYPE": "LoRA (standard)", "LEARNING_RATE": lr,
        "MAX_TRAIN_EPOCHS": epochs, "SAVE_EVERY_N_EPOCHS": 1, "SEED": 42, "FAMILY_SLIDER": slider,
        "ADAPTIVE_LR": adaptive is not None, "ADAPTIVE_LR_MIN": lo, "ADAPTIVE_LR_MAX": hi,
        "OPTIMIZER_TYPE": "muon", "OPTIMIZER_ARGS": MUON_DEFAULT_ARGS, "GRADIENT_ACCUMULATION": 1, "MAX_GRAD_NORM": 1.0,
        "DATASET_MEGAPIXELS": mp, "BLOCKS_SWAP": "Auto (detect from GPU)",
        "FAMILY_PRECISION": "Auto (fits your free VRAM)", "FAMILY_EMA": "0.98 (recommended)",
        "KREA2_LOSS_WATCH": True, "KREA2_PER_IMAGE_LR": True, "KREA2_AUTO_RECAPTION": False,
        "KREA2_WARMUP_LOOK": False,
        # a prompt slider's push strength: 3 on Krea 2 (Peter's slider tests, 1 Oct 2026; Qwen's is 2)
        "FAMILY_SLIDER_GUIDANCE": "3",
    }


KREA2 = FamilyDescription(
    key="krea2",
    options=(FamilyOption(
        key="KREA2_TRAINING_METHOD",
        label="Training method",
        choices=(("Standard", ""),
                 ("Global replay", "training_method=global_replay"),
                 ("Latent Forge", "training_method=latent_forge")),
        # the test build's label for the method its runs used; its other labels land on Standard
        choice_values=("", "Selective global replay H2D (experimental)", "latent_forge"),
        default="Standard",
        section="other",
        mode="lora",
        hint="Normal training. Works with every option.",
        choice_notes=(("Standard", "Normal training. Works with every option."),
                      ("Global replay", "First runs the whole model once to get the real loss, then replays it one "
                       "block at a time to work out each block's update. Only one block's working memory is held at "
                       "once, so it's faster and lighter on VRAM when blocks are swapped, and nothing is "
                       "approximated. Needs a standard LoRA."),
                      ("Latent Forge", "Experimental direct latent-guided correction. Qualification only; no conventional optimizer or dataset training yet.")),
        summary="{}",
    ), FamilyOption(
        key="LF_PRECISION", label="Base precision", kind="choice",
        choices=(("Native INT8", ""), ("Refined INT4", "")),
        default="Native INT8", section="other", mode="lora",
        requires="KREA2_TRAINING_METHOD=Latent Forge", hint="Uses model files in Preferences.",
    ), FamilyOption(
        key="LF_PIXELS", label="Qualification resolution", kind="choice",
        choices=(("512", ""), ("768", ""), ("1024", "")),
        default="512", section="other", mode="lora",
        requires="KREA2_TRAINING_METHOD=Latent Forge", hint="Square synthetic latent inputs; not dataset resolution.",
    ), FamilyOption(
        key="LF_RANK", label="LoRA rank", kind="choice",
        choices=(("2", ""), ("4", ""), ("8", ""), ("16", ""), ("32", "")),
        default="4", section="other", mode="lora",
        requires="KREA2_TRAINING_METHOD=Latent Forge", hint="Rank of the selected projection's A and B factors.",
    ), FamilyOption(
        key="LF_BLOCK", label="Correction block", kind="entry",
        default="24", section="other", mode="lora",
        requires="KREA2_TRAINING_METHOD=Latent Forge", hint="One transformer block, 0–27.",
    ), FamilyOption(
        key="LF_SWAP", label="Block swap", kind="entry",
        default="26", section="other", mode="lora",
        requires="KREA2_TRAINING_METHOD=Latent Forge", hint="Explicit H2D block swap, 1–26.",
    ), FamilyOption(
        key="LF_CYCLES", label="Correction cycles", kind="entry",
        default="1", section="other", mode="lora",
        requires="KREA2_TRAINING_METHOD=Latent Forge", hint="1–8 independent synthetic challenge cycles.",
    ), FamilyOption(
        key="LF_DIRECTIONS", label="Response directions", kind="choice",
        choices=(("2", ""), ("4", ""), ("8", "")), default="4", section="other", mode="lora",
        requires="KREA2_TRAINING_METHOD=Latent Forge", hint="Number of analytical response probes per discovery source.",
    ), FamilyOption(
        key="LF_REUSE", label="Adaptive directions", kind="entry",
        default="1", section="other", mode="lora",
        requires="KREA2_TRAINING_METHOD=Latent Forge", hint="Maximum accepted-history directions; 0 disables reuse. Must be below response direction count.",
    ), FamilyOption(
        key="LF_SEED", label="Seed", kind="entry",
        default="42", section="other", mode="lora",
        requires="KREA2_TRAINING_METHOD=Latent Forge", hint="Deterministic adapter initialization and challenge generation.",
    ), FamilyOption(
        key="LF_VRAM", label="Qualification allocator limit (GiB)", kind="entry",
        default="10", section="other", mode="lora",
        requires="KREA2_TRAINING_METHOD=Latent Forge", hint="Dedicated test limit; not a production VRAM estimate or spill guarantee.",
    ), FamilyOption(
        key="LF_RESUME", label="Resume checkpoint (optional)", kind="entry",
        default="", section="other", mode="lora",
        requires="KREA2_TRAINING_METHOD=Latent Forge", hint="Path to a Latent Forge research safetensors checkpoint.",
    ), FamilyOption(
        key="KREA2_SELECTIVE_BLOCK_CHECK",
        label="Selective block check",
        kind="check",
        tokens="selective_block_check=1",
        default="",                     # off by default: every block trains on every update
        section="other",
        mode="lora",
        requires="KREA2_TRAINING_METHOD=Global replay",
        hint="Every 8 steps, pauses blocks that are making the loss worse.",
        summary="Selective block check",
    ), FamilyOption(
        key="KREA2_SELECTIVE_COMPENSATION",
        label="Selective LR compensation",
        kind="check",
        tokens="selective_compensation=1",
        default="",
        section="other",
        mode="lora",
        requires="KREA2_SELECTIVE_BLOCK_CHECK",
        hint="Krea 2 Global replay + Selective + Muon only. Boosts active adapter updates by sqrt(total/active), "
             "capped at 1.5×. Full probes and weight decay stay unchanged. Off by default.",
        summary="Selective LR compensation",
    ), FamilyOption(
        key="KREA2_DIRECTION_EDIT",
        label="Text-fusion calibration",
        kind="check",
        tokens="direction_edit=1",
        default="",
        section="other",
        mode="lora",
        featured=True,
        hint="Scans the complete training dataset for consistently suppressed concepts before training. "
             "Uses this run's held-out Image Validation pictures to verify the edit; rejected edits are not included.",
        summary="Text-fusion calibration",
    ), FamilyOption(
        key="KREA2_DIRECTION_TARGET_TAGS",
        label="Target tags (optional)",
        kind="entry",
        tokens="direction_edit_target_tags={}",
        default="",
        section="other",
        mode="lora",
        requires="KREA2_DIRECTION_EDIT",
        hint="Leave blank for automatic discovery. Or enter comma-separated tags to test; each still must show "
             "consistent measured suppression or it is skipped.",
    ), FamilyOption(
        key="KREA2_NATIVE_GQA", label="Attention without padding (experimental)",
        kind="check", tokens="krea2_native_gqa=1", default="", section="memory", mode="lora",
        hint="Use real token lengths with native FlashAttention when supported. Upstream reported up to 0.9 GB "
             "more VRAM; start with Compile Blocks Off to avoid recompiles for new caption lengths.",
        summary="Attention without padding",
    ), FamilyOption(
        key="KREA2_BACKGROUND_KEPT", label="Background sent through the model (experimental)",
        choices=(("All", ""), ("Half", "background_kept=0.5"), ("Quarter", "background_kept=0.25")),
        default="All", section="masks", mode="lora",
        hint="Keep the subject and its border every step, and sample the outside background. "
             "With masks and fixed-batch Standard or Global/Selective Replay LoRA. Batches retain enough tokens for every picture; may change how the subject blends into its surroundings.",
        summary="Background: {}",
    )),
    trigger_attention=True,           # training maps' trigger-word map (an experiment)
    start_lr_bands=(("lora", 3e-5, 3e-4), ("slider", 7e-5, 6e-4)),
    masked_training=True,
    timestep_spread=timestep_spread.FLOW,     # Timestep focus presets (the shift's multiple / the curve's width)
    batch_training=True,              # Batch size (Other Options): training_loss_batch, exact per picture
    batch_gb=(1.2, 2.0),            # GB each extra picture takes: fixed, per MP (batch 1 vs 3)
    arch_id="krea2drv",
    display_name="Krea 2",
    gui_label="Krea 2",
    lora_name_suffix="krea2",
    experimental=False,

    model_files=(
        ModelFile("krea2_raw_dit", "Krea 2 RAW DiT", True, _COMFY, "diffusion_models/krea2_raw_bf16.safetensors",
                  25.9, "The undistilled base the LoRA trains on.", role="dit"),
        ModelFile("krea2_vae", "Qwen-Image VAE", True, _COMFY, "vae/qwen_image_vae.safetensors", 0.25,
                  "16 latent channels, 8x.", role="vae"),
        ModelFile("krea2_text_encoder", "Qwen3-VL-4B text encoder", True, _COMFY,
                  "text_encoders/qwen3vl_4b_fp8_scaled.safetensors", 5.2,
                  "Used for caching only, then unloaded before training steps. fp8_scaled: 3.4 GB less VRAM than "
                  "bf16, virtually identical output.", role="text_encoder"),
        ModelFile("krea2_turbo_lora", "Turbo LoRA (previews)", False, _COMFY,
                  "loras/krea2_turbo_lora_rank_64_bf16.safetensors", 0.47,
                  "8-step previews on the training model.", role="speed_lora", fetch_optional=False),
        ModelFile("krea2_turbo_dit", "Turbo DiT (fp8, workbench previews)", False, _COMFY,
                  "diffusion_models/krea2_turbo_fp8_scaled.safetensors", 13.1,
                  "Optional: Repair Studio and LoRA Royale preview on it by default (8-step, "
                  "CFG-free); without it they use the Turbo LoRA on the RAW model.", role="preview_dit"),
        ModelFile("krea2_refined_int4", "Refined INT4 DiT", False,
                  ARCHIVE_REPO, ARCHIVE_FILENAME, ARCHIVE_BYTES / 2**30,
                  role="refined_int4_archive", bulk_fetch=False,
                  download_note=f"~6.46 GB - {ARCHIVE_REPO} → {ARCHIVE_FILENAME}",
                  note="Purpose-built for LoRA training in Fizgig. Requires the matching RAW BF16 DiT; "
                       "not a standalone inference checkpoint."),
    ),
    prefs_note=("💡 Already have these files for ComfyUI? Filling the paths in by hand works perfectly — the download "
                "button is a convenience, not a requirement. The first time you caption or train while online, Fizgig "
                "quietly fetches a few tiny helper files and keeps them, and from then on everything runs fully "
                "offline. Setting up a machine that will never see the internet? Paste a complete HuggingFace model "
                "folder into the text encoder field instead of a single file and nothing needs downloading at all."),
    # measured 21 Oct 2026 with scripts/check_te_builds.py against qwen3vl_4b_fp8_scaled; the int8 (convrot) builds,
    # Comfy-Org's and Huihui's, don't load in Krea 2's encoder loader
    text_encoder_builds=(
        TextEncoderBuild("bf16", _COMFY, "text_encoders/qwen3vl_4b_bf16.safetensors", 8.88,
                         "36f3ff447ef59201722e8f9ce6020c9819fdcfba6aa2608c4e09b1c0ce114e34", 0.99897),
        TextEncoderBuild("bf16 (Flux 3's copy)", "black-forest-labs/flux-3-image-klein-comfy",
                         "text_encoders/qwen3vl_4b_bf16.safetensors", 8.88,
                         "f0b24fc5c8d7c0ea6ca909da14c20af5cac53f22506be942c6c956f838b9630f", 0.99897),
        TextEncoderBuild("Huihui abliterated, fp8", "ahmed22xa/Huihui-Qwen3-VL-4B-Instruct-abliterated-comfy",
                         "Huihui-Qwen3-VL-4B-Instruct-abliterated-fp8_scaled.safetensors", 5.24,
                         "45fe15d359fbc6fe8773f24cebc34acedf5696d96d41a0c9a3039611ece3b866", 0.99532, variant=True,
                         note="an abliterated fine-tune of Qwen3-VL-4B (community build)"),
        TextEncoderBuild("Huihui abliterated, bf16", "ahmed22xa/Huihui-Qwen3-VL-4B-Instruct-abliterated-comfy",
                         "Huihui-Qwen3-VL-4B-Instruct-abliterated.safetensors", 8.88,
                         "03590b45adf6a071dd5de231d4e2b697355746e36ce2d9368b4c0587ba014cd2", 0.99573, variant=True,
                         note="an abliterated fine-tune of Qwen3-VL-4B (community build)"),
    ),
    text_encoder_label="Qwen3-VL-4B",
    vae_label="Qwen-Image VAE",

    latent_channels=16,               # Qwen-Image VAE z_dim 16
    spatial_factor=8,                 # 2 ** len(temperal_downsample)
    bucket_step=16,                   # VAE 8 x patch 2 (the original's RESOLUTION_STEPS)
    image_channels=3,
    native_megapixels=1.0,

    n_blocks=28,                      # SingleStreamDiT: 28 main blocks at width 6144
    block_prefix="blocks",
    block_note="The LoRA also covers the text-fusion stack and the input / timestep / output layers (264 Linears "
               "in all), as the original Krea 2 trainer does.",

    lora=LoRAFormat(
        key_template="lora_unet_blocks_{block}_{module}.{ab}.weight",
        down="lora_down", up="lora_up",
        block_modules=("attn.wq", "attn.wk", "attn.wv", "attn.gate", "attn.wo", "mlp.gate", "mlp.up", "mlp.down"),
        alpha_key="{prefix}.alpha",
        kohya=True,
        file_prefix="lora_unet_",
        note="kohya keys (module path with dots as underscores), as every Fizgig Krea 2 LoRA; ComfyUI reads them.",
        source="src/fizgig/krea2/trainer.py create_network(None, 'lora_unet', ...)",
    ),

    driver="fizgig.krea2.driver:Krea2Driver",
    modelspec_arch="Krea-2",
    implementation="https://github.com/krea-ai/krea-2",
    ema_default="0.98",               # the original's default (Peter's A/B, 9 Sep 2026)
    precisions=("int8", "refined_int4", "nf4", "bf16"),
    auto_precisions=("int8", "nf4"),
    compiles=True,
    compile_hint=(
    "Auto (recommended) turns torch.compile on only when this run is long enough to repay it. "
    "It fuses the per-matmul quantise/dequantise work that bounds the INT8 and NF4 paths — "
    "2.0× per step on INT8 (0.59 → 0.29 s/step, matching OneTrainer) and 1.28× on "
    "NF4 (0.71 → 0.56) — but costs a ~90 s compile pause first, so a short run is SLOWER "
    "overall. Break-even is around 600 steps on INT8, 1200 on NF4. NF4 + compile still fits a 16 GB "
    "card (verified under a 13.5 GB cap). INT8 + compile fits from ~22 GB free: at high resolution "
    "the checkpoint automatically moves outside the compiled region, which keeps memory at eager "
    "levels (~18 GB at 1024px, measured ~27% faster than uncompiled). Requires Triton and, on "
    "Windows, a C++ compiler (VS Build Tools). Auto still leaves compilation off when swapping. "
    "On can compile Standard LoRA with Faster block swap when all blocks are checkpointed. "
    "On can also compile Native INT8/BF16 Global Replay blocks. Refined INT4 compiles only modulation "
    "and residual math; packed operators stay eager. Classic swap stays uncompiled."),
    preview_image=True,
    preview_checkpoint_sampling=SamplingSettings(
        "Turbo checkpoint", steps=8, cfg=1.0, sampler="euler", scheduler="simple", options=(("mu", 1.15),),
        note="The distilled Turbo: CFG-free, mu pinned at 1.15, as the original workbench.",
        source="the original Krea 2 workbench engine (removed with the original family)"),
    int8_attention=True,              # workbench renders: comfy-kitchen's INT8 attention
    activation_cache=True,            # Reuse unchanged blocks: step-1 replay, identical to a full render
    finetune=True,
    workbench=("repair", "profiler", "extract", "royale"),
    # the text-fusion boosts (15 Sep 2026, #137): the four text-fusion blocks at x2 / x3, everything else untouched.
    # Measured across several LoRAs, x3 lifted the detail metric ~72 -> ~77 and likeness 2-7 points on every LoRA but
    # an overtrained one, composition unchanged
    repair_presets=tuple((f"✨Text fusion ×{m}",
                          tuple((f"txt_{s}_{i}", float(m)) for s in ("lw", "rf") for i in range(2)))
                         for m in (2, 3)),
    # The original's measured 0.25 MP peaks (utils/capabilities.py: 5090, batch 1, rank 32; 0.42 GB saved per swapped
    # INT8 block) and the driver's measured growth to 1 MP on full-size photos (5090, rank 8, previews off): INT8
    # +2.9 GB (15.3 -> 18.2 GB whole-GPU; the original grows +2.6 on the same data), NF4 13.3 GB at 1 MP under a
    # 16 GB card. The original's +0.25 GB/MP under-plans 1 MP: INT8 + 16 swapped blocks ran out on a 12 GB card.
    # bf16: measured on the driver, rank 8, 0.25 MP, 26.0 GB; its 1 MP point carries INT8's growth.
    # NF4 at 1 MP is 15.0: rank 16 with previews on peaked 14.9 training / 15.2 previewing on a simulated 16 GB card
    # (#185, 11 Oct 2026) - the old 13.4 (rank 8, previews off) put 16 GB cards on NF4 at 1 MP and filled them;
    # INT8 + 16 swapped blocks peaked 12.7 / 12.9 on the same run
    train_memory={"int8": (((0.25, 16.2), (1.0, 19.1)), 0.42), "nf4": (((0.25, 11.4), (1.0, 15.0)), 0.0),
                  "bf16": (((0.25, 26.0), (1.0, 28.9)), 0.84)},
    # without gradient checkpointing: reserved peaks, compiled, ranks 8-16, previews on, RTX PRO 6000 (24 Oct 2026 night; the 2.0 points on real 2 MP photos)
    train_memory_nogc={"int8": ((0.25, 23.2), (0.37, 26.8), (0.5, 30.4), (0.75, 37.6), (1.05, 44.9), (1.5, 57.7), (2.0, 69.9)),
                       "bf16": ((0.25, 34.4), (0.37, 38.1), (0.5, 41.8), (0.75, 49.2), (1.05, 56.9), (1.5, 69.8), (2.0, 82.4))},
    # partial checkpointing (quant.plan_partial_checkpointing): every block checkpointed (outside the graph), GB per
    # block without it = the larger of the half-off and all-off slopes; RTX PRO 6000, previews on, 24 Oct 2026
    train_memory_partial={"int8": (28, ((1.0, 18.2, 0.96), (1.5, 19.2, 1.38), (2.0, 20.4, 1.78)))},
    optimizers=("adamw8bit", "adamw"),
    # the original's Automagic setup (Peter, 17 Sep 2026): the 264 Linears converge at very different speeds, and the
    # text-fusion stack (under-trained by the recipe) is the minority one shared rate outvotes; a 16-step sign window
    # because batch one, logit-normal timesteps and bucketed resolutions make consecutive steps different problems,
    # so the default 8 reads that noise as overshoot (measured: the rate crawled 1e-6 -> 4.3e-6 in an epoch)
    optimizer_families=(("txtfusion", ("txtfusion.",)), ("attn", (".attn.",)), ("mlp", (".mlp.",))),
    automagic_sign_window=16,
    network_types=("lora", "lokr"),
    slider_training=True,
    slider_guidance=3.0,              # Peter's slider tests (1 Oct 2026): 3 on Krea 2, where Qwen's 2 pushes too little
    # Ultra mode (Peter, 1 Oct 2026): blocks 0-7 + the four text-fusion blocks. His Repair Studio surgery on slider LoRAs
    # (detail blocks and the I/O layers off) held up at strength 20 without distortion
    slider_ultra_blocks=tuple(f"block_{i}" for i in range(8)) + ("txt_lw_0", "txt_lw_1", "txt_rf_0", "txt_rf_1"),

    sampling=(
        SamplingSettings("RAW", steps=28, cfg=4.5, sampler="euler", scheduler="simple", negative_prompt=True,
                         note="The undistilled model: guided, ~28 steps.", source="src/fizgig/krea2/sampling.py"),
    ),
    speed_loras=(
        SpeedLoRA(
            name="Krea 2 Turbo LoRA (8-step)",
            repo=_COMFY,
            file="loras/krea2_turbo_lora_rank_64_bf16.safetensors",
            pairs_with="Krea 2 RAW",
            strength=1.0,
            settings=SamplingSettings("Turbo 8-step", steps=8, cfg=1.0, sampler="euler", scheduler="simple",
                                      note="mu pinned at 1.15, as the original previews.",
                                      options=(("mu", 1.15),),
                                      source="src/fizgig/krea2/trainer.py _render_prompt_set"),
            load_unmerged=True,
            pref_key="krea2_turbo_lora",
            source=f"https://huggingface.co/{_COMFY}",
        ),
    ),
    preview_speed_lora="Krea 2 Turbo LoRA (8-step)",
    preview_speed_steps=10,
    preview_small_card_cap=768,       # previews on a card under 20 GB: canvas capped to 768 px (#123)
    preview_speed_strength=0.7,       # Samples previews: Turbo 0.7, 10 steps, CFG 1 (Peter's setup)
    preview_steps=8,
    preview_cfg=1.0,
    preview_negative=GENERAL_NEGATIVE,
    text_cache_trim=True,
    preview_width=1024,
    preview_height=1024,

    presets=(
        ("✨ Krea 2 Ultra Fast (rank 8, adaptive LR)", _preset(8, adaptive=("2e-4", "4e-4"))),
        ("✨ Krea 2 Standard (rank 32, full model)", _preset(32, epochs=64)),
        ("✨ Krea 2 Style (rank 16, gentle LR)", _preset(16, adaptive=("5e-5", "2e-4"), epochs=64)),
        # Slider: hot and short, as Qwen's and the experiment/slider-training branch's Krea 2 Slider (rank 8, 2e-4,
        # 0.5 MP). The loss watch and Adaptive LR are switched off for sliders by the trainer. 20 epochs: a happy/sad
        # prompt slider (16 practice pictures, guidance 2) was right at 20 and had turned +1 into an illustration by 25.
        ("✨ Krea 2 Slider (rank 8, 2e-4)", _preset(8, lr=2e-4, epochs=20, slider=True, mp="0.5")),
    ),
    polora_preset_overrides={"NETWORK_DIM": 16, "NETWORK_ALPHA": 16, "MAX_TRAIN_EPOCHS": 50},
    notes=(
        ("Timesteps: logit-normal with a resolution-dependent shift (mu 0.5 at 256 image tokens to 1.15 at 6400), "
         "unweighted MSE on the flow-matching velocity.", "src/fizgig/krea2/trainer.py sample_krea2_timesteps"),
    ),
)
