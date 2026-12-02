"""Matrix geometry pilot: reuse fixed-run queue controls from test/global-replay-comparison.

The rates are starting points from existing Fizgig recipes, not calibrated optima.
This is a one-seed feasibility pilot, not a definitive optimizer ranking.
"""
import os
from fizgig.web import memory_benchmark

DEFAULT_PREVIEW_PROMPTS = "\n".join((
    "Ferwildir, anthropomorphic red fox, female, full body, wearing a green traveling cloak, standing on a stone bridge above a forest stream, expressive eyes, detailed fur",
    "Ferwildir, solo, anthro, male wolf, white fur, blue and purple fur accents, spiky blue hair, blue eyes, full body, running along a beach, looking over shoulder, joyful expression",
    "solo, anthropomorphic male wolf, white fur, blue and purple fur accents, spiky blue hair, blue eyes, sitting in a cafe, realistic watercolor illustration, soft washes and natural lighting",
    "A small wooden boat on a quiet lake surrounded by autumn trees, distant mountains and soft morning light",
))

EPOCHS = 5
CASES = (
    ("adamw8bit", "adamw8bit", "0.0002", "weight_decay=0"),
    ("batched-muon", "muon", "0.0002", "adjust_lr_fn=match_rms_adamw weight_decay=0 momentum=0.95 nesterov=True ns_steps=5"),
    ("polora-budgeted", "polora", "0.02", "magnitude_scale=3 compile=False chunk_memory_mib=128"),
    ("tsd-balanced", "lora_tsd", "0.005", "magnitude_scale=3 balance=True max_delta_norm=0.1"),
    ("tsd-unbalanced", "lora_tsd", "0.005", "magnitude_scale=3 balance=False max_delta_norm=0.1"),
)


def settings(group, output_root):
    common = {
        "FAMILY_KIND": "standard", "NETWORK_TYPE": "LoRA (standard)",
        "NETWORK_DIM": "32", "NETWORK_ALPHA": "32",
        "GRADIENT_ACCUMULATION": "1", "BATCH_SIZE": "1",
        "MAX_TRAIN_EPOCHS": str(EPOCHS), "SAVE_EVERY_N_EPOCHS": "1",
        "SEED": "42", "FAMILY_PRECISION": "INT8 (8-bit, fastest)", "BLOCKS_SWAP": "22",
        "DATASET_MEGAPIXELS": "0.25", "COMPILE_BLOCKS": "Off",
        "FAMILY_EMA": "Off", "LR_SCHEDULER": "constant", "LR_WARMUP_STEPS": "0",
        "MAX_GRAD_NORM": "1.0", "CONTEXT_LORA_PATH": "", "FAMILY_DOP": False,
        "KREA2_TRAINING_METHOD": "Standard", "KREA2_SELECTIVE_BLOCK_CHECK": False,
        "KREA2_DIRECTION_EDIT": False, "KREA2_WARMUP_LOOK": False,
        "VALIDATION_LOSS": True, "VALIDATION_HOLDOUT": True, "VALIDATION_IMAGES": "4",
        "VALIDATION_GROUPS": "1", "VALIDATION_TIMESTEPS": "4", "VALIDATION_SEED": "42",
        "VALIDATION_EARLY_STOP": False, "ADAPTIVE_LR": False, "KREA2_LOSS_WATCH": False,
        "KREA2_PER_IMAGE_LR": False, "KREA2_AUTO_RECAPTION": False,
        "SAMPLE_ENABLED": True, "SAMPLE_PROMPT": DEFAULT_PREVIEW_PROMPTS, "SAMPLE_SEED": "1234",
        "SAMPLE_EVERY_N_EPOCHS": "1", "SAMPLE_AT_FIRST": True,
        "SAMPLE_WIDTH": "512", "SAMPLE_HEIGHT": "512", "SAMPLE_STEPS": "20",
        "POLORA_COMPILE": False, "BEST_CHECKPOINT_MODE": "Off",
        "TAG_SHUFFLE": False, "TAG_DROPOUT": "0", "CAPTION_DROPOUT": "Off",
        "RESUME_TRAINING": "", "MASKED_TRAINING": False, "FAMILY_REG_ON": False,
    }
    return [{**common, "__geometry_compare": case, "OPTIMIZER_TYPE": opt,
             "OPTIMIZER_ARGS": args, "LEARNING_RATE": lr,
             "LORA_NAME": f"{group}-{case}", "LORA_OUTPUT_DIR": os.path.join(output_root, group, case)}
            for case, opt, lr, args in CASES]


SOAP_CASES = (
    ("soap512-final", "soap", "0.00025", "max_precond_dim=512 precondition_frequency=10 weight_decay=0.01"),
    ("supersoap32-final", "soap", "0.00025", "memory_mode=compact compact_rank=32 variance_transport=momentum max_precond_dim=512 precondition_frequency=10 weight_decay=0.01"),
)
SOAP_NAMES = {r[0] for r in SOAP_CASES}


def soap_settings(group, output_root):
    base = settings(group, output_root)[0]
    return [{**base, "__geometry_compare": case, "OPTIMIZER_TYPE": opt,
             "OPTIMIZER_ARGS": args, "LEARNING_RATE": lr,
             "FAMILY_EMA": "0.98 (recommended)", "MAX_TRAIN_EPOCHS": "5",
             "SAVE_STATE": False, "SAVE_STATE_ON_TRAIN_END": False,
             "KREA2_SELECTIVE_COMPENSATION": False, "ENABLE_BUCKET": True,
             "BUCKET_NO_UPSCALE": False, "TRAIN_SUBFOLDERS": False,
             "FOLDER_BALANCE": False, "TRAINING_MAPS": False,
             "LORA_NAME": f"{group}-{case}",
             "LORA_OUTPUT_DIR": os.path.join(output_root, group, case)}
            for case, opt, lr, args in SOAP_CASES]


FEASIBILITY_CASE = "polora-r64-feasibility"
FEASIBILITY_STEPS = 50


def feasibility_settings(group, output_root):
    v = next(v for v in settings(group, output_root)
             if v["__geometry_compare"] == "polora-budgeted")
    return [{**v, "__geometry_compare": FEASIBILITY_CASE,
             "LORA_NAME": f"{group}-{FEASIBILITY_CASE}",
             "LORA_OUTPUT_DIR": os.path.join(output_root, group, FEASIBILITY_CASE),
             "NETWORK_DIM": "64", "NETWORK_ALPHA": "64",
             "MAX_TRAIN_EPOCHS": "1", "SAMPLE_ENABLED": False,
             "SAVE_STATE": False, "SAVE_STATE_ON_TRAIN_END": False}]


# Group equal resolutions together so the second rank can reuse the latent cache.
# Repeat the successful r64 probe with the unchunked control last (OOM is useful data).
RESOLUTION_CASES = tuple(
    (f"polora-r{rank}-mp{mp.replace('.', 'p')}-fit", rank, mp, 128)
    for mp in ("0.25", "0.50", "0.75", "1.00") for rank in (16, 32)
) + (("polora-r64-mp0p25-chunked-fit", 64, "0.25", 128),
     ("polora-r64-mp0p25-unchunked-fit", 64, "0.25", 0))


# Isolate the state-view patch at identical chunk sizes. TSD uses the repaired
# implementation in this branch, not the unsafe historical version.
QUALITY_CASES = (
    ("quality-adamw8bit", "adamw8bit", "0.0002", "weight_decay=0"),
    ("quality-muon", "muon", "0.0002", "adjust_lr_fn=match_rms_adamw weight_decay=0 momentum=0.95 nesterov=True ns_steps=5"),
    ("quality-polora-reference", "polora", "0.02", "magnitude_scale=3 compile=False chunk_memory_mib=128 research_state_views=False"),
    ("quality-polora-views", "polora", "0.02", "magnitude_scale=3 compile=False chunk_memory_mib=128 research_state_views=True"),
    ("quality-tsd-balanced", "lora_tsd", "0.005", "magnitude_scale=3 balance=True max_delta_norm=0.1 ball_iters=3 log_every=1"),
    ("quality-tsd-unbalanced", "lora_tsd", "0.005", "magnitude_scale=3 balance=False max_delta_norm=0.1 ball_iters=3 log_every=1"),
)
TSD_FIT_CASES = tuple(("fit-" + case, opt, lr, args)
                      for case, opt, lr, args in QUALITY_CASES[-2:])


def is_feasibility(case):
    return (case == FEASIBILITY_CASE or case in {x[0] for x in RESOLUTION_CASES}
            or case in {x[0] for x in TSD_FIT_CASES} or case in memory_benchmark.CASE_MAP)


def optimizer_settings(group, output_root, short=False):
    common = settings(group, output_root)[0]
    cases = TSD_FIT_CASES if short else QUALITY_CASES
    return [{**common, "__geometry_compare": case, "OPTIMIZER_TYPE": opt,
             "OPTIMIZER_ARGS": args, "LEARNING_RATE": lr,
             "NETWORK_DIM": "16", "NETWORK_ALPHA": "16", "BLOCKS_SWAP": "18",
             "MAX_TRAIN_EPOCHS": "1" if short else "5",
             "SAMPLE_ENABLED": not short, "SAVE_STATE": False,
             "SAVE_STATE_ON_TRAIN_END": False,
             "LORA_NAME": f"{group}-{case}",
             "LORA_OUTPUT_DIR": os.path.join(output_root, group, case)}
            for case, opt, lr, args in cases]


# Round 10: matched unbalanced arms avoid the additional gauge changes of scalar balancing.
_R10_TSD = "magnitude_scale=3 balance=False max_delta_norm=0.1 ball_iters=1 log_every=1"
R10_CASES = (
    ("r10-muon-a", *QUALITY_CASES[1][1:]),
    ("r10-muon-a-repeat", *QUALITY_CASES[1][1:]),
    ("r10-tsd-fixed", "lora_tsd", "0.005", _R10_TSD),
    ("r10-tsd-reduced", "lora_tsd", "0.005", _R10_TSD + " tangent_lr_scale=0.1"),
    ("r10-tsd-decay", "lora_tsd", "0.005", _R10_TSD + " tangent_lr_scale=0.3 tangent_decay=rsqrt tangent_horizon=10"),
    ("r10-tsd-snr", "lora_tsd", "0.005", _R10_TSD + " tangent_lr_scale=2 budget=snr"),
    ("r10-tsd-snr-svd", "lora_tsd", "0.005", _R10_TSD + " tangent_lr_scale=2 budget=snr polar=svd"),
)


def round10_settings(group, output_root):
    common = optimizer_settings(group, output_root)[0]
    return [{**common, "__geometry_compare": case, "OPTIMIZER_TYPE": opt,
             "OPTIMIZER_ARGS": args, "LEARNING_RATE": lr,
             "LORA_NAME": f"{group}-{case}",
             "LORA_OUTPUT_DIR": os.path.join(output_root, group, case)}
            for case, opt, lr, args in R10_CASES]


# Matched real-training quality arms, followed by deliberate memory-pressure arms.
MUON_ME_CASES = (
    ("muon-me-reference", *QUALITY_CASES[1][1:], 22, 5),
    ("muon-me-reference-repeat", *QUALITY_CASES[1][1:], 22, 5),
    ("muon-me-shape-local", "muon_me", QUALITY_CASES[1][2], QUALITY_CASES[1][3] + " chunk_memory_mib=0", 22, 5),
    ("muon-me-chunk128", "muon_me", QUALITY_CASES[1][2], QUALITY_CASES[1][3] + " chunk_memory_mib=128", 22, 5),
    ("muon-me-swap16-chunk128", "muon_me", QUALITY_CASES[1][2], QUALITY_CASES[1][3] + " chunk_memory_mib=128", 16, 1),
    ("muon-me-swap16-reference", *QUALITY_CASES[1][1:], 16, 1),
)


def muon_me_settings(group, output_root):
    common = optimizer_settings(group, output_root)[0]
    return [{**common, "__geometry_compare": case, "OPTIMIZER_TYPE": opt,
             "OPTIMIZER_ARGS": args, "LEARNING_RATE": lr,
             "NETWORK_DIM": "64", "NETWORK_ALPHA": "64", "BLOCKS_SWAP": str(swap),
             "MAX_TRAIN_EPOCHS": str(epochs),
             "LORA_NAME": f"{group}-{case}",
             "LORA_OUTPUT_DIR": os.path.join(output_root, group, case)}
            for case, opt, lr, args, swap, epochs in MUON_ME_CASES]


def memory_settings(group, output_root, paired=False, async_test=False, fixed_test=False, profile_test=False, suite_test=False, swap15_test=False, round9_test=False, round9b_test=False):
    common = next(v for v in muon_me_settings(group, output_root) if v['__geometry_compare'] == 'muon-me-chunk128')
    return memory_benchmark.settings(group, output_root, common, paired=paired, async_test=async_test, fixed_test=fixed_test, profile_test=profile_test, suite_test=suite_test, swap15_test=swap15_test, round9_test=round9_test, round9b_test=round9b_test)


def quality_suite_settings(group, output_root):
    short = memory_settings(group, output_root, round9b_test=True)
    base = short[0]
    full = [{**base, "__geometry_compare": case,
             "LORA_NAME": f"{group}-{case}", "LORA_OUTPUT_DIR": os.path.join(output_root, group, case),
             "MAX_TRAIN_EPOCHS": "5", "SAVE_EVERY_N_EPOCHS": "1",
             "SAMPLE_ENABLED": True, "SAMPLE_AT_FIRST": True,
             "SAVE_STATE": False, "SAVE_STATE_ON_TRAIN_END": False}
            for case in memory_benchmark.FULL_QUALITY_NAMES]
    return short + full


def highres_settings(group, output_root, swap=24, park_vae=True):
    if type(swap) is not int or swap not in (24,26):
        raise ValueError("High-resolution swap must be 24 or 26.")
    if type(park_vae) is not bool:
        raise ValueError("VAE parking must be boolean.")
    base = quality_suite_settings(group, output_root)[-2]
    return [{**base, "__geometry_compare": case, "__geometry_park_vae": park_vae, "LORA_NAME": f"{group}-{case}",
             "LORA_OUTPUT_DIR": os.path.join(output_root,group,case),
             "NETWORK_DIM": str(rank), "NETWORK_ALPHA": str(rank),
             "BLOCKS_SWAP": str(swap), "DATASET_MEGAPIXELS": "1.00",
             "ENABLE_BUCKET": True, "BUCKET_NO_UPSCALE": False,
             "FAMILY_EMA": "0.98 (recommended)", "MAX_TRAIN_EPOCHS": "2" if arm=="preflight" else "5"}
            for case,(rank,n,arm) in memory_benchmark.HIGHRES_CASES.items() if n==swap and case not in memory_benchmark.ME_HIGHRES_CASES and case not in memory_benchmark.CLOSEOUT_CASES]


def closeout_settings(group, output_root, *, remaining_only=False):
    if type(remaining_only) is not bool:
        raise ValueError('remaining_only must be boolean.')
    from fizgig.training.closeout_probe import check_r13_sources
    check_r13_sources()
    base = highres_settings(group, output_root, 26, True)[0]
    arms = []
    for case, recipe in memory_benchmark.CLOSEOUT_CASES.items():
        rank, _, phase = memory_benchmark.HIGHRES_CASES[case]
        if remaining_only and (rank != 32 or recipe != 'tsd-r13-compact'):
            continue
        opt, lr, args, _ = memory_benchmark.quality_recipe(case)
        arms.append({**base, "__geometry_compare": case,
                     "LORA_NAME": f"{group}-{case}",
                     "LORA_OUTPUT_DIR": os.path.join(output_root, group, case),
                     "NETWORK_DIM": str(rank), "NETWORK_ALPHA": str(rank),
                     "MAX_TRAIN_EPOCHS": "2" if phase == "preflight" else "5",
                     "OPTIMIZER_TYPE": opt, "OPTIMIZER_ARGS": args, "LEARNING_RATE": lr,
                     "MAX_GRAD_NORM": "0" if recipe.startswith("tsd-r13-") else "1.0"})
    return arms


def full_validation_settings(group, output_root):
    from fizgig.web.full_validation import CASES as diagnostics
    arms = highres_settings(group, output_root, 26, True)
    # Keep original Muon-ME arms unchanged; extend only the full-validation button.
    base = arms[0]
    for case in memory_benchmark.ME_HIGHRES_CASES:
        rank, _, phase = memory_benchmark.HIGHRES_CASES[case]
        opt, lr, args, _ = memory_benchmark.quality_recipe(case)
        arms.append({**base, "__geometry_compare": case,
                     "LORA_NAME": f"{group}-{case}",
                     "LORA_OUTPUT_DIR": os.path.join(output_root, group, case),
                     "NETWORK_DIM": str(rank), "NETWORK_ALPHA": str(rank),
                     "MAX_TRAIN_EPOCHS": "2" if phase == "preflight" else "5",
                     "OPTIMIZER_TYPE": opt, "OPTIMIZER_ARGS": args, "LEARNING_RATE": lr})
    for arm in arms:
        arm["__geometry_full_validation"] = True
    return [{**arms[0], "__geometry_compare": case, "LORA_NAME": f"{group}-{case}",
             "LORA_OUTPUT_DIR": os.path.join(output_root,group,case), "MAX_TRAIN_EPOCHS": "1"}
            for case in diagnostics] + arms


ADAM_CASES = {
    f"adam-{family}-{mode}-r{rank}": (rank, f"research_{family}{'32' if mode=='native' else '_me'}", lr)
    for rank in (32,64) for family,lr in (("lion","0.000025"),("ademamix","0.00025"))
    for mode in ("native","me")
}


def adam_settings(group, output_root):
    base = settings(group, output_root)[0]
    return [{**base, "__geometry_compare": case, "__geometry_park_vae": True,
             "NETWORK_DIM": str(rank), "NETWORK_ALPHA": str(rank), "BLOCKS_SWAP": "26",
             "DATASET_MEGAPIXELS": "1.00", "ENABLE_BUCKET": True, "BUCKET_NO_UPSCALE": False,
             "FAMILY_EMA": "0.98 (recommended)", "MAX_TRAIN_EPOCHS": "3",
             "OPTIMIZER_TYPE": opt, "OPTIMIZER_ARGS": "weight_decay=0.01", "LEARNING_RATE": lr,
             "SAVE_STATE": False, "SAVE_STATE_ON_TRAIN_END": False,
             "FAMILY_TURBO_ON": False, "FAMILY_TURBO_STRENGTH": "0", "FAMILY_PREVIEW_LOOK": False,
             "SAMPLE_STRENGTHS": False, "SAMPLE_LATER": False, "SAMPLE_CHECKPOINT": False,
             "KREA2_SELECTIVE_COMPENSATION": False, "TRAIN_SUBFOLDERS": False,
             "FOLDER_BALANCE": False, "TRAINING_MAPS": False,
             "LORA_NAME": f"{group}-{case}", "LORA_OUTPUT_DIR": os.path.join(output_root,group,case)}
            for case,(rank,opt,lr) in ADAM_CASES.items()]


def resolution_settings(group, output_root):
    v, = feasibility_settings(group, output_root)
    return [{**v, "__geometry_compare": case,
             "NETWORK_DIM": str(rank), "NETWORK_ALPHA": str(rank),
             "DATASET_MEGAPIXELS": mp,
             "OPTIMIZER_ARGS": f"magnitude_scale=3 compile=False chunk_memory_mib={budget}",
             "LORA_NAME": f"{group}-{case}",
             "LORA_OUTPUT_DIR": os.path.join(output_root, group, case)}
            for case, rank, mp, budget in RESOLUTION_CASES]


def adjust_plan(desc, values, plan):
    case = values.get("__geometry_compare")
    if not case:
        return plan
    from fizgig.web.full_validation import CASES as diagnostics
    if case in diagnostics:
        if desc.key != "krea2" or values.get("__geometry_full_validation") is not True:
            raise ValueError("Invalid full validation diagnostic.")
        if plan.problems:
            return plan
        stages = [stage for stage in plan.stages if stage.name == "Training"]
        if len(stages) != 1:
            plan.problems.append("Full validation requires one training launch template.")
            return plan
        cmd = stages[0].cmd
        from pathlib import Path
        from fizgig.families.launch import Stage
        script = str(Path(__file__).resolve().parents[1] / "training" / "full_validation_cuda.py")
        diagnostic = [cmd[0], "-u", script, "--case", case, "--output", values["LORA_OUTPUT_DIR"]]
        if case == diagnostics[1]:
            if "--vae" not in cmd:
                plan.problems.append("Full validation needs the configured Krea 2 VAE.")
                return plan
            diagnostic += ["--vae", cmd[cmd.index("--vae")+1]]
        plan.stages[:] = [Stage("CUDA correctness" if case == diagnostics[0] else "VAE residency", diagnostic)]
        plan.console.append("[matrix geometry] " + case + ": independent CUDA diagnostic; no training.")
        return plan
    if desc.key != "krea2" or (case not in {x[0] for x in CASES + QUALITY_CASES + R10_CASES + MUON_ME_CASES + SOAP_CASES} and case not in memory_benchmark.ALL_FULL_QUALITY_NAMES and case not in ADAM_CASES and not is_feasibility(case)):
        raise ValueError("Invalid Krea 2 matrix geometry comparison case.")
    if case in ADAM_CASES:
        from pathlib import Path
        root = Path(values["LORA_OUTPUT_DIR"]).parent
        expected = next(v for v in adam_settings(root.name,str(root.parent)) if v["__geometry_compare"]==case)
        if any(values.get(k)!=v for k,v in expected.items()):
            raise ValueError("Adam comparison recipe changed")
    if case in SOAP_NAMES:
        from pathlib import Path
        root = Path(values["LORA_OUTPUT_DIR"]).parent
        expected = next(v for v in soap_settings(root.name, str(root.parent)) if v["__geometry_compare"] == case)
        if any(values.get(k) != v for k,v in expected.items()):
            raise ValueError("SOAP final comparison recipe changed")
    if plan.problems:
        return plan
    stages = [stage for stage in plan.stages if stage.name == "Training"]
    if len(stages) != 1:
        plan.problems.append("Matrix geometry comparison needs exactly one normal Training stage.")
        return plan
    cmd = stages[0].cmd
    if "--holdout_file" not in cmd and "holdout_file =" not in plan.dataset_toml:
        plan.problems.append("Matrix geometry comparison requires a validation holdout.")
    if case in ADAM_CASES:
        from fizgig.web.adam_contract import plan_inputs
        try:
            _, held = plan_inputs(plan)
            if not held:
                raise ValueError("empty holdout")
        except (ValueError,RuntimeError,KeyError) as exc:
            plan.problems.append("Adam comparison requires planned holdout: "+str(exc))
            return plan
        if "--validation_holdout" not in cmd:
            cmd.append("--validation_holdout")
        memory_benchmark.pin_training_flags(cmd)
        cmd.extend(["--family_option","geometry_adam_final="+case,
                    "--family_option","geometry_park_vae=1",
                    "--family_option","geometry_optimizer_timing=1"])
        if "--sample_prompts" not in cmd:
            plan.problems.append("Adam comparison requires usable sample prompts.")
        rank,opt,lr = ADAM_CASES[case]
        from fizgig.families.vram_plan import adam_header_payload
        estimate = adam_header_payload(cmd[cmd.index("--dit")+1], rank, opt) if "--dit" in cmd else None
        plan.adam_memory_estimate = estimate
        if estimate is not None:
            plan.console.append(f"[adam-memory] Header tensor payload upper estimate {estimate['warm_peak']/2**30:.3f} GiB (excludes base, EMA, allocator and activations).")
        for flag,expected in (("--optimizer_type",opt),("--network_dim",str(rank)),("--learning_rate",lr)):
            if flag not in cmd or (float(cmd[cmd.index(flag)+1])!=float(expected) if flag=="--learning_rate" else cmd[cmd.index(flag)+1]!=expected):
                plan.problems.append("Adam comparison launch mismatch: "+flag)
    elif case in memory_benchmark.CASE_MAP:
        memory_benchmark.apply_flags(cmd, case)
    elif case in memory_benchmark.ALL_FULL_QUALITY_NAMES:
        memory_benchmark.pin_training_flags(cmd)
        cmd.extend(['--family_option',f'geometry_full_quality={case}'])
        if case in memory_benchmark.HIGHRES_CASES:
            parked = values.get('__geometry_park_vae')
            if type(parked) is not bool:
                plan.problems.append('Requeue epoch safety v3 with explicit VAE residency.')
            else:
                cmd.extend(['--family_option',f'geometry_park_vae={int(parked)}'])
        if '--sample_prompts' not in cmd:
            plan.problems.append('Full quality comparison requires usable sample prompts.')
    elif is_feasibility(case):
        cmd.extend(["--family_option", f"geometry_feasibility_steps={FEASIBILITY_STEPS}"])
    elif "--sample_prompts" not in cmd:
        plan.problems.append("Matrix geometry comparison requires usable sample prompts.")
    if case in {x[0] for x in QUALITY_CASES + TSD_FIT_CASES + R10_CASES + MUON_ME_CASES}:
        cmd.extend(["--family_option", "geometry_optimizer_timing=1"])
    if case in SOAP_NAMES:
        cmd.extend(["--family_option", "geometry_soap_final=" + case,
                    "--family_option", "geometry_optimizer_timing=1"])
    if "--train_blocks" in cmd:
        plan.problems.append("Matrix geometry comparison requires unrestricted eligible blocks.")
    plan.console.append(f"[matrix geometry pilot] {case}: fixed rank, data, seed, validation; provisional LR.")
    return plan
