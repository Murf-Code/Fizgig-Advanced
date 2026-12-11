"""Native plan adapter for the first real-image Latent Forge research probe."""
import json
from pathlib import Path

PROMPTS = (
    "Ferwildir, solo, anthro, portrait, male, smiling, looking at viewer, vibrant colors, male focus, smile, detailed fur, expressive eyes, white fur, wolf, cute, blue eyes, purple background, canine, side view, fluffy, blue fur, purple fur, blue hair, spiky hair, upper body, confident expression, purple eyes",
    "Ferwildir, anthro wolf male, solo, upper body portrait, smiling, looking at viewer, fluffy fur, blue and purple fur, white fur accents, spiky blue hair, expressive eyes, vibrant colors, confident expression, detailed fur, soft lighting",
    "Ferwildir, anthro wolf male, portrait, cute, fluffy, blue and purple fur, white fur, expressive eyes, confident smile, colorful background",
    "Ferwildir, anthro wolf male, three quarter portrait, confident expression, detailed fur, fluffy hair, blue and purple fur, white fur, vivid background lighting",
    "anthro wolf male, portrait, smiling, detailed fur, colorful background",
)
MARKER="LF_REAL_PROBE"
HOLDOUT="LF_REAL_HOLDOUT"
EPOCHS=6
SAMPLE_SIZE=768
SAMPLE_STEPS=32


def probe_values(draft, output, prefix, *, smoke=False, capacity=False, accumulation=False, directional=False):
    from fizgig.families import form, launch
    # Only dataset path/caption extension and optional explicit holdout picks
    # come from the draft; prevent hidden advanced settings from contaminating
    # the control. Both jobs use native cache and holdout preparation.
    common={**form.DEFAULTS,"DATASET_CAPTION_EXT":draft.get("DATASET_CAPTION_EXT") or ".txt",
            "FAMILY_KIND":"standard","KREA2_TRAINING_METHOD":"Standard",
            "FAMILY_PRECISION":launch.PRECISION_LABELS["refined_int4"],"BLOCKS_SWAP":"26",
            "DATASET_MEGAPIXELS":"0.5","NETWORK_DIM":"32","NETWORK_ALPHA":"32",
            "BATCH_SIZE":"1","GRADIENT_ACCUMULATION":"1","MAX_TRAIN_EPOCHS":str(EPOCHS),
            "SEED":"42","ENABLE_CACHE":True,"ENABLE_BUCKET":True,"SMART_BUCKETING":False,
            "BALANCE_BUCKETS":False,"TRAIN_SUBFOLDERS":False,"TAG_SHUFFLE":False,
            "TAG_DROPOUT":"0","CAPTION_DROPOUT":"Off","VALIDATION_HOLDOUT":True,
            "VALIDATION_LOSS":True,"VALIDATION_IMAGES":"2","VALIDATION_GROUPS":"2",
            "VALIDATION_TIMESTEPS":"4","VALIDATION_SEED":"42",
            "VALIDATION_PICKED":draft.get("VALIDATION_PICKED") or [],
            "SAMPLE_ENABLED":True,"SAMPLE_PROMPT":"\n".join(PROMPTS),"SAMPLE_SEED":"1234",
            "SAMPLE_WIDTH":str(SAMPLE_SIZE),"SAMPLE_HEIGHT":str(SAMPLE_SIZE),"SAMPLE_STEPS":str(SAMPLE_STEPS),"SAMPLE_CFG_SCALE":"1",
            "SAMPLE_AT_FIRST":True,"SAMPLE_EVERY_N_EPOCHS":"1","SAMPLE_CHECKPOINT":False,
            "FAMILY_TURBO_ON":False,"FAMILY_TURBO_STRENGTH":"0","SAMPLE_STRENGTHS":False,"FAMILY_PREVIEW_LOOK":False,
            "SAVE_EVERY_N_EPOCHS":"1","OPTIMIZER_TYPE":"muon_me","LEARNING_RATE":"0.00045",
            "OPTIMIZER_ARGS":"","FAMILY_EMA":"Off","ADAPTIVE_LR":False,
            "COMPILE_BLOCKS":"off","GRADIENT_CHECKPOINTING":"on","RESUME_TRAINING":""}
    if sum(map(bool,(smoke,capacity,accumulation,directional)))>1:
        raise ValueError("Choose one research qualification")
    result=[]
    for kind in (("directional",) if directional else ("accumulation",) if accumulation else ("capacity",) if capacity else ("smoke","native-smoke") if smoke else ("readout","muon")):
        name=f"{prefix}-{kind}"
        result.append({**common,MARKER:kind,"LORA_NAME":name,
                       **({"SAMPLE_PROMPT":"\n".join(PROMPTS[:2])} if smoke else {}),
                       **({"SAMPLE_ENABLED":False,"SAMPLE_AT_FIRST":False} if capacity or accumulation or directional else {}),
                       **({"NETWORK_DIM":"1","NETWORK_ALPHA":"1"} if directional else {}),
                       "LORA_OUTPUT_DIR":str(Path(output)/prefix/kind)})
    return result


def holdout_from_plan(plan):
    rows=[json.loads(data) for path,data in plan.files if str(path).endswith("_holdout.json")]
    if len(rows)!=1 or len(rows[0].get("paths",[]))!=4 or len(rows[0].get("names",[]))!=4:
        raise ValueError("Real-data comparison requires exactly four hold-out images. Use a 20–50 image dataset or pick four validation pictures.")
    return rows[0]


def adapt_plan(inputs, plan, values):
    from fizgig.families.launch import Stage
    if plan.problems:
        return plan
    try:
        held=holdout_from_plan(plan)
        expected=values.get(HOLDOUT)
        if expected is not None and held["paths"]!=expected:
            raise ValueError("The pinned comparison holdout changed; recreate the paired queue.")
        train=plan.stages[-1]
        if train.name!="Training":
            raise ValueError("Expected native training stage")
        def arg(key, default=None):
            return train.cmd[train.cmd.index(key)+1] if key in train.cmd else default
        if values[MARKER] in ("capacity","accumulation","directional"):
            from fizgig.families.launch import _model
            from fizgig.families.registry import get
            desc=get("krea2")
            cfg=dict(raw=arg("--dit"),archive=arg("--refined_int4_archive"),
                     dataset_config=arg("--dataset_config"),output=arg("--output_dir"),
                     name=arg("--output_name"),vae=arg("--vae") or _model(inputs,desc,"vae"),
                     te=arg("--text_encoder") or _model(inputs,desc,"text_encoder"),
                     seed=42,rank=32,alpha=32,swap=26,holdout_paths=held["paths"])
            if not all(cfg[k] and Path(cfg[k]).is_file() for k in ("raw","archive","vae","te")):
                raise ValueError("Set the Krea 2 RAW, Refined INT4, VAE and text encoder files in Preferences.")
            if values[MARKER]=="directional":
                cfg.update(rank=1,alpha=1)
                config_path=Path(cfg["output"])/"latent-forge-directional-config.json"
                plan.files.append((str(config_path),json.dumps(cfg,indent=2)))
                script=Path(inputs["repo_dir"])/"checks"/"run_latent_forge_directional_gpu.py"
                plan.stages[-1]=Stage("Latent Forge native directional qualification",[inputs["python"],"-u",str(script),str(config_path)])
                plan.console.append("Eight development cases; planted rank-one internal edit, all 56 projection writes, native hook/LoRA/prefix/reload checks. No character training, holdout scoring or previews.")
                return plan
            if values[MARKER]=="accumulation":
                cfg.update(prompts=[PROMPTS[0],
                    "Ferwildir, anthro wolf male, walking outdoors, three quarter view, detailed fur, soft daylight",
                    PROMPTS[-1]],sample_seed=1234,width=SAMPLE_SIZE,height=SAMPLE_SIZE,steps=SAMPLE_STEPS)
                config_path=Path(cfg["output"])/"latent-forge-accumulation-config.json"
                plan.files.append((str(config_path),json.dumps(cfg,indent=2)))
                script=Path(inputs["repo_dir"])/"checks"/"run_latent_forge_accumulation.py"
                plan.stages[-1]=Stage("Latent Forge cumulative supervised head", [inputs["python"],"-u",str(script),str(config_path)])
                plan.console.append("Four supervised-A correction cycles, fresh draws, fixed development panels, final holdout once after endpoint lock, three baseline/final prompts only.")
                return plan
            config_path=Path(cfg["output"])/"latent-forge-capacity-config.json"
            plan.files.append((str(config_path),json.dumps(cfg,indent=2)))
            script=Path(inputs["repo_dir"])/"checks"/"run_latent_forge_capacity.py"
            plan.stages[-1]=Stage("Latent Forge head capacity diagnostic", [inputs["python"],"-u",str(script),str(config_path)])
            plan.console.append("Capacity diagnostic: native parity, planted edit, matched random versus supervised rank-32 head; no training commits or previews. External holdout stays untouched.")
            return plan
        # Krea 2 has a strength control, not necessarily a Turbo on/off
        # tick. Normalize the generated command rather than reject a plan
        # because Preferences contains a Turbo or other preview model.
        def remove_flag(flag, valued=True):
            while flag in train.cmd:
                i=train.cmd.index(flag)
                del train.cmd[i:i+(2 if valued else 1)]
            train.cmd[:]=[v for v in train.cmd if not v.startswith(flag+"=")]
        for flag in ("--speed_lora","--speed_lora_strength","--preview_checkpoint",
                     "--preview_checkpoint_cache","--preview_lora","--preview_lora_strength"):
            remove_flag(flag)
        remove_flag("--preview_int8",False)
        for flag,val in (("--sample_width",str(SAMPLE_SIZE)),("--sample_height",str(SAMPLE_SIZE)),
                         ("--sample_steps",str(SAMPLE_STEPS)),("--sample_cfg_scale","1"),
                         ("--sample_seed","1234"),("--sample_every_n_epochs","1")):
            remove_flag(flag)
            train.cmd.extend([flag,val])
        plan.console.append(f"Comparison previews: native base, no Turbo/look adapter, {SAMPLE_SIZE}x{SAMPLE_SIZE}, {SAMPLE_STEPS} steps, CFG 1.")
        if values[MARKER] in ("readout","smoke","native-smoke"):
            smoke=values[MARKER] in ("smoke","native-smoke")
            cfg=dict(raw=arg("--dit"),archive=arg("--refined_int4_archive"),
                     dataset_config=arg("--dataset_config"),output=arg("--output_dir"),
                     name=arg("--output_name"),vae=arg("--vae"),te=arg("--text_encoder"),
                     epochs=0 if smoke else EPOCHS,seed=42,rank=32,alpha=32,swap=26,
                     smoke=smoke,native_control=values[MARKER]=="native-smoke",
                     prompts=list(PROMPTS[:2] if smoke else PROMPTS),sample_seed=1234,width=SAMPLE_SIZE,height=SAMPLE_SIZE,steps=SAMPLE_STEPS,
                     holdout_paths=held["paths"])
            if not all(cfg[k] and Path(cfg[k]).is_file() for k in ("raw","archive","vae","te")):
                raise ValueError("Set the Krea 2 RAW, Refined INT4, VAE and text encoder files in Preferences.")
            config_path=Path(cfg["output"])/"latent-forge-real-config.json"
            plan.files.append((str(config_path),json.dumps(cfg,indent=2)))
            script=Path(inputs["repo_dir"])/"checks"/"run_latent_forge_real_data.py"
            plan.stages[-1]=Stage("Native sampling control" if cfg["native_control"] else "Latent Forge sampling qualification" if smoke else "Latent Forge real dataset", [inputs["python"],"-u",str(script),str(config_path)])
            plan.console.append("Native control: ordinary training-model loader and shared preview renderer, no learned adapters." if cfg["native_control"] else "Research: fixed-A rank-32 output-head correction only; actual cached images/captions; not full-model Latent Forge.")
        elif values[MARKER]!="muon":
            raise ValueError("Invalid real-data comparison method")
        if values[MARKER] in ("smoke","native-smoke"):
            plan.console.append(f"Sampling qualification only: two consecutive {SAMPLE_STEPS}-step samples, no training. Five-minute no-progress watchdog prints thread stacks and exits only this diagnostic subprocess.")
        else:
            plan.console.append("Paired Ferwildir test: 6 epochs, 4 shared holdout images, 5 fixed prompts, baseline and epoch samples.")
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        plan.problems.append(str(exc))
    return plan
