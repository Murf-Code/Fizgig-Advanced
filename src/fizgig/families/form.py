"""The Training and Samples forms of a described family, as data: what a front end shows, in order, built from the
family description - so a family, an option or a preset added to a description reaches every front end that renders
this (the web UI today) with no change to that front end.

form(desc) -> {"sections": [{"id", "title", "tab", "rows": [row, ...]}, ...], "presets": [...]}. A row is a plain
dict: key, label, kind ("entry" | "choice" | "combo" (editable) | "check" | "text" (several lines) | "path" | "folder"
| "radio" | "note" | "shown": a read-only value the state fills), default, hint, choices (labels) and, for a family option, option=True. upload=True marks a file or a
folder of training data that may be on another computer than the one training (a browser front end offers to upload
it); output and resume folders never are. start ("data" | "output") is where a picker for it opens. Only rows the family can
ever show are in it (its abilities decide: Adaptive LR, loss watch, EMA, precisions, kinds of training, ...).

state(desc, values, image_folder) -> {"hidden": [keys], "disabled": [keys], "notes": {key: text}}: what depends on
the current values (LoKR hides rank and alpha, the kind of training picks its card, a family option's `requires` /
media / mode rules through launch.option_applies), so those rules live here once, in Python.

inputs(desc, values, prefs, ...) -> the launch plan's inputs (fizgig.families.launch), as the desktop app builds them
in _family_launch_inputs: the same keys, the same switches, the family options under FAMILY_OPTIONS.

The generic rows mirror the desktop Training and Samples tabs (lora_trainer_gui.py); their defaults are its
self.settings defaults, and a family's first preset is applied over them on a first visit, as the desktop does."""
import os

from fizgig.families import launch
from fizgig.families.description import POLORA_CHOICE_LABEL
from fizgig.training import timestep_spread as TS
from fizgig.training.best_checkpoint import DEFAULT_WINDOW as BEST_CHECKPOINT_DEFAULT_WINDOW

ADAPTIVE_MIN = ("1e-5", "5e-5", "1e-4", "2e-4", "3e-4")
ADAPTIVE_MAX = ("1e-4", "2e-4", "3e-4", "4e-4")
MEGAPIXELS = ("0.25", "0.37", "0.5", "0.75", "1.0", "1.05", "1.5", "2.0", "2.4", "3.0", "4.2")
SWAP = ("Auto (detect from GPU)", "0  (No swap — 16GB fp8 / 24GB bf16)", "4  (Light — 14GB fp8 / 20GB bf16)",
        "8  (Moderate — 12GB fp8 / 16GB bf16)", "12 (Aggressive — 10GB fp8 / 12GB bf16)", "16 (Max — 8GB fp8 / 10GB bf16)",
        "1", "2", "3", "5", "6", "7", "9", "10", "11", "13", "14", "15")        # the desktop's Blocks Swap list
NETWORK_TYPES = {"lora": "LoRA (standard)", "lokr": "LoKR (Kronecker)"}
EMA = ("Off", "0.98 (recommended)", "0.99 (stronger)", "0.995 (long runs only)")
EMA_SHORT = "Short run (window = ¼ of the run)"
EMA_HINT = ("Saves and previews a running average of the LoRA instead of its latest step: smoother, less overbaked. "
            "0.98 averages over roughly the last 50 steps.")
SIZES = ("512", "640", "768", "1024", "1280", "1536", "2048")
KINDS = (("standard", "Standard LoRA"), ("edit", "Edit (original + edited photo pairs)"),
         ("slider", "Slider (a dial between two looks)"), ("finetune", "Fine-tune the whole model"))
FT_REG_MULT = ("0.05", "0.1", "0.2", "0.3", "0.5", "0.75", "1.0")
# the Subjects card's Regularisation dataset (a LoRA's): how much of its folder each epoch uses
REG_MATCH = "Match my training pictures"
REG_USES = (REG_MATCH, "10%", "25%", "50%", "75%", "100%")
REG_FOLD = "Regularisation dataset (optional)"
CAPTION_DROPOUTS = ("Off", "0.05", "0.10 (strong)")
# rows that belong together, drawn as one box each on the Training tab (app.js renderSection): the box sits where its
# first row is, its rows side by side, their hints behind its ?
ROW_GROUPS = (
    ("lr", "Learning rate", ("LEARNING_RATE", "ADAPTIVE_LR")),
    ("network", "Network", ("NETWORK_TYPE", "NETWORK_DIM", "NETWORK_ALPHA", "LOKR_FACTOR")),
    ("resolution", "Resolution Staging", ("RESOLUTION_STAGES", "STAGE2_MP", "STAGE2_EPOCHS",
        "STAGE2_OPTIMIZER", "STAGE3_MP", "STAGE3_EPOCHS", "STAGE3_OPTIMIZER", "STAGE_REINFORCE")),
    ("length", "Length", ("MAX_TRAIN_EPOCHS", "SEED")),
    ("size", "Picture size", ("DATASET_MEGAPIXELS", "CLIP_MEGAPIXELS", "STAGE_MP", "STAGE_UNTIL")),
    ("context", "Context LoRA", ("CONTEXT_LORA_PATH", "CONTEXT_LORA_STRENGTH")),
    ("states", "Save state", ("SAVE_STATE", "SAVE_STATE_ON_TRAIN_END", "KEEP_LAST_N_STATES")),
    ("gradients", "Gradients", ("GRADIENT_ACCUMULATION", "MAX_GRAD_NORM")),
    ("schedule", "Learning-rate schedule", ("LR_SCHEDULER", "LR_WARMUP_STEPS")),
    ("buckets", "Buckets", ("ENABLE_BUCKET", "SMART_BUCKETING", "BALANCE_BUCKETS", "BUCKET_NO_UPSCALE")),
    ("metadata", "Metadata (saved in the LoRA)", ("METADATA_TITLE", "METADATA_AUTHOR", "METADATA_DESCRIPTION",
                                                  "METADATA_LICENSE", "METADATA_TAGS", "METADATA_TRIGGER_PHRASE",
                                                  "METADATA_THUMBNAIL")),
    ("previewsize", "Preview size", ("SAMPLE_WIDTH", "SAMPLE_HEIGHT", "SAMPLE_STEPS", "SAMPLE_SEED")),
    ("turbo", "Turbo LoRA", ("FAMILY_TURBO_ON", "FAMILY_TURBO_STRENGTH")),
    ("rotations", "Rotations", ("FAMILY_FT_ROTATIONS", "FAMILY_FT_SAVE_EVERY", "FAMILY_FT_ROTATE_EVERY")),
    ("reg", "Regularisation", ("FAMILY_FT_REG_DIR", "FAMILY_FT_REG_MULT")),
    ("elementboost", "Element boost (experimental)", ("FACE_BOOST", "FACE_BOOST_AREA")),
)
STAGE_MPS = ("Off", "0.25", "0.37", "0.5", "0.75")
STAGE_UNTILS = ("20%", "30%", "50%")
STAGE_HINT = ("Trains the first part of the run at this smaller size, then the full Target Megapixels: those epochs "
              "run faster (about a fifth less training time at 0.25 MP for the first 30%). Likeness arrives a little "
              "later than training at the full size throughout, so allow a few more epochs. Below Target Megapixels "
              "only; standard LoRAs (not edits, sliders or fine-tunes). Caching makes the smaller size's cache too.")
CAPTION_DROPOUT_HINT = ("This share of steps trains with no caption. 0.05 is the usual choice.")
CAPTION_DROPOUT_TIP = ("Trains this share of steps with no caption, so the LoRA leans less on the trigger word and "
                       "the caption's exact words. 0.05 is the usual choice.")
CAPTION_DROPOUT_TIPS = {
    "Off": "Every step trains with the caption.",
    "0.05": "About 1 in 20 steps trains with no caption.",
    "0.10 (strong)": "About 1 in 10 steps trains with no caption.",
}

OPTIMIZER_TYPE_TIP = ("How the LoRA's weights are updated each step. Some types set their own learning rate, or need "
                      "a different one.")
OPTIMIZER_TYPE_TIPS = {
    "adamw8bit": "AdamW with 8-bit optimizer state. Fizgig's default and the usual recipe.",
    "adamw": "AdamW with full-precision state. Uses more VRAM than the 8-bit version.",
    "adamw_me": "Experimental Matrix recipe: 32 MiB bounded foreach groups. Rank64 isolated workspace 907.72 to 32 MiB versus unbounded foreach; fused AdamW measured zero warm extra allocation.",
    "adamw8bit_me": "Legacy selection: uses native AdamW8bit. No separate ME implementation.",
    "lion_me": "Experimental FP32 Lion bounded dispatch, 128 MiB gradient staging; starting LR 0.000025. Faster than the native FP32 control in the isolated rank64 benchmark, not necessarily less resident memory.",
    "ademamix_me": "Experimental FP32 AdEMAMix bounded dispatch, 32 MiB gradient staging; starting LR 0.00025. Additional moment packing and FP32 state are charged in the planner.",
    "adafactor": "Factored state, much smaller than AdamW's. The default for full fine-tunes. Uses the Learning Rate box.",
    "came": "Confidence-guided updates with factored state. Uses the Learning Rate box, Adaptive LR, and the scheduler. "
            "Updates can be larger than AdamW's at the same rate.",
    "pagedadamw8bit": "AdamW 8-bit that can page optimizer state to RAM if VRAM gets tight.",
    "ademamix8bit": "Like AdamW 8-bit, with a second slow average, aimed at longer runs.",
    "pagedademamix8bit": "AdEMAMix 8-bit that can page optimizer state to RAM if VRAM gets tight.",
    "lion8bit": "Lion with 8-bit state. Use about a tenth of the usual AdamW learning rate.",
    "polora": "Trains each LoRA down/up pair together and sets its own step size. Usual starting point: LR 2e-2 and Magnitude 3.",
    "automagic3": "Sets its own learning rate from the update signs. The Learning Rate box is only the start; 1e-6 is recommended.",
    "prodigyplus": "Adaptive rate and averaged export weights; EMA and gradient clipping are off.",
    "prodigy": "Estimates its own learning rate. The Learning Rate box is locked to 1.0 (a multiplier).",
    "muon_me": "Memory-efficient FP32 Muon, bounded workspace; use your Muon learning rate.",
    "polaris_me": "Memory-efficient PoLoRA, bounded workspace; start at LR 2e-2 and Magnitude 3.",
    "muon": "Orthogonalized momentum, with step size matched to AdamW, so the usual AdamW learning rates apply.",
    "puresoap": "Bounded SOAP for FP32 or BF16 LoRA matrices. Axes larger than the cap skip preconditioning. Tested cap 512; start at LR 0.00025.",
    "soap": "Legacy SOAP with advanced options. Large or unrestricted covariance matrices can use enormous VRAM.",
    "lora_tsd": "Trains each LoRA down/up pair together by spectral descent. Starts at LR 5e-3 with magnitude_scale=3 "
                "in Optimizer Args (bigger steps); each step's change is capped, and the cap grows with it.",
    "automagic4": "Like Automagic v3, sets its own learning rate, and evens out how hard each weight is pushed. Start at 1e-6.",
}
OPTIMIZER_ARGS_TIP = ("Extra settings as key=value words, passed to the optimizer. Leave blank unless you know what "
                      "to set; some optimizers fill their own defaults here.")
POLORA_MAGNITUDE_HINT = "Scales the optimizer update size."
POLORA_MAGNITUDE_TIP = ("Magnitude scales update strength in addition to the learning rate. For LoRA-TSD and "
                        "Vesper-ME it also scales the update cap. Higher values can overcook training. "
                        "The optimizer's real default is shown when no explicit argument is set.")
POLORA_CURL_HINT = "How slowly PoLoRA updates its sense of the loss's curve. Empty: 0.99."
POLORA_CURL_TIP = ("PoLoRA's curvature_beta: how slowly it updates its sense of the loss's curve, between 0 and 1. "
                   "Higher (0.99) is smoother and steadier; lower reacts faster but is noisier. Empty uses 0.99.")
POLORA_COMPILE_HINT = ("Speeds up PoLoRA after a 30-second warm-up. Training results are the same. Untick if it "
                       "errors or runs out of VRAM.")
POLORA_COMPILE_TIP = ("On by default: uses torch.compile on PoLoRA's maths. If it can't compile (no triton, say) it "
                      "runs uncompiled with a note in the log; untick sets compile=False.")
LR_SCHEDULER_TIP = ("How the learning rate changes over the run. Has no effect with Adaptive LR, or with an "
                    "optimizer that sets its own rate (PoLoRA, Prodigy, Automagic).")
LR_SCHEDULER_TIPS = {
    "constant": "Stays at the learning rate for the whole run (after any warmup).",
    "constant_with_warmup": "Stays at the learning rate after the warmup steps. Set Warmup steps, or this matches Constant.",
    "cosine": "Falls in a smooth curve from the learning rate down to zero.",
    "cosine_with_restarts": "Like cosine, but the curve can restart. Fizgig uses one cycle by default.",
    "linear": "Falls in a straight line from the learning rate down to zero.",
    "polynomial": "Falls from the learning rate to zero on a curve. Fizgig's default matches Linear.",
}
LR_WARMUP_TIP = ("How many steps to ramp the learning rate up from zero at the start. Empty or 0 means no ramp. "
                 "Has no effect with Adaptive LR, or with an optimizer that sets its own rate.")
GRAD_ACCUM_HINT = "How many steps to average before each update, like a bigger batch without the extra memory."
GRAD_ACCUM_TIP = ("Averages this many steps into one optimizer update: the same as a bigger batch, without using "
                  "as much memory. 1 updates every step. Sliders already train both ends each step, so this stays at 1.")
MAX_GRAD_NORM_TIP = ("Caps how large a step's gradients can be, so one spike can't knock training off course. "
                     "1.0 is the usual cap; 0 turns clipping off.")


def caption_dropout_share(label):
    """The Caption dropout choice as a share of steps (0 = off). A Fizgig Advanced percent saved before it took
    upstream's choice ("5", "10") reads as that percent, not 5 or 10 whole shares."""
    try:
        v = float(str(label or "0").split(" ")[0])
    except ValueError:
        return 0.0
    if v >= 1:
        v /= 100.0
    return max(0.0, min(0.5, v))


def caption_dropout_label(value):
    """A saved Caption dropout value (an old percent too) as the nearest choice's label."""
    v = caption_dropout_share(value)
    return CAPTION_DROPOUTS[0] if v <= 0 else min(CAPTION_DROPOUTS[1:], key=lambda c: abs(caption_dropout_share(c) - v))

# the desktop app's self.settings defaults (lora_trainer_gui.py), for the keys these forms carry
DEFAULTS = {
    "LORA_NAME": "", "LEARNING_RATE": "4e-4", "LORA_LR_RATIO": "1", "NETWORK_DIM": "4", "NETWORK_ALPHA": "4",
    "NETWORK_TYPE": "LoRA (standard)", "LOKR_FACTOR": "8", "MAX_TRAIN_EPOCHS": "12", "SAVE_EVERY_N_EPOCHS": "1",
    "SAVE_LATER": False, "SAVE_UNTIL_EPOCH": "10", "SAVE_EVERY_AFTER": "1",
    "SEED": "42", "BLOCKS_SWAP": "Auto (detect from GPU)", "RESUME_TRAINING": "", "OPTIMIZER_TYPE": "adamw8bit",
    "OPTIMIZER_ARGS": "", "GRADIENT_ACCUMULATION": "1", "BATCH_SIZE": "1", "MAX_GRAD_NORM": "1.0", "LR_SCHEDULER": "constant",
    "LR_WARMUP_STEPS": "", "VALIDATION_LOSS": False, "VALIDATION_IMAGES": "2", "VALIDATION_GROUPS": "2", "VALIDATION_TIMESTEPS": "4",
    "VALIDATION_SEED": "42", "VALIDATION_EVERY_STEPS": "0", "VALIDATION_PICKED": [], "VALIDATION_HOLDOUT": True, "INT8_ROTATED_BACKWARD": False,
    "POLORA_MAGNITUDE": "", "POLORA_CURVATURE": "", "POLORA_COMPILE": True, "PURESOAP_BOUND": "512",
    "VALIDATION_EARLY_STOP": False, "VALIDATION_PATIENCE": "3",
    "BEST_CHECKPOINT_MODE": "Off", "BEST_CHECKPOINT_WINDOW": str(BEST_CHECKPOINT_DEFAULT_WINDOW),
    "BEST_CHECKPOINT_COOLDOWN": "100", "BEST_CHECKPOINT_MIN_DELTA": "0.5",
    "ADAPTIVE_LR": False, "ADAPTIVE_LR_ON_VAL": True, "ADAPTIVE_LR_MIN": "1e-5", "ADAPTIVE_LR_MAX": "4e-4",
    "CONTEXT_LORA_PATH": "", "CONTEXT_LORA_STRENGTH": "1.0", "FAMILY_DOP": False, "FAMILY_MULTI_PERSON": False, "FAMILY_DOP_TRIGGER": "",
    "FAMILY_DOP_CLASS": "", "FAMILY_DOP_TRIGGER2": "", "FAMILY_DOP_CLASS2": "",
    "FAMILY_DOP_TRIGGER3": "", "FAMILY_DOP_CLASS3": "", "FAMILY_DOP_TRIGGER4": "", "FAMILY_DOP_CLASS4": "",
    "COMPILE_BLOCKS": "Auto", "SAVE_STATE": True,
    "FAMILY_SUBJECTS": "1 subject", "FAMILY_PEOPLE_MODE": "Off - a normal LoRA", "FAMILY_SUBJECT_FIX": False,
    "FAMILY_MP_MANUAL": False, "FAMILY_MP_FACECROPS_FIRST": True, "FAMILY_SUBJECT_KIND": "From its captions", "FAMILY_SUBJECT_KIND2": "From its captions",
    "FAMILY_SUBJECT_KIND3": "From its captions", "FAMILY_SUBJECT_KIND4": "From its captions",
    "RESOLUTION_STAGING": False, "RESOLUTION_STAGES": "2", "STAGE_REINFORCE": "0",
    "DETAIL_CROPPING": False, "RARE_TARGETING": False, "RARE_CROP_LEVEL": "1", "VERIFY_CROPS": True, "CONCEPT_LOSS": False,
    "STAGE2_OPTIMIZER": "Inherit", "STAGE3_OPTIMIZER": "Inherit",
    "STAGE2_MP": "", "STAGE3_MP": "", "STAGE2_EPOCHS": "", "STAGE3_EPOCHS": "",
    "SAVE_STATE_ON_TRAIN_END": True, "KEEP_LAST_N_STATES": "2", "KREA2_LOSS_WATCH": False,
    "KREA2_PER_IMAGE_LR": False, "KREA2_AUTO_RECAPTION": False, "TRAIN_SUBFOLDERS": False, "FOLDER_BALANCE": False, "FOLDER_OPTS": {}, "CAPTION_TRIGGER_WORD": "",
    "RECAPTION_FIRST": "Training caption (person or character)", "RECAPTION_SECOND": "Exhaustive detail (person or character)", "KREA2_WARMUP_LOOK": False,
    "FAMILY_PRECISION": launch.PRECISION_LABELS["auto"], "FAMILY_EMA": "0.98 (recommended)", "FAMILY_EMA_CPU": False,
    "FAMILY_TRAINING_ADAPTER": True, "FAMILY_KIND": "standard", "FAMILY_FAST_ID": False,
    "FAMILY_MULTICONCEPT": False, "FAMILY_CONCEPT_DIR": "", "FAMILY_CONCEPT_COUNT": "2 subjects",
    "FAMILY_CONCEPT_DIR3": "", "FAMILY_CONCEPT_DIR4": "", "FAMILY_CONCEPT_BALANCE": False,
    "TIMESTEP_SPREAD": "Model default",
    "FAMILY_EDIT_DIR": "", "FAMILY_EDIT_REF": "", "FAMILY_EDIT_CAPTION": "",
    "FAMILY_EDIT_PICTURES": launch.EDIT_PHOTO_ONLY, "FAMILY_EDIT_EXTRAS_DIR": "",
    "FAMILY_SLIDER_SOURCE": "pairs", "FAMILY_SLIDER_DIR": "", "FAMILY_SLIDER_CAPTION": "",
    "FAMILY_SLIDER_BASE": "", "FAMILY_SLIDER_POS": "", "FAMILY_SLIDER_NEG": "", "FAMILY_SLIDER_ANCHORS": "",
    "FAMILY_SLIDER_ANCHOR_WEIGHT": "1", "FAMILY_SLIDER_ULTRA": False,
    "FAMILY_FT_ROTATIONS": "10", "FAMILY_FT_SAVE_EVERY": "1", "FAMILY_FT_ROTATE_EVERY": "1",
    "FAMILY_FT_FUSED": True, "FAMILY_FT_OPTIMIZER": "Adafactor (recommended)", "FAMILY_FT_REG_DIR": "",
    "FAMILY_FT_REG_MULT": "0.2",
    "FAMILY_REG_ON": False, "FAMILY_REG_DIR": "", "FAMILY_REG_CAPTION": "", "FAMILY_REG_MULT": "1.0", "FAMILY_REG_USE": REG_MATCH,
    "DATASET_MEGAPIXELS": "0.25", "DATASET_CAPTION_EXT": ".txt", "ENABLE_BUCKET": True, "BUCKET_NO_UPSCALE": True, "SMART_BUCKETING": False, "BALANCE_BUCKETS": False,
    "ENABLE_CACHE": True, "MASKED_TRAINING": False, "MASK_FLOOR": "0.1 (recommended)", "MASK_PRIOR": "Off", "FACE_BOOST": False, "FACE_BOOST_AREA": "Face and hair",
    "TAG_SHUFFLE": False, "TAG_KEEP_FIRST": "1", "TAG_DROPOUT": "0", "CAPTION_DROPOUT": "Off", "TAG_VARIANTS": "4",
    "TAG_VARIANT_CAP": "8",
    "METADATA_TITLE": "", "METADATA_AUTHOR": "", "METADATA_DESCRIPTION": "", "METADATA_LICENSE": "",
    "METADATA_TAGS": "", "METADATA_TRIGGER_PHRASE": "", "METADATA_THUMBNAIL": "",
    "SAMPLE_ENABLED": True, "SAMPLE_PROMPT": "A high quality photo", "SAMPLE_PAIRS": "", "SAMPLE_PAIRED": False, "SAMPLE_SEED": "1234",
    "SAMPLE_EVERY_N_EPOCHS": "1", "SAMPLE_LATER": False, "SAMPLE_UNTIL_EPOCH": "10",
    "SAMPLE_EVERY_AFTER": "1", "SAMPLE_AT_FIRST": True, "SAMPLE_CHECKPOINT": True, "CACHE_SAMPLE_MODEL": "auto",
}


BATCH_HINT = ("How many pictures train together each step. Faster when blocks are swapped, and on smaller models "
              "like SDXL and Anima. Uses more memory (Auto allows for it). Settings that need 1 grey out. Auto (where "
              "offered): the batch measured fastest for this model at your size, on a 40 GB+ card; 1 elsewhere.")
BATCH_OFF = "Off while Batch size is above 1: it reads one picture a step."

TRAINING_ORDER = ("model", "output", "params", "edit", "slider", "finetune", "memory", "optimizer", "other")
# any other Training card (Masked training, Subjects) comes after these, under the Extras divider
TRAINING_OPEN = ("output", "params")         # the Training tab's cards open when it opens; the rest start closed


def _row(key, label, kind="entry", hint="", choices=(), default=None, **extra):
    return {"key": key, "label": label, "kind": kind, "hint": hint, "choices": list(choices),
            "default": DEFAULTS.get(key, "") if default is None else default, **extra}


def _recaption_choices():
    from fizgig.krea2.caption_text import RECAPTION_CHOICES      # text only: no torch to load
    return RECAPTION_CHOICES


def _recaption_key(label, default):
    return next((k for k, lab in _recaption_choices() if lab == label), default)


VALIDATION_N_DEFAULT = 500          # How often to check > Every N steps: the box's first value


# UI labels only: preserve the optimizer keys used by presets, queues and resumes.
OPTIMIZER_CHOICE_LABELS = {
    "adamw8bit": "AdamW8bit", "adamw": "AdamW",
    "muon_me": "Muon-ME", "muon": "Muon",
    "polaris_me": "Polaris-ME", "polora": POLORA_CHOICE_LABEL,
    "lora_tsd": "LoRA-TSD", "puresoap": "PureSOAP",
    "adafactor": "Adafactor", "came": "CAME", "pagedadamw8bit": "Paged AdamW8bit",
    "ademamix8bit": "AdEMAMix8bit", "pagedademamix8bit": "Paged AdEMAMix8bit",
    "lion8bit": "Lion8bit", "prodigy": "Prodigy", "prodigyplus": "Prodigy + Schedule-Free",
    "automagic4": "Automagic v4", "automagic3": "Automagic v3",
    "adamw_me": "AdamW-ME (experimental)",
    "adamw8bit_me": "AdamW8bit (legacy selection)",
    "lion_me": "Lion-ME (experimental)", "ademamix_me": "AdEMAMix-ME (experimental)",
    "soap": "SOAP (legacy run)",
}

# Common choices first, related implementations adjacent, experimental variants last.
_OPTIMIZER_UI_ORDER = tuple(OPTIMIZER_CHOICE_LABELS)


def _optimizers():
    from fizgig.training.optimizer_metadata import available_optimizers
    try:
        names = [name for name in available_optimizers(probe=False) if name != "soap"]
        order = {name: i for i, name in enumerate(_OPTIMIZER_UI_ORDER)}
        return sorted(names, key=lambda name: order.get(name, len(order)))
    except Exception:
        return ["adamw8bit", "adamw"]


_BLOCK_GROUPS = {}


def _block_groups(desc):
    """The family's block map as the Custom picker shows it: [{label, blocks: [{id, label}]}] (kept per family -
    loading the driver to read it takes a second)."""
    if desc.train_block_groups:
        return [{"label": label, "blocks": [{"id": key, "label": text} for key, text in blocks]}
                for label, blocks in desc.train_block_groups]
    if desc.key not in _BLOCK_GROUPS:
        try:
            _BLOCK_GROUPS[desc.key] = [{"label": g.label.split()[0], "blocks": [
                {"id": b.id, "label": b.label.split()[-1]} for b in g.blocks]} for g in desc.load_driver().block_map()]
        except Exception:
            _BLOCK_GROUPS[desc.key] = []
    return _BLOCK_GROUPS[desc.key]


def _option_row(opt):
    """A family's own control (FamilyOption) as a row: its declared label, kind, choices, default and hint."""
    kind = {"choice": "choice", "check": "check"}.get(opt.kind, "combo" if opt.suggestions else
                                                      "split" if opt.split or opt.slide else "entry")
    labels = opt.choice_labels() if opt.kind == "choice" else []
    default = ((opt.default if opt.default in labels else labels[0]) if labels else
               opt.default == "1" if opt.kind == "check" else opt.default)
    return _row(opt.key, opt.label, kind, opt.hint, opt.choice_labels() if opt.kind == "choice" else
                [s.split(" · ")[0] for s in opt.suggestions], default, option=True, suffix=opt.suffix,
                **({"labels": list(opt.suggestions)} if kind == "combo" else {}),
                **({"warn": opt.warn, "warn_link": opt.warn_link} if opt.warn else {}),
                **({"featured": True} if opt.featured else {}),
                **({"explain": opt.explain} if opt.explain else {}),
                **({"renamed": dict(opt.choice_renamed)} if opt.choice_renamed else {}),
                **({"advanced_of": opt.requires.partition("=")[0]} if opt.advanced and opt.requires else {}),
                **({"split": list(opt.split), "split_hint": opt.split_hint} if kind == "split" and opt.split else {}),
                **({"slide": list(opt.slide), "slide_hint": opt.slide_hint,
                    **({"slide_alt": list(opt.slide_alt)} if opt.slide_alt else {})} if kind == "split" and opt.slide else {}),
                **({"single": opt.single} if kind == "split" and opt.single else {}),
                **({"choice_notes": dict(opt.choice_notes)} if opt.kind == "choice" and opt.choice_notes else {}))


def model_keys(desc):
    """The Preferences files a run of this family reads, as the desktop's _family_launch_inputs collects them: its
    model files, its speed LoRA, its training adapter and every file an option names (pref:KEY, ...->ALT)."""
    import re
    keys = [f.pref_key for f in desc.model_files]
    sp = desc.preview_speed()
    if sp and sp.pref_key:
        keys.append(sp.pref_key)
    if desc.training_adapter:
        keys.append(desc.training_adapter)
    for o in desc.options:
        for tok in [t for c in o.choices for t in c[1].split()] + o.tokens.split():
            keys += re.findall(r"pref:([A-Za-z0-9_]+)", tok) + re.findall(r"->([A-Za-z0-9_]+)", tok)
    return list(dict.fromkeys(keys))


def kind_sets(desc, kind):
    """What picking a kind of training also sets (the desktop's _family_kind_chosen): Fine-tune takes the family's
    fine-tune learning rate with Adaptive LR off; a family's kind_values come too."""
    out = dict(dict(getattr(desc, "kind_values", ()) or ()).get(kind, ()))
    if kind == "finetune":                   # Adafactor: what every fine-tune is tested on (#312)
        out.update(LEARNING_RATE=f"{desc.ft_learning_rate:g}", ADAPTIVE_LR=False, OPTIMIZER_TYPE="adafactor")
    return out


# what each kind is, under the choice (the desktop's _KIND_HINTS; a family words its own in kind_notes)
KIND_HINTS = {
    "standard": "A normal LoRA: a person, a style or a concept, learned from your captioned pictures.",
    "edit": "Teach the model an edit (a grade, a look, a relight) from pairs of the same photo: the original, and "
            "your edited version. The LoRA learns to make that edit to new photos.",
    "slider": "A dial: at strength +1 the LoRA moves a picture toward one look, at -1 toward the other, and "
              "anything in between. Previews show -1, 0 and +1 side by side.",
    "finetune": "The whole model learns your pictures, not a LoRA on top of it. The result is a full model file "
                "(large), loaded in place of the base. Needs plenty of system memory (the Log says how much).",
}
SLIDER_SOURCES = {"pairs": "Photo pairs", "prompts": "Prompts"}


def _kind_notes(desc):
    return {k: (label, hint) for k, label, hint in (getattr(desc, "kind_notes", ()) or ())}


def kinds(desc):
    """The kinds of training the family offers, in the desktop's order (Standard is always there), each labelled in
    the family's own words when it has them (description kind_notes)."""
    on = {"standard": True, "edit": desc.edit_training, "slider": desc.slider_training, "finetune": desc.finetune}
    kn = _kind_notes(desc)
    return [(k, kn.get(k, ("", ""))[0] or label) for k, label in KINDS if on[k]]


def slider_sources(desc):
    """Where the family's sliders come from (description slider_sources), in order; one = no chooser."""
    return [s for s in (getattr(desc, "slider_sources", ("pairs", "prompts")) or ("pairs", "prompts"))
            if s in SLIDER_SOURCES]


CONCEPT_COUNTS = ("2 subjects", "3 subjects", "4 subjects")
SUBJECT_COUNTS = ("1 subject",) + CONCEPT_COUNTS
# the Subjects card's "Your subject and other people": off / DOP / Fizgig LoRA Isolation (DOP + multi-person, the measured recipe)
PEOPLE_MODES = ("Off - a normal LoRA", "Leave the rest of the model alone",
                "Fizgig LoRA Isolation")
PEOPLE_HINT = ("Off: your subject can leak into prompts that don't use its trigger word (a face onto other "
               "people, a style onto every picture).\n"
               "Leave the rest of the model alone: ask for \"a man at a party\" without the trigger word and you get "
               "a stranger, just as the model made before you trained. Your subject only appears when you call for "
               "it. With one subject, use it when it must stay out of prompts without the trigger word; otherwise "
               "use Off.\n"
               "Fizgig LoRA Isolation: your subjects can stand together in one picture, or next to "
               "a person the model already knows well, and every face stays right. Best for people, and needs two or "
               "more subjects in the LoRA. "
               "Training takes about 1.5x as long. Prompt with the word shown at the bottom of this card for "
               "each subject, e.g. zwxemwoman.")
VIDEO = "https://youtu.be/8uW5NdL5b20"          # the Subjects card video: setting up Fizgig LoRA Isolation
GUIDE = "https://github.com/Murf-Code/Fizgig-Advanced/blob/fizgig-advanced/docs/MULTI_PERSON.md"     # the multi-person captioning guide (docs/MULTI_PERSON.md)
GUIDE_MASKS = "https://github.com/Murf-Code/Fizgig-Advanced/blob/fizgig-advanced/docs/MASKED_TRAINING.md"   # making and using masks
from fizgig.families.multi_person import KINDS as SUBJECT_KINDS  # noqa: E402
KIND_HINT = ("What each subject is decides what Fizgig adds to its training.\n"
             "From its captions: Fizgig decides - a person if the captions say woman, man, girl or boy, otherwise an "
             "animal or thing.\n"
             "A person: also trains on side-by-side pictures next to strangers, so other people keep their own "
             "faces.\n"
             "An animal or thing: a dog, a cat, a car. Its word is joined like a person's (rexodog), with no "
             "side-by-side pictures.\n"
             "A style or look: paper cut, a lighting style. Its trigger word stays as written, and the look only "
             "appears when you use it.")
KIND_ROWS = ("FAMILY_SUBJECT_KIND", "FAMILY_SUBJECT_KIND2", "FAMILY_SUBJECT_KIND3", "FAMILY_SUBJECT_KIND4")
SUBJECTS_HINT = ("Each subject is a folder of its own training {files}, with its own trigger word in every caption - "
                 "that is how the LoRA tells them apart. Caption each folder first.")
# measured on people, so only where the family has the people modes (not a music model)
SUBJECTS_PEOPLE_HINT = ("For people: up to 4 work well, with 2 or 3 of them in one picture. With a person the model "
                        "already knows well in the picture too: 2 is reliable, 3 is hit and miss.")

def form(desc):
    opts = [o for o in desc.options if o.kind != "fixed"]
    pictures = bool({"photo", "clip"} & set(desc.media))     # sizes and megapixels only mean something for pictures
    sizes = SIZES + tuple(str(s) for s in desc.preview_more_sizes)     # a model made for bigger pictures: more (#348)
    by_section = lambda tab, section=None, mode=None: [_option_row(o) for o in opts if o.tab == tab and (
        section is None or o.section == section) and (mode is None or (o.mode == "finetune") == (mode == "finetune"))]
    sections = []

    def add(sid, title, tab, rows, collapsed=False, help=None):
        """help: {"href", "text", "sub"?} - the card's video, a link across its top"""
        rows = [r for r in rows if r]
        if tab == "training":                    # the Training tab opens on Output and Training Parameters only
            collapsed = sid not in TRAINING_OPEN
        if rows:
            sections.append({"id": sid, "title": title, "tab": tab, "rows": rows, "collapsed": collapsed,
                             **({"help": help} if help else {})})

    add("model", "Base Model", "training", by_section("model"))
    add("output", "Output", "training", [
        _row("LORA_OUTPUT_DIR", "Output Directory", "folder", "Where the LoRA, its checkpoints and the previews go. A folder picked here is kept for "
             "this model; empty (or Reset to default) uses the LoRA output folder in Preferences.",
             default=""),
        _row("LORA_NAME", "LoRA Name", default=f"my_lora_{desc.lora_name_suffix}" if desc.lora_name_suffix else "my_lora"),
    ])
    ks = kinds(desc)
    params = [
        _row("_when_read", "Read when a run starts. While a run is paused, the rows marked Applies on Resume can still "
             "change" + (", and the previews' prompts can change while it trains (Samples tab)" if pictures else "") + ".",
             "note"),
        _row("FAMILY_KIND", "Kind of training", "radio", choices=[label for _, label in ks], default=ks[0][1],
             sets={label: kind_sets(desc, k) for k, label in ks if kind_sets(desc, k)}) if len(ks) > 1 else None,
        # shown on the Start tab, under the training folder (place); its explanation is the label's hover text (tip)
        _row("TRAIN_SUBFOLDERS", SUBFOLDERS_LABEL, "check", default=False, tip=SUBFOLDERS_HINT, place="start_folder"),
        _row("FOLDER_BALANCE", "Balance folders", "check", default=False,
             tip="Repeats the smaller folders so each gets about as many steps an epoch as the largest, at most "
                 "20 times. A folder that would need more is capped at 20, and the table says so. Epochs get "
                 "longer by the repeats.", place="start_folder"),
        _row("FOLDER_OPTS", "Folders", "folders", place="start_folder"),
        _row("LEARNING_RATE", "Learning Rate", default=DEFAULTS["LEARNING_RATE"]),
    ]
    if desc.adaptive_lr:
        params += [
            _row("ADAPTIVE_LR", "Adaptive LR (auto-adjust based on loss, gradient clipping & weight-norm growth)",

                 "check", "Starts at your Learning Rate and adjusts using loss and stability feedback. "
                 "No manual minimum or maximum is needed."),
        ]
    if desc.train_areas:
        names = [a[0] for a in desc.train_areas]
        params.append(_row("TARGET_LAYERS", "Model Area to Train", "choice",
                           "Which blocks train. Style also limits training to the late, clean timesteps. Custom picks "
                           "the blocks yourself.", names + ["Custom"],
                           names[0], timesteps={a[0]: [str(int(a[2][0] * 1000)), str(int(a[2][1] * 1000))]
                                                if a[2] else ["", ""] for a in desc.train_areas}))
        groups = _block_groups(desc)
        if groups:                           # the desktop's Custom block picker: All / None, an area's blocks, ticks
            params.append(_row("TRAINING_BLOCKS", "Blocks to train", "blocks", "", default={}, groups=groups,
                               areas={a[0]: list(a[1]) for a in desc.train_areas if a[1]}))
        params += [_row("MIN_TIMESTEP", "Min timestep", hint="0-1000: 0 is the clean end, 1000 pure noise. Empty = "
                        "the whole range."),
                   _row("MAX_TIMESTEP", "Max timestep")]
    if desc.timestep_spread:
        # Timestep focus (fizgig.training.timestep_spread): which noise levels the steps go to, as named presets; the
        # chosen one's line shows under it (state). MOSS-Image keeps its own Clean-end share instead
        params.append(_row("TIMESTEP_SPREAD", "Timestep focus", "choice", "Which noise levels training practises "
                           "most. Model default is the model's own usual mix.",
                           [TS.LABELS[k] for k in desc.timestep_spread], TS.LABELS["default"],
                           aliases=spread_aliases(desc),
                           timestep_map=TS.preview_spec(desc.key, desc.bucket_step, bool(desc.train_areas),
                                                        dict(kinds(desc)).get("finetune", ""))))
    params += [
        _row("NETWORK_DIM", "Network Dim (Rank)"),
        _row("NETWORK_ALPHA", "Network Alpha"),
        _row("MAX_TRAIN_EPOCHS", "Max Epochs"),
        # the same control as How often to preview (a cadence row): every N epochs, switched on another rate from
        # an epoch on; ticking fills in every 5, then from epoch 10 every 1
        _row("SAVE_EVERY_N_EPOCHS", "How often to save", "cadence",
             "Ticked: every N epochs up to that epoch, then the second rate (whole multiples). Every 5, then from "
             "epoch 10 every 1, saves epochs 5, 10, 11, 12, 13 and on. The last epoch is always saved.",
             tick_fills={"SAVE_EVERY_N_EPOCHS": "5"},
             parts=[{"key": "SAVE_LATER", "default": False}, {"key": "SAVE_UNTIL_EPOCH", "default": "10"},
                    {"key": "SAVE_EVERY_AFTER", "default": "1"}]),
        _row("SEED", "Seed"),
        _row("CONTEXT_LORA_PATH", "Context LoRA", "path",
             "Trains with an existing LoRA active on the base. Use the same LoRA and strength at inference.",
             upload=True, start="lora"),
        _row("CONTEXT_LORA_STRENGTH", "Context LoRA strength"),
        None if not pictures else _row("DATASET_MEGAPIXELS", "Target Megapixels", "combo",
             "Images are resized to this area, any aspect ratio: 0.25 = 496 x 496, 1.0 = 992 x 992, 1.05 = 1024 x 1024, 2.4 = 1536 x "
             "1536, 4.2 = 2048 x 2048. 4.2 MP wants 24-32 GB.", MEGAPIXELS),
        _row("CLIP_MEGAPIXELS", "Clip Target Megapixels", "combo",
             "The size your video clips are cached and trained at; photos keep the Target Megapixels. A clip takes "
             "far more memory and time than a photo of the same size, so e.g. photos at 1.0 with clips at 0.25 "
             "keeps caching and training fast. A clip that would not fit in your card's free memory is cached "
             "smaller still.", MEGAPIXELS, "0.25") if "clip" in desc.media else None,
        _row("STAGE_MP", "Start at a smaller size", "choice", STAGE_HINT, STAGE_MPS, default="Off")
        if pictures and desc.resolution_stages else None,
        _row("STAGE_UNTIL", "For the first", "choice", "Of the run's epochs, at the smaller size; the change to the "
             "full size blends over a tenth of the run.", STAGE_UNTILS, default="30%")
        if pictures and desc.resolution_stages else None,
    ]
    if len(desc.network_types) > 1:
        params += [_row("NETWORK_TYPE", "Network Type", "choice",
                        desc.network_hint or "LoKR: potentially higher quality · LoRA: ~20% faster training",
                        [NETWORK_TYPES.get(t, t) for t in desc.network_types]),
                   _row("LOKR_FACTOR", "LoKR Factor", hint="8 is the sweet spot · 4 = four times the parameters: "
                        "stronger, a bigger file, and ~5 GB more VRAM with adamw (use adamw8bit) · above 8: just use LoRA")]
    if desc.loss_watch:
        params += [
            _row("KREA2_LOSS_WATCH", "Track how each image trains (per-image loss)", "check",
                 "Follows every image's loss through the run. Most images do their work early and are simply learned "
                 "by the end, which is what you want; a few stay hard, often because the caption doesn't match the "
                 "picture. Each image's progress, with its thumbnail and its caption to edit, is under Per-image loss "
                 "on the run card while it trains, and in Runs & outputs. Works with every compatible optimizer; "
                 "tracking alone does not enable per-image adaptive LR."),
            _row("KREA2_PER_IMAGE_LR", "Per-image adaptive LR (throttle stuck images, boost healthy learned ones)",
                 "check", "Images that stay hard without improving train more gently (x0.7, then x0.5 down to x0.25); "
                 "mined-out ones ease off (x0.6) and healthy learned ones get a gentle boost (x1.1). "
                 "These are per-image loss weights, not guaranteed changes in optimizer step size. Works with batched "
                 "training where the driver supplies individual losses; the optimizer retains its native LR controller."),
            _row("KREA2_WARMUP_LOOK", "Warm up look outliers (unusual angles ease in at low LR - needs a Look "
                 "Filter scan)", "check", "Person LoRAs: images the Image Prep Look Filter scored as look outliers (tight angles, "
                 "profiles - real but unusual) start at x0.4 and ramp to x1.0 over the first ~4 epochs, so they refine "
                 "the identity instead of fighting it while it forms. Run the Look Filter (with 3 baselines) on this "
                 "folder first: it saves the scores with the dataset. Without them this does nothing."),
            _row("KREA2_AUTO_RECAPTION", "Auto-recaption stuck images (Qwen3-VL rewrites the caption between "
                 "epochs)", "check", "A stuck image gets a new caption written from what is in it, and a fresh start; "
                 "a second try goes into more detail. Still stuck after that, it is left out of training - edit its "
                 "caption to bring it back. The new captions are written by Qwen3-VL: the Krea 2 text encoder, or "
                 "Qwen3-VL 8B if you've set it as the secondary captioning model in Preferences. The other models on "
                 "the Captions tab (Florence-2, JoyCaption, the WD tagger) aren't used for auto-recaption."),
            _row("RECAPTION_FIRST", "First try uses", "choice",
                 "The Captions tab's instruction for that task, as you've edited it there. The defaults are the "
                 "person or character versions: for an object or product, pick the (object or product) Training "
                 "caption here and its Exhaustive detail for the second try; for a pose, an action or an effect, "
                 "the concept task (it uses the words in the Captions tab's The concept is box); for a style, "
                 "Style for both; for anything else, Custom with your own instruction.",
                 [label for _key, label in _recaption_choices()]),
            _row("RECAPTION_SECOND", "Second try uses", "choice",
                 "Used when the first new caption didn't help. Set separately from the first try.",
                 [label for _key, label in _recaption_choices()]),
            _row("CAPTION_TRIGGER_WORD", "Trigger word", hint="Used by Auto-recaption (below): it adds this word at the "
                 "end of a new caption. The training folder's word, the same as the Captions tab's."),
        ]
    if desc.training_maps:
        params.append(_row("TRAINING_MAPS", "Training maps (watch what your LoRA is learning)",
                           "check", "Heatmaps over three of your own pictures, updated every epoch: which parts the "
                           "LoRA has learned, which it hasn't yet, and where it's changing things it shouldn't, like "
                           "the background or clothes. Open them with the Training maps button on the run card. Adds "
                           "a few seconds an epoch."))
    if desc.element_boost and desc.masked_training:   # Element boost: stills, with or without masks (a mask trims it)
        params += [
            _row("FACE_BOOST", "On", "check",
                 "Early in the run, the face (or the part you pick below) counts for much more than the rest of "
                 "the picture, so it's learned faster. For sets of medium and full-length shots, where the face is "
                 "small in the frame. Needs Target Megapixels 0.75 or more."),
            _row("FACE_BOOST_AREA", "What it boosts", "choice",
                 "Face and hair (the default): the face and the hair around it. Face only: just the face, for when "
                 "the hair changes from picture to picture or shouldn't be learned. These two use the face "
                 "finder. The rest are the Make masks choices, found by its person finder: the clothes for an "
                 "outfit LoRA, the background for a place, and so on.",
                 launch.FACE_AREAS),
        ]
    params += by_section("training", "", "lora")
    if desc.identity_blocks:
        a, b = desc.identity_blocks[0], desc.identity_blocks[-1]
        params.append(_row("FAMILY_FAST_ID", "Fast Identity Mode", "check",
                           f"For a person or character LoRA: trains only the identity blocks ({a}-{b}), about 1.5x "
                           "faster. Leave it off for a style or concept."))
    params += by_section("training", "after", "lora")
    # who the LoRA is of and how it treats other people: the Subjects card (after Training Parameters)
    mc = dict(desc.multi_concept_defaults or {})
    subjects = [
        _row("_subjects_intro", "With 1 subject and Off, this is ordinary LoRA training. The other choices keep your "
             "subjects apart from everyone else, using Fizgig's own techniques together with DOP (Differential "
             "Output Preservation) from @ostris's AI-Toolkit.", "note"),
        _row("FAMILY_SUBJECTS", "Who or what is this LoRA of?", "radio",
             " ".join(t for t in ("\n".join(t for t in (SUBJECTS_HINT.format(files="pictures" if pictures else
                                                                            "files"),
                                                      SUBJECTS_PEOPLE_HINT if desc.subject_isolation else "") if t),
                                  desc.multi_concept_hint) if t), SUBJECT_COUNTS,
             default=SUBJECT_COUNTS[0],
             sets={SUBJECT_COUNTS[0]: {"FAMILY_MULTICONCEPT": False},
                   **{c: {**mc, "FAMILY_MULTICONCEPT": True, "FAMILY_CONCEPT_COUNT": c} for c in CONCEPT_COUNTS}})
        if desc.multi_concept else None,
        _row("_subject1_folder", "Subject 1", "shown", "The training folder - change it on the Start tab."),
        _row("FAMILY_SUBJECT_KIND", "Subject 1 is", "choice", KIND_HINT, SUBJECT_KINDS, default=SUBJECT_KINDS[0],
             hint_labels=True),                 # one spaced line per choice, its name in bold (said once, here)
        *([_row("FAMILY_CONCEPT_DIR", "Subject 2", "folder", upload=True, start="data"),
           _row("FAMILY_SUBJECT_KIND2", "Subject 2 is", "choice", choices=SUBJECT_KINDS, default=SUBJECT_KINDS[0]),
           _row("FAMILY_CONCEPT_DIR3", "Subject 3", "folder", upload=True, start="data"),
           _row("FAMILY_SUBJECT_KIND3", "Subject 3 is", "choice", choices=SUBJECT_KINDS, default=SUBJECT_KINDS[0]),
           _row("FAMILY_CONCEPT_DIR4", "Subject 4", "folder", upload=True, start="data"),
           _row("FAMILY_SUBJECT_KIND4", "Subject 4 is", "choice", choices=SUBJECT_KINDS, default=SUBJECT_KINDS[0]),
           ] if desc.multi_concept else []),
        _row("FAMILY_PEOPLE_MODE", "Your subject and other people", "radio", PEOPLE_HINT, PEOPLE_MODES,
             default=PEOPLE_MODES[0], hint_labels=True,           # one line per choice, its name in bold
             sets={PEOPLE_MODES[0]: {"FAMILY_DOP": False, "FAMILY_MULTI_PERSON": False},
                   PEOPLE_MODES[1]: {"FAMILY_DOP": True, "FAMILY_MULTI_PERSON": False},
                   PEOPLE_MODES[2]: {"FAMILY_DOP": True, "FAMILY_MULTI_PERSON": True}}),
        _row("FAMILY_MP_MANUAL", "Use my captions exactly as written", "check",
             "No joining or guessing: Fizgig trains on your captions as they are. Write each subject's joined word "
             "(zwxemwoman) into the captions yourself. The side-by-side pictures and the training recipe stay on.",
             link={"href": GUIDE + "#captioning-it-yourself", "text": "How to caption for this"}),
        _row("FAMILY_MP_FACECROPS_FIRST", "Side-by-side pictures: face crops first", "check",
             "The 16 pictures of your subject beside a stranger use Image Prep's face crops (FaceCrop_ files) "
             "first, then photos where a face is found. Untick to pick from every photo, e.g. for more body "
             "shape. A face crop is never cropped further; other photos are framed on the face, never zoomed."),
        _row("FAMILY_SUBJECT_FIX", "Correct a trigger word, or what a subject is", "check",
             "Fizgig reads each subject's trigger word, and what they are, from their captions. Tick this only if "
             "the line under a subject shows the wrong word."),
        # beside the card's other ticks (the tiles flow together): Use my captions, face crops first, Correct a trigger
        *([_row("FAMILY_CONCEPT_BALANCE", "Balance the subjects (optional)", "check", "Repeats the smaller folders "
                "so each subject gets about as many steps an epoch as the largest. Epochs get longer by the repeats.")]
          if desc.multi_concept else []),
        *[r for n in (1, 2, 3, 4) for r in (
            _row("FAMILY_DOP_TRIGGER" + ("" if n == 1 else str(n)), f"Subject {n} - trigger word",
                 hint="The word your captions use for this subject, e.g. zwxem.\n"
                      "The box shows the word Fizgig found. Type over it only if that is wrong."),
            _row("FAMILY_DOP_CLASS" + ("" if n == 1 else str(n)), f"Subject {n} - what they are",
                 hint="One word: woman, man, girl, boy, dog, cat, car ...\n"
                      "Leave the rest of the model alone: it takes the trigger word's place in the captions that keep "
                      "the model as it was, so the model's own man (or woman ...) is what stays. Empty, the trigger "
                      "word is just left out of them.\n"
                      "Fizgig LoRA Isolation: the box shows what Fizgig found. Type over it only if that is wrong."))],
        # how often and how strongly the trigger-free pass runs is the tested recipe (every second step, x2): no control
        # last, under everything that changes them: what training will use, per subject (one of its own captions)
        *[_row(f"_subject{n}_as", f"Subject {n} - what training will use", "note", hint_labels=True)
          for n in ((1, 2, 3, 4) if desc.multi_concept else (1,))],
        # the card's last part, in a fold of its own (closed until the tick is on), under Check a trigger word: a
        # regularisation dataset, which sets everything above aside for the run (#332)
        *([_row("FAMILY_REG_ON", "Train with a regularisation dataset", "check",
                "For a LoRA that changes too much besides its subject. Alongside your training pictures, Fizgig "
                "trains on a second folder of ordinary pictures of the same kind of thing (other people for a "
                "person, other characters for a character, other pictures in the genre for a style). They hold the "
                "model's idea of that kind of thing in place while your subject trains. It is an alternative to DOP "
                "and Fizgig LoRA Isolation, so the choices above are set aside while it is on.",
                fold="lorareg", fold_label=REG_FOLD, fold_on="FAMILY_REG_ON"),
           _row("FAMILY_REG_DIR", "Regularisation pictures", "folder",
                "Real pictures, each with its own caption or the fallback caption below, without your trigger word. Not "
                "pictures the model made: those teach it its own mistakes. Aim for at least as many as your "
                "training pictures.", upload=True, start="data", fold="lorareg"),
           _row("FAMILY_REG_CAPTION", "Caption for pictures without one", "entry",
                "Optional class caption for regularisation pictures with missing or empty caption files. "
                "Existing captions are preserved. Leave blank to require individual captions.", fold="lorareg"),
           _row("FAMILY_REG_MULT", "Regularisation LR ×", "combo",
                "The regularisation pictures train at this fraction of the learning rate. 1.0 trains them as firmly "
                "as your own pictures; lower makes them a lighter anchor.", choices=FT_REG_MULT, fold="lorareg"),
           _row("FAMILY_REG_USE", "Use each epoch", "choice",
                "How many of the regularisation pictures each epoch trains on: a different handful each epoch, so "
                "over a run the whole folder is used.", REG_USES, fold="lorareg")]
          if desc.lora_regularisation else []),
    ]
    if desc.training_adapter:
        params.append(_row("FAMILY_TRAINING_ADAPTER", "Training adapter (recommended)", "check",
                           desc.training_adapter_note))
    if desc.ema_default:
        params.append(_row("FAMILY_EMA", "Weight averaging (EMA)", "choice", desc.ema_hint or EMA_HINT,
                           EMA + ((EMA_SHORT,) if desc.ema_short_run else ())))
        params.append(_row("FAMILY_EMA_CPU", "Store EMA in system RAM (experimental)", "check",
                           "Keep the running average in system RAM, using pinned asynchronous copies. "
                           "The VRAM plan keeps its conservative allowance until GPU qualification."))
    if desc.key == "krea2":
        params += [
            _row("RESOLUTION_STAGING", "Training stages", "check",
                 "Add stages after initial training."),
            _row("DETAIL_CROPPING", "Detail Cropping", "check",
                 "Add one general close-up per eligible training image each epoch. Whole images always train."),
            _row("RARE_TARGETING", "Rare Tag Cropping", "check",
                 "Add distinct close-ups of verified rare tags each epoch. Whole images always train. Requires JTP-3 or WD."),
            _row("RARE_CROP_LEVEL", "Rare crops per image", "choice",
                 "Up to 1–4 extra crops per qualifying image each epoch. The whole image is retained. Actual count depends on verified rare-tag coverage.",
                 choices=["1", "2", "3", "4"]),
            _row("VERIFY_CROPS", "Verify crop captions", "check",
                 "Use the Crop Tool tagger to remove low-confidence tags from crop copies. Prose stays unchanged."),
            _row("CONCEPT_LOSS", "Concept Loss (experimental)", "check",
                 "Compare whole images with targeted crops and group loss by rare tag. With Per-image Adaptive LR on, eligible crops receive up to 10% extra weight."),
            _row("RESOLUTION_STAGES", "Total stages", "choice", choices=["2", "3"])]
        for n in (2, 3):
            params += [
                _row(f"STAGE{n}_MP", f"Stage {n} · MP", hint="Blank follows the first MP down to a minimum of 0.25 MP."),
                _row(f"STAGE{n}_EPOCHS", f"Stage {n} · epochs", hint="Additional epochs. Blank follows Stage 1."),
                _row(f"STAGE{n}_OPTIMIZER", f"Stage {n} · optimizer", "choice",
                     "Inherit keeps optimizer state. Switching starts fresh at Muon-ME 0.00045 or Polaris-ME 0.02. "
                     "Start with either optimizer and turn off Adaptive LR to switch.",
                     choices=["Inherit", "Muon-ME", "Polaris-ME"])]
        params.append(_row("STAGE_REINFORCE", "High-res rehearsal (%)",
                           hint="0% = off. 10% = about 1 in 10 lower-resolution steps uses a whole Stage 1 image. More rehearsal may preserve detail but costs speed.",
                           tip="Applies only below the initial resolution. Replaces existing steps, not extra steps; the current optimizer stays active. Detail crops are selected from the remaining steps. 100% uses only whole Stage 1 images in lower-resolution stages. Shared across stages; set before training."))
    # the on/off tiles together at the bottom of the card, under every plain box
    TILES = ("KREA2_LOSS_WATCH", "RESOLUTION_STAGING", "DETAIL_CROPPING", "RARE_TARGETING", "VERIFY_CROPS", "CONCEPT_LOSS", "KREA2_PER_IMAGE_LR", "KREA2_WARMUP_LOOK", "KREA2_AUTO_RECAPTION", "FAMILY_FAST_ID",
             "FAMILY_TRAINING_ADAPTER")
    UNDER = ("RESOLUTION_STAGES", "STAGE2_MP", "STAGE2_EPOCHS", "STAGE2_OPTIMIZER", "STAGE3_MP",
             "STAGE3_EPOCHS", "STAGE3_OPTIMIZER", "STAGE_REINFORCE", "RARE_CROP_LEVEL", "RECAPTION_FIRST", "RECAPTION_SECOND")      # Auto-recaption's pickers, straight under the tiles
    params = ([r for r in params if not (r and r["key"] in TILES + UNDER)] + [r for r in params if r and r["key"] in TILES]
              + [r for r in params if r and r["key"] in UNDER])
    add("params", "Training Parameters", "training", params)
    if desc.masked_training:
        add("masks", "Masked training", "training", [
            _row("MASKED_TRAINING", "Train on the parts your masks show", "check",
                 "For pictures where only part of the frame matters - the subject, not the room around it (a person, a "
                 "product, a pet).\n\n"
                 "Save a black-and-white mask beside a picture, named after it with -masklabel added: photo.jpg -> "
                 "photo-masklabel.png. White is trained fully, grey partly, black only as much as the setting "
                 "below. " + ("With Background set to All, the picture still trains whole.\n\n"
                              if desc.key == "krea2" else "The picture itself still trains whole.\n\n")
                 + "Pictures without a mask train as normal. Masks made in OneTrainer work as they are.",
                 link={"href": GUIDE_MASKS, "text": "How to make masks"}),
            *by_section("training", "masks", "lora"),
            _row("MASK_FLOOR", "How much outside the mask counts", "choice",
                 "0.1 keeps a little of the background, so the LoRA still knows your subject sits in a scene. "
                 "0 ignores it completely - then a very small mask trains hard on a few spots.", launch.MASK_FLOORS),
            _row("MASK_PRIOR", "Outside the mask, keep the model's own picture (prior preservation)", "choice",
                 "Off: outside the mask the LoRA still learns a little of your photos (as much as How much outside "
                 "the mask counts says).\n"
                 "0.5, 1 or 2: outside the mask it learns to draw what the model itself would, so backgrounds and the "
                 "model's look stay its own. The higher the number, the firmer.\n"
                 "Speed: each step takes up to about half as long again.",
                 launch.MASK_PRIORS, hint_labels=True),                 # one spaced line per choice, name in bold
        ])
    if getattr(desc, "caption_variants", True):
        # tag shuffle / tag dropout / caption dropout (dataset/tag_variants.py): the text encoder is frozen, so the
        # cache holds a few variants of each caption and every step each picture picks one
        add("captions", "Caption shuffle & dropout", "training", [
            _row("TAG_SHUFFLE", "Shuffle tags", "check",
                 "For tag captions (1girl, red dress, smiling, ...): each step a picture trains on its tags in another "
                 "order, so the LoRA doesn't lock onto one order and every tag keeps working on its own. Captions "
                 "written as sentences are left as they are."),
            _row("TAG_KEEP_FIRST", "Keep first N tags", hint="These tags always stay at the front, as written: your "
                 "trigger and character, say. The folder's trigger word is always kept first wherever it is in the "
                 "caption."),
            _row("TAG_DROPOUT", "Tag dropout %", "combo", "Each tag after the kept ones is left out of a variant at "
                 "this rate, so the LoRA learns the picture's other details without leaning on every tag. 5-10 is "
                 "usual; 0 = off.", ("0", "5", "10", "15", "20")),
            _row("TAG_VARIANTS", "Variants per caption", "combo", "How many shuffled / dropped versions of each "
                 "caption are cached; each step picks one at random (by the run's seed, so a resume picks the same). "
                 "More variants = more variety, a longer first cache and more disk. Variants that come out the same "
                 "are cached once, so a caption with only a few tags gets fewer.", launch.TAG_VARIANT_CHOICES),
            _row("TAG_VARIANT_CAP", "Max caption variants per picture", "combo", "A ceiling on the caption encodings cached "
                 "for each picture: its variants plus the empty caption (with caption dropout). Keeps the text cache "
                 "and the first caching time in check when Variants per caption is set high.", launch.TAG_CAP_CHOICES),
        ])
    add("subjects", "Subjects", "training", subjects,
        help={"href": VIDEO, "text": "How to set up Fizgig LoRA Isolation",
              "sub": "A step-by-step video of this card · Watch on YouTube"})
    if desc.edit_training:
        add("edit", "Edit pairs", "training", [
            _row("_edit_note", desc.edit_note, "note") if desc.edit_note else None,
            # a multi-picture edit (description edit_references > 1): the choice, then its own folder (step 2)
            _row("FAMILY_EDIT_PICTURES", "What the edit uses", "radio", choices=[launch.EDIT_PHOTO_ONLY, launch.EDIT_WITH_EXTRAS], hint=
                 "The photo only: an edit that changes how a photo looks (a grade, a relight, a retouch). The photo + "
                 "extra pictures: an edit that brings something from other pictures into it (a person, an object, a "
                 "place).", default=launch.EDIT_PHOTO_ONLY) if desc.edit_references > 1 else None,
            _row("FAMILY_EDIT_DIR", "1. Originals folder (before editing)", "folder",
                 "Your original, unedited photos. No captions needed.", upload=True, start="data"),
            _row("FAMILY_EDIT_EXTRAS_DIR", "2. Extra pictures folder", "folder",
                 "The pictures to bring into the edits: a person, an object, a place.\n"
                 "Name each after the photo it belongs to, adding _1, _2 ...: for beach.jpg, its extras are "
                 "beach_1.jpg, beach_2.jpg.\n"
                 "The number is the order the model sees them in: beach_1 is the second picture after the original, "
                 "beach_2 the third. Say so in the edit instruction, e.g. \"Put the man from the second picture into "
                 "this scene.\"\n"
                 f"A photo can have none (it trains as a normal pair) or up to {desc.edit_references - 1}. Any shape "
                 "or file type.", upload=True, start="data")
            if desc.edit_references > 1 else None,
            _row("_edit_extras_found", "", "note") if desc.edit_references > 1 else None,
            _row("_edit_edited_dir", "2. Edited folder (after editing)", "shown", "The same photos after your edit, "
                 "with the same file names as the originals. It is the training folder on the Start tab: choosing it "
                 "here changes it there too.", sets_training_folder=True),
            _row("FAMILY_EDIT_CAPTION", "3. Edit instruction", "text",
                 hint="What the edit is, e.g. \"Apply my concert grade.\" Write captions saves the first line as "
                 "the caption of every photo in the Edited folder.\n"
                 "Every line is a preview on the test photo: for a LoRA trained on several kinds of edit, put one "
                 "instruction per line (Enter starts the next) and each round previews them all.",
                 lines=True, action="write_captions"),
            _row("FAMILY_EDIT_REF", "4. Test photo (optional)", "path",
                 "Optional - you can leave this empty. A photo for the previews to edit, so you can watch the LoRA "
                 "learn: an original, unedited photo that is in neither folder. One it never trains on shows whether "
                 "it learned the edit itself. Any size.\n"
                 "Left empty, the previews use your first original - that works, but it is a photo the LoRA trains on, "
                 "so the previews can look better than the LoRA really is." + (
                     "\nWith extra pictures: put the test photo's own in the Extra pictures folder the same way "
                     "(test_1.jpg, test_2.jpg ... for test.jpg)." if desc.edit_references > 1 else ""),
                 upload=True, start="data"),
        ])
    if desc.slider_training:
        srcs = slider_sources(desc)
        pn = {k: (h, t) for k, h, t in (getattr(desc, "slider_prompt_notes", ()) or ())}
        # the desktop's wording (lora_trainer_gui's Slider card), unless the family says it its own way
        prompt_row = lambda key, label, hint: _row(key, pn.get(key, (label, hint))[0], hint=pn.get(key, (label, hint))[1])
        clips = "clip" in desc.media
        add("slider", "Slider", "training", [
            _row("FAMILY_SLIDER_SOURCE", "Slider from", "radio", choices=[SLIDER_SOURCES[x] for x in srcs],
                 default=SLIDER_SOURCES[srcs[0]]) if len(srcs) > 1 else None,
            _row("_slider_plus_dir", "1. +1 end folder", "shown", "Photos showing the +1 end of the dial (e.g. the "
                 "person smiling, or the room in warm light). The captions go in this folder (step 3). It is the training folder on the Start "
                 "tab: choosing it here changes it there too.", sets_training_folder=True),
            _row("FAMILY_SLIDER_DIR", "2. -1 end folder", "folder",
                 "The same shots showing the -1 end (e.g. not smiling), each with the same file name as its +1 photo. "
                 "No captions in this folder.", upload=True, start="data"),
            _row("FAMILY_SLIDER_CAPTION", "3. Caption for every pair", hint="Describe what the two photos of a pair have "
                 "in common, and leave out the difference. For a smile dial, where each +1 photo shows someone smiling "
                 "and its -1 photo the same person not smiling, the caption is \"a portrait photo of a person\" - not "
                 "\"a smiling person\", because the smile is the difference the dial learns from the photos. For a dial "
                 "about something else, describe the subject the same way, e.g. \"a photo of a room\" for a lighting "
                 "dial. Write captions saves the same line as the caption of every photo in the training (+1) folder, so "
                 "keep it general enough to fit every pair.", action="write_captions"),
            prompt_row("FAMILY_SLIDER_BASE", "1. What the picture is",
                       "The start of the prompt. Each end's words are added after it with a space, so end this line "
                       "with a comma if you want one. One person: describe them, e.g. \"a close-up photo of a young "
                       "woman with short dark hair,\" - the dial changes the expression and keeps her the same. Anyone: "
                       "keep it general, e.g. \"a close-up photo of a person who is\" - the practice pictures show a "
                       "different person each time, so the dial learns only the change and works on anyone. Something "
                       "else: describe it the same way, e.g. \"a photo of a living room,\" for a lighting dial."),
            prompt_row("FAMILY_SLIDER_POS", "2. The +1 end adds",
                       "e.g. \"happy\" - with the general line above the prompt reads \"a close-up photo of a person "
                       "who is happy\"."),
            prompt_row("FAMILY_SLIDER_NEG", "3. The -1 end adds",
                       "e.g. \"sad\". Words like this can bring more than a face (grey light, rain); if the whole scene "
                       "changes, try a narrower word such as \"unsmiling\"."),
            _row("FAMILY_SLIDER_GUIDANCE", "4. Push strength", default=f"{desc.slider_guidance:g}",
                 hint="How hard the ends are pushed apart. Higher gives a stronger dial but changes more than the one "
                      f"thing you asked for (a frown can turn into a different, older man). Start on "
                      f"{desc.slider_guidance:g}. You can change the prompts and this while it trains, on the Run card."),
            _row("FAMILY_SLIDER_ANCHORS", *pn.get("FAMILY_SLIDER_ANCHORS", ("5. Leave these alone (optional)", None))[:1],
                 "text", hint=pn.get("FAMILY_SLIDER_ANCHORS", (None, None))[1] or "Prompts the dial must not change, one a line. For a hair-length dial meant for women, \"a photo "
                      "of a man\" keeps men's hair as it is; for a smile dial, \"a photo of a dog\" keeps it to people. "
                      "Each step checks one of them in turn, and the previews show the first one beside the dial, so "
                      "you can see it stay put. Each one makes a step about half as long again. Empty = none."),
            _row("FAMILY_SLIDER_ANCHOR_WEIGHT", pn.get("FAMILY_SLIDER_ANCHOR_WEIGHT", ("6. How firmly",))[0],
                 default="1", hint=pn.get("FAMILY_SLIDER_ANCHOR_WEIGHT", (None, None))[1] or "How much keeping them as they are counts against the dial itself. 1 is equal weight; higher "
                      "holds them tighter but can weaken the dial; lower lets a little of the change through."),
            _row("FAMILY_SLIDER_ULTRA", "Ultra mode", "check",
                 hint="Allows use at a much higher range of strengths. Affects fine detail less than a regular slider "
                      "LoRA. Best for sliders from prompts; with photo pairs, best when the change is compositional "
                      "(pose, framing, layout).") if desc.slider_ultra_blocks else None,
            # how it works, at the bottom: the source's own help (the desktop's "Where the two ends come from")
            _row("_slider_help_pairs", "Photo pairs: two folders of the same shots, one for each end of the dial (e.g. "
                 "the same person smiling, and not smiling). 4 to 10 pairs, each pair framed the same. For a dial about "
                 "people, use a different person in each pair if you can: the dial then learns only the change, and "
                 "works on anyone. A dial about something else (lighting, colour, a scene) works the same way: the same "
                 "subject at both ends of a pair, and a different one in each pair." + (
                     " Clips work too: a pair can be two clips with the same file name, the +1 clip and the same clip "
                     "with the look you want at the other end (a frame-skip look, a visual effect, a rendering style). "
                     "Looks that only exist in motion train this way, and the previews play -1, 0 and +1 side by side "
                     "as one clip." if clips else ""), "note"),
            _row("_slider_help_prompts", "Prompts: no photos - you describe the picture and what each end adds, and "
                 "Fizgig renders its own practice pictures from the description and trains on them. The practice "
                 "pictures are the size Target Megapixels sets (0.5 = 704 x 704). The previews are strips of three "
                 "pictures on one seed, at -1, 0 and +1.", "note"),
        ])
    if desc.finetune:
        add("finetune", "Fine-tune", "training", [
            _row("FAMILY_FT_ROTATIONS", "Rotations", hint="Each rotation trains every part of the model once."),
            _row("FAMILY_FT_SAVE_EVERY", "Checkpoint + preview every N rotations"),
            _row("FAMILY_FT_ROTATE_EVERY", "Epochs per part before the next"),
            _row("FAMILY_FT_MAX_PARTS", "Window size", "choice", "How many parts train together. Auto packs as many as "
                 "your card holds - the whole model at once when it fits, so nothing rotates. A smaller cap means more "
                 "windows and more memory to spare, if Auto runs too close to your card's limit.",
                 [lab for lab, _ in launch.FT_WINDOW_SIZES], default=launch.FT_WINDOW_SIZES[0][0]),
            _row("FAMILY_FT_FUSED", "Free each gradient as soon as it's used (less memory - recommended)", "check"),
            _row("FAMILY_FT_OPTIMIZER", "Optimizer", "choice", "The optimizer this fine-tune trains with (the "
                 "Optimizer section's LoRA choice is hidden). Adafactor is the default and keeps almost no extra "
                 "memory. AdamW8bit, AdamW, AdEMAMix8bit and Lion8bit are also offered. CMuon is Muon with each "
                 "fused weight (Q/K/V together, gate+up, the AdaLN rows) stepped part by part, so no part drowns the "
                 "others out; it keeps a momentum copy of the window's weights, so windows hold fewer parts. "
                 "An experiment - compare it with Adafactor on the same pictures.",
                 [lab for lab, _ in launch.FT_OPTIMIZERS], default=launch.FT_OPTIMIZERS[0][0]),
            *by_section("training", mode="finetune"),
            *([_row("FAMILY_FT_REG_DIR", "Regularisation images (optional)", "folder", "A folder of ordinary photos "
                    "of the broader class (people for a person, cars for a car, plain photos of the same kinds of "
                    "scene for a style) with normal detailed captions. They hold the model's "
                    "sense of that class in place while your images train - a full fine-tune moves every weight, so "
                    "nothing else bounds that drift. Use real photos, not model output: generated images anchor the "
                    "model to its own artifacts. Leave empty to train without one.", upload=True, start="data"),
               _row("FAMILY_FT_REG_MULT", "Regularisation LR ×", "combo", "The regularisation photos train at this "
                    "fraction of the LR: 0.1-0.3 keeps them a light anchor; at 1.0 they are a second subject set.",
                    choices=FT_REG_MULT)]
              if getattr(desc, "ft_regularisation", True) else []),
            _row("_ft_to_lora", "To share a fine-tune as ordinary LoRAs (several ranks at once), use Extract > From a "
                 "fine-tune with the checkpoint it saves.", "note"),
        ])
    precisions = ["auto"] + [p for p in ("bf16", "int8", "refined_int4", "nf4", "hqq") if p in desc.precisions and not (desc.key == "krea2" and p == "nf4")]
    labels = {**launch.PRECISION_LABELS, **dict(desc.precision_labels or ())}
    add("memory", "Memory & Precision", "training", [
        _row("BLOCKS_SWAP", "Blocks Swap", "combo",
             ("H2D-only frozen Linear streaming. Choose an explicit count; Auto stays off until GPU memory estimates are validated."
              if not desc.swap_auto_qualified else
              "Auto plans from free VRAM. Adaptive also tunes H2D-only streaming during uncompiled Krea 2 LoRA "
              "updates with INT8 or BF16 and accumulation 1." if desc.key == "krea2" else "Auto plans the fewest swapped blocks that fit your free VRAM."),
             (("Auto (detect from GPU)",) + ((launch.ADAPTIVE_SWAP,) if desc.key == "krea2" else ())
              + tuple(str(n) for n in range((desc.swap_capacity if desc.swap_capacity is not None else 26) + 1)))
             if desc.key == "krea2" or desc.swap_capacity is not None else SWAP) if launch.swaps_blocks(desc) else None,
        _row("FAMILY_PRECISION", desc.precision_label or "Base precision", "choice", desc.precision_hint,
             [labels[p] for p in precisions], default=labels["auto"]) if len(desc.precisions) > 1 else None,
        _row("INT8_ROTATED_BACKWARD", "Rotated INT8 backward (experimental)", "check",
             "Off (default): with an INT8 base the backward pass runs in bf16, exact. On: it runs in INT8 too, after "
             "a Hadamard rotation that spreads out the gradients' spikes, so less detail is rounded away. Faster on "
             "cards with fast INT8, but it keeps a second INT8 copy of the model's block weights (more VRAM), and "
             "only works with INT8 (with Auto, only when Auto picks INT8).",
             warn="Experimental: the gradients are less exact, which may harm likeness. Compare against a run "
                  "with it off before you rely on it.") if "int8" in desc.precisions else None,
        *by_section("training", "memory", "lora"),
        _row("COMPILE_BLOCKS", "Compile Blocks", "choice", desc.compile_hint, ["Auto", "On", "Off"])
        if desc.compiles else None,
        _row("RESUME_TRAINING", "Resume Training", "folder", "Empty for a normal run. The easy way to carry "
             "a run on is Continue on Runs & outputs: from its newest save, with its own settings (a run that trained "
             "all its epochs asks how far to go). Here, a state folder (myLora-000012-state) continues that run with "
             "the settings on this tab, so keep them as the run had them - its Optimizer Type especially - and raise "
             "Max Train Epochs to train a finished LoRA further, or it ends at once."),
        _row("SAVE_STATE", "Save state at each checkpoint", "check"),
        _row("SAVE_STATE_ON_TRAIN_END", "Save state at the end of training", "check"),
        _row("KEEP_LAST_N_STATES", "Keep last N states", hint="States are big (a LoRA plus its optimizer)."),
    ])
    add("optimizer", "Optimizer", "training", [
        _row("OPTIMIZER_TYPE", "Optimizer Type", "choice", tip=OPTIMIZER_TYPE_TIP, choices=[o for o in _optimizers() if desc.key == "krea2" or o not in ("adamw_me", "lion_me", "ademamix_me")],
             choice_labels=OPTIMIZER_CHOICE_LABELS, choice_tips=OPTIMIZER_TYPE_TIPS),
        _row("OPTIMIZER_ARGS", "Optimizer Args", tip=OPTIMIZER_ARGS_TIP),
        _row("PURESOAP_BOUND", "Preconditioning cap", "combo", choices=("256", "512", "1024", "1536", "2048", "3072"),
             hint="512 recommended. Larger caps can sharply increase VRAM and training time.",
             tip="Preconditions matrix axes at or below this size. Memory changes only when another axis "
                 "becomes eligible; covariance memory grows quadratically with axis size. Higher caps "
                 "may change learning and are not GPU-validated. Other… accepts 1–3072; resume requires the original cap."),
        # PoLoRA's own settings as boxes (shown with PoLoRA only): each one IS its Optimizer Args word, kept in step
        # both ways (app.js POLORA_BOXES; state() reads the args back), so the args stay the one record
        _row("POLORA_MAGNITUDE", "Magnitude", hint=POLORA_MAGNITUDE_HINT, tip=POLORA_MAGNITUDE_TIP),
        _row("POLORA_CURVATURE", "Curl", hint=POLORA_CURL_HINT, tip=POLORA_CURL_TIP),
        _row("POLORA_COMPILE", "Compile", "check", POLORA_COMPILE_HINT, tip=POLORA_COMPILE_TIP),
        _row("LR_SCHEDULER", "LR Scheduler", "choice", tip=LR_SCHEDULER_TIP,
             choices=["constant", "constant_with_warmup", "cosine", "cosine_with_restarts", "linear", "polynomial"],
             choice_tips=LR_SCHEDULER_TIPS),
        _row("LR_WARMUP_STEPS", "Warmup steps", tip=LR_WARMUP_TIP),
        _row("CAPTION_DROPOUT", "Caption dropout", "choice", CAPTION_DROPOUT_HINT, CAPTION_DROPOUTS,
             default=CAPTION_DROPOUTS[0], tip=CAPTION_DROPOUT_TIP, choice_tips=CAPTION_DROPOUT_TIPS)
        if desc.caption_dropout and pictures else None,
        _row("GRADIENT_ACCUMULATION", "Gradient Accumulation", hint=GRAD_ACCUM_HINT, tip=GRAD_ACCUM_TIP),
        _row("MAX_GRAD_NORM", "Max Grad Norm", tip=MAX_GRAD_NORM_TIP),
    ], collapsed=True)
    add("other", "Other Options", "training", [
        _row("DATASET_CAPTION_EXT", "Caption Extension"),
        _row("ENABLE_BUCKET", "Enable Buckets", "check", "Traditional resolution buckets; train every image, including incomplete final batches."),
        _row("SMART_BUCKETING", "Smart Bucketing", "check", "Fill incomplete batches by grouping similar resolutions. Preserves No Upscale; may reduce individual pixel area by up to 15% and add up to 5% relative cropping. Analyzed at Start.") if desc.batch_training and pictures else None,
        _row("BALANCE_BUCKETS", "Balance Buckets", "check", "Preserve native resolutions, repeat images to fill batches, and rotate through padded cycles with compensated exposure and loss weights. Short runs may end inside a cycle.") if desc.batch_training and pictures else None,
        _row("BUCKET_NO_UPSCALE", "No Upscale (keep small images at native size)", "check"),
        _row("BATCH_SIZE", "Batch size", "choice", BATCH_HINT, launch.batch_choices(desc))
        if desc.batch_training and pictures else None,
        *by_section("training", "other", "lora"),
        _row("METADATA_TITLE", "Title"), _row("METADATA_AUTHOR", "Author"),
        _row("METADATA_DESCRIPTION", "Description"), _row("METADATA_LICENSE", "License"),
        _row("METADATA_TAGS", "Tags"),
        _row("METADATA_TRIGGER_PHRASE", "Trigger phrase", hint="Blank uses the captions' trigger word."),
        _row("METADATA_THUMBNAIL", "Thumbnail", "path", "Blank embeds the latest preview; type off for none.",
             upload=True, start="output"),
        _row("ENABLE_CACHE", "Prepare the cache before training", "check"),
    ], collapsed=True)

    # Samples tab
    neg = desc.preview_negative
    sp, spd = desc.preview_speed(), desc.preview_speed_defaults()
    turbo_rows = []
    if sp is not None and sp.pref_key and desc.samples_turbo_pace:     # H3's row: N steps at M%
        turbo_rows = [
            _row("FAMILY_TURBO_STEPS", "Turbo preview steps", default=str(spd[0])),
            _row("FAMILY_TURBO_PACE", "Turbo strength (%)", default=str(round(100 * spd[1])),
                 hint=f"Previews render in these few steps with the {sp.name} at this strength on top of your "
                      "training LoRA - previews only, never the saved LoRA. 6 steps at 75% is the tested "
                      "recommendation; without the Turbo, the Steps box applies."),
        ]
    elif sp is not None and sp.pref_key:
        live, plain = {"SAMPLE_STEPS": str(spd[0])}, {"SAMPLE_STEPS": str(desc.preview_steps)}
        if not desc.samples_cfg_free and sp.settings.cfg != desc.preview_cfg:
            live["SAMPLE_CFG_SCALE"], plain["SAMPLE_CFG_SCALE"] = f"{sp.settings.cfg:g}", f"{desc.preview_cfg:g}"
        cfg_on = "" if desc.samples_cfg_free else f", CFG {sp.settings.cfg:g}"
        cfg_off = "" if desc.samples_cfg_free else f", CFG {desc.preview_cfg:g}"
        turbo_rows = [_row(
            "FAMILY_TURBO_STRENGTH", "Turbo LoRA strength", default=f"{spd[1]:g}", boxed=True,
            hint=(f"0 = off: full-quality previews ({desc.preview_steps} steps{cfg_off}). 1 = on: the {sp.name} "
                  f"renders previews in {spd[0]} steps{cfg_on}, much faster but softer, so they undersell your LoRA. "
                  "Steps and CFG switch with it. Previews only, never the saved LoRA."
                  + (" It works with Kromoss as the preview model, and on previews of your Base, but not with SFT: "
                     "with SFT as the preview model this box is greyed out. To use it, set Kromoss as the preview "
                     "model in Preferences."
                     if desc.checkpoint_speed_except else
                     (" It works on previews of the training model only: untick "
                      f"\"{desc.preview_checkpoint_tick.split(' (')[0]}\" above to use it.")
                     if desc.train_preview_checkpoint else "")
                  + (" Default " + f"{spd[1]:g}." if spd[1] else "")),
            turbo={"on": live, "off": plain})]
        if desc.samples_turbo_tick:
            turbo_rows = [
                _row("FAMILY_TURBO_ON", f"Use the {sp.name} for previews", "check", default=True,
                     hint=f"On: previews render in {spd[0]} steps{cfg_on} with the {sp.name} at the strength beside "
                          f"it ({spd[1]:g} is Fizgig's recommended setting). Off: full-quality previews "
                          f"({desc.preview_steps} steps{cfg_off}), slower. Steps and CFG switch with it. Previews "
                          "only, never the saved LoRA. It works on previews of your Base, not on SFT."),
                dict(turbo_rows[0], label="Strength",
                     hint=f"The {sp.name}'s strength while the tick is on. {spd[1]:g} is Fizgig's recommended "
                          "setting.")]
    if sp is not None and sp.pref_key:
        turbo_rows.append(_row("TURBO_MISSING", "", "note",
                               f"Set the {sp.name} in Preferences for fast Turbo previews; without it previews use "
                               "the plain model."))
    add("samples", "Previews during training", "samples", [
        # an edit run's previews come from the Edit pairs card, not these prompts (shown only while Edit is picked)
        _row("_edit_samples_note", "Edit LoRA previews: each round makes one picture from your edit instruction and "
             "test photo (Training tab, Edit pairs" + (", with its extra pictures" if desc.edit_references > 1 else "")
             + "). The prompts below aren't used: to preview several instructions, put one per line in the Edit "
             "instruction box and each renders on the test photo. With no test photo set, previews use your first "
             "original. While a run trains, instructions typed below (one per line, with Change the previews of the "
             "run going now ticked) replace its previews from the next one.", "note")
        if desc.edit_training else None,
        _row("SAMPLE_ENABLED", "Make previews while training", "check"),
        _row("_prompts_note", " ".join(t for k, t in desc.samples_text if k == "prompts"), "note")
        if any(k == "prompts" for k, _t in desc.samples_text) else None,
        _row("SAMPLE_PROMPT", "Prompts", "text", default=desc.sample_prompt or None, hint=(" ".join(
             t for k, t in desc.samples_text if k == "banner") or
             "One prompt per line: Enter starts the next. Write them as your captions are, trigger word first, e.g. "
             "\"zwxem, a woman in a garden\" or \"zwxem, a harbour at dusk\". The numbers are the gallery's Prompt "
             "1, 2, 3…") + " End a prompt with --seed 77 to reuse that seed each round.",
             lines=True),
        _row("_overtrain_tip", "Tip - catch overtraining early: give one prompt something your dataset doesn't have, "
             "a pose, angle, setting or subject none of your pictures show. Early epochs follow it. When the LoRA starts to "
             "overtrain, that's the first thing to fail, as the previews drift back to your photos. The last epoch that "
             "still follows it is a good one to keep.", "note") if pictures else None,
        # the switches side by side (the grid tiles ticks), then the Turbo box, then the boxes they change
        _row("__SAMPLE_LIVE", "Change the previews of the run going now", "check",
             "On by default. While it's ticked, a change you make here (prompts, seed, size, steps, CFG, Turbo "
             "strength) goes to the run training now, from its next preview; new prompts are encoded again then. "
             "Untick to put the run back on its own.") if pictures else None,
        _row("SAMPLE_AT_FIRST", "Preview before training starts", "check"),
        *([_row("SAMPLE_CHECKPOINT", desc.preview_checkpoint_tick, "check", default=desc.preview_checkpoint_on,
                **({"follow": {"on": {"SAMPLE_STEPS": str(desc.preview_checkpoint_sampling.steps),
                                      "SAMPLE_CFG_SCALE": f"{desc.preview_checkpoint_sampling.cfg:g}"},
                               "off": {"SAMPLE_STEPS": str(desc.preview_steps),
                                       "SAMPLE_CFG_SCALE": f"{desc.preview_cfg:g}"}}}
                   if desc.preview_checkpoint_sampling else {}))] if desc.train_preview_checkpoint else []),
        _row("FAMILY_PREVIEW_LOOK", desc.preview_look_tick, "check", desc.preview_look_hint,
             default=desc.preview_look_on,
             **({"bold": desc.preview_look_bold} if desc.preview_look_bold else {}))
        if desc.preview_look() is not None else None,
        _row("FAMILY_PREVIEW_SMALL", f"Faster, smaller previews ({desc.preview_small_card_option} px)", "check",
             f"For cards under 20 GB. Previews render at {desc.preview_small_card_option} px on the long side instead "
             f"of full size, so they finish sooner. {desc.display_name} looks noticeably worse below its normal size "
             "(softer, odd colours, faces can break), so use them to watch progress, not to judge how good the LoRA "
             "is. On by default on these cards until you choose; untick it for full-size previews.", default=False)
        if desc.preview_small_card_option else None,
        _row("SAMPLE_STRENGTHS", "Also preview at strength " + ", ".join(f"{x:g}" for x in desc.preview_strengths),
             "check", "Each preview is rendered again at that strength (same prompt and seed), beside the "
             "full-strength one: how the LoRA will look or sound the way you'll use it.", default=True)
        if desc.preview_strengths else None,
        *turbo_rows,
        _row("SAMPLE_REFERENCE", "Reference", "path",
             f"Optional - fed through {desc.display_name}'s text encoder vision path so previews become visually "
             "aware of it ('prompt from a picture', not a pixel edit). Leave empty for normal previews."
             if desc.reference_kind == "vision" else
             "Optional - every preview edits this photo with its prompt, at the photo's shape. Leave empty for normal "
             "previews. An Edit LoRA run previews on the photo set on its own card instead.",
             upload=True, start="data") if desc.reference_kind else None,
        # a picture size only for a model that makes pictures (ACE-Step's previews are songs: the launcher then
        # uses the description's own preview size)
        _row("SAMPLE_WIDTH", "Width", "choice", choices=sizes, default=str(desc.preview_width)) if pictures else None,
        _row("SAMPLE_HEIGHT", "Height", "choice", choices=sizes, default=str(desc.preview_height)) if pictures else None,
        _row("SAMPLE_STEPS", "Steps", default=str(desc.preview_steps)),
        _row("SAMPLE_SEED", "Seed", hint="0 = random"),
        *by_section("samples"),
        # one control: how often previews run, and (ticked) another rate from an epoch on - its parts are their
        # own values (SAMPLE_LATER / SAMPLE_UNTIL_EPOCH / SAMPLE_EVERY_AFTER), greyed and hidden one by one; ticking
        # it fills in every 5, then from epoch 10 every 1 (few previews early, every epoch once it gets close)
        _row("SAMPLE_EVERY_N_EPOCHS", "How often to preview", "cadence",
             "Ticked: every N epochs up to that epoch, then the second rate (whole multiples). Every 5, then from "
             "epoch 10 every 1, previews epochs 5, 10, 11, 12, 13 and on.",
             default=str(getattr(desc, "preview_every", 1) or 1), tick_fills={"SAMPLE_EVERY_N_EPOCHS": "5"},
             parts=[{"key": "SAMPLE_LATER", "default": False}, {"key": "SAMPLE_UNTIL_EPOCH", "default": "10"},
                    {"key": "SAMPLE_EVERY_AFTER", "default": "1"}]),
        _row("CACHE_SAMPLE_MODEL", "Cache sample model in RAM", "choice", choices=["auto", "on", "off"],
             default="auto") if desc.train_preview_checkpoint else None,
    ])
    if not desc.samples_cfg_free:
        add("samples_adv", "Guidance", "samples", [
            _row("SAMPLE_CFG_SCALE", "CFG Scale", hint=desc.cfg_note(), default=str(desc.preview_cfg)),
            _row("SAMPLE_NEGATIVE", "Negative Prompt", "text", default=neg or "") if neg is not None else None,
        ])
    # the fixed validation loss: its own collapsible card on the Samples tab, after the preview cards (its keys are
    # VALIDATION_*, so presets carry them as before - only SAMPLE_* stay out of presets)
    add("validation", "Image Validation", "samples", [
        _row("VALIDATION_HOLDOUT", "Validation images", "check",
             "Sets aside a few images and checks them consistently during training to help detect overfitting. "
             "Off: all images train.", full=True),
        _row("VALIDATION_PICKED", "Pick validation images (optional)", "valpick", default=[]),
        _row("VALIDATION_IMAGES", "Images per group", hint="Maximum automatic picks per group. "
             "Smaller datasets use fewer images."),
        _row("VALIDATION_GROUPS", "Validation groups", "choice",
             "Separate groups help distinguish real changes from unusual results. More groups take longer to check.",
             ["1", "2", "3"]),
        _row("VALIDATION_TIMESTEPS", "Noise levels per image", hint="Evenly spaced from low to high noise "
             "(4 = 0.125, 0.375, 0.625, 0.875)."),
        _row("VALIDATION_SEED", "Validation seed", hint="The fixed noise. Keep it the same to compare runs."),
        # one value as before (0 = each epoch, N = every N steps), shown as a choice: old runs load as they ran
        _row("VALIDATION_EVERY_STEPS", "How often to check", "valevery", "Every epoch checks once at the end of "
             "each epoch (recommended), or check every N steps.", default="0", n_default=str(VALIDATION_N_DEFAULT)),
        _row("BEST_CHECKPOINT_MODE", "Automatically keep best mid-epoch checkpoint", "choice",
             "Optional, separate from epoch saves and Save Now. Smoothed training loss considers the average "
             "of recent steps (individual batch lows are noisy). Fixed validation loss compares the same images "
             "and noise. Only one rolling -best-train-step or -best-val-step LoRA is kept for the chosen mode; "
             "normal saves, final checkpoint and training continue unchanged.",
             ["Off", "Smoothed training loss", "Fixed validation loss"], default="Off", place="save_cadence"),
        _row("BEST_CHECKPOINT_WINDOW", "Training loss window (steps)",
             hint="How many recent training batches to average before selecting a low-loss checkpoint. "
             f"{BEST_CHECKPOINT_DEFAULT_WINDOW} is a good starting point; not used for Fixed validation loss.",
             default=str(BEST_CHECKPOINT_DEFAULT_WINDOW)),
        _row("BEST_CHECKPOINT_COOLDOWN", "Minimum steps between best saves",
             hint="Prevents repeated disk writes on tiny improvements. A new best still needs a meaningful "
             "improvement after this many steps.", default="100"),
        _row("BEST_CHECKPOINT_MIN_DELTA", "Minimum improvement (%)",
             hint="A new best must improve by at least this percentage over the saved best. "
             "0.5% is the default; this prevents saving on tiny random fluctuations.", default="0.5"),
        _row("VALIDATION_EARLY_STOP", "Stop when validation stops improving", "check",
             "Finishes the run once the validation loss hasn't got better for the Patience number of checks in a "
             "row. The best check's LoRA becomes the final LoRA; the normal saves are kept. Off by default.",
             full=True),
        _row("VALIDATION_PATIENCE", "Patience: checks", hint="How many checks in a row without a better validation "
             "loss before the run stops (a tiny change, under 0.1%, doesn't count as better)."),
        _row("ADAPTIVE_LR_ON_VAL", "Adaptive LR: use validation loss", "check",
             "On (default): Adaptive LR uses both the validation loss and the training loss. Validation leads and "
             "training loss confirms it. Off: uses training loss only.", full=True),
    ], collapsed=True)
    # the Training tab's order: what every run sets, then (after the Extras divider) the features you choose to use
    order = {sid: i for i, sid in enumerate(TRAINING_ORDER)}
    sections.sort(key=lambda sec: (sec["tab"] != "training", order.get(sec["id"], len(order))))
    first = next((sec for sec in sections if sec["tab"] == "training" and sec["id"] not in order), None)
    if first:
        first["extras"] = True               # the divider goes above it
    where = {k: (g, label) for g, label, keys in ROW_GROUPS for k in keys}
    for sec in sections:                     # each grouped row says its box
        for r in sec["rows"]:
            if r and r["key"] in where:
                r["group"], r["group_label"] = where[r["key"]]
    return {"sections": sections, "presets": [{"name": n, "values": dict(v)} for n, v in (desc.presets or ())]}


# what a preset never carries (the desktop's): the Samples tab and the Turbo boxes are the model's own, a resume path
# is one run's
def small_canvas(width, height, cap):
    """A preview canvas with its long side capped to `cap` px, rounded down to multiples of 32 - the trainer's
    _cap_canvas (Faster, smaller previews), here so the Samples tab can say the size before a run."""
    long = max(width, height)
    if long <= cap:
        return width, height
    s = cap / long
    return max(64, int(width * s) // 32 * 32), max(64, int(height * s) // 32 * 32)


def turbo_ticked_off(desc, values):
    """The Samples tab's Use the Turbo LoRA tick (description.samples_turbo_tick) unticked: previews without the Turbo,
    whatever its strength box says. A form that never saved the tick has it on."""
    if not getattr(desc, "samples_turbo_tick", False):
        return False
    on = (values or {}).get("FAMILY_TURBO_ON")
    return on is False or str(on).strip().lower() in ("false", "0", "no", "off")


# PoLoRA's boxes and the Optimizer Args word each one is (_polora_boxes, app.js POLORA_BOXES)
POLORA_BOXES = {"POLORA_MAGNITUDE": "magnitude_scale", "POLORA_CURVATURE": "curvature_beta", "POLORA_COMPILE": "compile"}
NOT_IN_PRESETS = ("FAMILY_TURBO_STRENGTH", "FAMILY_TURBO_ON", "FAMILY_PREVIEW_SMALL", "FAMILY_TURBO_STEPS", "FAMILY_TURBO_PACE", "CACHE_SAMPLE_MODEL",
                  "FAMILY_PREVIEW_LOOK",
                  "RESUME_TRAINING", "CAPTION_TRIGGER_WORD",     # the trigger word is the training folder's
                  *POLORA_BOXES, "PURESOAP_BOUND")                # Optimizer Args holds them (no duplicates)
# boxes a preset can't put an unknown value in (the desktop's _STRICT_COMBO_KEYS): the current choice stays
# (Adaptive LR's Min / Max take a value of your own, Other..., so a preset or Last Train brings theirs as it is)
STRICT_CHOICES = ("OPTIMIZER_TYPE", "LR_SCHEDULER", "NETWORK_TYPE", "TIMESTEP_SPREAD")


def spread_aliases(desc) -> dict:
    """Timestep focus's older saved names -> the dropdown's label, lower case ({"default": "Model default",
    "detail": "Detail (clean end)", ...}): the bare names saved before the labels changed ("Default"), which the web
    UI would otherwise add to the dropdown as an extra choice beside "Model default"."""
    return {n: TS.LABELS[k] for k in (desc.timestep_spread or ()) for n in (k, TS.LABELS[k].lower())}


BUCKET_MODE_KEYS = ("ENABLE_BUCKET", "SMART_BUCKETING", "BALANCE_BUCKETS")


def normalize_bucket_values(values):
    """Migrate old Smart settings that also had Enable Buckets checked."""
    if not any(k in values for k in BUCKET_MODE_KEYS):
        return values
    from fizgig.dataset.balance_buckets import selected_mode
    mode = selected_mode(values.get("ENABLE_BUCKET", True), values.get("SMART_BUCKETING", False),
                         values.get("BALANCE_BUCKETS", False))
    values.update(zip(BUCKET_MODE_KEYS, (mode == "standard", mode == "smart", mode == "balance")))
    return values


def migrate_crop_values(desc, values):
    """Retire the old replacement percentage while preserving active crop toggles."""
    if getattr(desc, "key", None) == "krea2" and isinstance(values, dict) and "DETAIL_PERCENT" in values:
        # The former child toggle defaulted to True even when cropping was off.
        # Preserve whether it was actually active, not the dormant default.
        old = values.pop("DETAIL_PERCENT")
        from fizgig.krea2.resolution_staging import _enabled
        parent = _enabled(values.get("DETAIL_CROPPING"))
        values["RARE_TARGETING"] = parent and _enabled(values.get("RARE_TARGETING", True))
        try:
            values["DETAIL_CROPPING"] = parent and float(old) > 0
        except (ValueError, TypeError):
            values["DETAIL_CROPPING"] = parent
    return values


def migrate_values(desc, values):
    """Normalize older saved form values. Changes values in place."""
    migrate_crop_values(desc, values)
    if desc is not None and getattr(desc, "timestep_spread", None) and isinstance(values, dict) \
            and "TIMESTEP_SPREAD" in values:
        try:
            k = TS.key(values["TIMESTEP_SPREAD"])
        except ValueError:
            k = None
        if k in desc.timestep_spread:
            values["TIMESTEP_SPREAD"] = TS.LABELS[k]
        else:
            values.pop("TIMESTEP_SPREAD")
    if isinstance(values, dict) and values.get("CAPTION_DROPOUT") not in (None, "") \
            and values["CAPTION_DROPOUT"] not in CAPTION_DROPOUTS:
        values["CAPTION_DROPOUT"] = caption_dropout_label(values["CAPTION_DROPOUT"])   # Fizgig Advanced's old percent
    if isinstance(values, dict):
        # Corrupt conflicting settings are left visible for launch validation.
        try:
            normalize_bucket_values(values)
        except ValueError:
            pass
    return values
LEGACY_AREAS = {"All Layers": "Full Model", "Identity Blocks": "Identity",
                "Style+Composition Blocks": "Style+Composition", "Details Blocks": "Details"}


SLIDER_PREVIEW_EVERY = "5"           # a Slider preset's preview cadence (apply_preset)


def _arg_words(raw):
    """Optimizer Args as {key: value text} (a word without = skipped: the trainer reports it)."""
    return dict(w.split("=", 1) for w in str(raw or "").split() if "=" in w)


def _compile_on(word):
    """PoLoRA's compile from its Optimizer Args word: on unless it says off (no word: PoLoRA's default, on)."""
    return str(word if word is not None else "true").strip().lower() not in ("false", "0", "no", "off", "none")


def _polora_boxes(values, hidden, force):
    """Magnitude is shared by pair optimizers; Curl and Compile are PoLoRA-only.
    Optimizer Args remains the sole serialized source of truth."""
    opt = str(values.get("OPTIMIZER_TYPE", "")).strip().lower()
    if opt not in ("polora", "polaris_me", "lora_tsd"):
        hidden.update(POLORA_BOXES)
        return
    words = _arg_words(values.get("OPTIMIZER_ARGS"))
    if opt == "lora_tsd":
        hidden.update(("POLORA_CURVATURE", "POLORA_COMPILE"))
    for key, arg in POLORA_BOXES.items():
        if opt == "lora_tsd" and key != "POLORA_MAGNITUDE":
            continue
        if key == "POLORA_MAGNITUDE":
            want = words.get(arg, "3" if opt == "polaris_me" else "1.0")
        elif key == "POLORA_COMPILE":
            want = _compile_on(words.get(arg, "False" if opt == "polaris_me" else None))
        else:
            want = words.get(arg, "")
        have = values.get(key, DEFAULTS[key])
        if (bool(have) if key == "POLORA_COMPILE" else str(have or "")) != want:
            force[key] = want


def _not_in_preset(k):
    return k.startswith("SAMPLE_") or k in NOT_IN_PRESETS


def apply_preset(desc, values, preset, whole=False):
    """The form's values with a preset applied, as the desktop's _apply_preset_values does: the family's aliases
    mapped first, the kind of training from its switches, a model-card option never taken from a preset, nor the
    Samples tab or a resume path (whole: a run's own record, Samples included), a strict box only given a value it
    offers, and a Model Area's own timesteps unless the preset has some."""
    p = migrate_crop_values(desc, dict(preset))
    for new, old in dict(getattr(desc, "settings_aliases", None) or ()).items():    # {current key: old key}
        if old in p and new not in p:
            p[new] = p.pop(old)
    if "MINIMAX_MULTICONCEPT" in p and "FAMILY_MULTICONCEPT" not in p:
        p["FAMILY_MULTICONCEPT"] = p.pop("MINIMAX_MULTICONCEPT")
    if "MINIMAX_CONCEPT_DIRS" in p:                      # a list: subject 2, 3, 4
        dirs = p.pop("MINIMAX_CONCEPT_DIRS") or []
        dirs = [dirs] if isinstance(dirs, str) else list(dirs)
        for (d, _t, _c), f in zip(CONCEPT_ROWS, list(dirs) + [""] * len(CONCEPT_ROWS)):
            p[d] = str(f or "").strip()
        p.setdefault("FAMILY_CONCEPT_COUNT", CONCEPT_COUNTS[min(max(len(dirs), 1), len(CONCEPT_COUNTS)) - 1])
    if not whole:
        p = {k: v for k, v in p.items() if not _not_in_preset(k)}
        # the one Samples box a preset sets: a Slider preset previews its dial every 5 epochs, whatever the model's
        # own preview default (every epoch is too often for a slider, ACE-Step's 40 too rare)
        if str(p.get("FAMILY_SLIDER")).lower() in ("true", "1"):
            p["SAMPLE_EVERY_N_EPOCHS"] = SLIDER_PREVIEW_EVERY
    rows = {r["key"]: r for sec in form(desc)["sections"] for r in sec["rows"] if r}
    if "TIMESTEP_SPREAD" in p:          # any case ("detail", as the trainer's flag writes it) -> the dropdown's label
        try:
            p["TIMESTEP_SPREAD"] = TS.label(p["TIMESTEP_SPREAD"])
        except ValueError:
            p.pop("TIMESTEP_SPREAD")
    # Preserve the exact optimizer on historical run restore; new presets use PureSOAP.
    if not whole and str(p.get("OPTIMIZER_TYPE", "")).lower() == "soap":
        p["OPTIMIZER_TYPE"] = "puresoap"
        p.pop("OPTIMIZER_ARGS", None)
    for k in STRICT_CHOICES:
        if k == "OPTIMIZER_TYPE":
            # Keep saved names even when an optional dependency is absent, or a custom class is specified.
            # A genuine typo should reach preflight instead of silently selecting this family's default.
            continue
        if k in p and k in rows and rows[k].get("choices"):
            opts, v = [str(c) for c in rows[k]["choices"]], str(p[k])
            v = v if v in opts else next((c for c in opts if c.split(" ")[0] == v.split(" ")[0]), None)
            if v is None:
                p.pop(k)                                 # not offered here: the current choice stays
            else:
                p[k] = v
    if "TARGET_LAYERS" in p and desc.train_areas:
        names = [a[0] for a in desc.train_areas]
        area = LEGACY_AREAS.get(str(p["TARGET_LAYERS"]), str(p["TARGET_LAYERS"]))
        p["TARGET_LAYERS"] = area if area in names + ["Custom"] else names[0]
        ts = rows.get("TARGET_LAYERS", {}).get("timesteps", {}).get(p["TARGET_LAYERS"])
        if ts:                                           # the area's window, unless the preset has its own
            p.setdefault("MIN_TIMESTEP", ts[0])
            p.setdefault("MAX_TIMESTEP", ts[1])
    model_keys = {o.key for o in desc.options if o.tab == "model"}
    out = {**values, **{k: v for k, v in p.items() if k not in model_keys}}
    # Presets can also enter or leave Schedule-Free without running the
    # browser's optimizer dropdown handler. Explicit preset values win.
    snapshot_key = "__prodigyplus_previous"
    preserved = ("LEARNING_RATE", "ADAPTIVE_LR", "FAMILY_EMA", "FAMILY_EMA_CPU", "MAX_GRAD_NORM")
    if whole:
        out.pop(snapshot_key, None)
    elif "OPTIMIZER_TYPE" in p:
        before = str(values.get("OPTIMIZER_TYPE") or "").strip().lower()
        after = str(out.get("OPTIMIZER_TYPE") or "").strip().lower()
        if after == "prodigyplus" and before != after:
            out[snapshot_key] = {"optimizer": before, "settings": {k: values[k] for k in preserved if k in values}}
        elif after != "prodigyplus" and before == "prodigyplus":
            snapshot = out.pop(snapshot_key, None)
            if isinstance(snapshot, dict) and isinstance(snapshot.get("settings"), dict):
                for key in preserved:
                    saved = snapshot["settings"].get(key)
                    if (key not in p and type(saved) in (str, bool, int, float)
                            and (key != "LEARNING_RATE" or snapshot.get("optimizer") == after)):
                        out[key] = saved
    if any(k in p for k in BUCKET_MODE_KEYS):
        try:
            normalize_bucket_values(p)
            out.update({k: p[k] for k in BUCKET_MODE_KEYS})
        except ValueError:
            pass
    labels = dict(kinds(desc))
    if any(k in p for k in ("FAMILY_EDIT", "FAMILY_SLIDER", "FAMILY_FT")):
        kind = ("finetune" if p.get("FAMILY_FT") else "slider" if p.get("FAMILY_SLIDER") else
                "edit" if p.get("FAMILY_EDIT") else "standard")
        out["FAMILY_KIND"] = labels.get(kind, labels["standard"])
    for o in desc.options:                       # an option's value under its old settings key
        if o.tab != "model" and o.key not in p and o.setting and o.setting in p:
            out[o.key] = p[o.setting]
    if str(p.get("OPTIMIZER_TYPE") or "").lower() == "puresoap":
        from fizgig.training.optimizer_metadata import PURESOAP_DEFAULT_ARGS, PURESOAP_DEFAULT_LR
        if not str(p.get("OPTIMIZER_ARGS") or "").strip():
            out["OPTIMIZER_ARGS"] = PURESOAP_DEFAULT_ARGS
        if not str(p.get("LEARNING_RATE") or "").strip():
            out["LEARNING_RATE"] = PURESOAP_DEFAULT_LR
        return out
    if "OPTIMIZER_ARGS" not in p:
        from fizgig.training.optimizer_metadata import builtin_optimizer_args
        # A preset changing optimizer must not inherit the prior optimizer's
        # explicit arguments. A historical run with saved args stays exact.
        previous = str(values.get("OPTIMIZER_TYPE") or "").strip()
        selected = str(out.get("OPTIMIZER_TYPE") or "").strip()
        if "OPTIMIZER_TYPE" in p and selected != previous:
            out["OPTIMIZER_ARGS"] = ""
        else:
            out["OPTIMIZER_ARGS"] = builtin_optimizer_args(selected, out.get("OPTIMIZER_ARGS"))
    return out


def to_preset(desc, values):
    """The form's values as a saved preset, in the desktop's format (presets/<model>/<name>.json): its settings by
    the same keys, the kind of training as FAMILY_EDIT / FAMILY_SLIDER / FAMILY_FT, Multi Concept's folder as the
    desktop's list, and none of the Base Model card's options, the Samples tab or a resume path (as on the
    desktop)."""
    model_keys = {o.key for o in desc.options if o.tab == "model"}
    kind = _kind(desc, values)
    out = {k: v for k, v in values.items() if not k.startswith("__") and k not in model_keys and k != "FAMILY_KIND"
           and not _not_in_preset(k) and k not in ("ADAPTIVE_LR_MIN", "ADAPTIVE_LR_MAX") and k not in {d for d, _t, _c in CONCEPT_ROWS}
           and not (k == "LORA_OUTPUT_DIR" and not str(v or "").strip())}      # an empty folder = the default
    out.update(FAMILY_EDIT=kind == "edit", FAMILY_SLIDER=kind == "slider", FAMILY_FT=kind == "finetune")
    if desc.multi_concept:
        out["MINIMAX_CONCEPT_DIRS"] = [str(values.get(d) or "").strip()
                                       for d, _t, _c in CONCEPT_ROWS[:concept_count(values) - 1]]
    return out


# subject 2, 3, 4: its folder, and its DOP word to remove / replacement
CONCEPT_ROWS = (("FAMILY_CONCEPT_DIR", "FAMILY_DOP_TRIGGER2", "FAMILY_DOP_CLASS2"),
                ("FAMILY_CONCEPT_DIR3", "FAMILY_DOP_TRIGGER3", "FAMILY_DOP_CLASS3"),
                ("FAMILY_CONCEPT_DIR4", "FAMILY_DOP_TRIGGER4", "FAMILY_DOP_CLASS4"))
DOP_EXTRA_ROWS = {k for _d, t, c in CONCEPT_ROWS for k in (t, c)}


REG_KEYS = ("FAMILY_REG_ON", "FAMILY_REG_DIR", "FAMILY_REG_CAPTION", "FAMILY_REG_MULT", "FAMILY_REG_USE")
REG_GREYED = "Greyed out: a regularisation dataset is on (at the bottom of this card). Untick it to use these."
_SUBJECT_KEYS = {}


def _subject_keys(desc):
    """The Subjects card's own settings, every one above its Regularisation dataset fold: what turning that on greys.
    Read from the card (form()), so a row added to it later is greyed too."""
    if desc.key not in _SUBJECT_KEYS:
        sec = next((s for s in form(desc)["sections"] if s["id"] == "subjects"), {"rows": []})
        _SUBJECT_KEYS[desc.key] = tuple(r["key"] for r in sec["rows"]
                                        if r["kind"] not in ("note", "shown") and not r.get("fold"))
    return _SUBJECT_KEYS[desc.key]


def reg_ticked(desc, values):
    """The Subjects card's Regularisation dataset is ticked and applies (a family with it, a Standard LoRA or LoKR)."""
    return bool(getattr(desc, "lora_regularisation", False)) and _kind(desc, values) == "standard" \
        and bool(values.get("FAMILY_REG_ON"))


def _reg_budget_note(desc, values, image_folder):
    """The figure beside Use each epoch: how many regularisation pictures an epoch takes, and what that does to an
    epoch's length (launch.lora_reg_budget: the number the trainer is given)."""
    st = {**values, "image_folder": image_folder, "subfolders": bool(values.get("TRAIN_SUBFOLDERS")),
          "FAMILY_FT": False, "FAMILY_SLIDER": False, "FAMILY_EDIT": False}
    if not launch.lora_reg_dir(desc, st):
        return "Pick the folder to see how many that is."
    per, have, train = launch.lora_reg_budget(desc, st)
    if not have:
        return "That folder has no pictures yet."
    said = (f"all {have} pictures, every epoch" if per >= have else
            f"{per} of {have} pictures, a different {per} each epoch" +
            (" (as many as your training pictures)" if not str(values.get("FAMILY_REG_USE") or "").strip()[:1].isdigit()
             else ""))
    return said[0].upper() + said[1:] + (f". Each epoch goes from {train} pictures to {train + per}." if train else ".")


def concept_count(values):
    """Subjects in a Multi Concept run, the training folder included (2-4)."""
    v = str(values.get("FAMILY_CONCEPT_COUNT") or CONCEPT_COUNTS[0])
    return next((i + 2 for i, c in enumerate(CONCEPT_COUNTS) if c == v or c.split(" ")[0] == v.split(" ")[0]), 2)


def _kind(desc, values):
    label = values.get("FAMILY_KIND", "")
    return next((k for k, lab in kinds(desc) if lab == label or k == label), "standard")


def batch_blockers(desc, values):
    """What in a run's Training-tab values trains one picture a step (Batch size above 1 greys it out or keeps the run
    at 1), in plain words; [] when the run can batch."""
    if not desc.batch_training:
        return ["this model trains one picture a step"]
    kind = _kind(desc, values)
    reg = reg_ticked(desc, values)          # a regularisation dataset sets DOP and Isolation aside (greyed, kept)
    out = [w for on, w in ((kind == "edit", "an edit"), (kind == "slider", "a slider"),
                           (values.get("FAMILY_DOP") and not reg, "DOP"),
                           (values.get("FAMILY_MULTI_PERSON") and not reg, "Fizgig LoRA Isolation"),
                           (str(values.get("STAGE_MP") or "Off") != "Off", "Start at a smaller size"),
                           (values.get("MASKED_TRAINING") and str(values.get("MASK_PRIOR") or "Off") != "Off",
                            "keeping the model's own picture outside the mask")) if on]
    return out + [o.label.strip() for o in desc.options if getattr(o, "batch_off", False) and _on(values, o)]


def _on(values, o):
    """A family check's value in the Training-tab values, its default when unset."""
    v = values.get(o.key, (values.get("FAMILY_OPTIONS") or {}).get(o.key, getattr(o, "default", "")))
    return v not in (None, "", False, "0", 0)


SUBFOLDERS_LABEL = "Include sub-folders"
SUBFOLDERS_HINT = ("Off: only the pictures directly in the training folder are used.\nOn: the pictures in its "
                   "sub-folders are trained on too, at any depth, each sub-folder as its own set with its own captions "
                   "and cache, so a big dataset can stay organised. Every picture trains once an epoch, wherever it "
                   "is. Fizgig's own folders (originals, excluded_by_look, removed, skipped) are never trained on. Image Prep's "
                   "'resized' and 'crops' folders are always trained, even with this off; a picture with a resized "
                   "copy trains from the copy only.\nImage Prep "
                   "and Captions work on one folder at a time: to caption or mask a sub-folder, choose it as the "
                   "training folder here.")


def subfolders_note(desc, values, image_folder):
    """(the tick's line, its Show all folders / Hide the folders button or None): what it will train and which
    folders still need captions (on), or what it is leaving out (off)."""
    if not image_folder or not os.path.isdir(image_folder):
        return "", None
    # the form's values name the kind of training (a label), not FAMILY_FT: a fine-tune's regularisation folder
    reg = _str(values.get("FAMILY_FT_REG_DIR")) if desc.finetune and _kind(desc, values) == "finetune" else ""
    reg = reg or (_str(values.get("FAMILY_REG_DIR")) if reg_ticked(desc, values) else "")   # or a LoRA's (#332)
    own = []                     # Fizgig's own folders (originals...): never trained, named when the tick is on
    subs = launch.subfolders(image_folder, (_str(values.get("LORA_OUTPUT_DIR")), reg), own)
    left_out = (f" Left out (Fizgig's own): {', '.join(own[:4])}{' …' if len(own) > 4 else ''}."
                if own and values.get("TRAIN_SUBFOLDERS") else "")
    top = launch._media_count(image_folder)
    here = f"This training folder has {top:,} picture{'s' if top != 1 else ''}."     # always shown
    if not subs:
        return (here + (" It has no sub-folders with pictures." + left_out
                        if values.get("TRAIN_SUBFOLDERS") else "")), None
    ext = _str(values.get("DATASET_CAPTION_EXT")) or ".txt"
    counts = [(rel, launch._media_count(f), _uncaptioned(f, ext)) for rel, f in subs]
    more = sum(n for _r, n, _u in counts)
    if not values.get("TRAIN_SUBFOLDERS"):
        return (f"{here} {len(subs)} sub-folder{'s' if len(subs) != 1 else ''} with pictures "
                f"{'is' if len(subs) == 1 else 'are'} not counted. Tick this to include them."), None
    rows = ([("the training folder", top, _uncaptioned(image_folder, ext))] if top else []) + counts
    named = ", ".join(f"{rel} ({n:,})" for rel, n, _u in counts[:8]) + (
        f" and {len(counts) - 8} more" if len(counts) > 8 else "")
    line = (f"Training on {len(rows)} folders, {top + more:,} pictures: {top:,} in the training folder, plus "
            f"{named}." + left_out)
    bare = [(rel, u) for rel, _n, u in rows if u]
    if bare:      # Start refuses a run with uncaptioned pictures: these come first
        line += (" Not captioned yet, so Start will refuse them: "
                 + " · ".join(f"{rel} ({u:,})" for rel, u in bare[:8])
                 + (f" · and {len(bare) - 8} more folders" if len(bare) > 8 else "") + ".")
    if len(counts) <= 8:          # every sub-folder is already named: no list button
        return line, None
    show = bool(values.get("_SUBFOLDER_LIST"))
    if show:
        line += " All folders: " + " · ".join(f"{rel} {n:,}" for rel, n, _u in rows) + "."
    return line, {"label": "Hide the folders" if show else "Show all folders", "values": {"_SUBFOLDER_LIST": not show}}


def _str(x):
    return "" if x is None else str(x).strip()


def _uncaptioned(folder, ext):
    """Training items in a folder with no caption beside them."""
    from fizgig.dataset.image_dataset import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
    from fizgig.dataset.masks import is_mask_file
    exts = {e.lower() for e in (*IMAGE_EXTENSIONS, *VIDEO_EXTENSIONS, *AUDIO_EXTENSIONS)}
    try:
        names = os.listdir(folder)
    except OSError:
        return 0
    caps = {os.path.splitext(n)[0] for n in names if n.lower().endswith(ext.lower())}
    return sum(1 for n in names if os.path.splitext(n)[1].lower() in exts and not is_mask_file(n)
               and os.path.splitext(n)[0] not in caps)


def state(desc, values, image_folder="", captioner="", speed_file=False, checkpoint_file=False, base_file="",
          checkpoint_path="", look_file=False, look_fetch=("", None), recaption_with=None, speed_missing=""):
    """What the current values hide, grey out or note (see the module docstring), and force: values the page sets
    (as the desktop unticks what automagic3 owns). captioner: the shared captioner's file when it is set and on disk
    (auto-recaption needs it); speed_file: the preview Turbo LoRA is set and on disk; checkpoint_file: the preview
    checkpoint (Klein's Distilled) is."""
    hidden, disabled, notes, force, actions = set(), set(), {}, {}, {}
    disabled_choices = {}                         # {key: {choice: why}}: single choices greyed in a row of pills
    tips = {}                                     # {key: why}: a greyed row's reason, on hover
    from fizgig.training.val_pick import picked_list, validation_every_steps
    _ve = str(values.get("VALIDATION_EVERY_STEPS", "0") if values.get("VALIDATION_EVERY_STEPS") is not None
              else "0").strip()
    if validation_every_steps(_ve) == 0:                # Every epoch: the steps box greys out
        disabled.add("VALIDATION_EVERY_N")
    if not _ve.isdigit():
        notes["VALIDATION_EVERY_STEPS"] = "Steps must be a whole number above 0 - checking every epoch until then."
    _on = lambda k: str(values.get(k, "")).lower() not in ("", "false", "0", "off", "none")
    if "int8" in desc.precisions and launch.precision_key(desc, values.get("FAMILY_PRECISION")) not in ("int8",
                                                                                                      "auto"):
        hidden.add("INT8_ROTATED_BACKWARD")              # only an INT8 base has an INT8 backward to rotate
    _best_mode = str(values.get("BEST_CHECKPOINT_MODE") or "Off").strip()
    if _best_mode == "Off":
        disabled |= {"BEST_CHECKPOINT_WINDOW", "BEST_CHECKPOINT_COOLDOWN", "BEST_CHECKPOINT_MIN_DELTA"}
    elif _best_mode == "Fixed validation loss":
        disabled.add("BEST_CHECKPOINT_WINDOW")
        notes["BEST_CHECKPOINT_MODE"] = ("Uses fixed validation measurements. When How often to check is "
                                          "Every epoch, Fizgig automatically checks at mid-epoch steps "
                                          "(about half an epoch or 100 steps, whichever is smaller).")
    # The unified switch is backed by hold-out. Legacy training-image validation and rolling best
    # validation remain supported without rewriting saved runs or presets.
    _held = launch.holdout_on(values)
    _fixed = _on("VALIDATION_LOSS")
    _validation = _held or _fixed or _best_mode == "Fixed validation loss"
    if _fixed and not _held:
        notes["VALIDATION_HOLDOUT"] = ("This saved setup checks training images. Switch off and back on "
                                       "to use held-out images.")
    elif not _held and _best_mode == "Fixed validation loss":
        notes["VALIDATION_HOLDOUT"] = "Best checkpoint still checks training images."
    if not _validation:
        disabled |= {"VALIDATION_EARLY_STOP", "VALIDATION_PATIENCE"}
        tips["VALIDATION_EARLY_STOP"] = "Turn on Validation images first."
    elif not _on("VALIDATION_EARLY_STOP"):
        disabled.add("VALIDATION_PATIENCE")
    if not desc.adaptive_lr:                            # no Adaptive LR on this model: nothing to judge
        hidden.add("ADAPTIVE_LR_ON_VAL")
    elif not _validation:
        disabled.add("ADAPTIVE_LR_ON_VAL")
        tips["ADAPTIVE_LR_ON_VAL"] = "Turn on Validation images first."
    elif not _on("ADAPTIVE_LR"):
        disabled.add("ADAPTIVE_LR_ON_VAL")
        tips["ADAPTIVE_LR_ON_VAL"] = "Turn on Adaptive LR (Learning Rate section) to use this."
    if picked_list(values.get("VALIDATION_PICKED")):    # your own validation images: the count is not used
        disabled.add("VALIDATION_IMAGES")
        notes["VALIDATION_IMAGES"] = "Not used: your picked images are checked instead."
    from fizgig.training.val_pick import clamp_groups
    _vg = clamp_groups(values.get("VALIDATION_GROUPS", DEFAULTS["VALIDATION_GROUPS"]) or 1)
    _picks = len(picked_list(values.get("VALIDATION_PICKED")))
    if _vg > 1 and _picks:
        notes["VALIDATION_GROUPS"] = (f"Your {_picks} picked image(s) are dealt between the groups." if _picks >= _vg
                                      else f"Only {_picks} picked image(s): that many groups, one image each.")
    elif _vg > 1:
        try:
            _per = max(1, int(str(values.get("VALIDATION_IMAGES") or DEFAULTS["VALIDATION_IMAGES"]).strip()))
        except ValueError:
            _per = int(DEFAULTS["VALIDATION_IMAGES"])
        notes["VALIDATION_GROUPS"] = f"{_vg} groups of {_per} images: {_vg * _per} in all, up to the dataset limit."
    poll = False                                  # something is under way (a download): the page asks again soon
    ck_turbo = False                              # previews on a preview checkpoint that takes the Turbo LoRA
    hidden |= ({"TURBO_MISSING"} if speed_file else
               {"FAMILY_TURBO_STRENGTH", "FAMILY_TURBO_STEPS", "FAMILY_TURBO_PACE", "FAMILY_TURBO_ON"})
    if speed_missing and desc.preview_speed():
        notes["TURBO_MISSING"] = f"Preview Turbo LoRA file is missing: {speed_missing}. Re-select it in Preferences or clear the setting to use plain previews."
    if speed_file and desc.samples_turbo_pace:     # H3 with its Turbo on renders at the Turbo row's steps
        try:
            pace = float(str(values.get("FAMILY_TURBO_PACE", "") or round(100 * desc.preview_speed_defaults()[1])))
        except ValueError:
            pace = 0.0
        if pace > 0:
            hidden.add("SAMPLE_STEPS")
    # auto-recaption uses the Captions tab's model (recaption_with; None when that is Qwen3-VL without its file, or
    # from an older caller: then the captioner file decides, as before)
    rw = recaption_with or {}
    can_recap = bool(rw) or bool(captioner)
    if not can_recap:
        hidden |= {"KREA2_AUTO_RECAPTION", "CAPTION_TRIGGER_WORD"}
    if not can_recap or not values.get("KREA2_AUTO_RECAPTION") or rw.get("backend", "qwen") != "qwen":
        hidden |= {"RECAPTION_FIRST", "RECAPTION_SECOND"}       # Qwen3-VL's instructions: the other models take none
    if rw.get("model"):
        notes["KREA2_AUTO_RECAPTION"] = f"Captions with {rw['model']} (picked on the Captions tab)."
    kind = _kind(desc, values)
    # a regularisation dataset (the Subjects card's last fold, #332): the rest of the card is set aside for the run -
    # greyed, its values kept - so nothing it would switch on elsewhere (Isolation's loss watch off) applies either
    reg = reg_ticked(desc, values)
    # Include sub-folders: a plain LoRA or a fine-tune (Subjects 2-4, DOP and Isolation keep one folder per
    # subject; an edit or a slider pairs files)
    if kind in ("edit", "slider") or (not reg and (values.get("FAMILY_MULTICONCEPT") or values.get("FAMILY_DOP")
                                                   or values.get("FAMILY_MULTI_PERSON"))):
        hidden.update({"TRAIN_SUBFOLDERS", "FOLDER_BALANCE", "FOLDER_OPTS"})
    else:
        notes["TRAIN_SUBFOLDERS"], act = subfolders_note(desc, values, image_folder)
        if act:
            actions["TRAIN_SUBFOLDERS"] = act
        if not values.get("TRAIN_SUBFOLDERS"):
            hidden.update({"FOLDER_BALANCE", "FOLDER_OPTS"})
    if not values.get("FACE_BOOST"):
        hidden.add("FACE_BOOST_AREA")
    if desc.element_boost and launch.boost_too_small(desc, values):    # too few pixels in a small face: greyed, kept
        disabled.add("FACE_BOOST")
        hidden.add("FACE_BOOST_AREA")
        notes["FACE_BOOST"] = launch.BOOST_TOO_SMALL.format(mp=launch.BOOST_MIN_MP)
    if desc.masked_training:
        prompt_slider = kind == "slider" and launch.slider_on(desc, {"FAMILY_SLIDER": True, "FAMILY_SLIDER_SOURCE": (
            "prompts" if values.get("FAMILY_SLIDER_SOURCE") == "Prompts" else "pairs")}, "prompts")
        subs = "TRAIN_SUBFOLDERS" not in hidden and bool(values.get("TRAIN_SUBFOLDERS"))
        if prompt_slider or launch.no_photos(image_folder, subs):  # same test as Start (#402)
            hidden.add("masks")             # a prompt slider makes its own pictures; a folder of clips has none to mask
            hidden |= {"FACE_BOOST", "FACE_BOOST_AREA"}   # nor anything for Element boost to find
        elif not values.get("MASKED_TRAINING"):
            hidden |= {"MASK_FLOOR", "MASK_PRIOR"}
        else:
            note = _mask_note(desc, values, image_folder)
            if note:
                notes["MASKED_TRAINING"] = note
            if kind in ("slider", "finetune"):      # it switches the LoRA off for a step: a slider or a fine-tune has none
                disabled.add("MASK_PRIOR")
                notes["MASK_PRIOR"] = "For a LoRA: a slider or a fine-tune trains without it."
    _tag_state(desc, values, image_folder, kind, hidden, disabled, notes)
    lokr = str(values.get("NETWORK_TYPE", "")).startswith("LoKR") and kind not in ("slider", "finetune")
    hidden |= {"NETWORK_DIM", "NETWORK_ALPHA"} if lokr else {"LOKR_FACTOR"}
    if lokr:
        notes["NETWORK_TYPE"] = "LoKR selected: consider a starting learning rate of 5e-5."
    hidden |= {"ADAPTIVE_LR_MIN", "ADAPTIVE_LR_MAX"}
    bad_lr = {}
    if values.get("ADAPTIVE_LR") and kind not in ("slider", "finetune"):
        from fizgig.families.checks import learning_rate_range
        problems = learning_rate_range(values)
        if problems:
            bad_lr["LEARNING_RATE"] = problems[0]
            notes.update(bad_lr)
    if kind == "finetune":       # a fine-tune trains at its own fixed rate: no Adaptive LR, on any model
        hidden.add("ADAPTIVE_LR")
    _polora_boxes(values, hidden, force)
    if kind == "finetune" or str(values.get("OPTIMIZER_TYPE", "")).strip().lower() != "puresoap":
        hidden.add("PURESOAP_BOUND")
    else:
        want_bound = _arg_words(values.get("OPTIMIZER_ARGS")).get("max_precond_dim", "512")
        if str(values.get("PURESOAP_BOUND", "512")) != want_bound:
            force["PURESOAP_BOUND"] = want_bound
    if kind == "finetune":       # Fine-tune > Optimizer is what trains; hide the LoRA optimizer (incl. PoLoRA)
        hidden |= {"OPTIMIZER_TYPE", "OPTIMIZER_ARGS", "POLORA_MAGNITUDE", "POLORA_CURVATURE", "POLORA_COMPILE"}
        opt = ""
        raw_args = cleaned_args = ""
    else:
        if str(values.get("OPTIMIZER_TYPE", "")).strip().lower() in ("polora", "polaris_me") and kind not in ("slider", "finetune"):
            notes["ADAPTIVE_LR"] = "PoLoRA / Polaris-ME adapts its real learning rate from the starting rate; magnitude_scale stays as set."
        if str(values.get("OPTIMIZER_TYPE", "")).strip().lower() == "lora_tsd" and kind not in ("slider", "finetune"):
            notes["ADAPTIVE_LR"] = "LoRA-TSD adapts its real learning rate; magnitude_scale stays as set, and each step's change stays " \
                                   "capped by max_delta_norm times magnitude_scale."
        from fizgig.training.optimizer_metadata import (
            MUON_DEFAULT_ARGS, PRODIGY_DEFAULT_ARGS, PRODIGY_PLUS_DEFAULT_ARGS, builtin_optimizer_args,
        )
        opt = str(values.get("OPTIMIZER_TYPE", "")).strip().lower()
        raw_args = str(values.get("OPTIMIZER_ARGS") or "").strip()
        cleaned_args = builtin_optimizer_args(opt, raw_args)
    if opt in ("automagic3", "automagic4"):
        disabled.add("ADAPTIVE_LR")
        if values.get("ADAPTIVE_LR"):
            force["ADAPTIVE_LR"] = False
            hidden.discard("LEARNING_RATE")
            hidden |= {"ADAPTIVE_LR_MIN", "ADAPTIVE_LR_MAX"}
        notes["OPTIMIZER_TYPE"] = f"{opt} sets its own learning rate: global Adaptive LR is off. Per-image weighting and look warm-up remain available."
    elif opt == "prodigyplus":
        disabled |= {"LEARNING_RATE", "ADAPTIVE_LR", "FAMILY_EMA", "FAMILY_EMA_CPU", "MAX_GRAD_NORM"}
        hidden |= {"ADAPTIVE_LR_MIN", "ADAPTIVE_LR_MAX", "FAMILY_EMA_CPU"}
        for key, want in {"LEARNING_RATE": "1.0", "ADAPTIVE_LR": False, "FAMILY_EMA": "Off",
                          "FAMILY_EMA_CPU": False, "MAX_GRAD_NORM": "0",
                          "OPTIMIZER_ARGS": cleaned_args or PRODIGY_PLUS_DEFAULT_ARGS}.items():
            if values.get(key) != want:
                force[key] = want
        notes["OPTIMIZER_TYPE"] = "Prodigy + Schedule-Free controls its rate and export average. EMA and gradient clipping are off."
    elif opt == "prodigy":
        # per-image LR stays: with Prodigy it is a weight on that image's loss, not a write to the group rate
        disabled |= {"LEARNING_RATE", "ADAPTIVE_LR"}
        if values.get("ADAPTIVE_LR"):
            force["ADAPTIVE_LR"] = False
        hidden |= {"ADAPTIVE_LR_MIN", "ADAPTIVE_LR_MAX"}
        if str(values.get("LEARNING_RATE") or "").strip() != "1.0":
            force["LEARNING_RATE"] = "1.0"
        want_args = cleaned_args or PRODIGY_DEFAULT_ARGS
        if want_args != raw_args:
            force["OPTIMIZER_ARGS"] = want_args
        notes["OPTIMIZER_TYPE"] = ("prodigy estimates its own learning rate (d): Learning Rate is locked to 1.0, and "
                                   "global Adaptive LR is off. Per-image weighting and look warm-up remain available.")
        notes["OPTIMIZER_ARGS"] = ("Prodigy defaults: decouple=True weight_decay=0.01 d_coef=1.0 "
                                   "use_bias_correction=True safeguard_warmup=True (also accepts betas=0.9,0.99, "
                                   "d0=1e-6, slice_p=11).")
    elif opt in ("muon", "muon_me"):
        want_args = cleaned_args or MUON_DEFAULT_ARGS
        if want_args != raw_args:
            force["OPTIMIZER_ARGS"] = want_args
        notes["OPTIMIZER_TYPE"] = ("muon orthogonalizes 2D LoRA updates via Newton-Schulz; "
                                   "adjust_lr_fn=match_rms_adamw matches AdamW step sizes so standard learning "
                                   "rates (1e-4 to 2e-4) and schedulers apply.")
        notes["OPTIMIZER_ARGS"] = ("Muon defaults: adjust_lr_fn=match_rms_adamw weight_decay=0.01 "
                                   "momentum=0.95 nesterov=True ns_steps=5.")
    elif opt in ("adamw_me", "lion_me", "ademamix_me"):
        notes["OPTIMIZER_TYPE"] = OPTIMIZER_TYPE_TIPS[opt] + " Initial integration: standard Krea 2 FP32 LoRA, explicit BF16/INT8 and block swap, compile off; no replay or dynamic placement."
    elif opt == "adamw8bit_me":
        notes["OPTIMIZER_TYPE"] = OPTIMIZER_TYPE_TIPS[opt]
    elif opt == "puresoap":
        from fizgig.training.optimizer_metadata import PURESOAP_DEFAULT_ARGS, puresoap_kwargs
        if not raw_args:
            force["OPTIMIZER_ARGS"] = PURESOAP_DEFAULT_ARGS
        notes["OPTIMIZER_TYPE"] = "PureSOAP: tested LR 0.00025, EMA 0.98. FP32 or BF16 matrix factors; no full-model fine-tuning."
        notes["OPTIMIZER_ARGS"] = ("precondition_frequency=10: updates between basis refreshes. Longer can be faster but changes learning. "
                                   "weight_decay=0.01: regularization. Resume requires the same settings.")
        try:
            puresoap_kwargs(raw_args)
        except ValueError as exc:
            notes["OPTIMIZER_ARGS"] = str(exc) + ". " + notes["OPTIMIZER_ARGS"]
    from fizgig.training.vesper import is_candidate as _is_vesper
    if _is_vesper(opt, raw_args):
        notes["OPTIMIZER_TYPE"] = ("Vesper-ME uses compact Round 13 on ordinary LoRA factors. EMA 0.98 recommended, not required. "
                                   "Supports Standard and, on Krea 2, Global/Selective Replay. Pause at an epoch boundary. "
                                   "Starting LR is not calibrated for every family.")
        notes["ADAPTIVE_LR"] = "Vesper-ME supports epoch-level Adaptive LR; keep the original mode and loss signal on resume."
        if "LEARNING_RATE" not in bad_lr:
            notes["LEARNING_RATE"] = "Vesper-ME: 0.005 suggested, editable before Start; unchanged on resume."
    if opt not in ("prodigy", "prodigyplus", "muon", "muon_me", "puresoap") and cleaned_args != raw_args:
        force["OPTIMIZER_ARGS"] = cleaned_args
    if opt not in ("prodigy", "prodigyplus"):
        try:
            lr_val = float(str(values.get("LEARNING_RATE") or "").strip())
        except ValueError:
            lr_val = 0.0
        if lr_val >= 0.1 and "LEARNING_RATE" not in bad_lr:
            tip = "Caution: unusually high starting LR for this optimizer. Check before training; your value is unchanged."
            notes["LEARNING_RATE"] = (notes.get("LEARNING_RATE", "") + " " + tip).strip()
    hidden |= {s for s, k in (("edit", "edit"), ("slider", "slider"), ("finetune", "finetune")) if k != kind}
    if kind == "finetune":
        disabled |= {"MAX_TRAIN_EPOCHS", "SAVE_EVERY_N_EPOCHS", "BEST_CHECKPOINT_MODE"}
        tips["BEST_CHECKPOINT_MODE"] = "Rolling best is for LoRA training, not full-model fine-tuning."
        hidden |= {"CONTEXT_LORA_PATH", "CONTEXT_LORA_STRENGTH"}
    if kind == "slider":
        disabled.add("BEST_CHECKPOINT_MODE")
        tips["BEST_CHECKPOINT_MODE"] = "Rolling best requires image training losses, not a prompt-only slider."
    if kind != "standard":
        hidden.add("FAMILY_FAST_ID")
    if not desc.subject_isolation:                    # a family without it (a music model): a normal LoRA, always
        hidden |= {"FAMILY_DOP", "FAMILY_MULTI_PERSON", "FAMILY_PEOPLE_MODE"}
        force.update({k: False for k in ("FAMILY_DOP", "FAMILY_MULTI_PERSON") if values.get(k)})
        values = {**values, "FAMILY_DOP": False, "FAMILY_MULTI_PERSON": False}
    if kind not in ("standard", "finetune"):          # DOP keeps a subject apart: a LoRA's or a fine-tune's job
        hidden.add("FAMILY_DOP")
    # Fizgig LoRA Isolation needs two or more subjects (its recipe teaches a face to belong to one trigger, against
    # a second one): with one, Off and Leave the rest of the model alone stay, Isolation is greyed, and a saved
    # one-subject form on Isolation moves to Leave the rest of the model alone (the nearest: it keeps the DOP pass)
    one_sub = kind == "standard" and not reg and \
        (concept_count(values) if values.get("FAMILY_MULTICONCEPT") else 1) == 1
    if one_sub:
        disabled_choices["FAMILY_PEOPLE_MODE"] = {PEOPLE_MODES[2]: "Needs two or more subjects: add one under Who or "
                                                                   "what is this LoRA of?"}
        if values.get("FAMILY_MULTI_PERSON"):
            force.update(FAMILY_MULTI_PERSON=False, FAMILY_DOP=True)
            values = {**values, "FAMILY_MULTI_PERSON": False, "FAMILY_DOP": True}
            notes["FAMILY_PEOPLE_MODE"] = (f"Moved to {PEOPLE_MODES[1]}: {PEOPLE_MODES[2]} needs two or more "
                                           "subjects.")
        else:                           # the greyed pill's reason, where it's seen (no hover on a phone)
            notes["FAMILY_PEOPLE_MODE"] = (f"{PEOPLE_MODES[2]} is greyed out because it needs two or more "
                                           "subjects. Pick 2 subjects above to use it.")
    if kind != "standard":                            # multi-person mode: a LoRA (its LR boost is per step)
        hidden.add("FAMILY_MULTI_PERSON")
    elif values.get("FAMILY_MULTI_PERSON") and not reg:     # it runs on DOP
        force["FAMILY_DOP"] = True
        disabled.add("FAMILY_DOP")
        if desc.loss_watch:             # a new AI caption would be encoded with the trigger unfused
            disabled.add("KREA2_AUTO_RECAPTION")
            force["KREA2_AUTO_RECAPTION"] = False
            notes["KREA2_AUTO_RECAPTION"] = "Off with Fizgig LoRA Isolation (Subjects card)."
            for k in ("KREA2_LOSS_WATCH", "KREA2_PER_IMAGE_LR", "KREA2_WARMUP_LOOK"):   # side-by-sides: hard on purpose
                disabled.add(k)
                force[k] = False
                notes[k] = "Off with Fizgig LoRA Isolation (Subjects card)."
        for o in desc.options:          # a family check that can't run beside it (H3 reference distillation)
            if getattr(o, "isolation_off", False):
                disabled.add(o.key)
                if values.get(o.key):
                    force[o.key] = False
                notes[o.key] = "Off with Fizgig LoRA Isolation (Subjects card)."
        values = {**values, "FAMILY_DOP": True}
        notes["SAMPLE_PROMPT"] =("Write prompts as your captions are (\"zwxem, a woman at a cafe\"): previews read "
                                  "them the way training reads the captions.")
    if kind in ("edit", "slider"):      # the first folder has a partner folder (originals, the -1 end): one subject
        hidden.add("subjects")
    n_sub = concept_count(values) if kind not in ("edit", "slider") and values.get("FAMILY_MULTICONCEPT") else 1
    # the card's two choices follow the settings under them (a preset, a saved run, an older setup)
    want = SUBJECT_COUNTS[n_sub - 1] if desc.multi_concept else SUBJECT_COUNTS[0]
    if str(values.get("FAMILY_SUBJECTS") or "") != want:
        force["FAMILY_SUBJECTS"] = want
    mode = PEOPLE_MODES[2 if values.get("FAMILY_MULTI_PERSON") and kind == "standard" else
                        1 if values.get("FAMILY_DOP") else 0]
    if str(values.get("FAMILY_PEOPLE_MODE") or "") != mode:
        force["FAMILY_PEOPLE_MODE"] = mode
    if kind == "finetune" and values.get("FAMILY_MULTI_PERSON"):
        notes["FAMILY_PEOPLE_MODE"] = "A fine-tune trains as On - only where you use its trigger word; the " \
                                      "group-picture option is for LoRAs."
    hidden.add("FAMILY_CONCEPT_COUNT")
    if n_sub == 1:
        hidden.add("FAMILY_CONCEPT_BALANCE")
    notes["_subject1_folder"] = image_folder or "Not chosen yet - pick it on the Start tab"
    dop = bool(values.get("FAMILY_DOP")) and kind in ("standard", "finetune")
    if not dop:
        hidden.add("FAMILY_SUBJECT_FIX")
    if not (kind == "standard" and values.get("FAMILY_MULTI_PERSON")):
        hidden |= {"FAMILY_MP_MANUAL", "FAMILY_MP_FACECROPS_FIRST"}
        hidden |= set(KIND_ROWS)            # what a subject is only changes the group-picture recipe
    iso = kind == "standard" and values.get("FAMILY_MULTI_PERSON")
    fix = dop and values.get("FAMILY_SUBJECT_FIX")
    if not fix:
        hidden |= {"FAMILY_DOP_TRIGGER"} | {t for _d, t, _c in CONCEPT_ROWS}
    # "what they are": Isolation's joined word (a correction, so with Correct ticked); with DOP alone, what the trigger
    # word becomes in the captions that keep the model as it was - Fizgig can't read that, so it's always shown (#365)
    if not ((iso and fix) or (dop and not iso)):
        hidden |= {"FAMILY_DOP_CLASS"} | {c for _d, _t, c in CONCEPT_ROWS}
    for i, (d, t, c) in enumerate(CONCEPT_ROWS, start=2):     # subject i's folder, line and words, up to the count
        if i > n_sub:
            hidden |= {d, t, c, f"_subject{i}_as", KIND_ROWS[i - 1]}
    # the Regularisation dataset fold: a family with it, a Standard LoRA or LoKR (a fine-tune has its own folder)
    if not getattr(desc, "lora_regularisation", False) or kind != "standard":
        hidden |= set(REG_KEYS)
    elif reg:
        disabled |= set(_subject_keys(desc))
        for k in ("FAMILY_SUBJECTS", "FAMILY_PEOPLE_MODE"):
            notes[k] = REG_GREYED
        hidden |= {f"_subject{i}_as" for i in (2, 3, 4)}       # one subject trains: the training folder
        notes["FAMILY_REG_USE"] = _reg_budget_note(desc, values, image_folder)
    else:
        disabled |= {"FAMILY_REG_DIR", "FAMILY_REG_CAPTION", "FAMILY_REG_MULT", "FAMILY_REG_USE"}
    
    kn = _kind_notes(desc)
    if len(kinds(desc)) > 1:
        notes["FAMILY_KIND"] = kn.get(kind, ("", ""))[1] or KIND_HINTS.get(kind, "")
    hint = getattr(desc, "long_run_hint", ()) or ()
    try:
        long_run = bool(hint) and kind == "standard" and int(float(values.get("MAX_TRAIN_EPOCHS") or 0)) >= hint[0]
    except (TypeError, ValueError):
        long_run = False
    if long_run:
        notes["MAX_TRAIN_EPOCHS"] = f"💡 Hint: {hint[1]}. {hint[2]}"
    small = getattr(desc, "small_dataset_hint", ()) or ()
    n_pics = _picture_count(image_folder) if small and kind == "standard" and image_folder else None
    if n_pics and n_pics < small[0]:            # a small dataset on a family that converges slowly on one
        tip = "💡 Hint: " + small[1].format(n=n_pics)
        notes["MAX_TRAIN_EPOCHS"] = notes["MAX_TRAIN_EPOCHS"] + " " + tip if notes.get("MAX_TRAIN_EPOCHS") else tip
    lr_note = _lr_hint(desc, values, kind, image_folder)
    if lr_note and lr_note[0] not in bad_lr and not notes.get(lr_note[0]):  # preserve explicit warnings
        notes[lr_note[0]] = lr_note[1]
        actions[lr_note[0]] = {"label": "Use 1e-4", "values": {"LEARNING_RATE": "1e-4"}}
    if kind in ("edit", "slider"):
        hidden.add("_overtrain_tip")
    if kind != "edit":
        hidden.add("_edit_samples_note")
    ts = _timestep_note(values)
    if ts:
        notes["MAX_TIMESTEP"] = ts
    if not values.get("SAMPLE_LATER"):        # Then preview less often: its two boxes wait for the tick
        disabled |= {"SAMPLE_UNTIL_EPOCH", "SAMPLE_EVERY_AFTER"}
    if not values.get("SAVE_LATER"):
        disabled |= {"SAVE_UNTIL_EPOCH", "SAVE_EVERY_AFTER"}
    if kind == "finetune":                     # a fine-tune previews and saves at whole rotations
        hidden |= {"SAMPLE_LATER", "SAMPLE_UNTIL_EPOCH", "SAMPLE_EVERY_AFTER", "SAVE_LATER", "SAVE_UNTIL_EPOCH",
                   "SAVE_EVERY_AFTER"}
    if kind in ("edit", "slider"):
        hidden.add("_prompts_note")     # the family's advice on writing prompts: these runs don't use them
        hidden.add("SAMPLE_PAIRED")     # nor paired likeness (a prompt tied to its training image)
    if kind == "edit":
        notes["SAMPLE_PROMPT"] = ("An Edit LoRA run doesn't use these prompts or the reference: its previews apply "
                                  "the edit instruction to the test photo on the Training tab's Edit pairs card.")
    elif kind == "slider":
        notes["SAMPLE_PROMPT"] = ("A slider run doesn't use these prompts: its previews are the slider's own -1 / 0 / "
                                  "+1 strip.")
    srcs = slider_sources(desc)
    pairs = (values.get("FAMILY_SLIDER_SOURCE") or SLIDER_SOURCES[srcs[0]]) != "Prompts" if len(srcs) > 1 \
        else srcs[0] == "pairs"
    hidden |= ({"FAMILY_SLIDER_BASE", "FAMILY_SLIDER_POS", "FAMILY_SLIDER_NEG", "FAMILY_SLIDER_GUIDANCE",
                "FAMILY_SLIDER_ANCHORS", "FAMILY_SLIDER_ANCHOR_WEIGHT", "_slider_help_prompts"} if pairs else {"_slider_plus_dir", "FAMILY_SLIDER_DIR", "FAMILY_SLIDER_CAPTION",
                                                       "_slider_help_pairs"})
    if pairs:
        notes["_slider_plus_dir"] = image_folder or "Not chosen yet - pick it on the Start tab"
    notes["_edit_edited_dir"] = image_folder or "Not chosen yet - pick it on the Start tab"
    # the folder's own media plus its sub-folders' when the run trains on them (the tick is shown and on): the clip
    # size row doesn't vanish when the clips sit only under a sub-folder
    subs_on = "TRAIN_SUBFOLDERS" not in hidden and bool(values.get("TRAIN_SUBFOLDERS"))
    media = launch.dataset_media(image_folder, subs_on) if image_folder else set()
    if "clip" in desc.media:
        for folder in launch.form_dataset_folders(desc, {**values, "image_folder": image_folder}):
            media |= launch.dataset_media(folder)
    if "clip" not in media:                          # clips' own size only when the folder holds clips
        hidden.add("CLIP_MEGAPIXELS")
    # what the run ignores (launch.plan): a slider or a fine-tune trains its own blocks (Model Area), and a
    # fine-tune every noise level (the timestep range)
    if kind in ("slider", "finetune"):
        hidden |= {"TARGET_LAYERS", "TRAINING_BLOCKS", "NETWORK_TYPE", "LOKR_FACTOR"}   # a slider is always a LoRA
    if kind in ("slider", "finetune") or not desc.ema_default or str(values.get("FAMILY_EMA") or desc.ema_default).lower().startswith("off"):
        hidden.add("FAMILY_EMA_CPU")
    if kind == "slider":         # the trainer turns these off for a slider: a slider step has two targets, not one
        hidden |= {"ADAPTIVE_LR", "ADAPTIVE_LR_MIN", "ADAPTIVE_LR_MAX", "FAMILY_EMA", "KREA2_LOSS_WATCH",
                   "KREA2_PER_IMAGE_LR", "KREA2_WARMUP_LOOK", "KREA2_AUTO_RECAPTION", "CAPTION_TRIGGER_WORD",
                   "RECAPTION_FIRST", "RECAPTION_SECOND"}
    if kind == "finetune":       # the model itself trains: no LoRA (rank, alpha), every noise level, its own continue
        hidden |= {"MIN_TIMESTEP", "MAX_TIMESTEP", "NETWORK_DIM", "NETWORK_ALPHA", "RESUME_TRAINING"}
        if desc.key == "minimax":
            notes["FAMILY_FT_OPTIMIZER"] = ("MiniMax H3 uses historical Adafactor calibration plus modeled state "
                                            "for the selected optimizer. Other combinations are GPU-unverified.")
    if str(values.get("TARGET_LAYERS") or "") != "Custom":   # the block picker is Model Area's Custom
        hidden.add("TRAINING_BLOCKS")
    if desc.timestep_spread:                 # Timestep focus: the chosen preset's one line
        notes["TIMESTEP_SPREAD"] = spread_note(desc, values.get("TIMESTEP_SPREAD"))
    vals = _option_values(desc, values)
    background_key = {"krea2": "KREA2_BACKGROUND_KEPT", "moss_image": "MOSS_BACKGROUND_KEPT",
                      "anima": "ANIMA_BACKGROUND_KEPT", "anima_29b": "ANIMA_BACKGROUND_KEPT",
                      "zimage": "ZIMAGE_BACKGROUND_KEPT", "zimage_base": "ZIMAGE_BACKGROUND_KEPT",
                      "qwen_image21": "QWEN_BACKGROUND_KEPT", "klein": "KLEIN_BACKGROUND_KEPT",
                      "flux3": "FLUX3_BACKGROUND_KEPT", "fibo2": "FIBO2_BACKGROUND_KEPT",
                      "minimax_image": "MINIMAX_IMAGE_BACKGROUND_KEPT"}.get(desc.key)
    if background_key:
        if not launch.masked_on(desc, {**values, "image_folder": image_folder}) or kind != "standard":
            hidden.add(background_key)
        else:
            problem = launch.background_thinning_problem(desc, {**values, "image_folder": image_folder, "FAMILY_OPTIONS": vals})
            if problem:
                notes[background_key] = problem
    if desc.key == "krea2" and kind != "standard":
        hidden.add("KREA2_NATIVE_GQA")
    for o in desc.options:
        if o.kind == "fixed" or o.tab == "model":
            continue
        if not launch.option_applies(o, media, vals, desc.options, finetune=kind == "finetune"):
            (disabled if o.always_shown else hidden).add(o.key)
            if o.always_shown and o.unmet_notes:      # the note for the choice that owns it now (the desktop's)
                key = o.requires.partition("=")[0]
                owner = next((x for x in desc.options if x.key == key), None)
                cur = owner.pick(vals.get(key, "")) if owner is not None else ""
                notes[o.key] = next((n for n in o.unmet_notes if n[0] == cur), o.unmet_notes[0])[1]
    try:                                         # CFG 1 or less renders without the negative: no box for it
        if not desc.samples_cfg_free and float(str(values.get("SAMPLE_CFG_SCALE") or desc.preview_cfg)) <= 1.0:
            hidden.add("SAMPLE_NEGATIVE")
    except ValueError:
        pass
    shown, labels = {}, {}
    if desc.edit_training and getattr(desc, "edit_references", 1) > 1:
        if kind == "edit" and str(values.get("FAMILY_EDIT_PICTURES") or "") == launch.EDIT_WITH_EXTRAS:
            labels = {"_edit_edited_dir": "3. Edited folder (after editing)", "FAMILY_EDIT_CAPTION": "4. Edit instruction",
                      "FAMILY_EDIT_REF": "5. Test photo (optional)"}
            notes["_edit_extras_found"] = _extras_found(desc, values, image_folder)
        else:
            hidden |= {"FAMILY_EDIT_EXTRAS_DIR", "_edit_extras_found"}
    for key, old, new, *when in desc.value_moves:     # a changed default, moved once in a saved form
        mark = f"_moved_{key}"
        if not values.get(mark):
            force[mark] = True
            try:                                  # a move tied to another setting: only while that one is on (> 0)
                on = not when or float(str(values.get(when[0]) or 0)) > 0
            except ValueError:
                on = False
            if on and str(values.get(key, "")).strip() == str(old):
                force[key] = new
    if desc.train_preview_checkpoint and desc.standard_base:
        # another Base than the released one (Kromoss, a fine-tune, SFT): previews on it by default, the model the LoRA
        # will be used on. The tick moves once per Base file, so a choice made after that stays
        from fizgig.families.base_check import is_standard_base
        std, mark = is_standard_base(desc, base_file), str(values.get("_SAMPLE_CHECKPOINT_BASE") or "")
        if std is False:
            notes["SAMPLE_CHECKPOINT"] = (f"Your Base DiT isn't {desc.display_name}'s own Base, so previews render on it, "
                                        "the model you'll use the LoRA on. Tick this to preview on the other model instead.")
            if mark != base_file:
                force["SAMPLE_CHECKPOINT"], force["_SAMPLE_CHECKPOINT_BASE"] = False, base_file
        elif std and mark:            # back on the released Base: its default again
            force["SAMPLE_CHECKPOINT"], force["_SAMPLE_CHECKPOINT_BASE"] = desc.preview_checkpoint_on, ""
    if desc.train_preview_checkpoint and checkpoint_file and values.get("SAMPLE_CHECKPOINT", True):
        # the Distilled: Steps and CFG switch to its own values and stay editable (the tick's follow), as the Turbo
        # LoRA's do; CFG 1 hides the negative (above)
        if desc.preview_checkpoint_sampling is None:
            disabled |= {"SAMPLE_STEPS", "SAMPLE_CFG_SCALE", "SAMPLE_NEGATIVE"}
        from fizgig.families.base_check import checkpoint_takes_speed
        if checkpoint_takes_speed(desc, checkpoint_path):
            ck_turbo = True                       # Kromoss as the preview model: the Turbo LoRA joins it
        elif speed_file and desc.preview_speed() is not None and not desc.samples_turbo_pace:
            # previews on this checkpoint never take the speed LoRA (it joins previews on the training model)
            disabled |= {"FAMILY_TURBO_STRENGTH", "FAMILY_TURBO_ON"}
            notes["FAMILY_TURBO_STRENGTH"] = (
                f"Greyed out: the {desc.preview_speed().name} doesn't work with this preview model. Set Kromoss as the "
                "preview model in Preferences to use it." if desc.checkpoint_speed_except else
                f"The {desc.preview_speed().name} applies to previews on the training model: untick "
                f"\"{desc.preview_checkpoint_tick.split(' (')[0]}\" to use it.")
    if turbo_ticked_off(desc, values):
        disabled.add("FAMILY_TURBO_STRENGTH")
    cap = int(getattr(desc, "preview_small_card_option", 0) or 0)
    if cap:                                       # Faster, smaller previews: the size they will really render at
        try:
            w = int(str(values.get("SAMPLE_WIDTH") or desc.preview_width))
            h = int(str(values.get("SAMPLE_HEIGHT") or desc.preview_height))
        except ValueError:
            w = h = 0
        if w > 0 and h > 0:
            cw, ch = small_canvas(w, h, cap)
            on = bool(values.get("FAMILY_PREVIEW_SMALL"))
            notes["FAMILY_PREVIEW_SMALL"] = (
                f"Your previews are already {cap} px or smaller, so this changes nothing." if (cw, ch) == (w, h) else
                f"Your {w} × {h} previews will render at {cw} × {ch}." if on else
                f"Ticked, your {w} × {h} previews would render at {cw} × {ch}.")
    if desc.preview_look() is not None:
        # the preview look LoRA (MOSS-Image's SFT look, Z-Image Base's Turbo look): on previews of the training model
        # only; its file comes down the first time it's ticked (look_fetch: that download's state)
        look_name = desc.preview_look().label.split(" (")[0]
        if desc.train_preview_checkpoint and checkpoint_file and values.get("SAMPLE_CHECKPOINT", True):
            disabled.add("FAMILY_PREVIEW_LOOK")
            notes["FAMILY_PREVIEW_LOOK"] = (
                f"Greyed out: previews render on the preview model, which has its own look. Untick "
                f"\"{desc.preview_checkpoint_tick.split(' (')[0]}\" to preview on your Base with this LoRA.")
        elif values.get("FAMILY_PREVIEW_LOOK"):
            state, gb = look_fetch
            if state == "running":
                got = f"{gb[0] * 1024:.0f} MB" if gb and gb[0] < 1 else f"{gb[0]:.1f} GB" if gb else ""
                notes["FAMILY_PREVIEW_LOOK"] = (f"Downloading the {look_name}: {got} of {gb[1]:.1f} GB. "
                                                if gb else f"Downloading the {look_name}. ") + \
                    "A run that's going picks it up at its next preview."
                poll = True
            elif state == "failed" and not look_file:
                notes["FAMILY_PREVIEW_LOOK"] = ("The download failed: check you're online, then tick this again, "
                                                "or download it from Preferences.")
            elif state == "done":
                notes["FAMILY_PREVIEW_LOOK"] = "Downloaded: previews use it from the next one."
    if desc.batch_training:
        one_a_step = kind in ("edit", "slider") or (not reg and (values.get("FAMILY_DOP") or
                                                                  values.get("FAMILY_MULTI_PERSON")))
        if one_a_step:
            disabled.add("BATCH_SIZE")
            notes["BATCH_SIZE"] = ("Greyed out: sliders, edits, DOP and Fizgig LoRA Isolation train one picture a "
                                   "step.")
        elif str(values.get("BATCH_SIZE") or "").strip().lower() == "auto":
            notes["BATCH_SIZE"] = launch.batch_auto_note(desc, values.get("DATASET_MEGAPIXELS") or 1.0)
        elif str(values.get("BATCH_SIZE") or "1") not in ("", "1"):
            off = {"STAGE_MP", "STAGE_UNTIL", "MASK_PRIOR"}
            off |= {o.key for o in desc.options if getattr(o, "batch_off", False)}
            disabled |= off
            for k in off:
                notes.setdefault(k, BATCH_OFF)
    folders, folder_items = [], 0
    if "FOLDER_OPTS" not in hidden and values.get("TRAIN_SUBFOLDERS"):
        opts = launch.folder_opts_of(values)
        for rel, info in launch.folder_schedule(desc, {**values, "image_folder": image_folder}).items():
            opt = opts.get(rel) or {}
            shown_w = opt["weight"] if opt.get("weight") not in (None, "") else 1
            items = info["count"] * info["repeats"]
            folder_items += items
            folders.append({"rel": rel, "label": rel or "the training folder", "count": info["count"],
                            "weight": shown_w, "repeats": info["repeats"], "items": items,
                            "uncapped": info["uncapped"], "cap_warn": info["cap_warn"], "error": info["error"]})
        if not folders:
            hidden.update({"FOLDER_BALANCE", "FOLDER_OPTS"})
    from fizgig.training.optimizer_metadata import OptimizerConfigError, lora_optimizer_problem
    if kind == "finetune":
        try:
            launch.ft_optimizer(values)
        except OptimizerConfigError as exc:
            notes["FAMILY_FT_OPTIMIZER"] = str(exc)
    else:
        optimizer_problem = lora_optimizer_problem(opt, force.get("OPTIMIZER_ARGS", raw_args))
        if optimizer_problem:
            notes["OPTIMIZER_ARGS"] = optimizer_problem
    if desc.key == "krea2":
        from fizgig.krea2.resolution_staging import schedule
        if launch.obsolete_krea2_method(desc, values):
            notes["KREA2_TRAINING_METHOD"] = launch.OBSOLETE_KREA2_METHOD_NOTE
        detail = bool(values.get("DETAIL_CROPPING"))
        rare = bool(values.get("RARE_TARGETING"))
        if kind != "standard":
            hidden.update(("RESOLUTION_STAGING", "DETAIL_CROPPING", "RARE_TARGETING", "RARE_CROP_LEVEL"))
        if kind != "standard" or not (detail or rare):
            hidden.update(("VERIFY_CROPS", "CONCEPT_LOSS"))
        elif not (rare or values.get("VERIFY_CROPS", True)):
            hidden.add("CONCEPT_LOSS")
        if not rare:
            hidden.add("RARE_CROP_LEVEL")
        enabled = kind == "standard" and values.get("RESOLUTION_STAGING")
        if not enabled:
            hidden.update(("RESOLUTION_STAGES", "STAGE_REINFORCE"))
        for n in (2, 3):
            if not enabled or (n == 3 and values.get("RESOLUTION_STAGES") != "3"):
                hidden.update(f"STAGE{n}_{field}" for field in ("MP", "EPOCHS", "OPTIMIZER"))
        if enabled:
            labels["MAX_TRAIN_EPOCHS"] = "Stage epochs" if int(values.get("RESOLUTION_STAGE_EDIT") or 0) > 0 else "Epochs"
            try:
                stages = schedule({**DEFAULTS, **values})
                notes["RESOLUTION_STAGES"] = f"{sum(s['epochs'] for s in stages)} epochs · " + " → ".join(
                    f"{s['epochs']} × {s['mp']:g} MP" for s in stages)
                if all(s["mp"] == stages[0]["mp"] for s in stages):
                    notes["RESOLUTION_STAGES"] += " · Same MP throughout. Raise Stage 1 MP to train at a higher resolution first."
                for n, row in enumerate(stages[1:], 2):
                    for k in ("mp", "epochs"):
                        key = f"STAGE{n}_{k.upper()}"
                        if not values.get(key):
                            labels[key] = f"Stage {n} · {k.upper() if k == 'mp' else k} (auto {row[k]:g})"
            except (TypeError, ValueError):
                notes["RESOLUTION_STAGES"] = "Check MP and epoch counts for each stage."
    return {"hidden": sorted(hidden), "disabled": sorted(disabled), "notes": notes, "kind": kind,
            "media": sorted(media), "turbo_file": bool(speed_file), "force": force, "actions": actions,
            "shown": shown, "checkpoint_file": bool(checkpoint_file), "labels": labels, "checkpoint_turbo": ck_turbo,
            "disabled_choices": disabled_choices, "poll": poll, "tips": tips, "folders": folders,
            "folder_items": folder_items}




def _extras_found(desc, values, image_folder):
    """The Extra pictures folder's readout: how many edited photos have extra pictures, and how many each."""
    xdir = str(values.get("FAMILY_EDIT_EXTRAS_DIR") or "").strip()
    if not xdir or not os.path.isdir(xdir) or not image_folder or not os.path.isdir(image_folder):
        return ""
    try:
        found, orphans, misnamed = launch.edit_extras(image_folder, xdir,
                                                      test_photo=str(values.get("FAMILY_EDIT_REF") or ""))
        total = sum(1 for f in os.listdir(image_folder) if os.path.splitext(f)[1].lower() in launch.PAIR_EXTS
                    and not launch.is_mask_file(f))
    except OSError:
        return ""
    counts = sorted(len(v) for v in found.values())
    line = (f"Found: {total} edited photos, {len(found)} with extra pictures"
            + (f" ({counts[0]}-{counts[-1]} each)" if counts and counts[0] != counts[-1] else
               f" ({counts[0]} each)" if counts else ""))
    loose = len(orphans) + len(misnamed)
    return line + (f". {loose} picture(s) here match no photo's name." if loose else ".")


def tag_cost_note(values, pictures):
    """The extra caching the tag settings cost, for the line under Variants per caption ("" when off)."""
    shuffle = bool(values.get("TAG_SHUFFLE"))
    try:
        td, cd = launch._pct(values.get("TAG_DROPOUT")), launch.variant_caption_dropout(values)
        k = int(float(str(values.get("TAG_VARIANTS") or "4").split(" ")[0]))
        cap = launch.tag_cap(values)
    except (TypeError, ValueError):
        return ""
    varies = shuffle or td > 0
    if not (varies or cd > 0):
        return ""
    k = max(1, min(k, cap - (1 if cd > 0 else 0)))          # the per-picture cap
    per = (k if varies else 0) + (1 if cd > 0 else 0)
    n = f", {pictures * per} extra for your {pictures} pictures" if pictures else ""
    what = (f"up to {k} variant(s)" if varies else "") + (" + " if varies and cd > 0 else "") + \
        ("the empty caption" if cd > 0 else "")
    return (f"Extra caching: {per} encoding(s) a caption ({what}){n}, the first time. The text encoder runs once "
            f"per variant, so text caching takes about {per + 1}x as long and the text cache about {per + 1}x the "
            "disk. Later runs reuse them; changing these settings or a caption re-encodes only the new variants. "
            "Training speed and memory are unchanged.")


def _tag_state(desc, values, image_folder, kind, hidden, disabled, notes):
    """The Caption shuffle & dropout card: hidden where a run can't use it, its count boxes greyed while nothing
    varies, the caching cost under Variants per caption."""
    if not getattr(desc, "caption_variants", True):
        return
    if kind in ("edit", "slider"):
        hidden.add("captions")
        return
    if values.get("FAMILY_MULTI_PERSON"):
        disabled.update(launch.TAG_KEYS)
        notes["TAG_SHUFFLE"] = "Off with Fizgig LoRA Isolation (Subjects card): it reads the trigger words as written."
        return
    try:
        varies = bool(values.get("TAG_SHUFFLE")) or launch._pct(values.get("TAG_DROPOUT")) > 0
    except ValueError:
        varies = True
        notes["TAG_DROPOUT"] = "A percentage from 0 to 100."
    if not varies:
        disabled.update({"TAG_KEEP_FIRST", "TAG_VARIANTS"})
    # Max caption variants per picture: shown only while something makes variants (tag shuffle / tag dropout, or
    # caption dropout's empty caption); hidden otherwise, its saved value kept
    if not varies and launch._cd_share(values.get("CAPTION_DROPOUT")) <= 0:
        hidden.add("TAG_VARIANT_CAP")
    cost = tag_cost_note(values, _picture_count(image_folder) if image_folder else 0)
    if cost:
        notes["TAG_VARIANTS"] = cost


def _timestep_note(values):
    """What a Min / Max timestep range trains (the desktop's readout, the right way round: in Fizgig's flow matching 0
    is the clean picture and 1000 pure noise)."""
    lo, hi = str(values.get("MIN_TIMESTEP") or "").strip(), str(values.get("MAX_TIMESTEP") or "").strip()
    if not lo and not hi:
        return ""
    try:
        a, b = int(float(lo)) if lo else 0, int(float(hi)) if hi else 1000
    except ValueError:
        return "Timesteps are whole numbers from 0 to 1000."
    if not 0 <= a < b <= 1000:
        return "Min must be below Max, both from 0 to 1000."
    if a == 0 and b >= 1000:
        return f"{a}-{b}: the whole range, every noise level."
    if b <= 400:
        return f"{a}-{b}: the clean end - style, texture and fine detail."
    if a >= 600:
        return f"{a}-{b}: the noisy end - composition, layout and pose."
    return f"{a}-{b}: part of the range."


def spread_note(desc, value):
    """The line under Timestep focus: what the chosen preset does, or what to pick when the value isn't offered."""
    try:
        k = TS.key(value)
    except ValueError:
        k = None
    if k not in desc.timestep_spread:
        return "Pick one of " + ", ".join(TS.LABELS[x] for x in desc.timestep_spread) + "."
    return TS.HINTS[k]


_lr_counts = {}                     # folder -> (modified time, pictures)


def _mask_note(desc, values, image_folder):
    """The line under Masked training: how many pictures have a mask, and any mask that won't be used."""
    rep = launch.mask_report(desc, {**values, "image_folder": image_folder,
                                    "extra_folders": [values.get(d) for d, _t, _c in CONCEPT_ROWS[:concept_count(values) - 1]]
                                    if values.get("FAMILY_MULTICONCEPT") and _kind(desc, values) not in ("edit", "slider")
                                    else []})
    if not rep["total"]:
        return ""
    if not rep["with"] and not rep["bad"]:
        line = ("No masks found in the training folder yet. Save one beside a picture as photo-masklabel.png "
                "(for photo.jpg). Start won't run with this ticked and no masks.")
    else:
        line = f"Masks found for {rep['with']} of {rep['total']} pictures. The rest train as normal."
    if rep["bad"]:
        shown = rep["bad"][:5]
        line += (f"\n\n{len(rep['bad'])} mask(s) won't be used, so their pictures train without one:\n"
                 + "\n".join(shown) + (f"\n... and {len(rep['bad']) - 5} more" if len(rep["bad"]) > 5 else ""))
    return line


def _picture_count(image_folder):
    """The pictures in a training folder, cached until the folder changes; None when it can't be read."""
    try:
        mt = os.stat(image_folder).st_mtime
    except (OSError, TypeError):
        return None
    hit = _lr_counts.get(image_folder)
    if not hit or hit[0] != mt:
        from fizgig.dataset.image_dataset import IMAGE_EXTENSIONS
        exts = {e.lower() for e in IMAGE_EXTENSIONS}
        try:
            n = sum(1 for e in os.scandir(image_folder) if e.is_file() and os.path.splitext(e.name)[1].lower() in exts
                    and not launch.is_mask_file(e.name))
        except OSError:
            n = 0
        hit = _lr_counts[image_folder] = (mt, n)
    return hit[1]


def _default_lr(desc) -> str:
    """The family's default standard-LoRA learning rate (e.g. '1e-4' or '5e-5')."""
    lr = getattr(desc, "lr", None)
    if lr is not None:
        try:
            v = float(lr)
            txt = f"{v:.0e}".replace("e-0", "e-").replace("e+0", "e+")
            return txt if float(txt) == v else f"{v:g}"
        except (TypeError, ValueError):
            return str(lr)
    for _name, pr in getattr(desc, "presets", None) or ():
        if (str(pr.get("OPTIMIZER_TYPE") or "").lower() not in ("automagic3", "automagic4", "prodigy", "prodigyplus", "polora", "polaris_me",
                                                                "lora_tsd")
                and not pr.get("FAMILY_SLIDER") and not pr.get("FAMILY_FT") and pr.get("LEARNING_RATE")):
            v = float(pr["LEARNING_RATE"])
            txt = f"{v:.0e}".replace("e-0", "e-").replace("e+0", "e+")
            return txt if float(txt) == v else f"{v:g}"
    return "1e-4"


def _lr_hint(desc, values, kind, image_folder):
    """The original AdamW8bit large-dataset hint: a standard LoRA whose starting rate is at or above the
    family's lr_hint rate, on more steps an epoch than its count (one picture a step), moves a long way each epoch -
    the best point can fall between two saves. -> (the box it goes under, the text) or None."""
    hint = getattr(desc, "lr_hint", (2e-4, 125))
    if not hint or kind != "standard" or not image_folder:
        return None
    # This recommendation belongs to the original AdamW8bit recipe, not to other optimizers.
    # Opt in explicitly rather than inheriting an uncalibrated rate recommendation.
    if str(values.get("OPTIMIZER_TYPE") or "").strip().lower() != "adamw8bit":
        return None
    key = "LEARNING_RATE"
    raw = str(values.get(key) or "").split(" ")[0].strip()
    try:
        if float(raw) < hint[0] * 0.999:
            return None
    except ValueError:
        return None
    n = _picture_count(image_folder)
    if n is None or n <= hint[1]:
        return None
    return key, (f"💡 Hint: a large dataset. With {n} images, a learning rate of {raw} moves the LoRA a long way each "
                 "epoch, so the best point can fall between two saves. For AdamW8bit, consider 1e-4.")


def _option_values(desc, values):
    """The family options' values as the launch plan reads them (a tick as "1" / "", the rest as text)."""
    out = {}
    for o in desc.options:
        if o.key in values:
            v = values[o.key]
            out[o.key] = ("1" if v else "") if o.kind == "check" else str(v)
    return out


def inputs(desc, values, *, models, python, repo_dir, image_folder, cache_root, samples_dir, inference_int8=False,
           captioner="", caption_overrides=None, vram_reclaim=None, recaption_with=None, caption_concept=""):
    """The launch plan's inputs from the form's values, as the desktop's _family_launch_inputs builds them."""
    values = migrate_crop_values(desc, dict(values))
    from fizgig.training.vesper import normalize_calibration_case
    v = {**DEFAULTS, **({"SAMPLE_PROMPT": desc.sample_prompt} if desc.sample_prompt else {}), **normalize_calibration_case(values)}
    kind = _kind(desc, v)
    b = lambda k: bool(v.get(k))
    s = lambda k: str(v.get(k, "") if v.get(k) is not None else "").strip()
    d = {k: val for k, val in v.items() if not k.startswith("_") and k not in ("FAMILY_KIND",)
         and k not in launch.LEGACY_RECLAIM_KEYS and k not in ("ADAPTIVE_LR_MIN", "ADAPTIVE_LR_MAX")}
    if kind != "standard":
        d.update(RESOLUTION_STAGING=False, DETAIL_CROPPING=False, RARE_TARGETING=False)
    # Start's own conversions (lora_trainer_gui._start_training_launch); text that does not convert stays text, so
    # the plan reports it as a problem
    for key, cast in (("LEARNING_RATE", float), ("LORA_LR_RATIO", int), ("NETWORK_DIM", int),
                      ("NETWORK_ALPHA", float), ("LOKR_FACTOR", int), ("MAX_TRAIN_EPOCHS", int),
                      ("SAVE_EVERY_N_EPOCHS", int), ("SEED", int)):
        try:
            d[key] = cast(s(key) or (8 if key == "LOKR_FACTOR" else ""))
        except ValueError:
            pass  # keep invalid input for launch validation; never silently substitute a rate
    d.update(
        FAMILY_EDIT=kind == "edit", FAMILY_SLIDER=kind == "slider", FAMILY_FT=kind == "finetune",
        FAMILY_SLIDER_SOURCE=(("prompts" if s("FAMILY_SLIDER_SOURCE") == "Prompts" else "pairs")
                              if len(slider_sources(desc)) > 1 else slider_sources(desc)[0]),
        ADAPTIVE_LR=b("ADAPTIVE_LR") and desc.adaptive_lr, SAVE_STATE=b("SAVE_STATE"),
        TRAINING_MAPS=b("TRAINING_MAPS") and desc.training_maps,
        SAVE_STATE_ON_TRAIN_END=b("SAVE_STATE_ON_TRAIN_END"), FAMILY_FT_FUSED=b("FAMILY_FT_FUSED"),
        FAMILY_SLIDER_ULTRA=b("FAMILY_SLIDER_ULTRA"),
        FAMILY_FAST_ID=b("FAMILY_FAST_ID") and kind == "standard" and bool(desc.identity_blocks),
        **({"FAMILY_TRAIN_AREA": s("TARGET_LAYERS") or desc.train_areas[0][0],
            "FAMILY_TRAIN_BLOCKS": [k for k, on in (v.get("TRAINING_BLOCKS") or {}).items() if on]}
           if desc.train_areas else {}),
        FAMILY_TRAINING_ADAPTER=b("FAMILY_TRAINING_ADAPTER"),
        FAMILY_TURBO_STRENGTH="0" if turbo_ticked_off(desc, v) else s("FAMILY_TURBO_STRENGTH"),
        FAMILY_TURBO_STEPS=s("FAMILY_TURBO_STEPS"),
        FAMILY_TURBO_PACE=s("FAMILY_TURBO_PACE"), FAMILY_PREVIEW_LOOK=b("FAMILY_PREVIEW_LOOK"), FAMILY_PREVIEW_SMALL=b("FAMILY_PREVIEW_SMALL"),
        CAPTION_DROPOUT=caption_dropout_share(s("CAPTION_DROPOUT")) if desc.caption_dropout else 0.0,
        MASKED_TRAINING=b("MASKED_TRAINING") and desc.masked_training, MASK_FLOOR=s("MASK_FLOOR"),
        MASK_PRIOR=s("MASK_PRIOR"), FACE_BOOST=b("FACE_BOOST") and desc.element_boost, FACE_BOOST_AREA=s("FACE_BOOST_AREA"),
        python=python, repo_dir=repo_dir, models=models, image_folder=image_folder,
        caption_ext=s("DATASET_CAPTION_EXT") or ".txt", batch_size=1,
        megapixels=s("DATASET_MEGAPIXELS"),
        STAGE_MP=s("STAGE_MP") if desc.resolution_stages else "", STAGE_UNTIL=s("STAGE_UNTIL"),
        clip_megapixels=s("CLIP_MEGAPIXELS") if "clip" in desc.media else "",
        enable_bucket=b("ENABLE_BUCKET") or b("SMART_BUCKETING") or b("BALANCE_BUCKETS"),
        no_upscale=b("BUCKET_NO_UPSCALE"), smart_bucketing=b("SMART_BUCKETING"),
        balance_buckets=b("BALANCE_BUCKETS"), cache_root=cache_root,
        blocks_swap=s("BLOCKS_SWAP"), enable_cache=b("ENABLE_CACHE"), resuming=bool(s("RESUME_TRAINING")),
        loss_watch={"detect": b("KREA2_LOSS_WATCH") and desc.loss_watch,
                    "per_image_lr": b("KREA2_PER_IMAGE_LR") and desc.loss_watch,
                    "warmup": b("KREA2_WARMUP_LOOK") and desc.loss_watch,
                    "recaption": b("KREA2_AUTO_RECAPTION") and desc.loss_watch},
        captioner=captioner, recaption_with=recaption_with, caption_trigger=s("CAPTION_TRIGGER_WORD"),
        caption_overrides=caption_overrides, caption_concept=caption_concept,
        recaption_tasks=(_recaption_key(s("RECAPTION_FIRST"), "training"),
                         _recaption_key(s("RECAPTION_SECOND"), "exhaustive")),
        samples={"enabled": b("SAMPLE_ENABLED"), "every": s("SAMPLE_EVERY_N_EPOCHS"), "later": b("SAMPLE_LATER"),
                 "until": s("SAMPLE_UNTIL_EPOCH"), "after": s("SAMPLE_EVERY_AFTER"), "width": s("SAMPLE_WIDTH"),
                 "height": s("SAMPLE_HEIGHT"), "steps": s("SAMPLE_STEPS"), "cfg": s("SAMPLE_CFG_SCALE") or
                 str(desc.preview_cfg), "negative": s("SAMPLE_NEGATIVE"), "seed": s("SAMPLE_SEED"),
                 "at_first": b("SAMPLE_AT_FIRST"), "prompts": s("SAMPLE_PROMPT").splitlines(), "pairs": s("SAMPLE_PAIRS") if b("SAMPLE_PAIRED") else "", "reference": s("SAMPLE_REFERENCE"),
                 "strengths": list(desc.preview_strengths) if desc.preview_strengths and
                 v.get("SAMPLE_STRENGTHS", True) else [],
                 **({"checkpoint": b("SAMPLE_CHECKPOINT"), "checkpoint_cache": s("CACHE_SAMPLE_MODEL") or "auto",
                     "int8": bool(inference_int8)} if desc.train_preview_checkpoint else {})},
        samples_dir=samples_dir, edit_caption=s("FAMILY_EDIT_CAPTION"),
        multiconcept=b("FAMILY_MULTICONCEPT") and desc.multi_concept and kind not in ("edit", "slider"),
        # subject 2 on, in order; a blank folder stays in its place so the plan can name it
        extra_folders=([s(d) for d, _t, _c in CONCEPT_ROWS[:concept_count(v) - 1]]
                       if b("FAMILY_MULTICONCEPT") and desc.multi_concept and kind not in ("edit", "slider") else []),
        concept_balance=b("FAMILY_CONCEPT_BALANCE"),
        subfolders=b("TRAIN_SUBFOLDERS"),
        folder_opts=dict(v["FOLDER_OPTS"]) if isinstance(v.get("FOLDER_OPTS"), dict) else {},
        folder_balance=b("FOLDER_BALANCE") and b("TRAIN_SUBFOLDERS"),
        FAMILY_OPTIONS=_option_values(desc, v),
        vram_reclaim=dict(vram_reclaim or {}),           # Preferences > Training memory (launch.reclaim_flags)
    )
    if launch.lora_reg_on(desc, d):        # a regularisation dataset: the rest of the Subjects card gives way (#332)
        d.update(multiconcept=False, extra_folders=[], FAMILY_DOP=False, FAMILY_MULTI_PERSON=False)
    return d


# ---- MiniMax H3 RefMod (fizgig/families/refmod.py): the desktop's RefMod card, on H3's files ----------------------
def refmod_form(h3, ref_dit_set=False):
    """RefMod's form: H3's Training Base (Reference first when the reference DiT is set, as the desktop switches it),
    Output, the RefMod card in the desktop's order, the cache tick; a note where the Samples tab would be."""
    from fizgig.families import refmod as rm
    model = [_option_row(o) for o in h3.options if o.tab == "model"]
    for r in model:
        if ref_dit_set and r["key"] == "H3_TRAIN_BASE":
            ref = next((c for c in r["choices"] if "ref2va" in c.lower()), None)
            if ref:
                r["default"] = ref           # a RefMod rides the ref2va path at generation
    sections = [
        {"id": "model", "title": "Base Model", "tab": "training", "rows": model + [_row(
            "_model_note", "A RefMod runs on MiniMax H3's files (set in Preferences under MiniMax H3). Reference "
            "(ref2va) is the model a RefMod rides at generation.", "note")]},
        {"id": "output", "title": "Output", "tab": "training", "rows": [
            _row("LORA_OUTPUT_DIR", "Output Directory", "folder", "Where the mod is saved: <name>.safetensors. Point "
                 "it at ComfyUI/models/refmods and the mod is ready to load. Empty (or Reset to default) uses the LoRA "
                 "output folder in Preferences.", default=""),
            _row("LORA_NAME", "Name", default="my_refmod")]},
        {"id": "refmod", "title": "RefMod", "tab": "training", "rows": [
            _row("MINIMAX_REFMOD_GRID", "Grid", "choice", "", rm.REFMOD_GRID_OPTIONS, rm.REFMOD_GRID_OPTIONS[0]),
            _row("MINIMAX_REFMOD_REFS", "References", "combo", "", rm.REFMOD_REFS_OPTIONS,
                 rm.REFMOD_DEFAULTS["MINIMAX_REFMOD_REFS"]),
            _row("REFMOD_TOKENS", "", "note"),
            _row("MINIMAX_REFMOD_STEPS", "Steps", "combo", "", rm.REFMOD_STEP_OPTIONS,
                 rm.REFMOD_DEFAULTS["MINIMAX_REFMOD_STEPS"]),
            _row("DATASET_MEGAPIXELS", "Target MP", "choice", "", rm.REFMOD_MP_OPTIONS, "0.25"),
            _row("MINIMAX_REFMOD_CLIPS", "Clips", "choice",
                 "How a clip in the dataset enters the mod. Sharpest still: one frame, the face — the identity choice. "
                 "Motion: every latent frame of the clip, the node pack's video reference (a dance, a camera move); "
                 "tokens are per frame, so a clip costs its length. Prepare clips with Gizmo first — cut to H3's "
                 "frame grid at the right size, they work best.", rm.REFMOD_CLIPS_OPTIONS,
                 rm.REFMOD_DEFAULTS["MINIMAX_REFMOD_CLIPS"]),
            _row("MINIMAX_REFMOD_DESC", "Description (mod hint)",
                 hint="A few words saying what the mod is — 'a ginger woman with messy hair', 'a 1970s film look'. "
                      "Stored in the file; RefMod Toolkit's '+ mod hints' and the pack's loader put 'concept: "
                      "description' into the prompt so the model knows what it is looking at.", default=""),
            _row("MINIMAX_REFMOD_CONCEPT", "Concept", "choice",
                 "What the mod is, in the pack's terms: identity (a person), style (a look), pose_motion (a dance, a "
                 "camera move), clothing, background, generic.", rm.REFMOD_CONCEPT_OPTIONS,
                 rm.REFMOD_DEFAULTS["MINIMAX_REFMOD_CONCEPT"]),
            _row("MINIMAX_REFMOD_TOKEN_CAP", "Clip token cap (stills untouched)", "choice",
                 "For clips as motion only: thin their frames to fit a token budget the way the pack's extractor "
                 "thins a clip. Only when the mod is over the cap, each clip loses the frames that are near-duplicates "
                 "of the last kept one (a held shot is mostly those), then what is left is spread evenly down to what "
                 "fits. Photos are never touched, whatever the cap; with no motion clips this does nothing. Off keeps "
                 "every frame.", rm.REFMOD_TOKEN_CAP_OPTIONS, rm.REFMOD_DEFAULTS["MINIMAX_REFMOD_TOKEN_CAP"]),
            _row("MINIMAX_REFMOD_AUDIO", "Audio support", "choice",
                 "Also make an audio mod: the folder's sound (each clip's soundtrack and any audio file, in file "
                 "order) through the H3 audio VAE, the pack's audio RefMod. One file puts it in <name>.safetensors "
                 "beside the visual mod (the pack's bundle; needs the current pack). Two files writes it as "
                 "<name>_audio.safetensors, which any version reads. A clip Gizmo marked mute (_mute in its name) "
                 "lends no sound, the same rule as H3 training. A plain encode, no training. Needs the Audio VAE "
                 "path in Preferences. RefMod Toolkit renders visual mods only; audio mods play in ComfyUI.",
                 rm.REFMOD_AUDIO_OPTIONS, rm.REFMOD_DEFAULTS["MINIMAX_REFMOD_AUDIO"]),
            _row("MINIMAX_REFMOD_AUDIO_CONCEPT", "Kind", "choice",
                 "What the sound is, in the pack's terms: voice, singing, music_style, sound_fx, ambience. Stored in "
                 "the file as its concept type.", rm.REFMOD_AUDIO_CONCEPT_OPTIONS,
                 rm.REFMOD_DEFAULTS["MINIMAX_REFMOD_AUDIO_CONCEPT"]),
            _row("MINIMAX_REFMOD_AUDIO_SECONDS", "Up to (seconds)", "combo", "", rm.REFMOD_AUDIO_SECONDS_OPTIONS,
                 rm.REFMOD_DEFAULTS["MINIMAX_REFMOD_AUDIO_SECONDS"]),
            _row("_refmod_note", "Steps 0 writes the plain encode (no captions needed). Steps above 0 optimise the mod "
                 "against H3: level on shots like your photos, well ahead on looks they never showed, cleaner skin in "
                 "both. RefMods make no previews: judge a mod in RefMod Toolkit.", "note"),
            _row("ENABLE_CACHE", "Prepare the cache before making the mod", "check", default=True)]},
        {"id": "samples_none", "title": "Previews", "tab": "samples", "rows": [_row(
            "_samples_note", "RefMods have no previews, so this tab isn't used. Judge a mod in the desktop app's "
            "RefMod Toolkit once it is made.", "note")]},
    ]
    return {"sections": sections,
            "presets": [{"name": n, "values": dict(v)} for n, v in rm.REFMOD_BUILT_IN_PRESETS.items()]}


def refmod_state(values, image_folder=""):
    """What RefMod's values hide and note: Kind and Up to only while Audio support is on; the token readout."""
    from fizgig.families import refmod as rm
    hidden, notes = set(), {}
    if not rm.refmod_audio_on(values.get("MINIMAX_REFMOD_AUDIO")):
        hidden |= {"MINIMAX_REFMOD_AUDIO_CONCEPT", "MINIMAX_REFMOD_AUDIO_SECONDS"}
    text, over = rm.token_text(values.get("MINIMAX_REFMOD_GRID"), values.get("MINIMAX_REFMOD_REFS"),
                               values.get("DATASET_MEGAPIXELS"))
    notes["REFMOD_TOKENS"] = ("⚠ " if over else "") + text
    from fizgig.families import launch
    media = launch.dataset_media(image_folder) if image_folder else set()
    return {"hidden": sorted(hidden), "disabled": [], "notes": notes, "kind": "standard", "media": sorted(media),
            "turbo_file": False}


def refmod_preset(values, preset):
    """A RefMod preset over the form's values: its keys as they are (the Training Base is never a preset's)."""
    return {**values, **{k: v for k, v in preset.items() if k != "H3_TRAIN_BASE"}}
