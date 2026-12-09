"""The launch plan for a described family: plain settings in, everything a run needs out.

One place turns the settings of a run into what starts it - the dataset TOML, the cache and training commands in
order, the prompt files the previews read, and the problems that would stop it - so every front end that starts a
run (the desktop app, a web UI, a queue, a command line) launches it the same way.

`inputs` is a plain dict: the run's settings (the same keys the desktop app saves: LORA_NAME, NETWORK_DIM,
FAMILY_EDIT, ...) plus the values the app reads from its other tabs, all lower case:

    python, repo_dir            interpreter and Fizgig checkout the commands run from
    models                      {pref_key: path} for the family's model files (Preferences)
    image_folder, caption_ext   the training folder (Start tab) and its caption extension
    batch_size, megapixels      Dataset settings
    enable_bucket, no_upscale
    cache_root                  the cache folder from Preferences (each dataset gets its own folder inside it)
    blocks_swap                 the Block Swap box as typed ("Auto (detect from GPU)", "8", ...)
    enable_cache, resuming      whether the cache stages run; a resume (or fine-tune continuation) skips them,
    recache                     unless its picture size changed (Target Megapixels): then they run, and keep what fits
    loss_watch                  {"detect", "per_image_lr", "warmup", "recaption": bool}
    captioner, caption_trigger, caption_overrides   auto-recaption: model path, trigger word, edited instructions
    caption_concept             the Captions tab's "The concept is" words, for a Concept task
    recaption_triggers          auto-recaption's trigger word for each other folder ({key prefix: word})
    recaption_tasks             auto-recaption's (first try, second try) Captions tab task keys
    recaption_with              auto-recaption's model: the Captions tab's pick, as its worker config (else Qwen3-VL)
    keep_checkpointing          a helper is set to train a share: gradient checkpointing stays on (both halves match)
    samples                     {"enabled", "every", "width", "height", "steps", "cfg", "negative", "seed",
                                 "at_first": ..., "prompts": [lines as typed on the Samples tab]}
    samples_dir                 where preview prompt files go (the output folder's sample/)
    edit_caption                the edit instruction typed in the Edit card

Switches (FAMILY_EDIT, FAMILY_SLIDER, ADAPTIVE_LR, SAVE_STATE, enable_cache, samples["enabled"], loss_watch[...],
...) must be real booleans: the string "false" counts as on. Numbers may be strings or numbers. The run's
settings the commands need are LORA_NAME, LORA_OUTPUT_DIR, DATASET_CONFIG (the path the plan's TOML is written
to), NETWORK_DIM, NETWORK_ALPHA, LEARNING_RATE, MAX_TRAIN_EPOCHS, SAVE_EVERY_N_EPOCHS, SEED; the number checks
also read LORA_LR_RATIO, GRADIENT_ACCUMULATION, MAX_GRAD_NORM (and ADAPTIVE_LR_MIN / _MAX with
Adaptive LR on, LOKR_FACTOR with LoKR). A missing one is a problem, never a crash.

plan() returns problems only when there are any: then it has no stages and no files, and nothing may be written or
started. Otherwise the caller creates plan.dirs, writes plan.files (the dataset TOML first), then runs the stages in
order. What the desktop app also does at Start, which a caller has to do itself: refuse to start while a run is
active; delete a stale <LORA_OUTPUT_DIR>/.pause_requested (the trainer would stop after one epoch) and a stale
.sample_override.json (it changes the previews); warn when the output drive is nearly full, or when a resume is
already at Max Train Epochs.
"""
import json
import math
import os
import re
from dataclasses import dataclass, field
from fizgig.utils.upright import upright_size

from fizgig.dataset.caption_file import read_caption
from fizgig.dataset.masks import is_mask_file

PRECISION_LABELS = {"auto": "Auto (fits your free VRAM)", "bf16": "bf16 (full precision)",
                    "int8": "INT8 (8-bit, fastest)", "nf4": "4-bit NF4 (smallest)",
                    "hqq": "4-bit HQQ (more accurate 4-bit)", "refined_int4": "Refined INT4"}
PAIR_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


@dataclass
class Stage:
    name: str
    cmd: list


@dataclass
class LaunchPlan:
    dataset_toml: str = ""                           # written to inputs["DATASET_CONFIG"] (also in files)
    stages: list = field(default_factory=list)      # Stage, in the order they run
    dirs: list = field(default_factory=list)        # folders to create before the stages run
    files: list = field(default_factory=list)       # (path, text) to write before the stages run
    console: list = field(default_factory=list)     # lines to show the user
    problems: list = field(default_factory=list)    # anything here and the run must not start
    warnings: list = field(default_factory=list)    # choices to surface before Start anyway


def _toml_str(x):
    """A TOML basic string's inside: backslashes and quotes escaped."""
    return str(x).replace("\\", "\\\\").replace('"', '\\"')


def _s(x):
    """A value from the inputs as trimmed text ("" for None) - they may arrive as numbers."""
    return "" if x is None else str(x).strip()


def _model(inputs, desc, role):
    return desc.model_path(role, (inputs.get("models") or {}).get)


def edit_on(desc, inputs):
    return bool(desc.edit_training and inputs.get("FAMILY_EDIT"))


# the Edit pairs card's "What the edit uses" choice (a family with edit_references > 1)
EDIT_PHOTO_ONLY, EDIT_WITH_EXTRAS = "The photo only", "The photo + extra pictures"


def edit_extras_on(desc, inputs):
    """An edit with extra pictures from their own folder (photo_1, photo_2 ... for photo.png)."""
    return (edit_on(desc, inputs) and getattr(desc, "edit_references", 1) > 1
            and _s(inputs.get("FAMILY_EDIT_PICTURES")) == EDIT_WITH_EXTRAS)


def preview_extras(desc, inputs, photo, exts=PAIR_EXTS):
    """The Extra pictures folder's pictures for `photo` (photo_1, photo_2 ... by their number), up to the model's
    count; [] outside a multi-picture edit."""
    xdir = _s(inputs.get("FAMILY_EDIT_EXTRAS_DIR"))
    if not edit_extras_on(desc, inputs) or not xdir or not os.path.isdir(xdir):
        return []
    stem = os.path.splitext(os.path.basename(photo))[0].casefold()
    found = []
    for f in os.listdir(xdir):
        b, e = os.path.splitext(f)
        head, _, n = b.rpartition("_")
        if e.lower() in exts and n.isdigit() and head.casefold() == stem:
            found.append((int(n), os.path.join(xdir, f)))
    return [p for _, p in sorted(found)][:max(0, desc.edit_references - 1)]


def edit_extras(after_dir, extras_dir, exts=PAIR_EXTS, test_photo=""):
    """({edited photo: its extra pictures}, extras with no edited photo, extras named exactly as a photo) for the
    Extra pictures folder: photo_1.png, photo_2.png ... belong to photo.png. The test photo's own extras (test_1 ...
    for the previews) are neither."""
    photos = {os.path.splitext(f)[0].casefold(): f for f in os.listdir(after_dir)
              if os.path.splitext(f)[1].lower() in exts}
    found, orphans, misnamed = {}, [], []
    for f in sorted(os.listdir(extras_dir)):
        b, e = os.path.splitext(f)
        if e.lower() not in exts:
            continue
        if b.casefold() in photos:
            misnamed.append(f)
            continue
        stem, _, n = b.rpartition("_")
        owner = photos.get(stem.casefold()) if n.isdigit() else None
        test_stem = os.path.splitext(os.path.basename(test_photo))[0].casefold() if test_photo else ""
        if owner is None and n.isdigit() and test_stem and stem.casefold() == test_stem:
            continue                      # the test photo's extras: its previews use them
        if owner is None:
            orphans.append(f)
        else:
            found.setdefault(owner, []).append(f)
    return found, orphans, misnamed


def slider_on(desc, inputs, source=None):
    """Slider mode for a family that offers it; source "pairs" / "prompts" narrows it to one kind."""
    on = bool(desc.slider_training and inputs.get("FAMILY_SLIDER"))
    if on and source:
        offered = tuple(getattr(desc, "slider_sources", ("pairs", "prompts"))) or ("pairs", "prompts")
        have = inputs.get("FAMILY_SLIDER_SOURCE") or "pairs"
        on = (have if have in offered else offered[0]) == source      # a family with one source always uses it
    return on


def _slider_value(text):
    """A slider prompt or anchor as the command gives it: one that starts with "-" ("-a photo of a man,") gets a space
    before it, so argparse takes it as a value, not an option (the trainer strips it)."""
    return " " + text if text.startswith("-") else text


_FLAG = re.compile(r"--[A-Za-z][\w-]*")


def _dash_values(cmd):
    """A box's value that starts with "-" (a negative "-blurry", a title "-test", a trigger word) goes as
    --flag=value: argparse reads a lone "-word" after a flag as another option and the run stopped at launch.
    Numbers stay as they are (argparse takes "-1"); a value after another value (a list) is its builder's
    (_slider_value)."""
    out = []
    for tok in cmd:
        if tok.startswith("-") and not _FLAG.fullmatch(tok) and out and _FLAG.fullmatch(out[-1]):
            try:
                float(tok)
            except ValueError:
                out[-1] = f"{out[-1]}={tok}"
                continue
        out.append(tok)
    return out


def swaps_blocks(desc):
    """The description supplies the UI capability without importing a model driver.
    The actual driver still validates the requested swap count at launch; the
    registry parity regression checks that each description agrees with it."""
    return bool(desc.swap_supported)


def ft_on(desc, inputs):
    """A full fine-tune of the base model, for a family whose driver offers one (description.finetune)."""
    return bool(desc.finetune and inputs.get("FAMILY_FT"))


# ---- a paused run's continuation point (both apps' Resume) -------------------------------------------------------
STATE_MARKERS = ("training_state.json", "random_states_0.pkl")   # written last: a state folder without one is a
                                                                  # half-written save


def latest_state(out_dir, name, since=0.0, *, entries=None):
    """The run's newest complete state folder (<name>-NNNNNN-state with its commit marker), or "". since: the time the
    run started; a state saved before it belongs to an earlier run that had the same name and folder, and is left out
    (it used to be taken for this run's, so a 20-epoch run read as 50 epochs done)."""
    def saved(d):
        times = []
        for m in STATE_MARKERS:
            try:
                times.append(os.path.getmtime(os.path.join(out_dir, d, m)))
            except OSError:
                pass
        return max(times) if times else None

    try:
        names = os.listdir(out_dir) if entries is None else entries
        pattern = re.compile(re.escape(name) + r"-\d{6}-state(?:\.previous)?")
        found = {d.removesuffix(".previous") for d in names if pattern.fullmatch(d)}
    except OSError:
        return ""
    from fizgig.training.state_safety import available_state
    valid = []
    for d in found:
        path = available_state(os.path.join(out_dir, d))
        if path and (saved(os.path.basename(path)) or -1.0) >= (float(since or 0) - 2 if since else 0):
            valid.append((d, path))
    return max(valid)[1] if valid else ""


def latest_ft_checkpoint(out_dir, name, *, entries=None):
    """A fine-tune's newest checkpoint (<name>-NNNNNN.safetensors - a fine-tune has no state folders), or ""."""
    try:
        names = os.listdir(out_dir) if entries is None else entries
        pattern = re.compile(re.escape(name) + r"-\d{6}\.safetensors")
        found = [f for f in names if pattern.fullmatch(f)]
    except OSError:
        return ""
    return os.path.join(out_dir, max(found)) if found else ""


def ft_continuation(path):
    """(next_window, epochs_done, n_windows) from a fine-tune checkpoint's metadata (the trainers stamp them); the
    -NNNNNN in the file name wins for the epochs. Anything missing reads as 0."""
    import struct
    from fizgig.utils.st_meta import read_metadata
    md = {}
    try:
        md = read_metadata(path)
    except (OSError, ValueError, struct.error):
        pass
    def num(k):
        try:
            return int(float(md.get(k) or 0))
        except (TypeError, ValueError):
            return 0
    epochs = num("fizgig_ft_epochs_done")
    m = re.search(r"-(\d{6})\.safetensors$", os.path.basename(path or ""))
    if m:
        epochs = int(m.group(1))
    return num("fizgig_next_start_window"), epochs, num("fizgig_ft_n_windows")


def ft_rotations_left(path, rotations, rotate_every):
    """What a family fine-tune paused at path has left of `rotations` (whole rotations of its cycle), and the
    continuation's FAMILY_FT_CONTINUE - as the desktop's Resume works it out."""
    nxt, done, nw = ft_continuation(path)
    per = max(1, _ft_int({"x": rotate_every}, "x", 1))
    rot = max(1, _ft_int({"x": rotations}, "x", 1))
    done_rot = round(done / (nw * per)) if nw else 0
    return rot - done_rot, done_rot, {"checkpoint": path, "start_window": nxt, "epochs_done": done}


def ft_reg_dir(desc, inputs):
    """A fine-tune's regularisation folder, when fine-tune is on and one is set (else "")."""
    return _s(inputs.get("FAMILY_FT_REG_DIR")) if ft_on(desc, inputs) and getattr(desc, "ft_regularisation", True)         else ""


def _ft_reg_mult(inputs):
    try:
        return max(0.0, float(str(inputs.get("FAMILY_FT_REG_MULT", "") or 0.2)))
    except ValueError:
        return None


# ---- a LoRA's regularisation dataset (the Subjects card's, #332) ---------------------------------------------------
def lora_reg_on(desc, st):
    """The Subjects card's Regularisation dataset ticked, on a family that offers it, for a Standard LoRA or LoKR run
    (a fine-tune has its own; a slider or an edit trains pairs). While it is on, the rest of the Subjects card gives
    way: no second subject, no DOP, no Fizgig LoRA Isolation (dop_on, multi_person_on, form.inputs)."""
    return (bool(getattr(desc, "lora_regularisation", False)) and bool(st.get("FAMILY_REG_ON"))
            and not (ft_on(desc, st) or slider_on(desc, st) or edit_on(desc, st)))


def lora_reg_dir(desc, st):
    """A LoRA run's regularisation folder, when it is on and one is set (else "")."""
    return _s(st.get("FAMILY_REG_DIR")) if lora_reg_on(desc, st) else ""


def reg_folder(desc, st):
    """The run's regularisation folder, a fine-tune's or a LoRA's ("" = none): its own dataset block, never a
    sub-folder of the training folder."""
    return ft_reg_dir(desc, st) or lora_reg_dir(desc, st)


def lora_reg_caption(desc, st):
    """Optional caption for missing or empty regularisation captions."""
    return _s(st.get("FAMILY_REG_CAPTION")) if lora_reg_on(desc, st) else ""


def _lora_reg_mult(st):
    try:
        return max(0.0, float(str(st.get("FAMILY_REG_MULT", "") or 1.0)))
    except ValueError:
        return None


def _reg_captions(folder, ext):
    """{picture file: its caption text, or None when it has no caption file} of a regularisation folder's pictures."""
    from fizgig.dataset.image_dataset import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
    exts = {e.lower() for e in (*IMAGE_EXTENSIONS, *VIDEO_EXTENSIONS, *AUDIO_EXTENSIONS)}
    ext = ext if ext.startswith(".") else "." + ext
    out = {}
    try:
        names = sorted(n for n in os.listdir(folder) if os.path.splitext(n)[1].lower() in exts and not is_mask_file(n))
    except OSError:
        return out
    for n in names:
        try:
            out[n] = read_caption(os.path.join(folder, os.path.splitext(n)[0] + ext))   # as training reads it
        except OSError:
            out[n] = None
    return out


def lora_reg_problems(desc, st):
    """What Start refuses for a LoRA's regularisation dataset: no folder, a missing or empty one, the training folder
    itself, a multiplier that isn't a number, and pictures without a caption (captions are required: an uncaptioned
    picture would train on an empty caption, the opposite of an anchor for the kind of thing it shows)."""
    if not lora_reg_on(desc, st):
        return []
    what = "Regularisation dataset (Subjects card)"
    reg = lora_reg_dir(desc, st)
    if not reg:
        return [f"{what}: pick its folder, or untick Train with a regularisation dataset"]
    if not os.path.isdir(reg):
        return [f"{what}: the folder {reg} does not exist - pick another, or untick Train with a regularisation dataset"]
    folder = _s(st.get("image_folder"))
    same = lambda a, b: os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))
    if folder and same(reg, folder):
        return [f"{what}: it is the training folder itself - it needs a folder of its own, of other pictures of the "
                f"same kind of thing"]
    out = []
    if _lora_reg_mult(st) is None:
        out.append(f"{what}: the Regularisation LR × must be a number")
    caps = _reg_captions(reg, _s(st.get("caption_ext")) or _s(st.get("DATASET_CAPTION_EXT")) or ".txt")
    if not caps:
        out.append(f"{what}: the folder {reg} has no pictures in it")
        return out
    none = [n for n, t in caps.items() if t is None or not t.strip()]
    if none and not lora_reg_caption(desc, st):
        out.append(f"{what}: {len(none)} of the {len(caps)} regularisation pictures have no caption "
                   f"({', '.join(none[:3])}{', ...' if len(none) > 3 else ''}). Set Caption for pictures without one, or caption them first: make that folder "
                   f"the training folder on Start, caption on the Captions tab without a trigger word, then switch "
                   f"back.")
    return out


def lora_reg_warnings(desc, st):
    """Start's warning for a LoRA's regularisation dataset: captions that use the run's trigger word."""
    reg = lora_reg_dir(desc, st)
    trig = _s(st.get("CAPTION_TRIGGER_WORD"))
    if not (reg and os.path.isdir(reg) and trig and trig.lower() != "trigger_word"):
        return []
    pat = re.compile(r"(?<!\w)" + re.escape(trig) + r"(?!\w)", re.I)
    caps = _reg_captions(reg, _s(st.get("caption_ext")) or _s(st.get("DATASET_CAPTION_EXT")) or ".txt")
    fallback = lora_reg_caption(desc, st)
    has = [n for n, t in caps.items() if pat.search(t.strip() if t and t.strip() else fallback)]
    if not has:
        return []
    return [f"{len(has)} regularisation caption{'s use' if len(has) != 1 else ' uses'} your trigger word '{trig}' "
            f"({', '.join(has[:3])}{', ...' if len(has) > 3 else ''}): a regularisation picture named with your "
            f"trigger teaches the opposite of what it is for."]


def _training_items(desc, st):
    """The run's own training items: the training folder's, its sub-folders' when it trains on them, and its detail
    crops' (the size it trains at). Counted only: no folder is made."""
    folder = _s(st.get("image_folder"))
    if not folder or not os.path.isdir(folder):
        return 0
    n = _media_count(folder)
    if subfolders_on(desc, st):
        n += sum(_media_count(f) for _r, f in subfolders(folder, (_s(st.get("LORA_OUTPUT_DIR")),
                                                                   _s(st.get("cache_root")), reg_folder(desc, st))))
        # the Start tab's per-folder Repeats (Balance folders too): a folder trained N times an epoch is N times its
        # pictures, the epoch the regularisation share is matched to (the trainer's own count includes them)
        n += sum(i["count"] * (i["repeats"] - 1) for i in folder_schedule(desc, st).values() if i["repeats"] > 1)
    if detail_crops_on(desc, st):
        from fizgig.dataset import detail_crops
        try:
            d = detail_crops.size_dir(folder, float(st.get("megapixels") or st.get("DATASET_MEGAPIXELS") or 0))
            n += _media_count(d) if os.path.isdir(d) else 0
        except (TypeError, ValueError):
            pass
    return n


def lora_reg_budget(desc, st):
    """(regularisation pictures an epoch uses, pictures in the folder, the run's training items), from the Subjects
    card's Use each epoch: Match my training pictures = as many as the training items (all of the folder when it has
    fewer); a share = that share of the folder (at least 1). The one figure the form shows and the trainer is given
    (--reg_per_epoch), a different handful each epoch."""
    folder = lora_reg_dir(desc, st)
    have = _media_count(folder) if folder and os.path.isdir(folder) else 0
    train = _training_items(desc, st)
    m = re.match(r"\s*(\d+)\s*%", _s(st.get("FAMILY_REG_USE")))
    if m:
        per = min(have, max(1, round(have * int(m.group(1)) / 100))) if have else 0
    else:
        per = min(have, train)
    return per, have, train


def _ft_int(inputs, key, default):
    try:
        return max(1, int(float(str(inputs.get(key, "") or default))))
    except ValueError:
        return None


def area_blocks(desc, inputs):
    """The block ids the Model Area to Train setting trains (FAMILY_TRAIN_AREA; "Custom" = FAMILY_TRAIN_BLOCKS), or
    [] for every block."""
    name = _s(inputs.get("FAMILY_TRAIN_AREA"))
    if name == "Custom":
        return [b for b in (inputs.get("FAMILY_TRAIN_BLOCKS") or []) if b]
    area = next((a for a in desc.train_areas if a[0] == name), None)
    return list(area[1]) if area else []


def timestep_flags(inputs):
    """The Timestep Range (MIN/MAX_TIMESTEP, 0-1000 as the Training tab shows it) as the trainer's 0-1 window."""
    out = []
    for key, flag in (("MIN_TIMESTEP", "--min_timestep"), ("MAX_TIMESTEP", "--max_timestep")):
        try:
            v = float(_s(inputs.get(key)))
        except ValueError:
            continue
        out += [flag, f"{min(max(v, 0.0), 1000.0) / 1000.0:g}"]
    return out


def spread_flags(desc, inputs):
    """Timestep focus (TIMESTEP_SPREAD) as --timestep_spread: only a preset other than Default, and only for a family
    that offers it, so a Default run's command is the one it always was. A value that isn't offered is a Start
    problem (spread_problems), never sent."""
    from fizgig.training import timestep_spread as TS
    if not desc.timestep_spread:
        return []
    try:
        k = TS.key(inputs.get("TIMESTEP_SPREAD"))
    except ValueError:
        return []
    return ["--timestep_spread", k] if k != "default" and k in desc.timestep_spread else []


def spread_problems(desc, inputs):
    from fizgig.training import timestep_spread as TS
    if not desc.timestep_spread:
        return []
    try:
        if TS.key(inputs.get("TIMESTEP_SPREAD")) in desc.timestep_spread:
            return []
    except ValueError:
        pass
    return [f"Timestep focus: pick one of {', '.join(TS.LABELS[k] for k in desc.timestep_spread)}."]


def uncached_pictures(toml_text, held_paths=None):
    """How many pictures in the dataset TOML's folders have no latent or no text cache in their cache folder (a
    resume skips caching, so a cache deleted by hand would leave it nothing to train on). held_paths: the run's
    validation hold-out as Start picked it - the TOML's holdout_file on disk is still the list the paused run gave
    back (emptied) until Start writes it, so read from there the held-out pictures would count as uncached."""
    import toml   # not tomllib: that's Python 3.11+, and 3.10 installs are supported
    from fizgig.dataset.image_dataset import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
    exts = {e.lower() for e in (*IMAGE_EXTENSIONS, *VIDEO_EXTENSIONS, *AUDIO_EXTENSIONS)}
    try:
        sets = toml.loads(toml_text or "").get("datasets") or []
    except toml.TomlDecodeError:
        return 0
    from fizgig.training.holdout import HOLDOUT_CACHE, held_stems
    hfile = (toml.loads(toml_text or "").get("general") or {}).get("holdout_file")

    def stems(cdir):
        names = os.listdir(cdir) if os.path.isdir(cdir) else []
        # <stem>_<WxH>_<arch>.safetensors and <stem>_<arch>_te.safetensors: the stem is all but the last two parts
        te = {"_".join(f[:-len(".safetensors")].split("_")[:-2]) for f in names if f.endswith("_te.safetensors")}
        lat = {"_".join(f.split("_")[:-2]) for f in names
               if f.endswith(".safetensors") and not f.endswith(("_te.safetensors", "_tags.safetensors"))}
        return te & lat
    n = 0
    for ds in sets:
        img, cdir = ds.get("image_directory"), ds.get("cache_directory")
        if not img or not cdir or not os.path.isdir(img):
            continue
        held = held_stems(hfile, img, held_paths)
        validation = held_stems(hfile, img, held_paths, holdout_only=True) if held else set()
        have, have_held = stems(cdir), (stems(os.path.join(cdir, HOLDOUT_CACHE)) if validation else set())
        for f in os.listdir(img):
            stem = os.path.splitext(f)[0]
            if stem in held and stem not in validation:
                continue                            # derivatives have no training or validation cache
            if os.path.splitext(f)[1].lower() in exts and not is_mask_file(f) and \
                    stem not in (have_held if stem in validation else have):
                n += 1
    return n


def start_checks(desc, st, image_folder):
    """Warnings for Start, each one line, never a block (Start anyway goes on): pictures with no caption, captions
    without the trigger word, a learning rate outside the model's usual band (description start_lr_bands)."""
    out = []
    folder = str(image_folder or "").strip()
    if folder and os.path.isdir(folder) and not slider_on(desc, st, "prompts"):
        from fizgig.dataset.image_dataset import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
        exts = {e.lower() for e in (*IMAGE_EXTENSIONS, *VIDEO_EXTENSIONS, *AUDIO_EXTENSIONS)}
        cap = _s(st.get("DATASET_CAPTION_EXT")) or ".txt"
        cap = cap if cap.startswith(".") else "." + cap
        items = sorted(f for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in exts and not is_mask_file(f))
        texts = {}
        for f in items:
            p = os.path.join(folder, os.path.splitext(f)[0] + cap)
            try:
                texts[f] = read_caption(p)          # as training reads it: UTF-16, Windows-1252 too
            except OSError:
                texts[f] = None
        none = [f for f, t in texts.items() if t is None or not t.strip()]
        if none:
            out.append(f"{len(none)} of {len(items)} pictures {'has' if len(none) == 1 else 'have'} no caption ({', '.join(none[:3])}"
                       f"{', ...' if len(none) > 3 else ''}): {'it trains' if len(none) == 1 else 'they train'} on an empty caption.")
        trig = _s(st.get("CAPTION_TRIGGER_WORD"))
        if trig and trig.lower() != "trigger_word" and not multi_person_on(desc, st):
            pat = re.compile(r"(?<!\w)" + re.escape(trig) + r"(?!\w)", re.I)
            lack = [f for f, t in texts.items() if t and t.strip() and not pat.search(t)]
            if lack:
                out.append(f"{len(lack)} caption{'s don' if len(lack) != 1 else ' doesn'}'t contain the trigger word "
                           f"'{trig}' ({', '.join(lack[:3])}{', ...' if len(lack) > 3 else ''}): "
                           + ("that picture trains" if len(lack) == 1 else "those pictures train") + " without it.")
        by_name = {}
        for f in items:
            by_name.setdefault(os.path.splitext(f)[0], []).append(f)
        twins = [fs for fs in by_name.values() if len(fs) > 1]
        if twins:                        # a.jpg + a.png: one caption file, one cache name (the stem) for the two
            shown = ", ".join(" and ".join(fs) for fs in twins[:2]) + (", ..." if len(twins) > 2 else "")
            out.append(f"{len(twins)} name{'s are' if len(twins) != 1 else ' is'} used by two pictures ({shown}): "
                       "the two share one caption file and one cache file name, so at the same size only one of "
                       "them trains. Rename one of each.")
    trig = _s(st.get("CAPTION_TRIGGER_WORD"))
    for rel, d in (detail_crop_folders(desc, st) if trig and trig.lower() != "trigger_word" else []):
        # the detail crops for this size: a caption edited without the trigger (the crop stage writes it in)
        pat = re.compile(r"(?<!\w)" + re.escape(trig) + r"(?!\w)", re.I)
        ext = _s(st.get("DATASET_CAPTION_EXT")) or ".txt"
        lack = []
        for f in (sorted(os.listdir(d)) if os.path.isdir(d) else []):
            if not f.lower().endswith(ext.lower()):
                continue
            try:
                text = read_caption(os.path.join(d, f))
            except OSError:
                continue
            if text.strip() and not pat.search(text):
                lack.append(f)
        if lack:
            out.append(f"{len(lack)} detail crop caption{'s' if len(lack) != 1 else ''} in {rel} don't contain the "
                       f"trigger word '{trig}': those crops train without it.")
    out += lora_reg_warnings(desc, st)
    # the presets' LR bands are AdamW numbers: Prodigy, Muon, Automagic and the rest run at very different LRs
    if not st.get("ADAPTIVE_LR") and "adamw" in (_s(st.get("OPTIMIZER_TYPE")) or "adamw8bit").lower():
        kind = "finetune" if ft_on(desc, st) else "slider" if slider_on(desc, st) else "lora"
        band = next(((lo, hi) for k, lo, hi in (desc.start_lr_bands or ()) if k == kind), None)
        try:
            lr = float(_s(st.get("LEARNING_RATE")))
        except ValueError:
            lr = None
        if band and lr is not None and not band[0] <= lr <= band[1]:
            what = {"finetune": "a fine-tune", "slider": "a slider"}.get(kind, "a LoRA")
            e = lambda x: (lambda m, x_: f"{float(m):g}e{int(x_)}")(*f"{x:.1e}".split("e"))   # 3e-5, not 3e-05
            out.append(f"Learning rate {e(lr)} is {'below' if lr < band[0] else 'above'} {desc.display_name}'s usual "
                       f"range for {what} ({e(band[0])} to {e(band[1])}, from its presets).")
    return out


def caches(desc, inputs):
    """Whether the cache stages run: a fresh run with Enable Cache on; a resume only when it trains at a different
    size from now on (recache: the latents that still fit are kept), and then whatever Enable Cache says, because
    nothing is cached at that size; never for a prompt slider (no photos)."""
    resuming = inputs.get("resuming") or bool(_s(inputs.get("RESUME_TRAINING")))
    if multi_person_on(desc, inputs) and not slider_on(desc, inputs, "prompts"):
        return True      # Fizgig LoRA Isolation builds its side-by-sides every start: always cache them (only what's new)
    return bool((inputs.get("recache") or (not resuming and inputs.get("enable_cache", True)))
                and not slider_on(desc, inputs, "prompts"))


# ---------------------------------------------------------------------------------------------------- pairs
def _pair_order(stem):
    """The dataset loader's order for a photo's partners: photo.<ext> first, then photo_1, photo_2 ..."""
    def key(name):
        bn = os.path.splitext(name)[0].casefold()
        if bn == stem.casefold():
            return 0
        suffix = bn.rsplit("_", 1)[-1]
        return int(suffix) + 1 if suffix.isdigit() else 999999
    return key


def pairs(after_dir, before_dir, exts=PAIR_EXTS, limit=1):
    """(photos without a partner, photos with more than `limit`, first partner's path) for an edit's or a slider's
    two folders, matched the way the dataset loader matches them: a partner of photo.png is photo.<ext> or
    photo_<anything>.<ext>, ignoring case. exts: what counts as an item (a clip family's sliders add .mp4). limit:
    partners a photo may have (a multi-reference edit: the family's edit_references)."""
    befores = sorted(f for f in os.listdir(before_dir) if os.path.splitext(f)[1].lower() in exts
                     and not is_mask_file(f))
    missing, multiple, first = [], [], None
    for f in sorted(os.listdir(after_dir)):
        b, e = os.path.splitext(f)
        if e.lower() not in exts or is_mask_file(f):
            continue
        m = [x for x in befores if x.casefold().startswith(b.casefold() + ".")    # IMG_1 pairs with img_1
             or x.casefold().startswith(b.casefold() + "_")]
        if not m:
            missing.append(f)
        elif len(m) > limit:
            multiple.append(f)
        first = first or (os.path.join(before_dir, sorted(m, key=_pair_order(b))[0]) if m else None)
    return missing, multiple, first


def pair_problems(after_dir, before_dir, caption_ext=".txt", exts=PAIR_EXTS):
    """(photos in after_dir without a caption, pairs whose shapes differ - photos only; a clip pair's size and
    length are checked when it is cached)."""
    from PIL import Image
    befores = sorted(f for f in os.listdir(before_dir) if os.path.splitext(f)[1].lower() in exts
                     and not is_mask_file(f))
    uncaptioned, shapes = [], []
    for f in sorted(os.listdir(after_dir)):
        b, e = os.path.splitext(f)
        if e.lower() not in exts or is_mask_file(f):
            continue
        if not os.path.exists(os.path.join(after_dir, b + caption_ext)):
            uncaptioned.append(f)
        m = sorted((x for x in befores if x.casefold().startswith(b.casefold() + ".")
                    or x.casefold().startswith(b.casefold() + "_")), key=_pair_order(b))
        if m and e.lower() in PAIR_EXTS:     # the original (the first): extra references may be any shape
            try:
                with Image.open(os.path.join(after_dir, f)) as ia, Image.open(os.path.join(before_dir, m[0])) as ib:
                    (wa, ha), (wb, hb) = upright_size(ia), upright_size(ib)
                    ra, rb = wa / ha, wb / hb
                if abs(ra - rb) / ra > 0.02:
                    shapes.append(f)
            except OSError:
                pass
    return uncaptioned, shapes


def edit_instructions(inputs):
    """The edit instructions for previews, one per line of the Edit instruction box (each renders on the test
    photo), else the first edited photo's caption file."""
    lines = [ln.strip() for ln in str(inputs.get("edit_caption") or "").splitlines() if ln.strip()]
    if lines:
        return lines
    folder = _s(inputs.get("image_folder"))
    ext = inputs.get("caption_ext") or ".txt"
    try:
        for f in sorted(os.listdir(folder)):
            b, e = os.path.splitext(f)
            cap = os.path.join(folder, b + ext)
            if e.lower() in PAIR_EXTS and os.path.exists(cap):
                line = read_caption(cap).strip().splitlines()      # Windows-1252 / UTF-16 too: never a crash
                if line and line[0].strip():
                    return [line[0].strip()]
    except OSError:
        pass
    return []


# the Training tab's window-size choice -> the planner's cap on parts per window (0 = as many as fit)
FT_WINDOW_SIZES = (("Auto - as few windows as fit", 0), ("At most 3 parts per window", 3),
                   ("At most 2 parts per window", 2), ("One part per window (most headroom)", 1))


def ft_max_parts(inputs):
    return dict(FT_WINDOW_SIZES).get(_s(inputs.get("FAMILY_FT_MAX_PARTS")), 0)


# Fine-tune > Optimizer: (label, --ft_optimizer). CMuon is fine-tune only (it splits a full model's fused weights)
FT_OPTIMIZERS = (("Adafactor (recommended)", "adafactor"),
                 ("AdamW8bit", "adamw8bit"),
                 ("AdamW", "adamw"),
                 ("AdEMAMix8bit", "ademamix8bit"),
                 ("Lion8bit", "lion8bit"),
                 ("CMuon - Muon per fused part (experiment, more memory)", "cmuon"))


def ft_optimizer(inputs):
    from fizgig.training.optimizer_metadata import ft_optimizer as resolve
    value = _s(inputs.get("FAMILY_FT_OPTIMIZER"))
    return resolve(dict(FT_OPTIMIZERS).get(value, value))


# ---------------------------------------------------------------------------------------------------- problems
def problems(desc, inputs):
    """What the family's own checks refuse: an edit's or a slider's pairs, a prompt slider's prompts, and every
    required model file (plus the training adapter while it is on) set and on disk."""
    errors = []
    folder = _s(inputs.get("image_folder"))
    if ft_on(desc, inputs):
        for key, label in (("FAMILY_FT_ROTATIONS", "Rotations"), ("FAMILY_FT_SAVE_EVERY", "Save every"),
                           ("FAMILY_FT_ROTATE_EVERY", "Epochs per window")):
            if _ft_int(inputs, key, 1) is None:
                errors.append(f"Fine-tune: {label} must be a whole number of 1 or more")
        reg = ft_reg_dir(desc, inputs)
        if reg and not os.path.isdir(reg):
            errors.append(f"Fine-tune: the regularisation folder {reg} does not exist - clear the box to train "
                          f"without one")
        elif reg and _ft_reg_mult(inputs) is None:
            errors.append("Fine-tune: the regularisation LR multiplier must be a number")
    errors += lora_reg_problems(desc, inputs)
    ext = inputs.get("caption_ext") or ".txt"
    if edit_on(desc, inputs) and slider_on(desc, inputs):
        errors.append("Edit LoRA and Slider are both on - a run is one kind of LoRA: pick Edit or Slider")
    if edit_on(desc, inputs):
        before = _s(inputs.get("FAMILY_EDIT_DIR"))
        ref = _s(inputs.get("FAMILY_EDIT_REF"))
        if not before or not os.path.isdir(before):
            errors.append("Edit LoRA is on: set the Originals folder (Training tab, Edit pairs)")
        elif os.path.isdir(folder):
            limit = 1          # one original per edited photo; extra pictures have their own folder
            missing, multiple, _ = pairs(folder, before, limit=limit)
            if missing:
                errors.append(f"Edit LoRA: {len(missing)} edited photo(s) have no original with the same file "
                              f"name in {before} (e.g. {', '.join(missing[:3])})")
            if multiple:
                errors.append(f"Edit LoRA: {len(multiple)} edited photo(s) match more than one original (e.g. "
                              f"{', '.join(multiple[:3])}) - keep one original per edited photo, with the same "
                              "file name" + (" (extra pictures go in their own folder: pick The photo + extra "
                              "pictures)" if getattr(desc, "edit_references", 1) > 1 else ""))
            uncaptioned, shapes = pair_problems(folder, before, ext)
            if uncaptioned:
                errors.append(f"Edit LoRA: {len(uncaptioned)} edited photo(s) have no caption (e.g. "
                              f"{', '.join(uncaptioned[:3])}) - type the edit and press Write captions")
            if shapes:
                errors.append(f"Edit LoRA: {len(shapes)} edited photo(s) have a different crop or shape from their "
                              f"original (e.g. {', '.join(shapes[:3])}) - export both at the same crop")
        if ref and not os.path.isfile(ref):
            errors.append(f"Edit LoRA test photo for previews does not exist: {ref}")
        if edit_extras_on(desc, inputs):
            xdir = _s(inputs.get("FAMILY_EDIT_EXTRAS_DIR"))
            most = desc.edit_references - 1
            if not xdir or not os.path.isdir(xdir):
                errors.append("Edit LoRA with extra pictures: set the Extra pictures folder (Training tab, Edit pairs)")
            elif os.path.isdir(folder):
                found, orphans, misnamed = edit_extras(folder, xdir, test_photo=ref)
                over = [p for p, xs in found.items() if len(xs) > most]
                if not found:
                    errors.append(f"Edit LoRA: no extra pictures in {xdir} belong to an edited photo - name them "
                                  "after it: photo_1.png, photo_2.png ... for photo.png")
                if over:
                    errors.append(f"Edit LoRA: {len(over)} photo(s) have more than {most} extra pictures (e.g. "
                                  f"{', '.join(over[:3])}) - {desc.display_name} takes up to {most} per photo")
                if misnamed:
                    errors.append(f"Edit LoRA: {len(misnamed)} extra picture(s) are named exactly as a photo (e.g. "
                                  f"{', '.join(misnamed[:3])}) - add _1, _2 ... (photo_1.png for photo.png)")
                if orphans:
                    errors.append(f"Edit LoRA: {len(orphans)} extra picture(s) belong to no edited photo (e.g. "
                                  f"{', '.join(orphans[:3])}) - name each after its photo: photo_1.png for photo.png")
    if slider_on(desc, inputs, "pairs"):
        other = _s(inputs.get("FAMILY_SLIDER_DIR"))
        _ex = PAIR_EXTS | ({".mp4"} if "clip" in desc.media else set())    # H3: clip pairs too
        if not other or not os.path.isdir(other):
            errors.append("Slider: set the -1 end folder (Training tab, Slider)")
        elif os.path.isdir(folder):
            missing, multiple, _ = pairs(folder, other, _ex)
            if missing:
                errors.append(f"Slider: {len(missing)} +1 photo(s) have no -1 photo with the same file name in "
                              f"{other} (e.g. {', '.join(missing[:3])})")
            if multiple:
                errors.append(f"Slider: {len(multiple)} +1 photo(s) match more than one -1 photo (e.g. "
                              f"{', '.join(multiple[:3])}) - keep one per photo, with the same file name")
            uncaptioned, shapes = pair_problems(folder, other, ext, _ex)
            if uncaptioned:
                errors.append(f"Slider: {len(uncaptioned)} photo(s) have no caption (e.g. "
                              f"{', '.join(uncaptioned[:3])}) - type what both ends share and press Write "
                              f"captions")
            if shapes:
                errors.append(f"Slider: {len(shapes)} photo(s) have a different crop or shape at the two ends "
                              f"(e.g. {', '.join(shapes[:3])}) - use the same framing for both")
    if slider_on(desc, inputs, "prompts"):
        for k, what in (("FAMILY_SLIDER_BASE", "what the picture is"), ("FAMILY_SLIDER_POS", "what the +1 end "
                        "adds"), ("FAMILY_SLIDER_NEG", "what the -1 end adds")):
            if not _s(inputs.get(k)):
                errors.append(f"Slider from prompts: fill in {what}")
        try:
            if float(inputs.get("FAMILY_SLIDER_GUIDANCE")) <= 0:
                raise ValueError
        except (TypeError, ValueError):
            errors.append("Slider push strength must be a number above 0")
        if _s(inputs.get("FAMILY_SLIDER_ANCHORS")):
            try:
                if float(_s(inputs.get("FAMILY_SLIDER_ANCHOR_WEIGHT")) or "1") <= 0:
                    raise ValueError
            except (TypeError, ValueError):
                errors.append("Slider anchor strength must be a number above 0")
    need = [f for f in desc.model_files if f.required]
    if desc.training_adapter and inputs.get("FAMILY_TRAINING_ADAPTER", True):
        need += [f for f in desc.model_files if f.pref_key == desc.training_adapter]
    for f in need:
        path = (inputs.get("models") or {}).get(f.pref_key, "")
        if not path:
            errors.append(f"{f.label} path is empty (set it on the Preferences tab)")
        elif not os.path.exists(path):
            errors.append(f"{f.label} file does not exist: {path}")
    return errors


# ---------------------------------------------------------------------------------------------------- commands
def _media_count(folder):
    """Training items (photos, clips, songs) in a folder."""
    from fizgig.dataset.image_dataset import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
    exts = {e.lower() for e in (*IMAGE_EXTENSIONS, *VIDEO_EXTENSIONS, *AUDIO_EXTENSIONS)}
    try:
        from fizgig.dataset.image_dataset import superseded_stems
        gone = superseded_stems(folder)
        return sum(1 for n in os.listdir(folder) if os.path.splitext(n)[1].lower() in exts and not is_mask_file(n)
                   and os.path.splitext(n)[0] not in gone)
    except OSError:
        return 0


# Folders Fizgig itself makes inside a training folder: never trained on as sub-folders. Image Prep's Keep them safe
# (originals, then originals_2, _3... on later runs; crop tag trimming backs captions up there too), Exclude by look,
# and the desktop's Remove. Matched in any case.
OWN_SUBFOLDERS = {"excluded_by_look", "originals", "removed", "skipped", "fizgig_detail_crops", "detail_masters",
                  "_fizgig_holdout", "watermarks", "removed_watermarks"}
# Image Prep's outputs (resized copies, close-ups): always trained, even with Include sub-folders off; a picture with
# a copy in resized/ trains from that copy only (the full-size one beside it is left out - no duplicates).
PREP_OUTPUTS = ("resized", "crops")
_OWN_NUMBERED = re.compile(r"originals(_\d+)?", re.IGNORECASE)


def is_own_subfolder(name):
    """A folder Fizgig made inside a training folder (originals, originals_2, excluded_by_look, removed)."""
    n = os.path.basename(str(name).rstrip("\\/")).lower()
    return n in OWN_SUBFOLDERS or bool(_OWN_NUMBERED.fullmatch(n))


def subfolders_on(desc, st):
    """Include sub-folders (the Start tab tick under the training folder, off by default): a plain LoRA or a fine-tune - not with
    Subjects 2-4, DOP or Fizgig LoRA Isolation (one folder per subject), nor an edit or a slider (paired files)."""
    return bool(st.get("subfolders")) and not (st.get("multiconcept") or dop_on(desc, st) or multi_person_on(desc, st)
                                               or edit_on(desc, st) or slider_on(desc, st))


def subfolders(folder, skip=(), skipped=None):
    """[(relative path with "/", folder)] of every sub-folder at any depth holding training items (photos, clips,
    songs), sorted: Fizgig's own (originals, originals_2..., excluded_by_look, removed), hidden ones, and any folder in
    `skip` (the output, cache or regularisation folder when it sits inside), with everything under them, are left out.
    skipped: a list that gets the relative paths of the Fizgig folders left out (for the run's log)."""
    if not folder or not os.path.isdir(folder):
        return []
    norm = lambda f: os.path.normcase(os.path.abspath(f)).rstrip("\\/")
    skip = {norm(f) for f in skip if f}
    out = []
    for root, dirs, _files in os.walk(folder):
        if skipped is not None:
            skipped += sorted(os.path.relpath(os.path.join(root, d), folder).replace("\\", "/")
                              for d in dirs if not d.startswith(".") and is_own_subfolder(d))
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not is_own_subfolder(d)
                         and norm(os.path.join(root, d)) not in skip)
        if norm(root) != norm(folder) and _media_count(root):
            out.append((os.path.relpath(root, folder).replace("\\", "/"), root))
    return out


def prep_subfolders(folder):
    """[(name, folder)] of Image Prep's outputs (resized, crops) directly inside folder that hold pictures."""
    out = []
    for n in PREP_OUTPUTS:
        d = os.path.join(folder, n) if folder else ""
        if d and os.path.isdir(d) and _media_count(d):
            out.append((n, d))
    return out


def run_subfolders(desc, st, skipped=None):
    """The run's sub-folders (subfolders, when the tick is on and applies; else Image Prep's resized/ and crops/), then
    its detail crops folder for the size it trains at (detail_crops_on)."""
    if not subfolders_on(desc, st):
        subs = [] if (edit_on(desc, st) or slider_on(desc, st)) else prep_subfolders(_s(st.get("image_folder")))
    else:
        subs = subfolders(_s(st.get("image_folder")), (_s(st.get("LORA_OUTPUT_DIR")), _s(st.get("cache_root")),
                                                       reg_folder(desc, st)), skipped)
    return subs + detail_crop_folders(desc, st)


def item_prefix(rel):
    """A sub-folder's item prefix in the dataset TOML (its key in the per-image loss and the auto-recaption triggers).
    Detail crops share one for every size, so a crop keeps one loss history through Start at a smaller size and maps
    to the folder of the size the run trains at."""
    return "fizgig_detail_crops/" if rel.split("/")[0] == "fizgig_detail_crops" else rel + "/"


def detail_crops_on(desc, st):
    """The training folder is switched to Detail crops (Image Prep) and this run can take them: a standard LoRA of a
    family with the ability (not an edit, a slider, a fine-tune or Fizgig LoRA Isolation)."""
    from fizgig.dataset import detail_crops
    folder = _s(st.get("image_folder"))
    if not (desc.detail_crops and folder and detail_crops.is_on(folder)):
        return False
    return not (edit_on(desc, st) or slider_on(desc, st) or ft_on(desc, st) or multi_person_on(desc, st))


def detail_crop_folders(desc, st):
    """[(relative path, folder)] of the detail crops for the size this dataset trains at (st's megapixels)."""
    if not detail_crops_on(desc, st):
        return []
    from fizgig.dataset import detail_crops
    try:
        mp = float(st.get("megapixels") or st.get("DATASET_MEGAPIXELS") or 0)
    except (TypeError, ValueError):
        return []
    if mp <= 0:
        return []
    d = detail_crops.size_dir(_s(st.get("image_folder")), mp)
    try:
        os.makedirs(d, exist_ok=True)            # a size not made yet: the Detail crops stage fills it before caching
    except OSError:
        pass
    return [(f"{detail_crops.DIR}/{detail_crops.size_name(mp)}", d)]


def detail_crop_sizes(desc, inputs):
    """The sizes a run's detail crops are made at: its Target Megapixels, and Start at a smaller size's."""
    if not detail_crops_on(desc, inputs):
        return []
    try:
        out = [float(inputs.get("megapixels"))]
    except (TypeError, ValueError):
        return []
    smp = stage_mp(desc, inputs)
    return out + ([smp] if smp else [])


def detail_crops_captioner(inputs):
    """The Captions tab's model for detail crop captions, as the caption worker's config, or None: its pick
    (recaption_with: a registry captioner, or JTP-3), else Qwen3-VL from the captioner file."""
    rw = inputs.get("recaption_with") or {}
    if isinstance(rw, dict) and (rw.get("backend") == "tagger" or (rw.get("captioner") and rw.get("captioner") != "qwen3vl")):
        return rw
    if isinstance(rw, dict) and rw.get("captioner") == "qwen3vl" and (rw.get("files") or {}).get("path"):
        return rw
    cap = _s((rw.get("files") or {}).get("path") if isinstance(rw, dict) else "") or _s(
        rw.get("text_encoder") if isinstance(rw, dict) else "") or _s(inputs.get("captioner"))
    return {"captioner": "qwen3vl", "files": {"path": cap}} if cap and os.path.isfile(cap) else None


def detail_crops_problem(desc, inputs):
    """Detail crops that still need captions, with no captioner to write them: why it can't start, or ""."""
    from fizgig.dataset import detail_crops
    from fizgig.dataset.crop_captions import find_caption
    if detail_crops_captioner(inputs):
        return ""
    folder, ext = _s(inputs.get("image_folder")), _s(inputs.get("caption_ext")) or ".txt"
    mps = detail_crop_sizes(desc, inputs)
    if not mps:
        return ""
    gone = detail_crops.deleted(folder, ext=ext, apply=False)    # a crop you deleted needs no caption
    copy = detail_crops.copy_settings(folder) is not None        # Image Prep's Copy the caption: the picture's
    for mp in mps:                       # each size the run trains at is captioned from its own crop
        d = detail_crops.size_dir(folder, mp)
        have = {os.path.splitext(n)[0] for n in os.listdir(d) if n.endswith(ext)} if os.path.isdir(d) else set()
        for n in detail_crops.pictures(folder):
            stem = os.path.splitext(n)[0]
            if stem in have or stem in gone:
                continue
            if copy and find_caption(os.path.join(detail_crops.picture_dir(folder, n), n), ext):
                continue
            return ("Detail crops need captions at the size this run trains at, written by the captioner: pick a "
                    "model on the Captions tab or set the Krea 2 text encoder in Preferences, tick \"Copy the "
                    "picture's caption to its crops\" in Image Prep, or switch Detail crops off for this folder.")
    return ""


def _missing_picks(desc, st, picked):
    """The picked training images (names, or "sub/name" for a sub-folder pick) not found in this run's folder(s)."""
    from fizgig.training.val_pick import resolve_picked
    folder = _s(st.get("image_folder"))
    if not picked or not folder or not os.path.isdir(folder):
        return []
    keys = [n for n in os.listdir(folder) if os.path.isfile(os.path.join(folder, n))]
    for rel, f in run_subfolders(desc, st):
        keys += [f"{rel}/{n}" for n in os.listdir(f) if os.path.isfile(os.path.join(f, n))]
    return resolve_picked(picked, keys)[1]


def stale_validation_picks(desc, st):
    """The Check button's warning when picked validation images aren't in this run's training folder(s) (an old pick
    from another dataset: the run then quietly uses its automatic pick), or ""."""
    from fizgig.training.val_pick import picked_list
    picked = picked_list(st.get("VALIDATION_PICKED"))
    missing = _missing_picks(desc, st, picked)
    if not missing:
        return ""
    n = len(missing)
    return (f"{n} of your {len(picked)} picked validation image{'s' if len(picked) != 1 else ''} "
            f"{'is' if n == 1 else 'are'} not in this training folder (e.g. {missing[0]}) - probably a pick from "
            "another dataset. Re-pick them under Your images to check, or the run skips "
            + ("it." if n < len(picked) else "them and uses its automatic pick."))


def stale_likeness_picks(desc, st):
    """The Check button's warning when the Samples tab's Likeness picks (SAMPLE_PAIRS) name images that aren't in this
    run's training folder(s): those previews go unscored. "" when all are there."""
    from fizgig.web.sample_pairs import dataset_rel, parse
    picked = [dataset_rel(p["image"]) for p in parse(st.get("pairs") or st.get("SAMPLE_PAIRS"))]   # the plan: "pairs"
    missing = _missing_picks(desc, st, picked)
    if not missing:
        return ""
    n = len(missing)
    return (f"{n} of your {len(picked)} Likeness pick{'s' if len(picked) != 1 else ''} on the Samples tab "
            f"{'is' if n == 1 else 'are'} not in this training folder (e.g. {missing[0]}) - probably from another "
            f"dataset. Re-pick {'it' if n == 1 else 'them'}, or {'that preview goes' if n == 1 else 'those previews go'}"
            " unscored.")


def own_skipped_line(desc, st):
    """The run log's one line naming the Fizgig folders the sub-folder tick left out, or "" (none, or tick off)."""
    skipped = []
    run_subfolders(desc, st, skipped)
    if detail_crops_on(desc, st):                # its detail crops train (as their own block): not "left out"
        skipped = [s for s in skipped if s.split("/")[0] != "fizgig_detail_crops"]
    if not skipped:
        return ""
    return "[sub-folders] Not trained (Fizgig's own folders): " + ", ".join(skipped[:6]) + (
        f" and {len(skipped) - 6} more" if len(skipped) > 6 else "")


def _balance_repeats(folders):
    """Multi Concept's balance: each folder repeated so its items come to about the largest folder's."""
    counts = {f: _media_count(f) for f in folders}
    top = max(counts.values() or [0])
    return {f: max(1, round(top / c)) for f, c in counts.items() if c}


FOLDER_REPEAT_CAP = 20


def _folder_key(rel):
    """A folder's key in FOLDER_OPTS: the relative path with '/', or "" for the training folder itself."""
    return str(rel or "").replace("\\", "/").strip("/")


def folder_opts_of(st):
    """The form's FOLDER_OPTS (or launch inputs' folder_opts): {rel: {weight, repeats}}."""
    raw = st.get("folder_opts")
    if raw is None:
        raw = st.get("FOLDER_OPTS")
    if not isinstance(raw, dict):
        return {}
    out = {}
    for rel, opt in raw.items():
        if isinstance(opt, dict):
            out[_folder_key(rel)] = opt
    return out


def folder_rows(desc, st):
    """[(rel, path, count)] of folders that become dataset blocks when Include sub-folders is on."""
    # the form's values use TRAIN_SUBFOLDERS; launch inputs use subfolders
    if "subfolders" not in st:
        st = {**st, "subfolders": bool(st.get("TRAIN_SUBFOLDERS"))}
    if not subfolders_on(desc, st):
        return []
    folder = _s(st.get("image_folder"))
    rows = []
    top = _media_count(folder) if folder else 0
    if top:
        rows.append(("", folder, top))
    for rel, f in run_subfolders(desc, st):
        n = _media_count(f)
        if n:
            rows.append((_folder_key(rel), f, n))
    return rows


def parse_folder_weight(opt):
    """(weight, error). Missing or blank is 1.0. 0, negative, or not a number is an error."""
    if not isinstance(opt, dict) or opt.get("weight") in (None, ""):
        return 1.0, ""
    try:
        w = float(opt.get("weight"))
    except (TypeError, ValueError):
        return None, "must be a number above 0 (0.5 trains at half weight)"
    if not math.isfinite(w) or w <= 0:
        return None, "must be a number above 0 (0.5 trains at half weight); 0 is not allowed"
    return w, ""


def parse_folder_repeats(opt):
    if not isinstance(opt, dict) or opt.get("repeats") in (None, ""):
        return 1
    try:
        r = int(float(opt.get("repeats")))
    except (TypeError, ValueError):
        return 1
    return max(1, r)


def folder_schedule(desc, st):
    """rel -> {path, count, weight, repeats, uncapped, cap_warn, error} for each training folder."""
    opts = folder_opts_of(st)
    rows = folder_rows(desc, st)
    bal = st.get("folder_balance")
    if bal is None:
        bal = st.get("FOLDER_BALANCE")
    balance = bool(bal)
    top = max((n for _r, _f, n in rows), default=0)
    out = {}
    for rel, path, n in rows:
        opt = opts.get(rel, {})
        w, err = parse_folder_weight(opt)
        if balance and n:
            raw = max(1, round(top / n))
            reps = min(FOLDER_REPEAT_CAP, raw)
            cap_warn = raw > FOLDER_REPEAT_CAP
        else:
            reps = parse_folder_repeats(opt)
            raw, cap_warn = reps, False
        out[rel] = {"path": path, "count": n, "weight": 1.0 if err else w, "repeats": reps,
                    "uncapped": raw, "cap_warn": cap_warn, "error": err}
    return out


def folder_problems(desc, st):
    """Start refusals for a folder weight of 0, a negative weight, or a weight that is not a number."""
    out = []
    for rel, info in folder_schedule(desc, st).items():
        if info["error"]:
            name = rel or "the training folder"
            out.append(f"Folder weight for {name} {info['error']}.")
    return out


def _append_folder_training(lines, rel, sched, concept_reps=1):
    """num_repeats and loss_weight for one dataset block, omitted when they are the defaults (1)."""
    sched = sched or {}
    if rel in sched:
        info = sched[rel]
        reps = info.get("repeats") or 1
        w = 1.0 if info.get("error") else info.get("weight", 1.0)
    else:
        reps, w = concept_reps or 1, 1.0
    if reps > 1:
        lines.append(f"num_repeats = {reps}")
    if w != 1:
        lines.append(f"loss_weight = {w:g}")



def dataset_media(folder, include_subfolders=False):
    """The media kinds in a training folder: {"photo", "clip", "voice"} (the dataset layer's extensions).

    With `include_subfolders`: the media kinds in the sub-folders the dataset trains on (the TRAIN_SUBFOLDERS tick),
    so a folder that holds its clips only under a sub-folder is still seen as mixed - the UI row for the clip size
    doesn't vanish just because the clips sit one level down."""
    from fizgig.dataset.image_dataset import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
    kinds = set()
    try:
        names = os.listdir(folder) if folder and os.path.isdir(folder) else []
    except OSError:
        names = []
    img, vid, aud = ({e.lower() for e in x} for x in (IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, AUDIO_EXTENSIONS))
    for n in names:
        ext = os.path.splitext(n)[1].lower()
        if is_mask_file(n):
            continue
        kinds |= {"photo"} if ext in img else {"clip"} if ext in vid else {"voice"} if ext in aud else set()
    if include_subfolders:
        for _rel, f in subfolders(folder):
            kinds |= dataset_media(f)                 # subfolders() already goes to every depth
    return kinds


def option_applies(opt, media, values=None, options=(), finetune=None):
    """Whether a FamilyOption is live for a dataset with these media kinds: a clip-only option without clips, or a
    mixed-dataset one on a dataset that is not mixed, is neither shown nor sent (#136: a retired category restored
    from a mixed run must not reach a photo-only run)."""
    if opt.show_if_media and opt.show_if_media not in media:
        return False
    if finetune is not None and opt.mode and (opt.mode == "finetune") != bool(finetune):
        return False
    if opt.mixed_only and not ("voice" in media and media & {"photo", "clip"}):
        return False
    if opt.requires and values is not None:
        key, eq, want = opt.requires.partition("=")
        have = values.get(key, "")
        if eq:
            o = next((x for x in options if x.key == key), None)
            if (o.pick(have) if o is not None else have) != (o.pick(want) if o is not None else want):
                return False
        elif str(have) not in ("1", "True", "true"):
            return False
    return True


def option_tokens(desc, inputs, missing=None):
    """(trainer args, cache --aux args) from the family's FamilyOption values (inputs["FAMILY_OPTIONS"]: key ->
    value; an unset key takes the option's default). "pref:KEY" becomes that Preferences file's path; `missing`
    (a list) collects (pref key, option) for every such file that is not set or not on disk."""
    vals = inputs.get("FAMILY_OPTIONS") or {}
    if multi_person_on(desc, inputs):   # checks that can't run beside Fizgig LoRA Isolation (H3 reference distillation)
        vals = {**vals, **{o.key: "" for o in desc.options if getattr(o, "isolation_off", False)}}
    if batch_size(desc, inputs) > 1:    # checks that read one picture a step (H3 reference distillation)
        vals = {**vals, **{o.key: "" for o in desc.options if getattr(o, "batch_off", False)}}
    models = inputs.get("models") or {}

    def path(v):
        """'pref:KEY' -> the file; 'pref:KEY[OPT=LABEL|OPT2=1->ALT]' -> ALT's file when any condition holds."""
        if not v.startswith("pref:"):
            return v
        key, _, cond = v[5:].partition("[")
        if cond:
            tests, _, alt = cond.rstrip("]").partition("->")
            for t in tests.split("|"):
                ok, _, want = t.partition("=")
                o = next((x for x in desc.options if x.key == ok), None)
                have = vals.get(ok, o.default if o else "")
                if o is not None and o.kind == "choice":
                    have, want = o.pick(have), o.pick(want)
                if str(have) == want or (want == "1" and str(have) in ("True", "true")):
                    key = alt
                    break
        p = models.get(key, "")
        if missing is not None and (not p or not os.path.exists(p)):
            missing.append((key, cur[0]))
        return p

    train, aux = [], []
    cur = [None]                        # the option being resolved (for `missing`)
    media = dataset_media(_s(inputs.get("image_folder")))
    for opt in desc.options:
        if not option_applies(opt, media, vals, desc.options, finetune=ft_on(desc, inputs)):
            continue
        if opt.key in ("KREA2_BACKGROUND_KEPT", "MOSS_BACKGROUND_KEPT", "ANIMA_BACKGROUND_KEPT", "ZIMAGE_BACKGROUND_KEPT", "QWEN_BACKGROUND_KEPT", "KLEIN_BACKGROUND_KEPT", "FLUX3_BACKGROUND_KEPT", "FIBO2_BACKGROUND_KEPT", "MINIMAX_IMAGE_BACKGROUND_KEPT") and (not masked_on(desc, inputs) or slider_on(desc, inputs)
                                                   or edit_on(desc, inputs) or ft_on(desc, inputs)):
            continue
        if opt.key == "KREA2_NATIVE_GQA" and (slider_on(desc, inputs) or edit_on(desc, inputs) or ft_on(desc, inputs)):
            continue
        cur[0] = opt
        for tok in opt.resolve(vals.get(opt.key, opt.default)):
            if tok.startswith("aux:"):
                k, _, v = tok[4:].partition("=")
                aux += ["--aux", f"{k}={path(v)}"]
            elif tok.startswith("--"):
                k, eq, v = tok.partition("=")
                train += [k, path(v)] if eq else [k]
            else:
                k, _, v = tok.partition("=")
                train += ["--family_option", f"{k}={path(v)}"]
    return train, aux


def _dedupe_flags(cmd):
    """A flag an option sets (--dit, --training_adapter) replaces the one the generic builder put earlier: the last
    occurrence of a valued flag wins and the earlier pair goes."""
    valued = {"--dit", "--training_adapter", "--train_blocks", "--ema_decay", "--optimizer_type"}
    out, seen = [], set()
    i = len(cmd) - 1
    while i >= 0:
        tok = cmd[i]
        if i > 0 and cmd[i - 1] in valued:
            if cmd[i - 1] not in seen:
                out += [tok, cmd[i - 1]]
                seen.add(cmd[i - 1])
            i -= 2
            continue
        out.append(tok)
        i -= 1
    return out[::-1]


def cache_command(desc, inputs, stage, config=""):
    """families/cache.py: latents with the family's VAE, text with its text encoder (config: another dataset TOML,
    Start at a smaller size's)."""
    model = _model(inputs, desc, "vae" if stage == "latents" else "text_encoder")
    cmd = [inputs["python"], os.path.join(inputs["repo_dir"], desc.cache_script), "--family", desc.key,
           "--stage", stage, "--dataset_config", config or inputs["DATASET_CONFIG"], "--model", model]
    cmd += option_tokens(desc, inputs)[1]
    cmd += _balance_flags(inputs)
    # latents: validated against the current bucket; text: against the caption it was encoded from (an edited
    # caption is encoded again)
    cmd.append("--skip_existing")
    if inputs.get("_holdout_file") and not config:
        cmd.append("--holdout_cache")   # the validation hold-out's pictures, cached on their own for validation
    if slider_on(desc, inputs, "pairs"):
        cmd.append("--slider")          # the control folder is the -1 end: its latents, captions encoded plainly
    return cmd


def _state_flags(st):
    """Save-state flags. Keep-N is clamped to >= 1 here as well as in the trainer: a blank or zero box must never
    reach a prune that would take the state just written with it."""
    flags = []
    if st.get("SAVE_STATE", True):
        flags.append("--save_state")
    if st.get("SAVE_STATE_ON_TRAIN_END", True):
        flags.append("--save_state_on_train_end")
    if flags:
        try:
            keep_n = max(1, int(str(st.get("KEEP_LAST_N_STATES", 2)).strip()))
        except (TypeError, ValueError):
            keep_n = 2
        flags += ["--keep_last_n_states", str(keep_n)]
    return flags


# Reclaim VRAM (training/vram_reclaim.py): app-wide, in Preferences > Training memory (prefs.json). pref key ->
# (trainer flag, default, type). auto_reclaim_vram is "1"/"0" like the other Preferences ticks.
RECLAIM_PREF_DEFAULTS = {"auto_reclaim_vram": "1", "reclaim_slowdown": "1.5", "reclaim_slow_steps": "20",
                         "reclaim_warmup_steps": "50", "reclaim_min_free_gb": "0.1", "reclaim_cooldown": "200",
                         "reclaim_max_tries": "3", "send_only_block_swap": "1", "send_only_force": "0", "pin_block_swap": "0",
                         "vram_margin_gb": "0.3", "background_loading": "1"}
RECLAIM_SETTINGS = (
    ("reclaim_slowdown", "--reclaim_slowdown", 1.5, float),
    ("reclaim_slow_steps", "--reclaim_slow_steps", 20, int),
    ("reclaim_warmup_steps", "--reclaim_warmup_steps", 50, int),
    ("reclaim_min_free_gb", "--reclaim_min_free_gb", 0.1, float),
    ("reclaim_cooldown", "--reclaim_cooldown", 200, int),
    ("reclaim_max_tries", "--reclaim_max_tries", 3, int),
)
# the training form's old keys for these (before they moved to Preferences): a saved run or preset that still
# has them loads as before, and they are ignored - Preferences decide
LEGACY_RECLAIM_KEYS = ("AUTO_RECLAIM_VRAM", "RECLAIM_SLOWDOWN", "RECLAIM_SLOW_STEPS", "RECLAIM_WARMUP_STEPS",
                       "RECLAIM_MIN_FREE_GB", "RECLAIM_COOLDOWN", "RECLAIM_MAX_TRIES")


def clean_reclaim_prefs(changes):
    """A Preferences change as stored: the tick as "1"/"0", each number checked (above 0; a blank box = its
    default; an int box takes 20.0 as 20). Other keys pass through. ValueError for text that isn't a number."""
    ch = dict(changes)
    for tick in ("auto_reclaim_vram", "send_only_block_swap", "send_only_force", "background_loading", "pin_block_swap"):
        if tick in ch:
            ch[tick] = "1" if ch[tick] in (True, "1", 1, "true", "True") else "0"
    if "vram_margin_gb" in ch:                 # the Auto plan's safety margin: 0 to 8 GiB, blank = default
        raw = str(ch["vram_margin_gb"] if ch["vram_margin_gb"] is not None else "").strip()
        if not raw:
            ch["vram_margin_gb"] = RECLAIM_PREF_DEFAULTS["vram_margin_gb"]
        else:
            try:
                n = float(raw)
            except ValueError:
                raise ValueError(f"{raw!r} isn't a number.")
            if not 0 <= n <= 8:
                raise ValueError("Please enter a number of GB from 0 to 8.")
            ch["vram_margin_gb"] = f"{n:g}"
    for key, _flag, dflt, typ in RECLAIM_SETTINGS:
        if key not in ch:
            continue
        raw = str(ch[key] if ch[key] is not None else "").strip()
        if not raw:
            ch[key] = f"{dflt:g}" if typ is float else str(dflt)
            continue
        try:
            n = typ(float(raw))
        except ValueError:
            raise ValueError(f"{raw!r} isn't a number.")
        if n <= 0:
            raise ValueError("Please enter a number above 0.")
        ch[key] = f"{n:g}" if typ is float else str(n)
    return ch


def reclaim_on(prefs):
    v = (prefs or {}).get("auto_reclaim_vram", "1")
    return not (v is False or str(v).strip().lower() in ("false", "0", "off", "no"))


def send_only_flags(prefs):
    """Preferences > Training memory > "Faster block swap (send-only)": on unless switched off (the trainer's
    --send_only_swap defaults on, so only the off switch is passed). On, it still stands down for a run where it
    won't help (families/train.py send_only_wont_help) unless "Even when it won't help" is ticked (--send_only_force)."""
    def tick(key, dflt):
        v = (prefs or {}).get(key, dflt)
        return not (v is False or str(v).strip().lower() in ("false", "0", "off", "no", ""))
    if not tick("send_only_block_swap", "1"):
        return ["--no-send_only_swap"]
    return ["--send_only_force"] if tick("send_only_force", "0") else []


def background_loading_flags(prefs):
    """Preferences > Training memory > "Background loading": on unless switched off (the trainer's
    --background_loading defaults on, so only the off switch is passed)."""
    v = (prefs or {}).get("background_loading", "1")
    off = v is False or str(v).strip().lower() in ("false", "0", "off", "no")
    return ["--no-background_loading"] if off else []


def vram_margin_flags(prefs):
    """Preferences > Training memory > "Safety margin": the GiB the Auto plan leaves free (the trainer's default
    is not passed)."""
    from fizgig.families.vram_plan import DEFAULT_MARGIN_GB, margin
    m = margin((prefs or {}).get("vram_margin_gb", DEFAULT_MARGIN_GB))
    return [] if abs(m - DEFAULT_MARGIN_GB) < 1e-9 else ["--vram_margin_gb", f"{m:g}"]


def reclaim_flags(prefs):
    """The trainer's reclaim flags from Preferences: on unless switched off; thresholds only when they differ from
    the trainer's defaults (a blank or unreadable box keeps the default)."""
    prefs = prefs or {}
    if not reclaim_on(prefs):
        return ["--no-auto_reclaim_vram"]
    out = []
    for key, flag, dflt, typ in RECLAIM_SETTINGS:
        raw = str(prefs.get(key, "") or "").strip().split(" ")[0]
        try:
            v = typ(float(raw)) if raw else dflt
        except ValueError:
            v = dflt
        if v > 0 and v != dflt:
            out += [flag, f"{v:g}" if typ is float else str(v)]
    return out


def train_command(desc, inputs, plan):
    """families/train.py. Model paths from the description's roles, training settings from the run's settings,
    previews from the sample settings. Preview prompt files and console lines go into `plan`."""
    st = inputs
    cmd = [st["python"], os.path.join(st["repo_dir"], desc.train_script), "--family", desc.key,
           "--dit", _model(st, desc, "dit"),
           "--dataset_config", st["DATASET_CONFIG"],
           "--output_dir", st["LORA_OUTPUT_DIR"], "--output_name", st["LORA_NAME"],
           "--network_dim", str(st["NETWORK_DIM"]), "--network_alpha", str(st["NETWORK_ALPHA"]),
           "--learning_rate", str(st["LEARNING_RATE"]), "--max_train_epochs", str(st["MAX_TRAIN_EPOCHS"]),
           "--save_every_n_epochs", str(st["SAVE_EVERY_N_EPOCHS"]), "--seed", str(st["SEED"])]
    cmd += _balance_flags(st)
    # How often to save, switched on (a fine-tune saves at whole rotations)
    later = [_s(st.get(k)) for k in ("SAVE_UNTIL_EPOCH", "SAVE_EVERY_AFTER")] \
        if st.get("SAVE_LATER") and not ft_on(desc, st) else []
    if later and all(x.isdigit() and int(x) > 0 for x in later):     # How often to save, switched on
        cmd += ["--save_until_epoch", later[0], "--save_every_n_epochs_after", later[1]]
    cmd += _state_flags(st)
    if _s(st.get("RESUME_TRAINING")) and not ft_on(desc, st):
        cmd += ["--resume", _s(st["RESUME_TRAINING"])]
    if desc.training_adapter and st.get("FAMILY_TRAINING_ADAPTER", True):
        cmd += ["--training_adapter", (st.get("models") or {}).get(desc.training_adapter, "")]
    ctx = _s(st.get("CONTEXT_LORA_PATH"))
    if ctx and not ft_on(desc, st):         # a fine-tune trains the base itself: there is no LoRA to stack on
        cmd += ["--context_lora_path", ctx,
                "--context_lora_strength", _s(st.get("CONTEXT_LORA_STRENGTH") or "1.0") or "1.0"]
    mp_subs = [x[1] for x in multi_person_subjects(desc, st) if x[1]] if multi_person_on(desc, st) else []
    # Caption dropout is upstream's one share-of-steps setting. --caption_dropout drops the caption for the whole
    # step, so at Batch Size > 1 Fizgig Advanced's cached empty-caption variant carries it instead (each image in the
    # batch rolls its own) - never both
    _cd = _cd_share(st.get("CAPTION_DROPOUT"))
    if _cd > 0 and desc.caption_dropout and not variant_caption_dropout(st, desc) \
            and not slider_on(desc, st, "prompts"):
        cmd += ["--caption_dropout", f"{_cd:g}"]
    if masked_on(desc, st):
        cmd += ["--masked_training", "--mask_floor", f"{mask_floor(st):g}"]
        if mask_prior(desc, st) and batch_size(desc, st) <= 1:
            cmd += ["--mask_prior", f"{mask_prior(desc, st):g}"]
    if face_weight(desc, st) is not None:
        cmd += ["--face_weight", f"{face_weight(desc, st):g}", "--face_area", dict(FACE_AREA_KEYS).get(str(st.get("FACE_BOOST_AREA") or ""), "head"),
                "--face_cycle", f"{FACE_CYCLE[0]}:{FACE_CYCLE[1]}", "--face_until", f"{FACE_STOP[0]}:{FACE_STOP[1]}"]
    if dop_on(desc, st) or mp_subs:
        trig, cls = dop_rules(st)
        if mp_subs:          # the captions are read fused: DOP swaps "zwxemwoman" for "a woman"
            trig, cls = [s["fused"] for s in mp_subs], [s["phrase"] for s in mp_subs]
        # the tested recipe, always (Peter, 16 Oct 2026: every second step is proven, every step not needed): on half
        # the steps at twice the weight - the same preservation on average, about half the extra time (the weight
        # scales the DOP pass's loss, never the run's learning rate - its gradient joins the step's own)
        every, weight = 2, 1.0
        cmd += ["--dop", "--dop_weight", f"{weight * every:g}", "--dop_every", str(every)]
        if trig:
            cmd += ["--dop_trigger", ", ".join(trig), "--dop_class", ", ".join(cls)]
    best_mode = {"Smoothed training loss": "train", "Fixed validation loss": "validation",
                 "train": "train", "validation": "validation"}.get(str(st.get("BEST_CHECKPOINT_MODE") or "Off"), "off")
    if best_mode != "off" and not ft_on(desc, st) and not slider_on(desc, st, "prompts"):
        from fizgig.training.best_checkpoint import DEFAULT_WINDOW, DEFAULT_COOLDOWN, DEFAULT_MIN_DELTA
        def _best_number(key, default, lo, hi, cast):
            try:
                return cast(max(lo, min(hi, float(st.get(key) or default))))
            except (TypeError, ValueError, OverflowError):
                return cast(default)
        cmd += ["--best_checkpoint_mode", best_mode,
                "--best_checkpoint_window", str(_best_number("BEST_CHECKPOINT_WINDOW", DEFAULT_WINDOW, 2, 8192, int)),
                "--best_checkpoint_cooldown", str(_best_number("BEST_CHECKPOINT_COOLDOWN", DEFAULT_COOLDOWN, 1, 1000000, int)),
                "--best_checkpoint_min_delta",
                str(_best_number("BEST_CHECKPOINT_MIN_DELTA", DEFAULT_MIN_DELTA * 100, 0, 100, float) / 100)]
    else:
        best_mode = "off"
    _val = ((bool(st.get("VALIDATION_LOSS")) and str(st.get("VALIDATION_LOSS")).lower()
             not in ("false", "0", "off")) or best_mode == "validation")
    if _val or st.get("_holdout_file"):     # the validation hold-out (on by default) checks its pictures every epoch
        from fizgig.training.val_pick import picked_list, validation_every_steps
        def _vi(key, dflt):
            m = re.match(r"\d+", str(st.get(key, dflt) or dflt).strip())
            return m.group() if m else dflt
        cmd += ["--validation_loss", "--validation_images", _vi("VALIDATION_IMAGES", "4"),
                "--validation_groups", str(validation_groups(st)),
                "--validation_timesteps", _vi("VALIDATION_TIMESTEPS", "4"),
                "--validation_seed", _vi("VALIDATION_SEED", "42"),
                "--validation_every_steps", str(validation_every_steps(st.get("VALIDATION_EVERY_STEPS")))]
        for name in picked_list(st.get("VALIDATION_PICKED")):     # your own images: the count is not used
            cmd += ["--validation_pick", name]
        if st.get("VALIDATION_EARLY_STOP") and str(st.get("VALIDATION_EARLY_STOP")).lower() not in ("false", "0",
                                                                                                    "off"):
            cmd += ["--validation_early_stop", "--validation_patience",
                    str(max(1, int(_vi("VALIDATION_PATIENCE", "3"))))]
    from fizgig.training.optimizer_me import BOUNDED_ME
    if _s(st.get("OPTIMIZER_TYPE")).lower() in BOUNDED_ME:
        cmd += ["--no-auto_reclaim_vram"]  # only this run; preserve the user's preference
    else:
        cmd += reclaim_flags(st.get("vram_reclaim"))
    cmd += send_only_flags(st.get("vram_reclaim"))
    cmd += vram_margin_flags(st.get("vram_reclaim"))
    cmd += background_loading_flags(st.get("vram_reclaim"))
    if st.get("ADAPTIVE_LR") and desc.adaptive_lr and not ft_on(desc, st):   # a fine-tune trains at its own rate
        cmd += ["--adaptive_lr"]
        if str(st.get("ADAPTIVE_LR_ON_VAL", True)).lower() in ("false", "0", "off"):   # old configs: on
            cmd += ["--adaptive_lr_train_loss"]
    else:
        sched = _s(st.get("LR_SCHEDULER") or "constant") or "constant"
        if sched != "constant":
            cmd += ["--lr_scheduler", sched]
        try:
            if int(float(str(st.get("LR_WARMUP_STEPS", "") or 0))) > 0:
                cmd += ["--lr_warmup_steps", str(int(float(st["LR_WARMUP_STEPS"])))]
        except ValueError:
            pass
    if desc.compiles:
        cb = str(st.get("COMPILE_BLOCKS", "auto") or "auto").lower()
        if cb in ("auto", "on", "off", "outside"):
            cmd += ["--compile_blocks", cb]
    if st.get("keep_checkpointing"):
        cmd += ["--gradient_checkpointing", "on"]
    if batch_auto(desc, st):
        cmd += ["--batch_size_auto"]
    try:
        if int(float(str(st.get("GRADIENT_ACCUMULATION", "") or 1))) > 1:
            cmd += ["--gradient_accumulation_steps", str(int(float(st["GRADIENT_ACCUMULATION"])))]
    except ValueError:
        pass
    try:
        if abs(float(str(st.get("MAX_GRAD_NORM", "") or 1.0)) - 1.0) > 1e-9:
            cmd += ["--max_grad_norm", str(float(st["MAX_GRAD_NORM"]))]
    except ValueError:
        pass
    if len(desc.precisions) > 1:
        chosen_precision = precision_key(desc, st.get("FAMILY_PRECISION"))
        cmd += ["--precision", chosen_precision]
        if chosen_precision == "refined_int4":
            archive = _model(st, desc, "refined_int4_archive")
            if archive:
                cmd += ["--refined_int4_archive", os.path.abspath(archive)]
        elif chosen_precision == "auto" and desc.key == "krea2":
            # Candidate is optional; the trainer resolves Auto on its actual
            # GPU and host when this queued job starts.
            from fizgig.krea2.refined_int4_archive import available_archive
            archive = _model(st, desc, "refined_int4_archive")
            if available_archive(archive):
                cmd += ["--refined_int4_archive", os.path.abspath(archive)]
        if desc.key == "krea2" and chosen_precision in ("auto", "refined_int4") and st.get("refined_on_demand"):
            cmd.append("--refined_int4_on_demand")
        if desc.key == "krea2" and chosen_precision == "auto" and st.get("legacy_krea2_auto_nf4"):
            cmd.append("--legacy_krea2_auto_nf4")
    if ("int8" in desc.precisions and str(st.get("INT8_ROTATED_BACKWARD", False)).lower() in ("true", "1", "on")
            and precision_key(desc, st.get("FAMILY_PRECISION")) in ("int8", "auto")):
        cmd.append("--int8_rotated_backward")     # experimental, opt-in: the trainer uses it only on an INT8 base
    if ft_on(desc, st):
        # the length and cadence in whole rotations; a continuation starts from the paused run's checkpoint
        cmd += ["--finetune", "--ft_rotations", str(_ft_int(st, "FAMILY_FT_ROTATIONS", 10)),
                "--ft_save_every_rotations", str(_ft_int(st, "FAMILY_FT_SAVE_EVERY", 1)),
                "--ft_rotate_every", str(_ft_int(st, "FAMILY_FT_ROTATE_EVERY", 1))]
        if ft_max_parts(st):
            cmd += ["--ft_max_parts", str(ft_max_parts(st))]
        if st.get("FAMILY_FT_FUSED", True):
            cmd.append("--ft_fused_backward")
        cmd += ["--ft_optimizer", ft_optimizer(st)]
        if ft_reg_dir(desc, st):
            cmd += ["--reg_lr_multiplier", f"{_ft_reg_mult(st):g}"]
        cont = st.get("FAMILY_FT_CONTINUE") or {}
        if cont.get("checkpoint"):
            cmd += ["--ft_start_window", str(int(cont.get("start_window", 0))),
                    "--ft_epochs_done", str(int(cont.get("epochs_done", 0)))]
    if lora_reg_dir(desc, st):         # a LoRA's regularisation dataset: its LR share, and how many an epoch uses
        cmd += ["--reg_lr_multiplier", f"{_lora_reg_mult(st):g}",
                "--reg_per_epoch", str(max(1, lora_reg_budget(desc, st)[0]))]
    if st.get("TRAINING_MAPS") and desc.training_maps:     # training/train_maps.py: the Samples tab's Training maps
        cmd += ["--training_maps"]
    # per-image loss watch (families/loss_watch.py): at any Batch Size, each image of a batch keeps its own loss
    lw = (st.get("loss_watch") or {}) if desc.loss_watch else {}
    if multi_person_on(desc, st):    # the side-by-sides are hard on purpose: no verdicts, per-image LR or look warm-up
        lw = {**lw, "detect": False, "per_image_lr": False, "warmup": False}
    watch = [("detect", "--log_per_image_loss"), ("per_image_lr", "--per_image_lr"), ("warmup", "--warmup_look_outliers")]
    # auto-recaption uses only Qwen3-VL (the Krea 2 text encoder / secondary captioning model). The Captions tab's
    # other models never load in a training run, so the memory plans only ever fit around it (fizgig/captioners/).
    can_recaption = bool(st.get("captioner"))
    # multi-person mode reads triggers fused as captions load; a new AI caption is encoded as written, unfused
    can_recaption = can_recaption and not multi_person_on(desc, st)
    if can_recaption:
        watch.append(("recaption", "--auto_recaption"))
    cmd += [flag for key, flag in watch if lw.get(key)]
    if can_recaption and lw.get("recaption"):
        cmd += ["--captioner", st.get("captioner", "")]
        trig = _s(st.get("caption_trigger"))
        if trig and trig.lower() != "trigger_word":
            cmd += ["--trigger_word", trig]      # leads each AI caption, as the Captions tab writes it
        if st.get("recaption_triggers"):         # the other folders' own: {key prefix: trigger word}
            import json as _json
            cmd += ["--recaption_triggers", _json.dumps(st["recaption_triggers"])]
        from fizgig.krea2.caption_text import RECAPTION_DEFAULTS, recaption_instruction
        ovr = st.get("caption_overrides") or {}
        tasks = tuple(st.get("recaption_tasks") or RECAPTION_DEFAULTS)   # Qwen3-VL's instructions
        for key, (flag, task_flag) in zip(tasks, (("--recaption_instruction", "--recaption_task"),
                                                  ("--recaption_instruction_detailed", "--recaption_task_detailed"))):
            label, instr, edited = recaption_instruction(key, ovr, st.get("caption_concept") or "")
            cmd += [flag, instr, task_flag, f'"{label}"' + (" (your edit)" if edited else " (as shipped)")]
    if any(lw.get(key) for key, _ in watch) and "--text_encoder" not in cmd:
        cmd += ["--text_encoder", _model(st, desc, "text_encoder")]   # caption repair re-encodes
    if ("lokr" in desc.network_types and str(st.get("NETWORK_TYPE", "")).startswith("LoKR")
            and not slider_on(desc, st)):        # a slider is always a plain LoRA
        cmd += ["--network_type", "lokr", "--lokr_factor", str(st.get("LOKR_FACTOR", 8))]
    swap = swap_blocks(st.get("blocks_swap"))
    if swap:
        cmd += ["--blocks_to_swap", str(swap)]       # -1: the trainer sizes it for the precision that runs
    if desc.ema_default and _s(st.get("OPTIMIZER_TYPE")).lower() != "prodigyplus":
        ema = str(st.get("FAMILY_EMA", "") or desc.ema_default).split(" ")[0]
        if ema != "Off":
            cmd += ["--ema_decay", ema]
            if not (slider_on(desc, st) or ft_on(desc, st)):
                cpu = str(st.get("FAMILY_EMA_CPU") or "").lower() in ("1", "true", "on", "yes")
                cmd += ["--ema_device", "cpu" if cpu else "gpu"]
    if ft_on(desc, st):
        # Fine-tune > Optimizer is sent as --ft_optimizer above. Do not send the hidden LoRA
        # Optimizer Type (PoLoRA / Muon / …): the engine would ignore it, and the Run card / CLI
        # would still show a LoRA optimizer that is not what trains (#312).
        pass
    elif str(st.get("OPTIMIZER_TYPE", "") or "").strip():
        cmd += ["--optimizer_type", str(st["OPTIMIZER_TYPE"]).strip()]
    if ft_on(desc, st):                    # its optimizers take no args here
        pass
    elif str(st.get("OPTIMIZER_ARGS", "") or "").strip():
        cmd += ["--optimizer_args", str(st["OPTIMIZER_ARGS"]).strip()]
    for key, flag in (("METADATA_TITLE", "--metadata_title"), ("METADATA_AUTHOR", "--metadata_author"),
                      ("METADATA_DESCRIPTION", "--metadata_description"),
                      ("METADATA_LICENSE", "--metadata_license"), ("METADATA_TAGS", "--metadata_tags"),
                      ("METADATA_THUMBNAIL", "--metadata_thumbnail")):
        val = str(st.get(key, "") or "").strip()
        if val:
            cmd += [flag, val]
    trig = _s(st.get("METADATA_TRIGGER_PHRASE")) or _s(st.get("caption_trigger"))
    if mp_subs:
        from fizgig.families import multi_person as _mp
        trig = ", ".join(s["fused"] for s in mp_subs)        # the LoRA answers to the fused words
        if any(s["kind"] == "person" for s in mp_subs):      # the side-by-side pictures' steps (people only)
            cmd += ["--lr_boost", f"{_mp.PREFIX}={_mp.LR_BOOST:g}"]
    if trig and trig.lower() != "trigger_word":
        cmd += ["--metadata_trigger_phrase", trig]
    cmd += _preview_flags(desc, st, plan, cmd)
    if (desc.identity_blocks and st.get("FAMILY_FAST_ID")
            and not (slider_on(desc, st) or edit_on(desc, st) or ft_on(desc, st))):
        cmd += ["--train_blocks", ",".join(desc.identity_blocks)]
    elif desc.train_areas and not (slider_on(desc, st) or ft_on(desc, st)):
        blocks = area_blocks(desc, st)
        if blocks:
            cmd += ["--train_blocks", ",".join(blocks)]
    if desc.train_areas and not ft_on(desc, st):
        cmd += timestep_flags(st)
    cmd += spread_flags(desc, st)
    if slider_on(desc, st):
        if desc.slider_ultra_blocks and st.get("FAMILY_SLIDER_ULTRA"):
            cmd += ["--train_blocks", ",".join(desc.slider_ultra_blocks)]
        if slider_on(desc, st, "prompts"):
            base = _s(st.get("FAMILY_SLIDER_BASE"))
            # the user's own comma, if any; one that starts with "-" goes as a value (_slider_value)
            cmd += ["--slider_prompts", *map(_slider_value, (base, f"{base} {_s(st.get('FAMILY_SLIDER_POS'))}",
                                                              f"{base} {_s(st.get('FAMILY_SLIDER_NEG'))}")),
                    "--slider_guidance", _s(st.get("FAMILY_SLIDER_GUIDANCE")) or f"{desc.slider_guidance:g}"]
            anchors = [a.strip() for a in str(st.get("FAMILY_SLIDER_ANCHORS") or "").splitlines() if a.strip()]
            if anchors:                  # prompts the dial must leave alone (#252)
                cmd += ["--slider_anchors", *map(_slider_value, anchors),
                        "--slider_anchor_weight", _s(st.get("FAMILY_SLIDER_ANCHOR_WEIGHT")) or "1"]
            try:        # the practice pictures (and so the training) at Target Megapixels, a square on the 16 px grid
                side = int((float(st.get("megapixels")) * 1_000_000) ** 0.5) // 16 * 16
                if side >= 256:
                    cmd += ["--slider_bank_res", str(side)]
            except (TypeError, ValueError):
                pass
            for flag, role in (("--text_encoder", "text_encoder"), ("--vae", "vae")):
                if flag not in cmd:          # the practice images and the three prompts need both
                    cmd += [flag, _model(st, desc, role)]
        else:
            cmd.append("--slider_pairs")
    if (desc.key == "krea2" or st.get("_tcr_root")) and "--text_encoder" not in cmd:
        cmd += ["--text_encoder", _model(st, desc, "text_encoder")]  # exact schedule provenance even without previews
    if "--dop" in cmd and "--text_encoder" not in cmd:
        cmd += ["--text_encoder", _model(st, desc, "text_encoder")]   # the swapped captions are encoded at the start
    if desc.options:
        cmd = _dedupe_flags(cmd + option_tokens(desc, st)[0])
    cont = (st.get("FAMILY_FT_CONTINUE") or {}) if ft_on(desc, st) else {}
    if cont.get("checkpoint"):       # after the options: a model option's own --dit (H3's reference base) is what the
        cmd[cmd.index("--dit") + 1] = cont["checkpoint"]     # paused run started from; its checkpoint goes on
    return _dash_values(cmd)


def _preview_flags(desc, st, plan, cmd):
    """The preview flags, and the prompt file they read (added to plan.files)."""
    sm = st.get("samples") or {}
    out = []
    if not sm.get("enabled"):
        return out
    sp = desc.preview_speed()
    speed_path = (st.get("models") or {}).get(sp.pref_key, "") if sp and sp.pref_key else ""
    turbo_steps = None
    if speed_path and os.path.isfile(speed_path):
        dflt = desc.preview_speed_defaults()[1]
        try:
            if desc.samples_turbo_pace:        # H3's row: N steps at M% (the Steps box is the plain-model count)
                ts = float(str(st.get("FAMILY_TURBO_PACE", "") or round(100 * dflt))) / 100.0
                turbo_steps = str(st.get("FAMILY_TURBO_STEPS", "") or "").strip() or str(desc.preview_speed_defaults()[0])
            else:
                ts = float(str(st.get("FAMILY_TURBO_STRENGTH", "") or dflt))
        except ValueError:
            ts = dflt
        if ts > 0:
            out += ["--speed_lora", speed_path]
            if abs(ts - dflt) > 1e-9:
                out += ["--speed_lora_strength", f"{max(0.0, min(2.0, ts)):g}"]
        else:
            turbo_steps = None
            if not desc.samples_turbo_pace:     # strength 0: known to the run, loaded at the first preview that asks
                out += ["--speed_lora", speed_path, "--speed_lora_strength", "0"]
    samples_dir = st.get("samples_dir") or os.path.join(_s(st.get("LORA_OUTPUT_DIR")), "sample")
    prompts = None
    prompt_seeds = []
    if edit_on(desc, st):              # edit previews: the edit instruction, not the Samples-tab prompts
        instr = edit_instructions(st)
        if instr:
            prompts = os.path.join(samples_dir, f"{desc.key}_edit_prompt.txt")
            plan.dirs.append(samples_dir)
            plan.files.append((prompts, "\n".join(instr) + "\n"))
    elif slider_on(desc, st):          # slider previews: the dial on its own picture, not the Samples tab
        own = (st.get("FAMILY_SLIDER_BASE") if slider_on(desc, st, "prompts")
               else st.get("FAMILY_SLIDER_CAPTION"))
        prompts = os.path.join(samples_dir, f"{desc.key}_slider_prompt.txt")
        plan.dirs.append(samples_dir)
        plan.files.append((prompts, (str(own or "").strip() or "a photo") + "\n"))   # the trainer reads the captions
    else:
        from fizgig.families.sample_prompts import prompt_entries
        entries = prompt_entries(sm.get("prompts"), legacy_flags=True)
        lines = [text for text, _ in entries]
        prompt_seeds = [seed for _, seed in entries]
        if multi_person_on(desc, st):            # the previews read the prompts fused, as training reads the captions
            from fizgig.families import multi_person as mp
            rules = [r for _f, s, _w, _x in multi_person_subjects(desc, st) if s for r in s["rules"]]
            lines = [mp.fuse(ln, rules) for ln in lines]
        plan.dirs.append(samples_dir)            # the sample folder exists either way
        if lines or _sample_image(desc, sm):     # a reference alone previews too ('generate from this picture')
            prompts = os.path.join(samples_dir, f"{desc.key}_prompts.txt")
            plan.files.append((prompts, "\n".join(lines) + "\n"))
        if st.get("LORA_NAME"):          # paired likeness (off by default): prompt -> its training image, by the previews
            from fizgig.web import sample_pairs
            side = sample_pairs.sidecar(samples_dir, _s(st.get("LORA_NAME")))
            text = sample_pairs.sidecar_text(sm.get("pairs"), sm.get("prompts") or [], _s(st.get("image_folder")))
            if json.loads(text)["pairs"]:
                plan.files.append((side, text))
            elif os.path.exists(side):    # turned off (or nothing paired): an earlier run's pairings stop scoring
                plan.files.append((side, text))
    every = str(sm.get("every") or "").strip()
    if every.isdigit() and int(every) > 0 and slider_on(desc, st):
        # a slider previews as set; only a cadence longer than the run (a family's long-run default - ACE-Step's 40 -
        # on a 20-epoch slider) would leave it with nothing after its epoch-0 preview: then once per saved checkpoint
        try:
            total = int(float(st.get("MAX_TRAIN_EPOCHS")))
            if int(every) > total:
                every = str(max(1, min(total, int(float(st.get("SAVE_EVERY_N_EPOCHS"))))))
        except (TypeError, ValueError):
            pass
    if prompts and every.isdigit() and int(every) > 0:
        later = [str(sm.get(k) or "").strip() for k in ("until", "after")] if sm.get("later") else []
        if later and all(x.isdigit() and int(x) > 0 for x in later):   # Then preview less often (off = nothing)
            out += ["--sample_until_epoch", later[0], "--sample_every_n_epochs_after", later[1]]
        if any(seed is not None for seed in prompt_seeds):
            out += ["--sample_prompt_seeds", ",".join("" if seed is None else str(seed) for seed in prompt_seeds)]
        out += ["--sample_prompts", prompts, "--sample_every_n_epochs", every,
                "--vae", _model(st, desc, "vae"),
                "--text_encoder", _model(st, desc, "text_encoder"),
                "--sample_width", str(sm.get("width") or "").strip() or str(desc.preview_width),
                "--sample_height", str(sm.get("height") or "").strip() or str(desc.preview_height)]
        if turbo_steps and turbo_steps.isdigit():
            out += ["--sample_steps", turbo_steps]
        if st.get("FAMILY_PREVIEW_SMALL") and getattr(desc, "preview_small_card_option", 0):
            out += ["--preview_small_card_cap", str(desc.preview_small_card_option)]   # the trainer applies it <20 GB
        elif str(sm.get("steps") or "").strip():
            out += ["--sample_steps", str(sm["steps"]).strip()]
        try:
            cfg = float(str(sm.get("cfg") or "").strip() or desc.preview_cfg)
        except ValueError:
            cfg = desc.preview_cfg
        out += ["--sample_cfg_scale", str(cfg)]
        neg = str(sm.get("negative") or "").strip()
        if neg and cfg > 1.0:
            out += ["--sample_negative", neg]
        try:
            out += ["--sample_seed", str(int(str(sm.get("seed")).strip()))]
        except ValueError:
            pass
        if sm.get("at_first"):
            out.append("--sample_at_first")
        strengths = [float(x) for x in (sm.get("strengths") or ()) if 0 < float(x) != 1.0]
        if strengths and not ft_on(desc, st) and not slider_on(desc, st) and not edit_on(desc, st):
            # each preview again at these LoRA strengths (a standard LoRA: a fine-tune has no strength to turn down)
            out += ["--sample_strengths", ",".join(f"{x:g}" for x in strengths)]
        if not edit_on(desc, st) and not slider_on(desc, st) and _sample_image(desc, sm):
            # the Samples tab's picture: seen through the vision path, or edited by every preview prompt
            out += ["--sample_image" if desc.reference_kind == "vision" else "--sample_reference",
                    _sample_image(desc, sm)]
        if edit_on(desc, st):
            ref = _s(st.get("FAMILY_EDIT_REF"))
            if not ref:
                try:
                    ref = pairs(_s(st.get("image_folder")), _s(st.get("FAMILY_EDIT_DIR")))[2] or ""
                except OSError:
                    ref = ""
            if ref:
                # a multi-picture edit previews with the photo's own extras (test.jpg -> test_1, test_2 ... in the
                # Extra pictures folder; the first original's when no test photo is set)
                out += ["--sample_reference", ref, *preview_extras(desc, st, ref)]
        ck = desc.preview_checkpoint()
        if (desc.train_preview_checkpoint and ck and sm.get("checkpoint") and not slider_on(desc, st)
                and not ft_on(desc, st)):      # a fine-tune previews the model it trains, not the Distilled
            path = _s((st.get("models") or {}).get(ck[0].pref_key))
            if path and os.path.exists(path):        # Klein's "Use Distilled model for samples"
                out += ["--preview_checkpoint", path,
                        "--preview_checkpoint_cache", _s(sm.get("checkpoint_cache")) or "auto"]
                if sm.get("int8"):
                    out.append("--preview_int8")
        if (desc.train_preview_checkpoint and ck and ck[1] and sm.get("checkpoint")
                and "--preview_checkpoint" not in out):
            # ticked, but this run previews on its own model (a fine-tune, a slider, no preview file): the boxes hold
            # the checkpoint's Steps and CFG (the tick's follow - Z-Image Turbo's 8 and 1), which render the training
            # model badly; its own come back for them, with its negative once CFG is above 1
            _swap_sample_value(out, "--sample_steps", ck[1].steps, desc.preview_steps)
            if _swap_sample_value(out, "--sample_cfg_scale", ck[1].cfg, desc.preview_cfg) and desc.preview_cfg > 1.0 \
                    and "--sample_negative" not in out:
                neg = _s(sm.get("negative")) or _s(desc.preview_negative)
                if neg:
                    out += ["--sample_negative", neg]
        look = desc.preview_look()
        if look is not None and st.get("FAMILY_PREVIEW_LOOK") and "--preview_checkpoint" not in out:
            # on the training model's previews only; a file still downloading is picked up at a later preview
            out += ["--preview_lora", look_path(desc, st), "--preview_lora_strength", f"{desc.preview_look_strength:g}"]
    return out


def _swap_sample_value(out, flag, was, now) -> bool:
    """The value after `flag` in a command list, replaced by `now` when it is `was` (as a number). True = replaced."""
    try:
        i = out.index(flag)
        if float(out[i + 1]) == float(was) and float(was) != float(now):
            out[i + 1] = f"{now:g}" if isinstance(now, float) else str(now)
            return True
    except (ValueError, IndexError):
        pass
    return False


def look_path(desc, st):
    """Where the preview look LoRA is: its Preferences path when set, else where its download puts it."""
    look = desc.preview_look()
    p = _s((st.get("models") or {}).get(look.pref_key))
    if p:
        return p
    from fizgig.user_data import MODELS_DIR
    return os.path.join(MODELS_DIR, look.local_name or os.path.basename(look.path))


def _sample_image(desc, sm):
    """The Samples tab's reference image, for families whose previews take one (reference_kind), when it exists."""
    ref = _s(sm.get("reference")) if desc.reference_kind else ""
    return ref if ref and os.path.isfile(ref) else ""


# ---------------------------------------------------------------------------------------------------- tag shuffle
TAG_KEYS = ("TAG_SHUFFLE", "TAG_KEEP_FIRST", "TAG_DROPOUT", "TAG_VARIANTS", "TAG_VARIANT_CAP")
TAG_VARIANT_CHOICES = ("2", "4", "8", "16")
TAG_CAP_CHOICES = ("4", "8", "16", "32")      # the most encodings cached per picture (tag_variants.DEFAULT_CAP = 8)


def tag_cap(inputs):
    """Max caption variants per picture: the box's whole number, 2-33 (8 when empty). ValueError for anything else."""
    raw = _s(inputs.get("TAG_VARIANT_CAP")).split(" ")[0]
    c = int(float(raw)) if raw else 8
    if not 2 <= c <= 33:
        raise ValueError("cap")
    return c


def _pct(raw):
    """'10', '10%', '0.5' -> percent as a float; '' / 'Off' -> 0. ValueError for anything else or outside 0-100."""
    t = _s(raw).rstrip("%").strip()
    if not t or t.lower() == "off":
        return 0.0
    v = float(t)
    if not 0 <= v <= 100:
        raise ValueError(t)
    return v


def tags_apply(desc, inputs):
    """Whether this run can use tag shuffle / caption dropout: a family on the shared text cache (not MiniMax H3's own
    or ACE-Step's songs), a standard LoRA or a fine-tune (an edit pair's or slider's captions are encoded otherwise),
    and not Fizgig LoRA Isolation (it reads triggers fused as captions load)."""
    return (getattr(desc, "caption_variants", True) and not edit_on(desc, inputs) and not slider_on(desc, inputs)
            and not multi_person_on(desc, inputs))


def _cd_share(value):
    """A Caption dropout value (upstream's share) as a share of steps, 0..0.5; an old Fizgig Advanced percent ("5")
    reads as 0.05."""
    try:
        token = str(value or "0").strip().split(" ")[0]
        percent = token.endswith("%")
        v = float(token.rstrip("%"))
    except ValueError:
        return 0.0
    return max(0.0, min(0.5, v / 100.0 if percent or v >= 1 else v))


def _batch_size(desc, inputs):
    """Pictures a step for these values: batch_size() (Other Options' Batch size); with no family, the box itself."""
    if desc is not None:
        return batch_size(desc, inputs)
    try:
        return int(float(_s(inputs.get("BATCH_SIZE")) or 1))
    except ValueError:
        return 1


def variant_caption_dropout(inputs, desc=None):
    """Caption dropout as the percent the cached tag variants take: the setting at Batch Size > 1 on a run that can
    use them (each image in the batch drops its own caption), else 0 (upstream's whole-step --caption_dropout)."""
    if desc is not None and not (getattr(desc, "caption_dropout", True) and tags_apply(desc, inputs)):
        return 0.0
    if _batch_size(desc, inputs) <= 1:
        return 0.0
    return _cd_share(inputs.get("CAPTION_DROPOUT")) * 100.0


def tag_settings(desc, inputs):
    """The run's tag settings as the dataset TOML takes them - {tag_shuffle, keep_first_tags, tag_dropout,
    caption_dropout (percent), caption_variants} - or None when none is on (or the run can't use them). ValueError
    for a box that isn't a number."""
    if not tags_apply(desc, inputs):
        return None
    shuffle = bool(inputs.get("TAG_SHUFFLE"))
    td, cd = _pct(inputs.get("TAG_DROPOUT")), variant_caption_dropout(inputs, desc)
    if not (shuffle or td > 0 or cd > 0):
        return None
    keep = int(float(_s(inputs.get("TAG_KEEP_FIRST")) or 1))
    k = int(float(_s(inputs.get("TAG_VARIANTS")).split(" ")[0] or 4))
    if keep < 0 or not 1 <= k <= 32:
        raise ValueError("range")
    return {"tag_shuffle": shuffle, "keep_first_tags": keep, "tag_dropout": td, "caption_dropout": cd,
            "caption_variants": k, "caption_variant_cap": tag_cap(inputs)}


def tag_problems(desc, inputs):
    try:
        tag_settings(desc, inputs)
    except (TypeError, ValueError):
        return ["Caption shuffle & dropout: Tag dropout and Caption dropout are percentages from 0 to 100, Keep first "
                "N tags is a whole number (0 or more), Variants per caption is 1 to 32, and Most per picture is 2 to 33."]
    return []


def _tag_lines(desc, inputs):
    """[general] lines for the tag settings ([] when off)."""
    t = tag_settings(desc, inputs)
    if not t:
        return []
    return [f"tag_shuffle = {'true' if t['tag_shuffle'] else 'false'}", f"keep_first_tags = {t['keep_first_tags']}",
            f"tag_dropout = {t['tag_dropout']:g}", f"caption_dropout = {t['caption_dropout']:g}",
            f"caption_variants = {t['caption_variants']}", f"caption_variant_cap = {t['caption_variant_cap']}"]


def _keep_words_line(word):
    """A dataset block's trigger word, kept first when tags are shuffled or dropped."""
    import json as _json
    w = _s(word).rstrip(",").strip()
    return [f"keep_words = {_json.dumps([w])}"] if w and w.lower() != "trigger_word" else []


# ---------------------------------------------------------------------------------------------------- dataset
def cache_dir_for(cache_root, image_dir):
    """`<cache_root>/<folder name>-<hash of full path>`: one cache folder per image folder. The trainer builds its
    item list by globbing the cache folder, so two datasets sharing one would train on each other's leftovers; the
    hash keeps it stable per folder and unique across same-named folders (case and trailing slash normalised)."""
    import hashlib
    norm = image_dir.lower().replace("\\", "/").rstrip("/")
    h = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:8]
    nm = "".join(c if (c.isalnum() or c in "-_") else "_"
                 for c in os.path.basename(image_dir.rstrip("/\\"))) or "dataset"
    return os.path.join(cache_root, f"{nm}-{h}")


STAGE_BLEND = 0.1      # the share of the run the change from the smaller size to the full one blends over


BATCH_SIZES = ("1", "2", "3", "4", "6", "8")
BATCH_AUTO = "Auto"


def batch_choices(desc):
    """The Batch size row's choices: Auto (after 1) for a family with a measured sweet spot (description batch_auto)."""
    return (BATCH_SIZES[0], BATCH_AUTO) + BATCH_SIZES[1:] if desc.batch_auto else BATCH_SIZES


def batch_auto(desc, inputs):
    """Batch size Auto: the trainer picks the family's measured fastest batch on a 40 GB+ card (--batch_size_auto); the
    dataset config says 1 (batch_size() reads Auto as 1) and the trainer raises it before the dataset is built."""
    if str(_s(inputs.get("BATCH_SIZE")) or "").strip().lower() != "auto" or not (desc.batch_training and desc.batch_auto):
        return False
    return not (edit_on(desc, inputs) or slider_on(desc, inputs) or dop_on(desc, inputs)
                or multi_person_on(desc, inputs))


BATCH_AUTO_MIN_CARD_GB = 38.0   # quant.NOGC_MIN_CARD_GB (a 40 GB card reports ~39.4 GiB), without importing torch here


def batch_auto_note(desc, megapixels, card_gb=None):
    """What Auto picks at this size, for the row's note - on this card when its size is known (card_gb, GiB)."""
    try:
        mp = float(megapixels)
        n = desc.auto_batch(mp)
    except (TypeError, ValueError):
        return ""
    if n <= 1:
        return f"Auto: 1 at {mp:g} MP - {desc.display_name} measured fastest a picture at a time there."
    if card_gb and card_gb < BATCH_AUTO_MIN_CARD_GB:
        return (f"Auto: 1 picture a step on this {card_gb:.0f} GB card. Auto batches on 40 GB+ cards, where "
                f"{n} at {mp:g} MP measured fastest for {desc.display_name}.")
    where = f"this {card_gb:.0f} GB card" if card_gb else "a 40 GB+ card"
    return (f"Auto: {n} pictures a step at {mp:g} MP on {where} - the fastest measured for {desc.display_name}. "
            f"1 when a setting reads one picture a step.")



def precision_key(desc, label):
    """The trainer's --precision for the Training tab's Base precision label ("auto" for anything it doesn't name)."""
    labels = {**PRECISION_LABELS, **desc.precision_labels}
    if str(label or "").strip().lower() in ("refined int4", "refined_int4"):
        if "refined_int4" not in desc.precisions:
            raise ValueError(f"{desc.display_name} does not support Refined INT4")
        return "refined_int4"
    prec = next((k for k, v in labels.items() if v == str(label or "")), "auto")
    return prec if prec == "auto" or prec in desc.precisions else "auto"


def swap_blocks(text):
    """The trainer's --blocks_to_swap for the Blocks Swap value: -1 for Auto, else the number (0 = none)."""
    raw = str(text or "").strip()
    if raw.lower().startswith("auto"):
        return -1
    m = re.match(r"\d+", raw)
    return int(m.group()) if m else 0


def krea2_swap_problem(text):
    """Strict custom entry validation while accepting historical labeled presets."""
    raw = str(text if text is not None else "").strip()
    if not raw or re.fullmatch(r"auto(?:\s+\([^)]*\))?", raw, re.IGNORECASE):
        return ""
    if re.fullmatch(r"\d+(?:\s+\([^)]*\))?", raw) and 0 <= swap_blocks(raw) <= 26:
        return ""
    return "Krea 2 block swap must be Auto or a whole number from 0 to 26."


def train_side(mp):
    """The square side the dataset TOML trains Target Megapixels at (that area on the 16-pixel grid)."""
    return int((mp * 1_000_000) ** 0.5) // 16 * 16

def batch_size(desc, inputs):
    """Pictures a step (Other Options' Batch size): 1 unless the family trains batches (description batch_training)
    and the run is a LoRA or a fine-tune - an edit, a slider, DOP and Fizgig LoRA Isolation read one picture a
    step."""
    try:
        n = int(str(_s(inputs.get("BATCH_SIZE")) or 1).strip())
    except ValueError:
        return 1
    if n <= 1 or not desc.batch_training:
        return 1
    if edit_on(desc, inputs) or slider_on(desc, inputs) or dop_on(desc, inputs) \
            or multi_person_on(desc, inputs):
        return 1
    return n


def stage_mp(desc, inputs):
    """Start at a smaller size: its Target Megapixels, or 0 (off, not below Target Megapixels, or a run it isn't for:
    an edit, a slider, a fine-tune, Fizgig LoRA Isolation)."""
    try:
        smp = float(_s(inputs.get("STAGE_MP")) or 0)
        full = float(inputs.get("megapixels") or 0)
    except (TypeError, ValueError):
        return 0.0
    if not (desc.resolution_stages and 0.25 <= smp < full):
        return 0.0
    if edit_on(desc, inputs) or slider_on(desc, inputs) or ft_on(desc, inputs) or multi_person_on(desc, inputs):
        return 0.0
    if batch_size(desc, inputs) > 1:
        return 0.0
    return smp


def stage_until(inputs):
    """The share of the run at the smaller size (the For the first choice)."""
    try:
        return max(0.05, min(0.9, float(_s(inputs.get("STAGE_UNTIL")).rstrip("%") or 30) / 100))
    except ValueError:
        return 0.3


def dataset_toml(desc, inputs, cache_suffix=""):
    """The dataset TOML for the run: the training folder at Target Megapixels (a square of that area on the
    16-pixel grid), an edit's originals or a slider's -1 end as its control folder, and its own cache folder.
    Raises ValueError on a Target Megapixels that is not a number. Batch size: batch_size()."""
    mp = float(inputs.get("megapixels"))
    if mp <= 0:
        raise ValueError(f"Target Megapixels {mp}")
    side = train_side(mp)
    batch = batch_size(desc, inputs)      # 1 unless Other Options' Batch size is up and the family trains batches
    folder = _s(inputs.get("image_folder"))
    extra = [_s(f) for f in (inputs.get("extra_folders") or []) if _s(f)] if desc.multi_concept else []
    from fizgig.dataset.balance_buckets import selected_mode
    mode = selected_mode(inputs.get("enable_bucket", True),
                         inputs.get("smart_bucketing") or inputs.get("SMART_BUCKETING"),
                         inputs.get("balance_buckets") or inputs.get("BALANCE_BUCKETS"))
    lines = ["[general]", f"resolution = [{side}, {side}]",
             f'caption_extension = "{_s(inputs.get("caption_ext", ".txt"))}"',
             f"batch_size = {batch}", "num_repeats = 1",
             f"enable_bucket = {'true' if mode != 'off' else 'false'}",
             f"bucket_no_upscale = {'true' if inputs.get('no_upscale', True) else 'false'}"]
    if mode == "balance":
        lines.append("balance_buckets = true")
    try:
        cmp_ = float(inputs.get("clip_megapixels") or 0)
    except (TypeError, ValueError):
        cmp_ = 0.0
    # the clips counted wherever the dataset trains on them: a folder whose clips sit only in a sub-folder (the
    # TRAIN_SUBFOLDERS tick) still gets its clip size - without it the sub-folder inherits the pictures' resolution
    subs = run_subfolders(desc, inputs)
    if cmp_ > 0 and "clip" in desc.media and any("clip" in dataset_media(f) for f in active_dataset_folders(desc, inputs, subs=subs)):
        lines.append(f"clip_megapixels = {cmp_:g}")      # clips cache and train at their own size
    tags = _tag_lines(desc, inputs)
    if inputs.get("_tcr_root"):
        tags = [f"caption_variants = {inputs['_tcr_slots']}", f"caption_variant_cap = {inputs['_tcr_slots']}"]
    lines += tags
    if inputs.get("_holdout_file"):      # the validation hold-out (training/holdout.py): left out of every block
        lines.append(f'holdout_file = "{_toml_str(inputs["_holdout_file"].replace(chr(92), "/"))}"')
    trig = (lambda w: _keep_words_line(w)) if tags and not inputs.get("_tcr_root") else (lambda w: [])
    reps = _balance_repeats([folder] + extra) if extra and inputs.get("concept_balance") else {}
    sched = folder_schedule(desc, inputs)
    mp = {f: (s, w) for f, s, _why, w in multi_person_subjects(desc, inputs) if s} \
        if multi_person_on(desc, inputs) else {}

    def _fuse(f):
        if f in mp:          # TOML arrays of strings read as JSON writes them
            import json as _json
            if mp[f][0]["rules"]:            # none when the captions are used as written
                lines.append(f"caption_replace = {_json.dumps(mp[f][0]['rules'])}")
            if isolation_photos_only(desc):  # a clip / voice family trains Isolation's subjects from their stills
                lines.append("photos_only = true")
    head = len(lines)
    lines += ["", "[[datasets]]", f'image_directory = "{folder.replace(chr(92), "/")}"']
    _append_folder_training(lines, "", sched, reps.get(folder, 1))
    _fuse(folder)
    lines += trig(inputs.get("DOP_FOLDER_TRIGGER") or inputs.get("CAPTION_TRIGGER_WORD") or inputs.get("caption_trigger"))
    if edit_on(desc, inputs):
        lines.append(f'control_directory = "{_s(inputs.get("FAMILY_EDIT_DIR")).replace(chr(92), "/")}"')
        if edit_extras_on(desc, inputs):
            lines.append(f'extra_reference_directory = "{_s(inputs.get("FAMILY_EDIT_EXTRAS_DIR")).replace(chr(92), "/")}"')
    elif slider_on(desc, inputs, "pairs"):
        lines.append(f'control_directory = "{_s(inputs.get("FAMILY_SLIDER_DIR")).replace(chr(92), "/")}"')
    root = _s(inputs.get("cache_root"))
    if inputs.get("_tcr_root"):
        lines.append(f'cache_directory = "{_toml_str(os.path.join(inputs["_tcr_root"], "cache").replace(chr(92), "/"))}"')
    elif root and folder:
        lines.append(f'cache_directory = "{(cache_dir_for(root, folder) + cache_suffix).replace(chr(92), "/")}"')
    if subs and not _media_count(folder):     # everything is in the sub-folders: the training folder has no block
        del lines[head:]
    for rel, f in subs:                  # Include sub-folders: each its own block and cache folder
        lines += ["", "[[datasets]]", f'image_directory = "{f.replace(chr(92), "/")}"',
                  f'item_prefix = "{_toml_str(rel + "/")}"']
        _append_folder_training(lines, _folder_key(rel), sched)
        lines += trig((inputs.get("recaption_triggers") or {}).get(item_prefix(rel)))
        if root:
            lines.append(f'cache_directory = "{(cache_dir_for(root, f) + cache_suffix).replace(chr(92), "/")}"')
    for n, f in enumerate(extra, start=2):   # Multi Concept: each subject its own block and cache folder
        lines += ["", "[[datasets]]", f'image_directory = "{f.replace(chr(92), "/")}"', f'item_prefix = "s{n}:"']
        if reps.get(f, 1) > 1:
            lines.append(f"num_repeats = {reps[f]}")
        _fuse(f)
        lines += trig(inputs.get(f"DOP_FOLDER_TRIGGER{n}"))
        if root:
            lines.append(f'cache_directory = "{(cache_dir_for(root, f) + cache_suffix).replace(chr(92), "/")}"')
    _subj = [_s(inputs.get("image_folder"))] + extra
    for f, (_s_, w) in mp.items():        # multi-person mode: each person's composites, already captioned fused
        if _s_["kind"] != "person":
            continue
        # keyed mp<n>: by subject - every subject's composites share file names (fizgig_mp_00..), so without it two
        # subjects' pictures were one key, and nothing could find them (they live in the cache, not a training folder)
        n = next((i + 1 for i, g in enumerate(_subj) if g == f), 1)
        lines += ["", "[[datasets]]", f'image_directory = "{w.replace(chr(92), "/")}"', f'item_prefix = "mp{n}:"']
        if root:
            lines.append(f'cache_directory = "{(cache_dir_for(root, w) + cache_suffix).replace(chr(92), "/")}"')
    reg = reg_folder(desc, inputs)
    if reg:                              # a regularisation set (a fine-tune's or a LoRA's): its own block and cache
        lines += ["", "[[datasets]]", f'image_directory = "{reg.replace(chr(92), "/")}"', 'item_prefix = "reg:"']
        if root:
            lines.append(f'cache_directory = "{(cache_dir_for(root, reg) + cache_suffix).replace(chr(92), "/")}"')
        lines.append("is_reg = true")
        if lora_reg_caption(desc, inputs):
            # JSON string escaping also handles line breaks and control characters in TOML basic strings.
            import json
            lines.append("default_caption = " + json.dumps(lora_reg_caption(desc, inputs), ensure_ascii=False))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------------- the plan
def multi_concept_problems(desc, inputs):
    """Multi Concept ticked (inputs["multiconcept"], the web form's): each extra subject folder becomes its own
    [[datasets]] block, so it has to be there, be its own folder and carry its own captions (the desktop's checks)."""
    if not (desc.multi_concept and inputs.get("multiconcept")):
        return []
    norm = lambda f: f.lower().replace("\\", "/").rstrip("/")
    seen, out = {norm(_s(inputs.get("image_folder")))}, []
    wanted = list(inputs.get("extra_folders") or [])
    for i, f in enumerate(wanted, start=2):
        if not _s(f):
            out.append(f"Subjects: set the subject {i} folder, or pick fewer subjects.")
    extra = [_s(f) for f in wanted if _s(f)]
    if not wanted:
        out.append("Subjects: no folder set for subject 2 - pick one, or choose 1 subject.")
    ext = _s(inputs.get("caption_ext")) or ".txt"
    for f in extra:
        if norm(f) in seen:
            out.append(f"Subjects: {f} is the same folder as another subject - each needs its own folder.")
            continue
        seen.add(norm(f))
        if not os.path.isdir(f):
            out.append(f"Subjects: folder does not exist: {f}")
        elif not any(fn.lower().endswith(ext.lower()) for fn in os.listdir(f)):
            out.append(f"Subjects: no {ext} captions in {f}. Caption every subject's folder before training - "
                       f"each needs its own trigger word in every caption, or they will blend.")
    return out


def automagic(inputs):
    return _s(inputs.get("OPTIMIZER_TYPE")).lower() in ("automagic3", "automagic4")


def prodigy(inputs):
    return _s(inputs.get("OPTIMIZER_TYPE")).lower() in ("prodigy", "prodigyplus")


def muon(inputs):
    return _s(inputs.get("OPTIMIZER_TYPE")).lower() in ("muon", "muon_me")


def _dop_folders(st):
    """DOP's per-folder (name, words to remove, replacements): the training folder's, then subject 2's (Multi
    Concept). A folder's box left empty takes that folder's own trigger word (the Captions tab's, which the web
    server puts in DOP_FOLDER_TRIGGER / DOP_FOLDER_TRIGGER2)."""
    out = [("Subject 1", _s(st.get("FAMILY_DOP_TRIGGER")) or _s(st.get("DOP_FOLDER_TRIGGER"))
            or _s(st.get("CAPTION_TRIGGER_WORD")) or _s(st.get("caption_trigger")), _s(st.get("FAMILY_DOP_CLASS")))]
    if st.get("multiconcept"):
        for i, _f in enumerate(st.get("extra_folders") or [], start=2):
            out.append((f"Subject {i}", _s(st.get(f"FAMILY_DOP_TRIGGER{i}")) or _s(st.get(f"DOP_FOLDER_TRIGGER{i}")),
                        _s(st.get(f"FAMILY_DOP_CLASS{i}"))))
    rows = []
    for name, trig, cls in out:
        t = [x for x in (y.strip() for y in trig.split(",")) if x]
        c = [x.strip() for x in cls.split(",")]
        rows.append((name, t, c * len(t) if len(c) == 1 else c))     # one replacement (or none) for them all
    return rows


def dop_rules(st):
    """DOP's (words to remove, replacements) over every folder, in order. A subject's "what they are" ("man") takes
    its trigger's place as "a man" (#365); empty, the trigger is left out."""
    from fizgig.families.multi_person import class_phrase
    trig, cls = [], []
    for _name, t, c in _dop_folders(st):
        if len(c) == len(t):
            trig += t
            cls += [class_phrase(x) for x in c]
    return trig, cls


def dop_on(desc, st):
    """DOP (the Subjects card's "Leave the rest of the model alone", and under Fizgig LoRA Isolation): a family that
    offers it (description subject_isolation), never an edit or a slider."""
    return bool(st.get("FAMILY_DOP")) and desc.subject_isolation and not (slider_on(desc, st) or edit_on(desc, st)
                                                                          or lora_reg_on(desc, st))


MASK_FLOORS = ("0 - not at all", "0.05", "0.1 (recommended)", "0.2", "0.3", "0.5")
# masked prior preservation (OneTrainer's weight): outside the mask, the model's own picture at this weight
MASK_PRIORS = ("Off", "0.5", "1", "2")


def no_photos(folder, include_subfolders=False):
    """True when a nonempty training folder has clips/audio but no photos, including enabled subfolders.

    Upstream Fizgig #402: invisible saved mask/Element-boost settings must not block video-only runs.
    """
    media = dataset_media(folder, include_subfolders) if folder else set()
    return bool(media) and "photo" not in media


def masked_on(desc, st):
    """Masked training (fizgig/dataset/masks.py): the tick on, a family whose driver takes masks, a run that trains on
    pictures (a prompt slider makes its own)."""
    return (bool(st.get("MASKED_TRAINING")) and desc.masked_training and not slider_on(desc, st, "prompts")
            and not no_photos(_s(st.get("image_folder")), subfolders_on(desc, st)))


def background_thinning_problem(desc, inputs):
    """Fail before data preparation when explicit thinning cannot run; All keeps every prior workflow."""
    key = {"krea2": "KREA2_BACKGROUND_KEPT", "moss_image": "MOSS_BACKGROUND_KEPT",
           "anima": "ANIMA_BACKGROUND_KEPT", "anima_29b": "ANIMA_BACKGROUND_KEPT",
           "zimage": "ZIMAGE_BACKGROUND_KEPT", "zimage_base": "ZIMAGE_BACKGROUND_KEPT",
           "qwen_image21": "QWEN_BACKGROUND_KEPT", "klein": "KLEIN_BACKGROUND_KEPT",
           "flux3": "FLUX3_BACKGROUND_KEPT", "fibo2": "FIBO2_BACKGROUND_KEPT",
           "minimax_image": "MINIMAX_IMAGE_BACKGROUND_KEPT"}.get(desc.key)
    if (key is None or not masked_on(desc, inputs) or slider_on(desc, inputs)
            or edit_on(desc, inputs) or ft_on(desc, inputs)):
        return ""
    vals = inputs.get("FAMILY_OPTIONS") or {}
    if str(vals.get(key) or "").lower() not in ("half", "quarter"):
        return ""
    method = next((o for o in desc.options if o.key == "KREA2_TRAINING_METHOD"), None)
    if ((desc.key != "krea2" and method is not None and method.pick(vals.get(method.key, method.default)) != "Standard")
            or _s(inputs.get("BATCH_SIZE")).lower() == "auto"
            or str(inputs.get("NETWORK_TYPE") or "lora").lower().startswith("lokr")
            or dop_on(desc, inputs) or multi_person_on(desc, inputs) or face_weight(desc, inputs) is not None):
        mode = "LoRA" if desc.key == "krea2" else "Standard LoRA"
        batch_label = "fixed batch size"
        return (f"Background thinning needs {desc.display_name} {mode} and {batch_label}, without Face Boost, "
                "DOP or Isolation. Choose All for this run or adjust those settings.")
    return ""


def mask_floor(st):
    """How much outside a mask counts, from the Training tab's choice (0.1 unless it reads as a number 0-1)."""
    try:
        v = float(str(st.get("MASK_FLOOR") or "0.1").split()[0])
    except ValueError:
        return 0.1
    return min(1.0, max(0.0, v))


def mask_prior(desc, st):
    """Outside the mask, keep the model's own picture: the Training tab's weight, 0 when off - and for a slider or
    a fine-tune (it switches the LoRA off for a step: there's none to switch)."""
    if slider_on(desc, st) or ft_on(desc, st):
        return 0.0
    try:
        return max(0.0, float(str(st.get("MASK_PRIOR") or "Off").split()[0]))
    except ValueError:
        return 0.0


# Boost the face (one tick, an experiment): the head (face and hair) at x9 in the loss, 3 boosted stretches then 1
# normal, for the first 12 epochs or 600 steps, whichever is sooner - Peter's pick from the 10 Nov 2026 pixie runs
FACE_BOOST = 9.0
FACE_CYCLE = (3, 1)
FACE_STOP = (12, 600)
# What it boosts: --face_area. Face and hair / Face only: the face detector's oval; the rest: the Make masks
# picker's person-finder kinds (their labels as on the masks card), its "Just the face and hair" left out
FACE_AREA_KEYS = (("Face and hair", "head"), ("Face only", "face"), ("The person (hair to clothes)", "person"),
                  ("The person, not their clothes", "no_clothes"),
                  ("The body and clothes, not the face or hair", "body_clothes"),
                  ("The body's skin, not the face, hair or clothes", "body"), ("Just the clothes", "clothes"),
                  ("Everything but the faces", "not_faces"), ("Just the background, not the people", "background"))
FACE_AREAS = tuple(k[0] for k in FACE_AREA_KEYS)


# Element boost needs pictures of at least this size (Peter, 12 Nov 2026): the model sees a picture as 16-pixel patches
# (8x VAE, 2x2 patches), and in a medium or full-length shot a face at 0.5 MP can be 1-3 patches wide - boosting
# that teaches the LoRA pixelation; at 0.75 MP most are a few patches wide
BOOST_MIN_MP = 0.75
BOOST_TOO_SMALL = ("Needs Target Megapixels {mp:g} or more: below that a small face is too few pixels, and boosting it "
                   "teaches the LoRA pixelation.")


def boost_mp(desc, st):
    """The picture size Element boost trains at: Start at a smaller size's while it's on (the boost runs early in the
    run), else Target Megapixels; 0 when unknown."""
    try:
        mp = float(st.get("megapixels") or st.get("DATASET_MEGAPIXELS") or 0)
    except (TypeError, ValueError):
        return 0.0
    return stage_mp(desc, {**st, "megapixels": mp}) or mp


def boost_too_small(desc, st):
    return 0 < boost_mp(desc, st) < BOOST_MIN_MP


def face_weight(desc, st):
    """Boost the face: the face weight when ticked, else None. Stills of a family with masked training, not a
    prompt slider (no photos), at BOOST_MIN_MP or more."""
    if not (st.get("FACE_BOOST") and desc.element_boost and desc.masked_training) or slider_on(desc, st, "prompts"):
        return None
    if no_photos(_s(st.get("image_folder")), subfolders_on(desc, st)):
        return None
    if boost_too_small(desc, st):
        return None
    return FACE_BOOST


def mask_folders(desc, st):
    """The folders whose pictures train (and so whose masks count): the training folder, its sub-folders when
    they train, and Multi Concept's others."""
    extra = [_s(f) for f in (st.get("extra_folders") or []) if _s(f)] if desc.multi_concept else []
    return [f for f in [_s(st.get("image_folder"))] + [f for _r, f in run_subfolders(desc, st)] + extra if f]


def mask_report(desc, st):
    from fizgig.dataset.image_dataset import IMAGE_EXTENSIONS
    from fizgig.dataset.masks import folder_report
    return folder_report(mask_folders(desc, st), IMAGE_EXTENSIONS)


def multi_person_on(desc, st):
    """Fizgig LoRA Isolation (multi-person mode, families/multi_person.py): a standard LoRA run with the tick on, on a
    family that offers it."""
    return bool(st.get("FAMILY_MULTI_PERSON")) and desc.subject_isolation and         not (slider_on(desc, st) or edit_on(desc, st) or ft_on(desc, st) or lora_reg_on(desc, st))


def isolation_photos_only(desc):
    """Fizgig LoRA Isolation trains people from their stills: a family that also trains clips or voice (MiniMax H3)
    leaves those out of the subjects' folders - the side-by-sides are stills and DOP's preservation pass is a picture's."""
    return "photo" in desc.media and bool({"clip", "voice"} & set(desc.media))


def multi_person_subjects(desc, st):
    """[(folder, subject or None, problem, composites folder)] for each subject folder, in order: its one trigger
    word fused with its class ("zwxem" + "a woman" -> "zwxemwoman"), and where its composites are built."""
    from fizgig.families import multi_person as mp
    folders = [_s(st.get("image_folder"))] + ([_s(f) for f in st.get("extra_folders") or []]
                                              if st.get("multiconcept") else [])
    ext = _s(st.get("caption_ext")) or ".txt"
    root = _s(st.get("cache_root"))
    out = []
    for n, (folder, (name, t, c)) in enumerate(zip(folders, _dop_folders(st)), start=1):
        where = (cache_dir_for(root, folder) if root else folder.rstrip("/\\")) + "-multiperson"
        kind = mp.kind_key(st.get("FAMILY_SUBJECT_KIND" + ("" if n == 1 else str(n))))
        if len(t) != 1:
            out.append((folder, None, f"Fizgig LoRA Isolation: {name.lower()} needs exactly one trigger "
                                      f"word ({len(t)} given) - one person per folder", where))
            continue
        if st.get("FAMILY_MP_MANUAL"):   # the captions as written: the trigger is already the joined word
            sub, why = mp.subject_as_written(t[0], c[0] if c else "", kind)
        else:
            sub, why = mp.subject(folder, t[0], c[0] if c else "", ext, kind)
        out.append((folder, sub, f"Fizgig LoRA Isolation: {name.lower()} - {why}" if why else "", where))
    return out


def multi_person_problems(desc, v):
    if not multi_person_on(desc, v):
        return []
    out = [why for _f, _s_, why, _w in multi_person_subjects(desc, v) if why]
    if isolation_photos_only(desc):      # it trains people from their stills: a folder of only clips has none
        folders = [_s(v.get("image_folder"))] + ([_s(f) for f in v.get("extra_folders") or []]
                                                 if v.get("multiconcept") else [])
        for (name, _t, _c), f in zip(_dop_folders(v), folders):
            if f and "photo" not in dataset_media(f):
                out.append(f"Fizgig LoRA Isolation: {name.lower()} has no photos. It trains people from their photos "
                           f"(clips and voice are left out), so add some photos of them to its folder, or pick "
                           f"another option under Your subject and other people.")
    return out


def dop_problems(desc, v):
    if not (dop_on(desc, v) or multi_person_on(desc, v)):
        return []
    out = []
    for name, t, c in _dop_folders(v):
        if not t:
            out.append(f"Subjects: no trigger word found for {name.lower()} - tick "
                       "Correct a trigger word and type it, or caption the folder with one.")
        elif len(c) != len(t):
            out.append(f"Subjects: {name.lower()} has {len(t)} trigger words "
                       f"({', '.join(t)}) but {len(c)} 'what it is' words - give one for each, in the same order, one "
                       "for them all, or none.")
    return out


def start_problems(desc, inputs):
    """Everything Start refuses, in the order the desktop app lists it: the shared checks (fizgig.families.checks)
    with the family's own (problems) in their place. The dataset TOML is written by the plan itself, so only its
    path is required here."""
    from fizgig.families import checks
    v = inputs
    out = checks.learning_rate(v)
    from fizgig.training.optimizer_metadata import OptimizerConfigError, lora_optimizer_problem
    if ft_on(desc, v):
        try:
            ft_optimizer(v)
        except OptimizerConfigError as exc:
            out.append(str(exc))
    elif _s(v.get("OPTIMIZER_TYPE")).lower() != "puresoap":
        problem = lora_optimizer_problem(v.get("OPTIMIZER_TYPE"), v.get("OPTIMIZER_ARGS"))
        if problem:
            out.append(problem)
    from fizgig.training import vesper
    if vesper.is_candidate(v.get("OPTIMIZER_TYPE"), v.get("OPTIMIZER_ARGS")) and not ft_on(desc, v):
        tokens, _ = option_tokens(desc, v)
        lw = v.get("loss_watch") or {}
        out += vesper.recipe_problems(
            args=v.get("OPTIMIZER_ARGS"),
            selective=desc.key == "krea2" and "training_method=global_replay" in tokens and "selective_block_check=1" in tokens,
            compensation="selective_compensation=1" in tokens, finetune=False,
            accumulation=v.get("GRADIENT_ACCUMULATION") or 1, rate=v.get("LEARNING_RATE"),
            ema=str(v.get("FAMILY_EMA") or desc.ema_default).split(" ")[0],
            adaptive=bool(v.get("ADAPTIVE_LR")), per_image=bool(lw.get("per_image_lr")),
            recaption=bool(lw.get("recaption")), early_stop=str(v.get("VALIDATION_EARLY_STOP") or "").lower() in ("1", "true", "on", "yes"),
            staged=stage_mp(desc, v), warmup=bool(lw.get("warmup")),
            scheduler=v.get("LR_SCHEDULER") or "constant", warmup_steps=v.get("LR_WARMUP_STEPS") or 0,
            plain_lora=not (str(v.get("NETWORK_TYPE") or "").lower().startswith("lokr") or slider_on(desc, v)
                           or edit_on(desc, v) or dop_on(desc, v) or multi_person_on(desc, v)))
    from fizgig.training.optimizer_me import BOUNDED_ME
    if _s(v.get("OPTIMIZER_TYPE")).lower() in BOUNDED_ME:
        if (desc.key != "krea2" or ft_on(desc, v) or slider_on(desc, v) or edit_on(desc, v)
                or getattr(desc, "trainable_dtype", "fp32") != "fp32"
                or str(v.get("NETWORK_TYPE") or "").lower().startswith("lokr")
                or precision_key(desc, v.get("FAMILY_PRECISION")) not in ("bf16", "int8")
                or not 0 <= swap_blocks(v.get("blocks_swap", v.get("BLOCKS_SWAP"))) <= 26
                or str(v.get("COMPILE_BLOCKS") or "").lower() != "off"
                or batch_auto(desc, v) or v.get("INT8_ROTATED_BACKWARD")
                or str(v.get("STAGE_MP") or "Off").lower() != "off"
                or v.get("KREA2_AUTO_RECAPTION")
                or str(v.get("KREA2_TRAINING_METHOD") or "Standard").lower() != "standard"
                or v.get("FAMILY_FAST_ID") or (desc.train_areas and area_blocks(desc, v))
                or dop_on(desc, v)):
            out.append("Bounded ME candidate: use standard Krea 2 LoRA, explicit BF16/INT8, fixed block swap 0–26, compile off, no auto batch, staged data, replay, custom blocks or auto-recaption.")
    if not ft_on(desc, v) and _s(v.get("OPTIMIZER_TYPE")).lower() == "puresoap":
        from fizgig.training.optimizer_metadata import puresoap_kwargs
        if getattr(desc, "trainable_dtype", "fp32") not in ("fp32", "bf16"):
            out.append("PureSOAP requires FP32 or BF16 trainable LoRA matrix factors.")
        if ("lokr" in desc.network_types and str(v.get("NETWORK_TYPE", "")).startswith("LoKR")
                and not slider_on(desc, v)):
            out.append("PureSOAP currently supports standard LoRA only (not LoKR).")
        try:
            puresoap_kwargs(_s(v.get("OPTIMIZER_ARGS")))
        except ValueError as exc:
            out.append(str(exc))
    out += checks.network(v, lokr="lokr" in desc.network_types and str(v.get("NETWORK_TYPE", "")).startswith("LoKR"))
    out += checks.numbers(v)
    sm = v.get("samples") or {}
    if sm.get("enabled"):
        sp = desc.preview_speed()
        speed_path = (v.get("models") or {}).get(sp.pref_key, "") if sp and sp.pref_key else ""
        if speed_path and not os.path.isfile(speed_path):
            out.append(f"Samples: {sp.name} file is missing: {speed_path}. Re-select it in Preferences or clear the setting to use plain previews.")
    if sm.get("enabled"):                # the Samples tab's boxes: "3,5" fell back to the default CFG with nothing said,
        for label, key, cast, least in (("Samples: CFG Scale", "cfg", float, 0),    # a seed was dropped, and steps
                                        ("Samples: Steps", "steps", int, 1),       # stopped the trainer at launch
                                        ("Samples: Seed", "seed", int, None)):
            if str(sm.get(key) or "").strip():                  # empty = the model's own
                out += checks.number(label, sm[key], cast, least)
    out += checks.dataset_config(v.get("DATASET_CONFIG"), must_exist=False)
    out += problems(desc, inputs)
    out += precision_problems(desc, inputs)
    out += multi_concept_problems(desc, v)
    out += dop_problems(desc, v)
    out += multi_person_problems(desc, v)
    out += tag_problems(desc, v)
    if automagic(v) and not v.get("ADAPTIVE_LR") and not ft_on(desc, v):
        try:
            lr = float(v.get("LEARNING_RATE"))
        except (TypeError, ValueError):
            lr = 0.0
        if lr > 1e-3:
            out.append(f"Automagic v3 starts at the Learning Rate you give and finds its own rate: {lr:g} is an AdamW "
                       f"number. Use 1e-6 (its default) or at most 0.001.")
    out += checks.context_lora(v)
    out += spread_problems(desc, v)
    raw_swap = str(v.get("blocks_swap") or "").strip()
    m = re.match(r"\d+", raw_swap)
    swap = 0 if raw_swap.lower().startswith("auto") or not m else int(m.group())   # Auto always fits
    if not swaps_blocks(desc):
        swap = 0               # no block swap at all (no row on the form): a saved number loads without it, as it says
    out += checks.run(v, blocks_swap=swap, swap_max=(max(0, desc.n_blocks - 2) if desc.swap_capacity is None else desc.swap_capacity), arch_label=desc.gui_label,
                      name_error=checks.tidy_name(v.get("LORA_NAME"))[1], numbers_checked=True)
    # a Preferences file an option asks for (H3's ref2va base, an Ostris adapter): set and on disk
    background_problem = background_thinning_problem(desc, inputs)
    if background_problem:
        out.append(background_problem)
    miss = []
    option_tokens(desc, inputs, missing=miss)
    for key, opt in dict.fromkeys(miss):
        row = next((f.label for f in desc.model_files if f.pref_key == key), key)
        p = (inputs.get("models") or {}).get(key, "")
        why = f"'{opt.label}' on the Training tab needs it" if opt is not None and opt.label else "a setting needs it"
        out.append(f"{row} is {'empty' if not p else 'not where Preferences says (' + p + ')'} — {why}. Set it on "
                   f"the Preferences tab (its Download link, or the download button there).")
    # a typed block range (an option with counts_blocks) that does not parse, caught before any model loads
    vals = inputs.get("FAMILY_OPTIONS") or {}
    media = dataset_media(_s(v.get("image_folder")))
    for opt in desc.options:
        if not opt.counts_blocks or not option_applies(opt, media, vals, desc.options, finetune=ft_on(desc, inputs)):
            continue
        spec = str(vals.get(opt.key, opt.default) or "all").split("·")[0].strip() or "all"
        if spec.lower() != "all":
            from fizgig.utils.block_spec import parse_block_spec
            try:
                parse_block_spec(spec, opt.counts_blocks)
            except ValueError as e:
                out.append(f"{opt.label}: {e}")
    from fizgig.dataset.image_dataset import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
    exts = {e.lower() for e in IMAGE_EXTENSIONS}
    if "clip" in desc.media:
        exts |= {e.lower() for e in VIDEO_EXTENSIONS}       # the clip formats the dataset layer reads
    if "voice" in desc.media:
        exts |= {e.lower() for e in AUDIO_EXTENSIONS}
    subs = run_subfolders(desc, v)
    if not (subs and not _media_count(_s(v.get("image_folder")))):   # all in the sub-folders: nothing to check here
        out += checks.training_folder(_s(v.get("image_folder")), _s(v.get("caption_ext", ".txt")),
                                      check_captions=not slider_on(desc, inputs, "prompts"), media_exts=exts)
        out += clip_problems(desc, _s(v.get("image_folder")))
    for rel, f in subs:                  # Include sub-folders: each one's captions and clips too
        if rel.split("/")[0] == "fizgig_detail_crops":
            continue                     # the Detail crops stage makes and captions them (detail_crops_problem)
        out += checks.training_folder(f, _s(v.get("caption_ext", ".txt")), media_exts=exts,
                                      label=f"the sub-folder {rel}")
        out += clip_problems(desc, f)
    out += folder_problems(desc, v)
    if masked_on(desc, v) and not mask_report(desc, v)["with"]:
        out.append("Masked training is on, but no picture in the training folder has a mask it can use. Save each "
                   "mask beside its picture with -masklabel added to the name (photo.jpg -> photo-masklabel.png: "
                   "white = train, black = mostly ignore), or untick Masked training.")
    return out


def precision_problems(desc, inputs):
    """A Base precision picked by hand that the DiT file can't load at (MiniMax H3's int8 of its full unpruned file,
    #357), refused at Start with what to pick instead. Auto leaves such a
    precision out by itself (quant.plan with dit_path)."""
    try:
        prec = precision_key(desc, inputs.get("FAMILY_PRECISION"))
    except ValueError as exc:
        return [str(exc)]
    if getattr(desc, "key", "") == "krea2":
        problem = krea2_swap_problem(inputs.get("blocks_swap", inputs.get("BLOCKS_SWAP")))
        if problem:
            return [problem]
    if (getattr(desc, "key", "") == "krea2" and batch_size(desc, inputs) > 1
            and prec not in ("auto", "int8", "refined_int4")
            and "training_method=global_replay" in option_tokens(desc, inputs)[0]):
        return ["Batched Krea 2 replay requires Native INT8 or Refined INT4."]
    if len(desc.precisions) < 2 or not desc.driver:
        return []
    if prec == "refined_int4":
        from fizgig.krea2.refined_int4_archive import qualification_recipe, qualify_workload, ARCHIVE_BYTES
        archive = _model(inputs, desc, "refined_int4_archive")
        tokens = option_tokens(desc, inputs)[0]
        errors = []
        try:
            qualification_recipe(family=desc.key, precision=prec, archive_path=archive,
                                 global_replay="training_method=global_replay" in tokens,
                                 selective="selective_block_check=1" in tokens,
                                 optimizer=_s(inputs.get("OPTIMIZER_TYPE")),
                                 swap=swap_blocks(inputs.get("blocks_swap", inputs.get("BLOCKS_SWAP"))),
                                 allow_auto_swap=True,
                                 auto_batch=batch_auto(desc, inputs),
                                 auto_reclaim=reclaim_on(inputs.get("vram_reclaim")),
                                 estimate_without_archive=bool(inputs.get("refined_on_demand")))
            qualify_workload(inputs.get("NETWORK_DIM"), inputs.get("NETWORK_ALPHA"), inputs.get("megapixels"))
        except ValueError as exc:
            errors.append(str(exc))
        if archive and not inputs.get("refined_on_demand") and (not os.path.isfile(archive) or os.path.getsize(archive) != ARCHIVE_BYTES):
            errors.append("Refined INT4 archive is missing or has the wrong size. Set the locked local file in Preferences.")
        if (ft_on(desc, inputs) or slider_on(desc, inputs) or edit_on(desc, inputs)
                or str(inputs.get("NETWORK_TYPE") or "").startswith("LoKR")):
            errors.append("Refined INT4 qualification needs ordinary fixed-batch LoRA training.")
        return errors
    if ft_on(desc, inputs) or prec == "auto":
        return []
    dit = _model(inputs, desc, "dit")
    toks = option_tokens(desc, inputs)[0]
    if "--dit" in toks:                  # an option's own base (H3's reference base) is the one that trains
        dit = toks[toks.index("--dit") + 1]
    why = desc.load_driver().precision_problem(prec, dit) if dit else ""
    return [why] if why else []


_CLIP_CHECKED = {}          # (path, mtime, size) -> problem: a Start re-check does not probe an unchanged clip again


def clip_problems(desc, folder):
    """Every clip in the training folder that is off the family's ClipSpec, with the reason - before anything
    caches, so a wrong frame rate or frame count is refused at Start, not found an hour into caching. Plus the
    driver's own media checks (media_problem) for anything the spec cannot say."""
    if not ({"clip", "voice"} & set(desc.media)) or not folder or not os.path.isdir(folder):
        return []
    from fizgig.families import clips
    from fizgig.dataset.image_dataset import AUDIO_EXTENSIONS, VIDEO_EXTENSIONS
    vid = {e.lower() for e in VIDEO_EXTENSIONS} if "clip" in desc.media else set()
    aud = {e.lower() for e in AUDIO_EXTENSIONS} if "voice" in desc.media else set()
    driver, out = None, []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        ext = os.path.splitext(name)[1].lower()
        if ext not in vid | aud or not os.path.isfile(path):
            continue
        st = os.stat(path)
        key = (path, st.st_mtime, st.st_size)
        if key not in _CLIP_CHECKED:
            why = clips.problem(path, desc.clip_spec, desc.display_name) if ext in vid and desc.clip_spec else ""
            if not why and desc.driver:
                if driver is None:
                    driver = desc.load_driver()
                why = driver.media_problem(path)
            _CLIP_CHECKED[key] = why
        if _CLIP_CHECKED[key]:
            out.append(_CLIP_CHECKED[key])
    return out


_HOW = {"picked": "your validation pictures", "auto": "picked by Fizgig: about a tenth of the pictures in the "
         "main folder, spread over picture shapes", "resume": "the same ones as before the pause"}


def validation_groups(st):
    """Image Validation's Validation groups: 1 to 3 (anything else, or nothing: 1 - the check as it always was)."""
    from fizgig.training.val_pick import clamp_groups
    return clamp_groups(st.get("VALIDATION_GROUPS") or 1)


def holdout_on(st):
    """Validation hold-out's switch (Image Validation): on unless switched off."""
    v = st.get("VALIDATION_HOLDOUT", True)
    return str(v).strip().lower() not in ("false", "0", "off", "none", "")


def holdout_pick(desc, st, toml_text):
    """(paths, names, how, why) of the pictures this run holds out for validation (training/holdout.py): a resume's
    own list from its restore point; your picked validation pictures; else Fizgig's even pick. Nothing (why says so)
    for runs that don't validate on a cached picture set: sliders, edits, fine-tunes, Fizgig LoRA Isolation, clips."""
    from fizgig.training import holdout as _ho
    state = _s(st.get("RESUME_TRAINING"))
    if state:                                  # a checkpoint owns this split, not the draft toggle
        was = _ho.from_state(state)
        if not was or not was.get("paths"):
            return [], [], "", "the run being resumed held none out"
        paths = was["paths"]
        saved_names = was.get("names") or []
        names = [saved_names[i] if i < len(saved_names) else os.path.basename(p) for i, p in enumerate(paths)]
        gone = sum(not os.path.isfile(p) for p in paths)
        # Retain missing identities too: an original/resized derivative may
        # still exist. Do not select new pictures partway through a run.
        return paths, names, "resume", (f"{gone} unavailable validation image(s) remain excluded from training"
                                        if gone else "")
    if not holdout_on(st):
        return [], [], "", ""
    off = next((why for on, why in (
        (slider_on(desc, st), "a slider trains on pairs or prompts"),
        (edit_on(desc, st), "an edit trains on before-and-after pairs"),
        (ft_on(desc, st), "a fine-tune has no fixed validation loss"),
        (multi_person_on(desc, st), "Fizgig LoRA Isolation builds its own pictures"),
        (bool({"clip", "voice"} & set(desc.media or ())), f"{desc.display_name} trains clips and voices"),
        (not st.get("enable_cache", True), "Enable Cache is off")) if on), "")
    if off:
        return [], [], "", off
    try:
        cap = max(1, int(re.match(r"\d+", str(st.get("VALIDATION_IMAGES") or "4").strip()).group()))
    except (AttributeError, ValueError):
        cap = 4
    from fizgig.training.val_pick import picked_list
    return _ho.choose(_ho.candidates(toml_text), cap, picked_list(st.get("VALIDATION_PICKED")),
                      groups=validation_groups(st))


def _balance_flags(inputs):
    if not inputs.get("_tcr_root"):
        return []
    return ["--tcr_prepared", inputs["_tcr_root"], "--tcr_ready_sha256", inputs["_tcr_sha"]]


def _balance_context(desc, inputs):
    """Validate a queued/draft prepared identity without hashing every image in the UI.
    The actual cache and trainer reverify the complete immutable inventory.
    """
    from pathlib import Path
    import hashlib
    import json
    pin = inputs.get("DATASET_BALANCE_PLAN")
    if not inputs.get("DATASET_BALANCE_ENABLED"):
        # A prepared folder without its identity is not an ordinary dataset.
        # Keep explicit opt-out when the matching pin exists.
        folder = Path(_s(inputs.get("image_folder")))
        ready = folder.parent / "READY.json"
        if folder.name.lower() == "train" and ready.is_file():
            try:
                marker = json.loads(ready.read_bytes())
            except (OSError, ValueError):
                marker = {}
            if marker.get("schema") == "tcr-ready-v1" and not (
                    isinstance(pin, dict) and pin.get("root")
                    and Path(str(pin["root"])).resolve() == folder.parent.resolve()):
                raise ValueError("Prepared Dataset Balance folder has no matching schedule selected. Return to the original dataset and Apply Dataset Balance before starting.")
        return
    if desc.key not in ("anima", "krea2") or not isinstance(pin, dict):
        raise ValueError("Dataset Balance needs a prepared Anima or Krea 2 dataset.")
    root = Path(str(pin.get("root") or "")).resolve(strict=True)
    if Path(_s(inputs.get("image_folder"))).resolve() != root / "train":
        raise ValueError("Dataset Balance is bound to a different prepared folder. Apply it again or turn it off.")
    ready_bytes = (root / "READY.json").read_bytes()
    digest = hashlib.sha256(ready_bytes).hexdigest()
    ready = json.loads(ready_bytes)
    if digest != pin.get("readySha256") or ready.get("schema") != "tcr-ready-v1":
        raise ValueError("Prepared Dataset Balance identity changed.")
    pool_bytes = (root / "tcr" / "unified-pool.json").read_bytes()
    if hashlib.sha256(pool_bytes).hexdigest() != ready.get("unifiedSha256"):
        raise ValueError("Prepared caption pool changed.")
    pool = json.loads(pool_bytes)
    slots, epochs = pool["maxVariants"], pool["epochs"]
    if (pool.get("schema") != "tcr-unified-pool-v1" or pool.get("reserveEmpty") or
            type(slots) is not int or not 1 <= slots <= 32 or type(epochs) is not int or
            not 1 <= int(inputs.get("MAX_TRAIN_EPOCHS")) <= epochs):
        raise ValueError("Training epochs or caption slots exceed the prepared Dataset Balance schedule.")
    incompatible = []
    loss_watch = inputs.get("loss_watch") or {}
    loss_conflicts = [label for key, label in (
        ("per_image_lr", "Per-image adaptive LR"),
        ("warmup", "Warm up look outliers"),
        ("recaption", "Auto-recaption stuck images"),
    ) if loss_watch.get(key)]
    for on, label in (
        (edit_on(desc, inputs) or slider_on(desc, inputs) or ft_on(desc, inputs), "non-standard training"),
        (multi_person_on(desc, inputs) or inputs.get("multiconcept") or reg_folder(desc, inputs), "subjects / regularisation"),
        (inputs.get("subfolders") or inputs.get("smart_bucketing") or inputs.get("balance_buckets"), "subfolders / Smart or Balance Buckets"),
        (stage_mp(desc, inputs) or detail_crops_on(desc, inputs), "staged resolutions / detail crops"),
        (inputs.get("TAG_SHUFFLE") or _pct(inputs.get("TAG_DROPOUT")) or _cd_share(inputs.get("CAPTION_DROPOUT")), "independent caption shuffle/dropout"),
        (dop_on(desc, inputs), "DOP"), (holdout_on(inputs), "validation holdout"),
        (batch_auto(desc, inputs), "automatic batch size"),
        (not inputs.get("enable_cache", True), "disabled cache preparation"),
        (inputs.get("caption_ext") != ".txt", "non-.txt captions"),
        (bool(option_tokens(desc, inputs)[1]), "custom auxiliary caches"),
    ):
        if on:
            incompatible.append(label)
    if incompatible or loss_conflicts:
        messages = []
        if loss_conflicts:
            messages.append("Dataset Balance: open Training settings and untick:\n  - " +
                            "\n  - ".join(loss_conflicts) +
                            "\nYou can leave Track how each image trains (per-image loss) enabled.")
        if incompatible:
            messages.append("Dataset Balance: turn off " + ", ".join(incompatible) + " for this fixed-schedule research mode.")
        messages.append("After changing the settings, press Start again. No need to reapply Dataset Balance.")
        raise ValueError("\n".join(messages))
    inputs.update(_tcr_root=str(root), _tcr_sha=digest, _tcr_slots=slots, recache=True)


def _balance_resume_admission(desc,inputs):
    """Reject changed exact schedules before running expensive cache stages."""
    from pathlib import Path
    import json
    resume=_s(inputs.get("RESUME_TRAINING"))
    if not resume:
        return
    state=Path(resume)/"training_state.json"
    enabled=bool(inputs.get("_tcr_root"))
    if not state.is_file():
        if enabled:
            raise ValueError("Dataset Balance resume requires its original native checkpoint.")
        return
    saved=json.loads(state.read_text(encoding="utf-8")).get("tcr_caption_contract")
    if saved is None and not enabled:
        return
    if not isinstance(saved,dict) or not enabled:
        raise ValueError("Dataset Balance checkpoint mode changed. Restore its prepared dataset or start from weights.")
    if (saved.get("readySha256")!=inputs.get("_tcr_sha") or saved.get("architecture")!=desc.arch_id or
            saved.get("batchSize")!=batch_size(desc,inputs)):
        raise ValueError("Dataset Balance checkpoint identity or batch size changed. Restore its original settings.")


def plan(desc, inputs):
    """The whole launch: problems first (a plan with problems must not start), then the stages in order."""
    from fizgig.families.checks import tidy_name
    inputs = dict(inputs)
    requested = _s(inputs.get("RESUME_TRAINING"))
    if requested and not os.path.isfile(requested):
        from fizgig.training.state_safety import resolve_state
        resolved = resolve_state(requested)
        if resolved is not None:
            inputs["RESUME_TRAINING"] = resolved
    if desc.key == "krea2":
        _family_values = inputs.get("FAMILY_OPTIONS") or {}
        _calibration_on = (_family_values.get("KREA2_DIRECTION_EDIT")
                           if "KREA2_DIRECTION_EDIT" in _family_values else _family_values.get("direction_edit"))
        if str(_calibration_on or "").strip().lower() in ("1", "true", "on", "yes"):
            inputs["VALIDATION_HOLDOUT"] = True
            inputs["VALIDATION_LOSS"] = True
    folder = _s(inputs.get("image_folder"))
    if folder and not os.path.isabs(folder):
        inputs["image_folder"] = os.path.abspath(folder)     # the subprocesses run from the Fizgig folder
    inputs["LORA_NAME"] = tidy_name(_s(inputs.get("LORA_NAME")))[0]
    if automagic(inputs) or prodigy(inputs):   # native global rate controller; image loss weights are independent
        inputs["ADAPTIVE_LR"] = False
    from fizgig.training.optimizer_metadata import MUON_DEFAULT_ARGS, PRODIGY_DEFAULT_ARGS, PRODIGY_PLUS_DEFAULT_ARGS, builtin_optimizer_args
    raw_oargs = builtin_optimizer_args(inputs.get("OPTIMIZER_TYPE"), inputs.get("OPTIMIZER_ARGS"))
    if _s(inputs.get("OPTIMIZER_TYPE")).lower() == "prodigyplus":
        inputs.update(LEARNING_RATE="1.0", ADAPTIVE_LR=False, FAMILY_EMA="Off", FAMILY_EMA_CPU=False,
                      MAX_GRAD_NORM="0", OPTIMIZER_ARGS=raw_oargs or PRODIGY_PLUS_DEFAULT_ARGS)
    elif prodigy(inputs):
        try:
            if float(inputs.get("LEARNING_RATE") or 0) < 0.1:
                inputs["LEARNING_RATE"] = 1.0
        except (TypeError, ValueError):
            inputs["LEARNING_RATE"] = 1.0
        inputs["OPTIMIZER_ARGS"] = raw_oargs or PRODIGY_DEFAULT_ARGS
    elif muon(inputs):
        inputs["OPTIMIZER_ARGS"] = raw_oargs or MUON_DEFAULT_ARGS
    elif _s(inputs.get("OPTIMIZER_TYPE")).lower() == "puresoap":
        from fizgig.training.optimizers import PURESOAP_DEFAULT_ARGS, PURESOAP_DEFAULT_LR
        # Preserve raw arguments for fail-closed validation, including stale advanced SOAP args.
        inputs["OPTIMIZER_ARGS"] = _s(inputs.get("OPTIMIZER_ARGS")) or PURESOAP_DEFAULT_ARGS
        if not _s(inputs.get("LEARNING_RATE")):
            inputs["LEARNING_RATE"] = PURESOAP_DEFAULT_LR
    else:
        inputs["OPTIMIZER_ARGS"] = raw_oargs
    try:
        _balance_context(desc, inputs)
        _balance_resume_admission(desc,inputs)
    except (OSError, ValueError, TypeError, KeyError) as e:
        return LaunchPlan(problems=[str(e)])
    p = LaunchPlan(problems=start_problems(desc, inputs))
    if inputs.get("_tcr_root"):
        p.console.append("[Dataset Balance] Exact planned captions; separate prepared data and cache.\n")
    if (inputs.get("smart_bucketing") or inputs.get("SMART_BUCKETING")) and (inputs.get("balance_buckets") or inputs.get("BALANCE_BUCKETS")):
        p.problems.append("Smart Bucketing and Balance Buckets are mutually exclusive.")
    _cp = detail_crops_problem(desc, inputs) if not p.problems else ""
    if _cp:
        p.problems.append(_cp)
    if not p.problems:
        try:
            p.dataset_toml = dataset_toml(desc, inputs)
        except (TypeError, ValueError):
            p.problems.append("Target Megapixels (Dataset) must be a number above 0")
    holdout_paths = []
    if not p.problems and _s(inputs.get("DATASET_CONFIG")):
        # the validation hold-out (on by default): its list written fresh every Start (an empty one when off, so a
        # list an interrupted run left can never hold pictures out of another), named in the TOML when it holds any
        from fizgig.training import holdout as _ho
        hpath = _ho.path_for(inputs["DATASET_CONFIG"])
        paths, names, how, why = holdout_pick(desc, inputs, p.dataset_toml)
        holdout_paths = list(paths)
        p.files.append((hpath, _ho.content(paths, names, how, why)))
        if why.startswith(("not found:", "picked images not found:")):
            outcome = ("Using only the available picks." if how == "picked" else
                       "Using an automatic hold-out if the dataset is large enough.")
            p.warnings.append(f"Validation {why}. {outcome} Re-pick the images to change this.")
        if paths:
            inputs["_holdout_file"] = hpath
            p.dataset_toml = dataset_toml(desc, inputs)
            shown = ", ".join(names[:6]) + (f" and {len(names) - 6} more" if len(names) > 6 else "")
            how_txt = _HOW.get(how, how)
            if how == "auto" and validation_groups(inputs) > 1:
                how_txt = ("picked by Fizgig: up to a fifth of the pictures in the main folder, spread over picture "
                           f"shapes, for {validation_groups(inputs)} validation groups")
            if why:
                how_txt = f"{how_txt}; {why.lstrip('; ').rstrip()}"
            p.console.append(f"[validation] Hold-out: {len(paths)} picture(s) set aside for validation for the whole "
                             f"run, never cached or trained as training pictures ({how_txt}): {shown}\n")
        elif why:
            p.console.append(f"[validation] Hold-out off for this run: {why}\n")
    missing = [k for k in ("python", "repo_dir", "DATASET_CONFIG", "LORA_OUTPUT_DIR", "NETWORK_DIM", "NETWORK_ALPHA",
                           "LEARNING_RATE", "MAX_TRAIN_EPOCHS", "SAVE_EVERY_N_EPOCHS", "SEED") if not _s(inputs.get(k))]
    if missing and not p.problems:
        p.problems.append(f"Missing settings: {', '.join(missing)}")
    if p.problems:
        return p                        # nothing to write or run
    # Freeze the geometry after hold-out selection, before preflight or any cache writes.
    from fizgig.dataset import smart_bucketing as _sb
    import toml as _toml
    smart_requested = bool(inputs.get("smart_bucketing") or inputs.get("SMART_BUCKETING"))
    balance_requested = bool(inputs.get("balance_buckets") or inputs.get("BALANCE_BUCKETS"))
    smart_active = (smart_requested and batch_size(desc, inputs) > 1
                    and set(desc.media or ()) == {"photo"} and not detail_crop_sizes(desc, inputs)
                    and not multi_person_on(desc, inputs) and not slider_on(desc, inputs) and not edit_on(desc, inputs)
                    and not stage_mp(desc, inputs))
    try:
        smart_state = {}
        if _s(inputs.get("RESUME_TRAINING")):
            state_file = os.path.join(_s(inputs["RESUME_TRAINING"]), "training_state.json")
            if os.path.isfile(state_file):
                import json as _json
                with open(state_file, encoding="utf-8") as f:
                    smart_state = _json.load(f)
        if smart_active:
            p.dataset_toml, messages = _sb.prepare_toml(p.dataset_toml, desc, holdout_paths,
                                                       saved_plans=smart_state.get("smart_bucket_plans"))
            p.console.extend(line + "\n" for line in messages)
        elif smart_requested:
            p.console.append("[smart buckets] Native buckets retained for this run: fixed batch above 1 and ordinary still-image buckets are needed.\n")
        smart_signature = _sb.signature(_toml.loads(p.dataset_toml)) if smart_active else None
        if _s(inputs.get("RESUME_TRAINING")):
            _sb.require_resume(smart_state.get("smart_bucket_layout"), smart_signature)
            if bool(smart_state.get("balance_bucket_mode")) != balance_requested:
                raise ValueError("Balance Buckets checkpoint mode changed; restore the saved mode or start from LoRA weights.")
    except (OSError, ValueError, TypeError, KeyError) as e:
        p.problems.append(f"Bucketing: {e}")
        return p
    p.files.append((inputs["DATASET_CONFIG"], p.dataset_toml))
    smp = stage_mp(desc, inputs)
    stage_cfg = ""
    if smp:                             # Start at a smaller size: that size's dataset, in its own cache folder
        stage_cfg = os.path.splitext(inputs["DATASET_CONFIG"])[0] + f"_stage{smp:g}.toml"
        p.files.append((stage_cfg, dataset_toml(desc, {**inputs, "megapixels": smp}, f"-{smp:g}mp")))
        p.console.append(f"[stages] the first {stage_until(inputs) * 100:.0f}% of the epochs at {smp:g} MP, then "
                         f"{float(inputs['megapixels']):g} MP\n")
    own = own_skipped_line(desc, inputs)
    if own:
        p.console.append(own)
    train = train_command(desc, inputs, p)
    people = [(f, s, w) for f, s, _why, w in multi_person_subjects(desc, inputs) if s and s["kind"] == "person"] \
        if multi_person_on(desc, inputs) else []
    if people:                          # the side-by-side pictures: people only (an animal or a style has none)
        cmd = [inputs["python"], os.path.join(inputs["repo_dir"], "src", "fizgig", "scripts", "multi_person.py"),
               "--ext", _s(inputs.get("caption_ext")) or ".txt"]
        if not inputs.get("FAMILY_MP_FACECROPS_FIRST", True):
            cmd.append("--no_face_first")
        for f, s, w in people:
            cmd += ["--subject", f, s["fused"], w]
        p.stages.append(Stage("Multi-person composites", cmd))
    resuming = inputs.get("resuming") or bool(_s(inputs.get("RESUME_TRAINING")))
    crop_sizes = detail_crop_sizes(desc, inputs)
    cache_checked = stage_cache_checked = None
    # Most image LoRAs only need two independent caches: VAE latents and caption embeddings.
    # The cache preflight checks image headers + cached tensor metadata (not decoded pixels).
    # On a fully valid cache, neither expensive subprocess is needed. With an edited caption
    # only the text stage runs; with an edited image only the latent stage runs.
    # Generated crops, isolation, edit/reference pairs and extra model-specific aux stages
    # still use the normal cache pipeline, where --skip_existing is the safety net.
    if (inputs.get("enable_cache", True) and not crop_sizes and not inputs.get("_tcr_root")
            and not multi_person_on(desc, inputs) and not edit_on(desc, inputs)
            and not slider_on(desc, inputs) and not option_tokens(desc, inputs)[1]):
        from fizgig.families.cache_preflight import scan as scan_caches
        source = dict(held_paths=holdout_paths, vae_model=_model(inputs, desc, "vae"),
                      text_model=_model(inputs, desc, "text_encoder"))
        cache_checked = scan_caches(desc, p.dataset_toml, **source)
        if stage_cfg:
            stage_toml = next((body for path, body in p.files if path == stage_cfg), "")
            if stage_toml:
                stage_cache_checked = scan_caches(desc, stage_toml, **source)
        proven = [v for v in (cache_checked, stage_cache_checked) if v is not None]
        if proven:
            count = sum(v["checked"] for v in proven)
            lat, txt = sum(v["latents"] for v in proven), sum(v["text"] for v in proven)
            p.console.append(f"[cache] Checked {count} picture(s): {lat} image cache(s) and "
                             f"{txt} caption cache(s) need updating; reusing everything else.\n")
            if (lat or txt) and resuming:
                inputs["recache"] = True
    if (resuming and inputs.get("enable_cache", True) and cache_checked is not None
            and stage_cfg and stage_cache_checked is None):
        # The first-stage cache has an unknown layout: don't omit its incremental
        # verification just because the main-resolution cache is complete.
        inputs["recache"] = True
    if smart_signature and resuming and cache_checked is None and inputs.get("enable_cache", True):
        inputs["recache"] = True  # unknown provenance must check the frozen bucket geometry
    if cache_checked is None and resuming and not inputs.get("recache") and inputs.get("enable_cache", True):
        # Legacy/complex layouts keep their established resume behavior: only
        # recheck when something is missing, instead of scanning every video/paired
        # image again on every resume. The strict fast path above covers plain photos.
        # Hold-outs are taken from this Start, not the returned list on disk.
        n = uncached_pictures(p.dataset_toml, held_paths=holdout_paths)
        if desc.key == "krea2":
            # Complex layouts (notably shuffled captions) have no fast provenance scan.
            # An incremental cache pass validates fingerprint and variants, even on resume.
            inputs["recache"] = True
            p.console.append("[cache] Checking Krea 2 cache provenance before resume.\n")
        if n:
            inputs["recache"] = True
            p.console.append(f"[cache] {n} picture(s) have no cache - caching them before the run resumes.\n")
    if crop_sizes:                      # before caching: the crops (and their captions) the dataset blocks name
        from fizgig.krea2.caption_text import recaption_instruction
        instr = os.path.splitext(inputs["DATASET_CONFIG"])[0] + "_crops_instruction.txt"
        p.files.append((instr, recaption_instruction("style", inputs.get("caption_overrides") or {})[1]))
        cmd = [inputs["python"], os.path.join(inputs["repo_dir"], "src", "fizgig", "scripts", "detail_crops.py"),
               "--folder", _s(inputs.get("image_folder")), "--captioner", _s(inputs.get("captioner")),
               "--instruction_file", instr, "--ext", _s(inputs.get("caption_ext")) or ".txt"]
        rw = detail_crops_captioner(inputs)
        if rw:
            import json as _json
            cmd += ["--recaption_with", _json.dumps(rw)]
        for mp in crop_sizes:
            cmd += ["--mp", f"{mp:g}"]
        trig = _s(inputs.get("caption_trigger"))
        if trig and trig.lower() != "trigger_word":
            cmd += ["--trigger", trig]
        p.stages.append(Stage("Detail crops", _dash_values(cmd)))
    if caches(desc, inputs):
        if cache_checked is None or cache_checked["latents"]:
            p.stages.append(Stage("Cache Preparation", cache_command(desc, inputs, "latents")))
        if cache_checked is None or cache_checked["text"]:
            p.stages.append(Stage("Text Encoder Caching", cache_command(desc, inputs, "text")))
    if stage_cfg:
        if caches(desc, inputs):
            if stage_cache_checked is None or stage_cache_checked["latents"]:
                p.stages.append(Stage(f"Cache Preparation ({smp:g} MP)",
                                      cache_command(desc, inputs, "latents", stage_cfg)))
            if stage_cache_checked is None or stage_cache_checked["text"]:
                p.stages.append(Stage(f"Text Encoder Caching ({smp:g} MP)",
                                      cache_command(desc, inputs, "text", stage_cfg)))
        train += ["--stage_dataset_config", stage_cfg, "--stage_until", f"{stage_until(inputs):g}",
                  "--stage_blend", f"{STAGE_BLEND:g}"]
    p.stages.append(Stage("Training", train))
    return p


def active_dataset_folders(desc, st, *, subs=None):
    """The same source directories emitted as dataset blocks (excluding generated composites)."""
    subs = run_subfolders(desc, st) if subs is None else subs
    extra = st.get("extra_folders") or [] if desc.multi_concept else []
    return sorted({os.path.abspath(f) for f in
                   [_s(st.get("image_folder")), *extra, reg_folder(desc, st),
                    *(p for _, p in subs)] if f})


def form_dataset_folders(desc, values):
    """Mirror the active dataset blocks, including subjects and regularisation."""
    from fizgig.families import form
    v = {**form.DEFAULTS, **values}
    kind = form._kind(desc, v)
    multi = bool(v.get("FAMILY_MULTICONCEPT")) and desc.multi_concept and kind not in ("edit", "slider")
    st = {**v, "subfolders": bool(v.get("TRAIN_SUBFOLDERS")), "multiconcept": multi,
          "extra_folders": [v.get(d) for d, _, _ in form.CONCEPT_ROWS[:form.concept_count(v)-1]] if multi else []}
    st.update(FAMILY_FT=kind == "finetune", FAMILY_EDIT=kind == "edit", FAMILY_SLIDER=kind == "slider")
    if lora_reg_on(desc, st):
        st.update(multiconcept=False, extra_folders=[], FAMILY_DOP=False, FAMILY_MULTI_PERSON=False)
    return active_dataset_folders(desc, st)


