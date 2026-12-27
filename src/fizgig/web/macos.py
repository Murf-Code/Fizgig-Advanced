"""Apple Silicon training controls. Keep the registry, saved presets and run history intact."""

from dataclasses import replace

from fizgig.families import form, launch
from fizgig.families.macos import SUPPORTED_FAMILIES
from fizgig.utils.gpu_backend import mps_requested

_FIXED = {
    "OPTIMIZER_TYPE": "adamw",
    "NETWORK_TYPE": form.NETWORK_TYPES["lora"],
    "FAMILY_PRECISION": launch.PRECISION_LABELS["bf16"],
    "BLOCKS_SWAP": "0",
    "COMPILE_BLOCKS": "Off",
}


def browser_family(desc):
    """Use Anima Base for training and previews, even when Turbo paths are saved in Preferences."""
    if not mps_requested() or getattr(desc, "key", None) != "anima":
        return desc
    return replace(desc, model_files=tuple(f for f in desc.model_files if f.role not in ("speed_lora", "preview_dit")),
                   speed_loras=(), preview_speed_lora="", train_preview_checkpoint=False,
                   preview_checkpoint_sampling=None, workbench_checkpoint_follows_tick=False,
                   workbench_render_choice=False, preview_labels=(), int8_attention=False)


def builtin_presets(desc):
    """One source for the initial form, preset list and Apply preset request."""
    presets = desc.presets or ()
    if not mps_requested() or getattr(desc, "key", None) not in SUPPORTED_FAMILIES:
        return presets
    # Keep each family's rank, alpha, learning rate and epoch count.
    standard = [(name, values) for name, values in presets
                if not values.get("FAMILY_SLIDER") and not values.get("FAMILY_FT")
                and values.get("OPTIMIZER_TYPE") != "polora"]
    return [(name, {**values, **_FIXED, "OPTIMIZER_ARGS": "", "KREA2_AUTO_RECAPTION": False,
                    "BATCH_SIZE": "1", "DATASET_MEGAPIXELS": "0.5"})
            for name, values in sorted(standard, key=lambda item: item[1]["NETWORK_DIM"])]


def configure_schema(schema):
    """Put supported families first in the picker and Preferences. Keep the catalog for other tools and history."""
    schema.update(mps=True, order=list(SUPPORTED_FAMILIES))
    order = {key: index for index, key in enumerate(SUPPORTED_FAMILIES)}
    schema["families"].sort(key=lambda family: order.get(family["key"], len(order)))
    for family in schema["families"]:
        if family["key"] in order:
            _configure_family(family)


def _configure_family(family):
    name = "Anima Base v1.0" if family["key"] == "anima" else family["display_name"]
    family["gui_label"] = f"{name} · Apple MPS (experimental)"
    if family["key"] == "anima":
        family["prefs_title"] = f"Model Paths ({name})"
        family["prefs_intro"] = ("Choose the three split files below. For offline use, keep tokenizer/tokenizer.json "
                                 "and t5_tokenizer/tokenizer.json in the model folder or set FIZGIG_ANIMA_TOKENIZERS "
                                 "to their shared parent folder. Training and previews use Anima Base.")
    family["form"]["presets"] = family["presets"]
    for section in family["form"]["sections"]:
        for row in section["rows"]:
            key = row["key"]
            if key in _FIXED:
                value = _FIXED[key]
                row.update(kind="choice", choices=[value], default=value, hint="", tip="")
            elif key == "FAMILY_KIND":
                row["choices"] = [row["default"]]
            elif key == "BATCH_SIZE":
                row.update(choices=list(launch.BATCH_SIZES), hint="Start with one image per step to save memory.")
            elif key in ("SAMPLE_WIDTH", "SAMPLE_HEIGHT"):
                row["default"] = "512"


def configure_state(state, values, error):
    """Avoid CUDA memory probes. Let users undo incompatible settings loaded from old presets."""
    hidden = {"RECAPTION_FIRST", "RECAPTION_SECOND", "INT8_ROTATED_BACKWARD"}
    if values.get("KREA2_AUTO_RECAPTION"):
        state["notes"]["KREA2_AUTO_RECAPTION"] = "Turn off auto-recaptioning before training on Apple MPS."
    else:
        hidden.add("KREA2_AUTO_RECAPTION")
    state["hidden"] = sorted(set(state["hidden"]) | hidden)
    if str(values.get("BATCH_SIZE") or "").lower() == "auto":
        state["notes"]["BATCH_SIZE"] = "Auto uses one image per step on Apple MPS."
    state["vram_plan"] = {"unavailable": True, "reason": error or
                          "Apple Silicon shares memory between the CPU and GPU. "
                          "Check Unified RAM in the sidebar as you train."}
