"""Apple Silicon training controls. Keep the registry, saved presets and run history intact."""

from dataclasses import replace

from fizgig.families import form, launch
from fizgig.families.macos import SUPPORTED_FAMILIES, model_files
from fizgig.utils.gpu_backend import mps_requested

_FIXED = {
    "OPTIMIZER_TYPE": "adamw",
    "NETWORK_TYPE": form.NETWORK_TYPES["lora"],
    "FAMILY_PRECISION": launch.PRECISION_LABELS["bf16"],
    "BLOCKS_SWAP": "0",
    "COMPILE_BLOCKS": "Off",
}


def browser_family(desc, *, planning=False):
    """Offer single-image training and previews on the training checkpoint.

    Planning still needs to recognize an Edit request from a saved CUDA draft so it can report
    the unsupported mode rather than silently running a different kind of training.
    """
    if not mps_requested() or getattr(desc, "key", None) not in SUPPORTED_FAMILIES:
        return desc
    return replace(desc, model_files=model_files(desc), text_encoder_builds=(),
                   edit_training=planning and desc.edit_training,
                   reference_strength=False, activation_cache=False, int8_attention=False,
                   speed_loras=(), preview_speed_lora="", samples_turbo_tick=False,
                   preview_look_tick="", preview_look_on=False, preview_small_card_option=0,
                   train_preview_checkpoint=False, preview_checkpoint_on=False, preview_checkpoint_sampling=None,
                   workbench_checkpoint_follows_tick=False, workbench_render_choice=False, preview_labels=(),
                   samples_text=tuple((key, text) for key, text in desc.samples_text if key != "banner"))


def builtin_presets(desc):
    """One source for the initial form, preset list and Apply preset request."""
    presets = desc.presets or ()
    if not mps_requested() or getattr(desc, "key", None) not in SUPPORTED_FAMILIES:
        return presets
    # Keep each family's rank, alpha, learning rate and epoch count.
    standard = [(name, values) for name, values in presets
                if not any(values.get(key) for key in ("FAMILY_SLIDER", "FAMILY_FT", "FAMILY_EDIT"))
                and values.get("OPTIMIZER_TYPE") != "polora"]
    if desc.key == "anima":
        from fizgig.families.anima import _preset as anima_preset

        # Start with the one-epoch Safari reference run. Keep the longer recipes available.
        standard.insert(0, ("✨ Anima Standard (rank 16, alpha 8, 1e-4)",
                            {**anima_preset(16, 1e-4, epochs=1), "NETWORK_ALPHA": 8}))
    return [(name, {**values, **_FIXED, "OPTIMIZER_ARGS": "", "KREA2_AUTO_RECAPTION": False,
                    "BATCH_SIZE": "1", "DATASET_MEGAPIXELS": str(min(float(values["DATASET_MEGAPIXELS"]), 0.5))})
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
    family["prefs_title"] = f"Model Paths ({name}) · Apple MPS"
    if family["key"] == "anima":
        family["prefs_intro"] = ("Choose the three split files below. For offline use, keep tokenizer/tokenizer.json "
                                 "and t5_tokenizer/tokenizer.json in the model folder or set FIZGIG_ANIMA_TOKENIZERS "
                                 "to their shared parent folder. Training and previews use Anima Base.")
    elif family["key"] == "moss_image":
        for file in family["model_files"]:
            if file["role"] == "dit":
                file["hint"] = "Use MOSS-Image Base BF16 for training and previews."
            elif file["role"] == "text_encoder":
                file["hint"] = "Use the BF16 encoder. MPS reads its layers from disk as needed."
    family["form"]["presets"] = family["presets"]
    for section in family["form"]["sections"]:
        for row in section["rows"]:
            key = row["key"]
            if key in _FIXED:
                value = _FIXED[key]
                row.update(kind="choice", choices=[value], default=value, hint="", tip="")
            elif key == "FAMILY_KIND":
                row.update(choices=[row["default"]], sets={})
            elif key == "BATCH_SIZE":
                row.update(choices=list(launch.BATCH_SIZES), hint="Start with one image per step to save memory.")
            elif key in ("SAMPLE_WIDTH", "SAMPLE_HEIGHT"):
                row["default"] = "512"


def configure_state(state, values, error):
    """Avoid CUDA memory probes. Let users undo incompatible settings loaded from old presets."""
    hidden = {"RECAPTION_FIRST", "RECAPTION_SECOND", "INT8_ROTATED_BACKWARD"}
    if values.get("SAMPLE_REFERENCE"):
        # This field isn't available on the Mac form. Clear a stale path when restoring a draft.
        state["force"]["SAMPLE_REFERENCE"] = ""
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
