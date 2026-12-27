"""Local Anima split models and tokenizer layout. Safe in the torch-free browser process."""

import os
from pathlib import Path

from fizgig.utils.gpu_backend import mps_requested

WEIGHTS = {
    "anima_dit": "diffusion_models/anima-base-v1.0.safetensors",
    "anima_text_encoder": "text_encoders/qwen_3_06b_base.safetensors",
    "anima_vae": "vae/qwen_image_vae.safetensors",
}
TOKENIZERS = ("tokenizer/tokenizer.json", "t5_tokenizer/tokenizer.json")


def model_root():
    configured = os.environ.get("FIZGIG_ANIMA_MODELS")
    if configured:
        return Path(configured).expanduser().absolute()
    # A local Fizgig extraction next to the project's existing models directory.
    return Path(__file__).resolve().parents[4] / "models"


def split_paths(root, family="anima"):
    """Both versions share text and VAE files but have distinct preference keys and DiTs."""
    root = Path(root).expanduser().absolute()
    weights = dict(WEIGHTS)
    if family == "anima_29b":
        weights["anima_dit"] = "diffusion_models/Anima-2.9B-preview-v1.safetensors"
    if not (root / weights["anima_dit"]).is_file() and (root / "split_files").is_dir():
        root = root / "split_files"
    return {key.replace("anima", family, 1): root / path for key, path in weights.items()}


def browser_defaults(prefs):
    """Keep explicit preferences, and offer a complete local split set on first launch."""
    root = model_root()
    for family in ("anima", "anima_29b"):
        files = split_paths(root, family)
        if all(path.is_file() for path in files.values()):
            prefs = {**prefs, **{k: str(p) for k, p in files.items() if not prefs.get(k)}}
    return prefs


def tokenizer_root(text_encoder=None):
    """Find both tokenizer files together. An explicit override must never fall through to the Hub."""
    override = os.environ.get("FIZGIG_ANIMA_TOKENIZERS")
    if override:
        root = Path(override).expanduser().absolute()
        missing = [name for name in TOKENIZERS if not (root / name).is_file()]
        if missing:
            raise FileNotFoundError(f"FIZGIG_ANIMA_TOKENIZERS is missing {', '.join(missing)} under {root}")
        return root
    candidates = []
    if text_encoder:
        parent = Path(text_encoder).expanduser().absolute().parent
        candidates.append(parent)
        if parent.name == "text_encoders":
            candidates.append(parent.parent)
            if parent.parent.name == "split_files":
                candidates.append(parent.parent.parent)
    if os.environ.get("FIZGIG_ANIMA_MODELS") or mps_requested():
        candidates.append(model_root())
    for base in candidates:
        for root in (base / "training/anima-base-v1.0", base):
            if all((root / name).is_file() for name in TOKENIZERS):
                return root
    return None
