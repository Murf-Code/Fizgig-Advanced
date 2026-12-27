"""Reload an export through Studio's adapter path and compare two fixed-seed renders."""
from pathlib import Path

from fizgig.families.lora import FamilyLoRA
from fizgig.families.registry import get
from fizgig.training.numerical_safety import require_finite, require_finite_tensors
from fizgig.utils.device import empty_device_cache

# isort: split
# Import Fizgig first so PyTorch sees the Mac fallback setting.
import numpy as np
import torch
from safetensors.torch import load_file


@torch.no_grad()
def verify_reload(checkpoint: str, lora: str, device: str, out_dir: Path, *, family="sdxl",
                  text_encoder=None, vae_path=None, tiny=False) -> dict:
    """Validate weights and renders. A very small update may round away in the decoded pixels."""
    size, steps = (64, 2) if tiny or checkpoint == "tiny" else (512, 4)
    seed = 42
    weights = load_file(lora)
    require_finite_tensors(weights.items(), f"exported {family} LoRA")
    desc = get(family)
    # Match the M1 Pro reference renders without changing Studio's sampling defaults.
    cfg = 3.0 if family == "anima" else desc.preview_cfg
    expected = sum(key.endswith(f".{desc.lora.up}.weight") for key in weights)
    if not expected or expected != sum(key.endswith(f".{desc.lora.down}.weight") for key in weights):
        raise RuntimeError(f"Missing or incomplete {family} LoRA weight pairs")
    del weights

    # Release each component before loading the next to conserve unified memory.
    driver = desc.load_driver()
    driver.set_options({})
    te = driver.load_text_encoder(text_encoder or checkpoint, device)
    try:
        cond, neg = driver.encode_text(te, ["green", "red"])
    finally:
        driver.unload_text_encoder(te)
    del te
    unet = driver.load_dit(checkpoint, device).eval()
    net = FamilyLoRA(unet, driver, device)
    if family in ("anima", "anima_29b") and expected != len(net.targets):
        raise RuntimeError(f"Expected all {len(net.targets)} {family} LoRA targets, found {expected}")
    loaded = net.add_file(lora, "export")
    if loaded != expected:
        raise RuntimeError(f"Reloaded {loaded} of {expected} exported {family} LoRA modules")
    net.move_adapter("export", device)
    latents = {}
    for label in ("base", "adapted"):
        net.set_enabled("export", label == "adapted")
        z = driver.generate(unet, cond, size, size, steps=steps, seed=seed, cfg=cfg, neg_cond=neg)
        require_finite(z, f"{label} preview latents")
        latents[label] = z.float().cpu()
    if tiny and torch.equal(latents["base"], latents["adapted"]):
        raise RuntimeError(f"Reloaded {family} LoRA had no effect on the miniature model's latents")
    del net, unet, z
    empty_device_cache(device)

    out_dir.mkdir(parents=True, exist_ok=True)
    vae = driver.load_vae(vae_path or checkpoint, device)
    # Catch a decoder overflow before the driver clamps and converts the output to bytes.
    hook = vae.decoder.register_forward_hook(lambda _, args, img: require_finite(img, "VAE output"))
    pixels = {}
    try:
        for label, z in latents.items():
            image = driver.decode(vae, z, size, size)
            if image.size != (size, size):
                raise RuntimeError(f"Unexpected {label} preview size {image.size}")
            pixels[label] = np.asarray(image.convert("RGBA"), dtype=np.int16)
            image.save(out_dir / f"{label}.png")
    finally:
        hook.remove()
    diff = np.abs(pixels["base"] - pixels["adapted"])
    return {
        "loaded_modules": loaded, "seed": seed, "steps": steps, "size": size, "cfg": cfg,
        "latent_mae": float((latents["base"] - latents["adapted"]).abs().mean()),
        "pixel_mae": float(diff.mean()), "changed_pixels": int(np.count_nonzero(diff.any(axis=-1))),
    }
