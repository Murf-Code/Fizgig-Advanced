"""Shared checks for the experimental Apple Silicon training path. No PyTorch import in the UI."""

from dataclasses import replace

from fizgig.utils.gpu_backend import mps_requested

# Explicit opt-in for drivers with a resident BF16 image LoRA path.
SUPPORTED_FAMILIES = ("anima", "sdxl", "anima_29b", "zimage", "zimage_base", "flux3", "qwen_image21", "moss_image")


def model_files(desc):
    """Training and Studio use the same base. Keep frozen training adapters, skip preview-only weights."""
    if not mps_requested() or desc.key not in SUPPORTED_FAMILIES:
        return desc.model_files
    files = []
    for f in desc.model_files:
        if f.role in ("speed_lora", "preview_dit", "look_lora"):
            continue
        if desc.key == "moss_image" and f.role == "text_encoder":
            # The alternative is packed INT8 and needs CUDA kernels.
            f = replace(f, alt_repo="", alt_path="", alt_label="", alt_note="", alt_size_gb=0., fetch_choice=())
        files.append(f)
    return tuple(files)


def model_problem(family, precision="auto", swap=0, *, alternate_preview=False):
    if family not in SUPPORTED_FAMILIES:
        return f"{family} is unavailable for Apple MPS training. Choose a supported image model."
    if precision not in ("auto", "bf16"):
        return "Apple MPS requires a BF16 base. Choose BF16 or Auto."
    if swap not in (-1, 0):
        return "Apple MPS uses unified memory. Set Block Swap to 0 or Auto."
    if alternate_preview:
        return "Apple MPS previews use the training model. Disable Turbo acceleration and alternate preview checkpoints."


def training_problem(family, *, precision, swap, optimizer, optimizer_args, network, finetune,
                     slider, compile_blocks, recaption, edit=False, alternate_preview=False):
    problem = model_problem(family, precision, swap, alternate_preview=alternate_preview)
    if problem:
        return problem
    if edit:
        return "Apple MPS supports standard LoRA training without edit pairs or reference images."
    if finetune or slider or str(network).lower() != "lora":
        return "Choose standard LoRA training on Apple MPS. Fine-tuning, sliders and LoKR are unavailable."
    if str(optimizer or "adamw").strip().lower() != "adamw":
        return "Choose AdamW for Apple MPS. Other optimizers are unavailable in this version."
    from fizgig.training.optimizer_metadata import builtin_optimizer_args, parse_optimizer_args
    try:
        args = parse_optimizer_args(builtin_optimizer_args("adamw", optimizer_args))
    except ValueError as exc:
        return str(exc)
    if any(args.get(k) for k in ("fused", "capturable", "foreach")):
        return "Remove fused, capturable and foreach overrides from AdamW arguments on Apple MPS."
    if str(compile_blocks or "off").lower() not in ("auto", "off"):
        return "Set Compile Blocks to Off or Auto on Apple MPS."
    if recaption:
        return "Turn off automatic recaptioning during training on Apple MPS."


def place_text_encoder(model, device):
    """Keep BF16 weights file-backed when the encoder would compete with an already loaded DiT.

    This is for frozen text-only Qwen models loaded with mmap and assign=True. Accelerate's
    hooks materialise weights for each module call. The diffusion model stays in place.
    """
    import torch
    if torch.device(device).type == "mps":
        import logging

        import psutil
        from accelerate import cpu_offload

        torch.mps.empty_cache()
        room = min(psutil.virtual_memory().available,
                   torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory())
        weights = sum(p.numel() * p.element_size() for p in model.parameters())
        if weights + 2 * 1024 ** 3 > room:
            logging.getLogger(__name__).info("[text encoder] Streaming BF16 weights on Apple MPS")
            return cpu_offload(model, execution_device=device)
    return model.to(device)
