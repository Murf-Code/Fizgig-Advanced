"""Shared checks for the experimental Apple Silicon training path. No PyTorch import in the UI."""

# Each family uses its own model files and driver. Additional families must qualify both
# training and inference on the native BF16, non-streaming path before they appear here.
SUPPORTED_FAMILIES = ("anima", "sdxl")


def model_problem(family, precision="auto", swap=0, *, alternate_preview=False):
    if family not in SUPPORTED_FAMILIES:
        return "Choose Anima Base v1.0 or SDXL for Apple MPS."
    if precision not in ("auto", "bf16"):
        return "Apple MPS requires a BF16 base. Choose BF16 or Auto."
    if swap not in (-1, 0):
        return "Apple MPS uses unified memory. Set Block Swap to 0 or Auto."
    if alternate_preview:
        return "Apple MPS previews use the training model. Disable Turbo and alternate preview checkpoints."


def training_problem(family, *, precision, swap, optimizer, optimizer_args, network, finetune,
                     slider, compile_blocks, recaption, alternate_preview=False):
    problem = model_problem(family, precision, swap, alternate_preview=alternate_preview)
    if problem:
        return problem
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
