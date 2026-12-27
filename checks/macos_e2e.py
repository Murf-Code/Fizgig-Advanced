"""Exercise the Mac port with an isolated synthetic dataset, saved state and reloaded LoRA."""

import argparse
import gc
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def training_settings(tiny):
    """Record the same settings that go to the trainer, including the M1 Pro reference recipe."""
    return {
        "network_dim": 2 if tiny else 16,
        "network_alpha": 1 if tiny else 8,
        "learning_rate": 1e-4,
        "optimizer_type": "adamw",
        "precision": "bf16",
        "blocks_to_swap": 0,
        "gradient_checkpointing": True,
    }


def dataset(root, side, batch_size):
    import toml
    from PIL import Image, ImageDraw

    images = root / "sample images"
    images.mkdir()
    image = Image.new("RGB", (side, side), "#dfffea")
    ImageDraw.Draw(image).rectangle((side // 4, side // 4, side * 3 // 4, side * 3 // 4), fill="#168141")
    image.save(images / "square.png")
    (images / "square.txt").write_text("a green square", encoding="utf-8")
    config = root / "dataset.toml"
    config.write_text(
        toml.dumps(
            {
                "general": {
                    "resolution": [side, side],
                    "caption_extension": ".txt",
                    "batch_size": batch_size,
                },
                "datasets": [
                    {
                        "image_directory": str(images),
                        "cache_directory": str(root / "cache"),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return str(config)


def use_tiny_models(stack, driver):
    """Use the very same randomly initialized base on each load, including adapter inference."""
    import torch
    from macos_sdxl_smoke import tiny_encoders, tiny_unet, tiny_vae

    def loader(factory):
        def load(self, path, device):
            # All three factories construct the model on CPU before transferring it.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(2026)
                return factory(device)

        return load

    for method, factory in (
        ("load_dit", tiny_unet),
        ("load_vae", tiny_vae),
        ("load_text_encoder", tiny_encoders),
    ):
        stack.enter_context(patch.object(driver, method, loader(factory)))


def check_state(output, epoch, target):
    import torch
    from PIL import Image

    from fizgig.training.state_safety import verified_state

    state = output / f"validation-{epoch:06d}-state"
    require(
        verified_state(str(state), fresh=True),
        f"Invalid training state for epoch {epoch}",
    )
    meta = json.loads((state / "training_state.json").read_text())
    require(
        meta["epoch"] == meta["global_step"] == epoch,
        "Unexpected epoch or optimizer step",
    )
    require(meta["optimizer"] == "AdamW", "Expected AdamW")
    rng = torch.load(state / "rng.pt", weights_only=True, map_location="cpu")
    require(
        "training_generator" in rng and (target != "mps" or "mps" in rng),
        "Missing RNG state",
    )
    previews = list((output / "sample").glob(f"validation_e{epoch:06d}_*.png"))
    require(previews, f"No preview for epoch {epoch}")
    with Image.open(previews[0]) as image:
        image.verify()
    return state


def compare_runs(first, resumed):
    import torch
    from PIL import Image
    from safetensors.torch import load_file

    final = [root / "validation-000002-state" for root in (first, resumed)]
    snapshots = [
        json.loads((state / "training_state.json").read_text())["validation_snapshot"] for state in final
    ]
    require(snapshots[0] and snapshots[0] == snapshots[1], "Validation snapshot changed on resume")
    losses, previews = [], []
    for output in (first, resumed):
        log = output / ".fizgig_loss_validation.jsonl"
        entries = [json.loads(s) for s in log.read_text().splitlines()]
        losses.append(next(e["v"] for e in entries if e.get("k") == "val" and e["s"] == 2))
        with Image.open(next((output / "sample").glob("validation_e000002_*.png"))) as image:
            previews.append((image.size, image.convert("RGB").tobytes()))
    opt_a, opt_b = (
        torch.load(state / "optimizer.pt", weights_only=True, map_location="cpu")["state"] for state in final
    )
    require(opt_a and opt_a.keys() == opt_b.keys(), "Different optimizer parameter sets after resume")
    moments = all(
        torch.equal(opt_a[k][key], opt_b[k][key]) for k in opt_a for key in ("exp_avg", "exp_avg_sq", "step")
    )
    del opt_a, opt_b
    a, b = (load_file(root / "validation.safetensors") for root in (first, resumed))
    require(a and a.keys() == b.keys(), "Different LoRA tensor sets after resume")
    for model in (a, b):
        require(
            all(torch.isfinite(t).all() for t in model.values()),
            "Nonfinite LoRA tensor",
        )
        require(
            any(t.any() for k, t in model.items() if k.endswith("lora_up.weight")),
            "No LoRA update",
        )
    peak = max(float((a[k].float() - b[k].float()).abs().max()) for k in a)
    return {
        "validation_loss": losses,
        "identical_preview_pixels": previews[0] == previews[1],
        "identical_adamw_state": moments,
        "exported_tensors": len(a),
        "max_abs_export_delta": peak,
        "identical_exports": all(torch.equal(a[k], b[k]) for k in a),
    }


def run(root, files, target, report, stage):
    # Load Fizgig first to set the MPS fallback policy before torch imports.
    from fizgig.utils.gpu_backend import default_device

    # isort: split
    import torch

    family = report["family"]
    tiny = not files
    report.update(torch=str(torch.__version__), mps_available=torch.backends.mps.is_available())
    if target == "mps":
        require(
            sys.platform == "darwin" and platform.machine() == "arm64" and default_device() == "mps",
            "Mac validation requires native arm64 Python on Apple Silicon with working MPS.",
        )
        report["chip"] = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        report["memory_gib"] = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 2**30
    else:
        torch.set_num_threads(1)
    stage("Web server")
    subprocess.run([sys.executable, str(ROOT / "checks/macos_web_e2e.py")], check=True)
    from fizgig.families import cache, train
    if family == "sdxl":
        stage("SDXL smoke")
        subprocess.run(
            [sys.executable, str(ROOT / "checks/macos_sdxl_smoke.py"), "--device", target],
            check=True,
        )
        from fizgig.sdxl.driver import SDXLDriver
        owner, method = SDXLDriver, "_unet"
    else:
        from fizgig.anima.model import Anima
        owner, method = Anima, "forward_mini_train_dit"

    config = dataset(root, report["training_side"], report["batch_size"])
    checks = {"training": 0, "inference": 0}
    report["unet_calls" if family == "sdxl" else "dit_calls"] = checks
    original = getattr(owner, method)

    def observed_forward(self, *args, **kwargs):
        dit, x = (self, args[0]) if family == "anima" else args[:2]
        require(
            next(dit.parameters()).device.type == x.device.type == target,
            "Unexpected training or inference device",
        )
        checks["training" if torch.is_grad_enabled() else "inference"] += 1
        return original(self, *args, **kwargs)

    with ExitStack() as stack:
        if target == "cpu":
            stack.enter_context(patch.object(train, "default_device", return_value="cpu"))
            stack.enter_context(patch.object(cache, "default_device", return_value="cpu"))
        if family == "anima":
            if tiny:
                stage("Prepare miniature split files")
                from macos_anima_fixture import prepare_anima
                files, folder = prepare_anima(stack, root / "models")
                os.environ["FIZGIG_ANIMA_TOKENIZERS"] = str(folder)
            checkpoint, te, vae = (files[k] for k in ("anima_dit", "anima_text_encoder", "anima_vae"))
        else:
            if tiny:
                use_tiny_models(stack, SDXLDriver)
            checkpoint = te = vae = files.get("sdxl_checkpoint", "tiny")
        stack.enter_context(patch.object(owner, method, observed_forward))
        for kind in ("latents", "text"):
            stage("Cache " + kind)
            with patch.object(
                sys,
                "argv",
                [
                    "cache",
                    "--stage",
                    kind,
                    "--model",
                    vae if kind == "latents" else te,
                    "--dataset_config",
                    config,
                    "--family",
                    family,
                ],
            ):
                cache.main()
        first, resumed = root / "uninterrupted", root / "resumed"
        preview = 64 if tiny else 512
        options = {
            **report["training"],
            "max_train_epochs": 2,
            "save_state": True,
            "save_state_on_train_end": True,
            "validation_loss": True,
            "validation_timesteps": 1,
            "validation_images": 1,
            "te_path": te,
            "vae_path": vae,
            "sample_prompts": ["green"],
            "sample_negative": "red",
            "sample_every_n_epochs": 1,
            "sample_width": preview,
            "sample_height": preview,
            "sample_steps": 2 if tiny else 4,
            "seed": 42,
            "sample_seed": 42,
        }
        for output in (first, resumed):
            stage("Two epochs" if output == first else "Resume from epoch one")
            before = checks["training"]
            train.train_family(family, checkpoint, config, str(output), "validation", **options)
            require(
                checks["training"] - before == (2 if output == first else 1),
                "Unexpected training step count",
            )
            if output == first:
                options["resume_state_dir"] = str(check_state(output, 1, target))
                # Resuming in a separate directory keeps both exports available for comparison.
                resumed.mkdir()
                for snapshot in first.glob(".fizgig_val_validation*.pt"):
                    shutil.copyfile(snapshot, resumed / snapshot.name)
            check_state(output, 2, target)
            gc.collect()
            if target == "mps":
                torch.mps.synchronize()
                torch.mps.empty_cache()
        stage("Compare exported weights")
        report["resume"] = compare_runs(first, resumed)
        stage("Reload exported LoRA")
        from macos_lora_reload import verify_reload

        report["reload"] = verify_reload(checkpoint, str(resumed / "validation.safetensors"), target, root,
                                         family=family, text_encoder=te, vae_path=vae, tiny=tiny)
        require(checks["inference"] > 0, "No inference on the requested device")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("sdxl", "anima"), help="Without weights, run a tiny offline test.")
    parser.add_argument("--checkpoint", type=Path, help="Use a full local SDXL .safetensors checkpoint.")
    parser.add_argument("--anima-root", type=Path, help="Local Anima models directory containing the split weights.")
    parser.add_argument("--dit", type=Path, help="Anima Base v1.0 DiT file")
    parser.add_argument("--text-encoder", type=Path, help="Qwen3 0.6B base file")
    parser.add_argument("--vae", type=Path, help="Qwen-Image VAE file")
    parser.add_argument("--tokenizers", type=Path, help="Directory with tokenizer/ and t5_tokenizer/")
    parser.add_argument("--output", type=Path, default=ROOT / "user_data" / "validation")
    parser.add_argument(
        "--cpu-control",
        action="store_true",
        help="Linux development check with tiny models only.",
    )
    args = parser.parse_args()
    anima = any((args.anima_root, args.dit, args.text_encoder, args.vae, args.tokenizers))
    family = args.family or ("anima" if anima else "sdxl")
    if args.cpu_control and (args.checkpoint or anima or sys.platform != "linux"):
        parser.error("CPU control is reserved for tiny Linux tests.")
    if (args.checkpoint and family != "sdxl") or (anima and family != "anima"):
        parser.error("Use --checkpoint for SDXL or --anima-root for Anima.")
    files = {"sdxl_checkpoint": args.checkpoint} if args.checkpoint else {}
    if anima:
        # Set the M1 Pro reference default before even the first Fizgig import.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
        from fizgig.anima.paths import split_paths, tokenizer_root
        if args.anima_root:
            files = split_paths(args.anima_root)
            os.environ["FIZGIG_ANIMA_MODELS"] = str(args.anima_root.expanduser().resolve())
        for key, value in (("anima_dit", args.dit), ("anima_text_encoder", args.text_encoder), ("anima_vae", args.vae)):
            if value:
                files[key] = value
            if key not in files:
                parser.error("Provide --anima-root or all three of --dit, --text-encoder and --vae.")
        if args.tokenizers:
            os.environ["FIZGIG_ANIMA_TOKENIZERS"] = str(args.tokenizers.expanduser().resolve())
        try:
            folder = tokenizer_root(files["anima_text_encoder"])
        except FileNotFoundError as exc:
            parser.error(str(exc))
        if not folder:
            parser.error("Pass --tokenizers pointing to the folder containing tokenizer/ and t5_tokenizer/.")
        os.environ["FIZGIG_ANIMA_TOKENIZERS"] = str(folder)
    for key, path in files.items():
        if path.suffix.lower() != ".safetensors" or not path.expanduser().is_file():
            parser.error(f"Missing .safetensors file for {key}: {path}")
    files = {k: str(p.expanduser().resolve()) for k, p in files.items()}
    target = "cpu" if args.cpu_control else "mps"
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=family + "-", dir=args.output.resolve()))
    os.environ["FIZGIG_USER_DATA"] = str(root / "settings")
    os.environ["FIZGIG_GPU_BACKEND"] = "mps"
    if not args.checkpoint:
        os.environ["HF_HUB_OFFLINE"] = "1"
    report = {
        "platform": platform.system(),
        "macos": platform.mac_ver()[0],
        "arch": platform.machine(),
        "python": platform.python_version(),
        "target": target,
        "family": family,
        "model": "full" if files else "tiny",
        "training_side": 704 if files else 64,
        "batch_size": 1,
        "training": training_settings(tiny=not files),
        "mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "1") if target == "mps" else None,
        "status": "incomplete",
        "stages": [],
    }
    summary = root / "report.json"
    start = time.monotonic()

    def stage(name):
        print(f"\n=== {name} ===", flush=True)
        report["stages"].append({"name": name, "started_at_seconds": round(time.monotonic() - start, 2)})
        summary.write_text(json.dumps(report, indent=2))

    print("Results:", root, flush=True)
    try:
        stage("Device check")
        run(
            root,
            files,
            target,
            report,
            stage,
        )
        comparison = report["resume"]
        losses = comparison["validation_loss"]
        match = (
            comparison["identical_exports"] and comparison["identical_adamw_state"]
            and comparison["identical_preview_pixels"] and losses[0] == losses[1]
        )
        report["status"] = "passed" if match else "review_resume_differences"
    except BaseException as exc:
        report.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report.update(
            seconds=round(time.monotonic() - start, 2),
            peak_process_rss_mib=round(rss / (2**20 if sys.platform == "darwin" else 1024), 1),
        )
        summary.write_text(json.dumps(report, indent=2) + "\n")
        print(f"{family} / {target} / {report['model']} / {report['status']}   {summary}", flush=True)
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    sys.exit(main())
