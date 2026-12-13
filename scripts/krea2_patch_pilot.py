"""Opt-in Krea 2 patch pilot. Run from a Fizgig environment, see docs/research/FAPS_PILOT.md."""
if __name__ == "__main__":
    print("[FaPS] Starting worker · importing training libraries", flush=True)

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import random
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image, ImageOps
from safetensors.torch import load_file, save_file
import torch

from fizgig.families.krea2 import KREA2
from fizgig.families.lora import FamilyLoRA
from fizgig.krea2 import staged_resolution as staged, swap_calibration, reinforcement
from fizgig.krea2.patch_sampling import Visit, pixel_views, ratio_view, schedule, seed_for, visit_loss
from fizgig.training.muon_me import MuonME
from fizgig.training.step_log import StepLog


def digest(path, label=None):
    elapsed_at = started = perf_counter()
    total = path.stat().st_size if label else 0
    done = 0
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
            if label:
                done += len(chunk)
                now = perf_counter()
                if now - elapsed_at >= 10:
                    print(f"[FaPS] {label} · {done:,}/{total:,} bytes read · {now - started:.0f}s elapsed", flush=True)
                    elapsed_at = now
    return h.hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")


def picture(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).copy()


def prepare(args, driver):
    start = perf_counter()
    rows = json.loads(args.sources.read_text(encoding="utf-8-sig"))
    root = args.sources.parent
    ids = [r["image"] for r in rows]
    queued = bool(getattr(args, "prompts", None))
    tokens = {r["image"]: r["size"][0]*r["size"][1]//256 for r in rows} if queued else 4096
    visits = list(schedule(ids, args.seed, args.cycles, tokens))
    args.cache.mkdir(parents=True, exist_ok=False)
    sources = {}
    seen = set()
    for i, row in enumerate(rows):
        src = row["image"]
        path = root / src
        image = picture(path)
        key = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
        if key in seen or not row["caption"].strip():
            raise ValueError(f"duplicate pixels or empty caption for {src}")
        seen.add(key)
        mask = picture(root / row["mask"]) if row.get("mask") else None
        folder = args.cache / str(i)
        folder.mkdir()
        rng = random.Random(seed_for(args.seed, src, "crop"))
        origin = row.get("origin", [rng.randrange(33) * 16 for _ in range(2)])
        for view, pixels, _ in pixel_views(image, origin, mask, bucket=queued):
            Image.fromarray(pixels).save(folder / (view + ".png"))
        sources[src] = dict(index=i, origin=origin, pixels=key, caption=row["caption"],
                            mask=digest(root / row["mask"]) if mask else None)
    plan = dict(version=1, seed=args.seed, sources=sources, visits=[asdict(v) for v in visits])
    if queued:
        plan.update(prompts=args.prompts, tokens=tokens)
        for row in rows:
            w, h = row["size"]
            sources[row["image"]]["full_hw"] = [h // 8, w // 8]
    write(args.cache / "plan.json", plan)
    if args.preview:
        print(f"Inspect {args.cache} and confirm crops and captions before encoding.")
        return
    if getattr(args, "reviewed", None):
        reviewed = json.loads(args.reviewed.read_text(encoding="utf8"))
        if reviewed != plan:
            raise ValueError("preview differs from current inputs, regenerate and review it")
    elif any("origin" not in r for r in rows):
        print("Using automatic crops without a preview comparison. Check captions against detail PNGs.")
    torch.manual_seed(args.seed)
    plan.update(vae=digest(args.vae), encoder=digest(args.encoder))
    vae = driver.load_vae(str(args.vae), "cuda")
    for row in rows:
        src = row["image"]
        info = sources[src]
        folder = args.cache / str(info["index"])
        mask = picture(root / row["mask"]) if info["mask"] else None
        if mask and digest(root / row["mask"]) != info["mask"]:
            raise ValueError("mask changed during preparation")
        for view, pixels, weight in pixel_views(picture(folder / "native.png"), info["origin"], mask, bucket=queued):
            t0 = perf_counter()
            latent, = driver.encode_images(vae, [pixels])
            if not torch.isfinite(latent).all():
                raise ValueError(f"nonfinite latent for {src}")
            tensors = {"latent": latent.contiguous()}
            if weight is not None:
                tensors["mask"] = weight
            save_file(tensors, str(folder / (view + ".safetensors")))
            info[view + "_seconds"] = perf_counter() - t0
        print(f"[cache] images {info['index']+1}/{len(rows)}", flush=True)
    del vae
    gc.collect()
    torch.cuda.empty_cache()
    encoder = driver.load_text_encoder(str(args.encoder), "cuda")
    for info in sources.values():
        cond, = driver.encode_text(encoder, [info["caption"]])
        if not torch.isfinite(cond["hidden_states"]).all():
            raise ValueError("nonfinite caption embedding")
        save_file({k: t.contiguous() for k, t in cond.items()},
                  str(args.cache / str(info["index"]) / "cond.safetensors"))
    if queued:
        from fizgig.krea2.patch_experiment import encode_prompts
        encode_prompts(driver, encoder, args.cache, args.prompts)
    driver.unload_text_encoder(encoder)
    plan["files"] = {p.relative_to(args.cache).as_posix(): digest(p)
                     for p in sorted(args.cache.rglob("*.safetensors"))}
    plan["prepare_seconds"] = perf_counter() - start
    write(args.cache / "ready.json", plan)


def train(args, driver):
    from fizgig.families.quant import load_base

    start = perf_counter()
    ready = args.cache / "ready.json"
    plan = json.loads(ready.read_text(encoding="utf8"))
    if plan["version"] != 1 or not plan.get("sources"):
        raise ValueError("unknown pilot version")
    custom = args.arm == "Progressive"
    expected = {f"{i}/{view}.safetensors" for i in range(len(plan["sources"]))
                for view in ("native", "small", "detail", "cond")}
    if custom:
        from fizgig.krea2 import progressive, progressive_cache
        if args.resume or args.steps or not args.queue_name:
            raise ValueError("Progressive resolution requires a complete queued schedule")
        expected = set()
        for item in plan["sources"].values():
            prefix = str(item["index"]) + "/"
            expected.add(prefix + "cond.safetensors")
            for view in item["views"]:
                expected.add(prefix + view + ".safetensors")
                if view.startswith("detail"):
                    expected.add(prefix + view + "-cond.safetensors")
    if plan.get("prompts"):
        expected.update(f"prompt-{i}.safetensors" for i in range(len(plan["prompts"])+1))
    if set(plan["files"]) != expected or sorted(s["index"] for s in plan["sources"].values()) != list(range(len(plan["sources"]))):
        raise ValueError("invalid cache inventory")
    retention = args.arm in reinforcement.RETENTION
    sweep = retention or args.arm in reinforcement.RATES
    continuing = args.arm in staged.ARMS + staged.COMBINED
    ratio = args.arm in ("C25", "C75", "C100")
    print(f"[FaPS] {args.arm} · Verifying cached latents and text conditioning", flush=True)
    last_check = perf_counter()
    for index, (name, checksum) in enumerate(plan["files"].items(), 1):
        if (ratio or continuing) and name.startswith("prompt-"):
            continue  # Replaced by the verified dataset-tag review embeddings.
        if digest(args.cache / name) != checksum:
            raise ValueError(f"cache changed: {name}")
        if perf_counter() - last_check >= 10:
            print(f"[FaPS] Checked cache inventory · {index}/{len(plan['files'])} entries", flush=True)
            last_check = perf_counter()
    if custom:
        visits, custom_steps = progressive_cache.visits_for(plan)
        placement = progressive.Placement()
        last_seconds = None
        last_placement = None
        reclaim = args.output.parent / ".reclaim_now"
        boundaries = set()
        end = 0
        for spec in plan["progressive"]["stages"]:
            end += spec["epochs"] * len(plan["sources"])
            boundaries.add(end)
    else:
        visits = [Visit(**r) for r in plan["visits"]]
        cycles, remainder = divmod(len(visits), 8 * len(plan["sources"]))
        if remainder or visits != list(schedule(plan["sources"], plan["seed"], cycles, plan.get("tokens", 4096))):
            raise ValueError("schedule does not reproduce from cache manifest")
    if sweep:
        if cycles != 2 or args.steps or not args.queue_name or bool(args.resume) != (args.arm != "Full16"):
            raise ValueError("Expected full control or matched epoch 10 continuation")
        stage_root = args.cache.parent
        stage_info = json.loads((stage_root / "stages.json").read_text(encoding="utf8"))
        stage_info["reinforcement"] = True
        stage_info["retention"] = retention
        stage_data = dict(pairs=[(i, *p) for i, p in enumerate(plan["prompts"], 1)])
        print("[FaPS] Verifying reinforcement and holdout latents", flush=True)
        for name, signature in stage_info["files"].items():
            if digest(stage_root / "views" / name) != signature:
                raise ValueError(f"Changed reinforcement view {name}")
    if continuing:
        if cycles != 1 or not args.resume or args.steps or not args.queue_name:
            raise ValueError("Staged runs require the complete epoch 8 pilot checkpoint")
        cycles = 2
        visits = list(schedule(plan["sources"], plan["seed"], cycles, plan["tokens"]))
    if args.steps and args.steps > len(visits):
        raise ValueError("step budget exceeds prepared schedule")
    limit = args.steps or len(visits)
    args.output.mkdir(parents=True, exist_ok=False)
    print("[FaPS] Verifying base model on disk", flush=True)
    config = dict(plan=digest(ready), base=digest(args.dit, "Verifying base model"), arm=args.arm,
                  rank=args.rank, lr=args.lr, swap=args.swap, method=args.method,
                  precision="int8", optimizer="MuonME", torch=str(torch.__version__))
    if sweep:
        config["stages"] = digest(stage_root / "stages.json")
        if args.resume:
            control = json.loads((stage_root / "Full16/result.json").read_text(encoding="utf8"))
            print("[FaPS] Verifying epoch 10 checkpoint on disk", flush=True)
            if digest(args.resume, "Verifying epoch 10 checkpoint") != control["checkpoint"]:
                raise ValueError("Changed epoch 10 fork")
    elif getattr(args, "queue_name", None) and args.arm not in ("A", "Progressive"):
        reference = json.loads((args.cache.parent / "A/work/config.json").read_text(encoding="utf8"))
        if {**config, "arm": "A"} != reference:
            raise ValueError("Base model, cache or training configuration changed since A")
    if ratio:
        from fizgig.krea2.patch_ratios import load_ratio
        if not args.queue_name or cycles != 1 or limit != len(visits) or args.resume:
            raise ValueError("Ratio tests require a full eight-epoch queue run")
        ratio_data = load_ratio(args.output.parent.parent, config["plan"])
    if continuing:
        stage_root = args.output.parent.parent
        stage_info, stage_data = staged.continuation(stage_root, config, args.resume)
    polaris_first = custom and plan["progressive"].get("polaris_first", False)
    if polaris_first:
        config.update(optimizer="Polaris-ME → Muon-ME", first_stage_lr=.02)
    write(args.output / "config.json", config)
    device = torch.device("cuda")
    print(f"[FaPS] Loading base model and setting up {args.swap} swapped blocks", flush=True)
    driver.set_options({"training_method": args.method})
    model, swapped = load_base(driver, str(args.dit), device, "int8", args.swap,
                               send_only=bool(args.swap and driver.global_replay))
    if swapped != args.swap:
        raise ValueError("actual block swap count differs from pilot")
    if driver.global_replay and swapped and not hasattr(getattr(model, "offloader", None), "copier"):
        raise RuntimeError("Global Replay pilot requested H2D-only swapping but the loader declined it")
    if not driver.global_replay:
        driver.enable_gradient_checkpointing(model, True)
    torch.manual_seed(plan["seed"])
    model.requires_grad_(False).train()
    net = FamilyLoRA(model, driver, device=device)
    net.add_trainable(args.rank, args.rank, blocks={b.id for b in driver.block_map(model)[0].blocks})
    params = net.parameters()
    if polaris_first:
        from fizgig.training.optimizers import create_optimizer, polora_pairs
        opt, _ = create_optimizer("polaris_me", polora_pairs(net), config["first_stage_lr"])
        optimizer_name = "Polaris-ME"
    else:
        opt = MuonME(params, lr=args.lr, weight_decay=.01)
        optimizer_name = "Muon-ME"
    offset = 0
    if args.resume:
        print("[FaPS] Restoring LoRA weights, optimizer and RNG state", flush=True)
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        expected_config = reference if continuing else config
        if sweep:
            expected_config = {**config, "arm": "Full16"}
            if state["step"] != reinforcement.FORK * len(plan["sources"]):
                raise ValueError("Expected epoch 10 fork")
        if continuing and state["step"] != limit // 2:
            raise ValueError("Expected epoch 8 resume state")
        if state["config"] != expected_config or not 0 < state["step"] < limit:
            raise ValueError("resume configuration or cursor mismatch")
        with torch.no_grad():
            for name, p in net.named_parameters():
                p.copy_(state["weights"][name])
        opt.load_state_dict(state["optimizer"])
        offset = state["step"]
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["cuda"])
        del state
    torch.cuda.synchronize()
    profile = stage_info.get("swap_profile") if continuing else None
    if profile and profile["hardware"] != swap_calibration.hardware():
        raise ValueError("GPU changed since staged preparation. Start a new staged comparison.")
    combined = continuing and bool(stage_info.get("rare"))
    views = staged.combined_views(args.arm, visits[offset:limit], plan["seed"]) if combined else None
    if sweep:
        views = reinforcement.views(args.arm, len(plan["sources"]), plan["seed"])
        print(f"{args.arm} · {views.count('native')}/{len(views)} updates at 1 MP · {views.count('detail')} crops", flush=True)
    total_epochs = len(visits)//len(plan["sources"])
    graph = StepLog(args.output.parent, args.queue_name) if getattr(args, "queue_name", None) else None
    previous_rate = None
    train_start = perf_counter()
    with (args.output / "steps.jsonl").open("x", encoding="utf8") as log:
        for step, visit in enumerate(visits[offset:limit], offset + 1):
            per_epoch = len(plan["sources"])
            if (step - 1) % per_epoch == 0:
                print(f"[training-progress] epoch {visit.epoch+1}/{total_epochs} start step "
                      f"{step-1}/{limit}, 0/{per_epoch} in epoch", flush=True)
            switch_seconds = 0.
            if custom:
                stage, view = custom_steps[step-1]
                mp = int(view.removeprefix("detail").removeprefix("whole"))/100
                if step == 1 or custom_steps[step-2][0] != stage:
                    if stage == 2 and polaris_first:
                        opt.zero_grad(set_to_none=True)
                        del opt
                        opt = MuonME(params, lr=args.lr, weight_decay=.01)
                        optimizer_name = "Muon-ME"
                        print("[FaPS] Keeping trained LoRA weights · starting fresh Muon-ME state", flush=True)
                    print(f"[FaPS] Stage {stage} · {optimizer_name} · LR {opt.param_groups[0]['lr']} · "
                          f"{plan['progressive']['stages'][stage-1]} · {per_epoch} steps per epoch", flush=True)
                if reclaim.is_file():
                    reclaim.unlink(missing_ok=True)
                    opt.zero_grad(set_to_none=True)
                    gc.collect()
                    torch.cuda.empty_cache()
                    placement.reset()
                    print("VRAM reclaimed · checking placement after warmup", flush=True)
                if args.swap and plan["progressive"]["adaptive"]:
                    target = placement.target(mp, model.blocks_to_swap, torch.cuda.mem_get_info()[0], last_seconds)
                    if target != model.blocks_to_swap:
                        opt.zero_grad(set_to_none=True)
                        switch_seconds = swap_calibration.change_swap(driver, model, params, target, device)
                        print(f"{mp:g} MP · {target} swapped blocks · {switch_seconds:.2f}s", flush=True)
                placement_now = (stage, mp, optimizer_name, opt.param_groups[0]["lr"], model.blocks_to_swap)
                if placement_now != last_placement:
                    print(f"[FaPS] Stage {stage} · {mp:g} MP · {optimizer_name} · "
                          f"LR {opt.param_groups[0]['lr']} · {model.blocks_to_swap} blocks swapped", flush=True)
                    last_placement = placement_now
            if combined:
                view = views[step-offset-1]
            if profile and (combined or (step - 1) % per_epoch == 0):
                target = (profile["swaps"][staged.view_grid(view)] if combined else
                          swap_calibration.count_for(profile, args.arm, visit.epoch))
                if target != model.blocks_to_swap:
                    opt.zero_grad(set_to_none=True)
                    switch_seconds = swap_calibration.change_swap(driver, model, params, target, device)
                    print(f"Epoch {visit.epoch+1}: {target} blocks swapped in {switch_seconds:.2f}s", flush=True)
            t0 = perf_counter()
            source = plan["sources"][visit.source]
            folder = args.cache / str(source["index"])
            if sweep:
                view = views[step-offset-1]
            elif continuing:
                if not combined:
                    view = staged.stage_view(args.arm, visit, step-offset, plan["seed"])
            elif ratio:
                view = ratio_view(visit, plan["seed"], args.arm)
            elif not custom:
                view = visit.view(args.arm)
            conditioning = folder / "cond.safetensors"
            if custom and view.startswith("detail"):
                conditioning = folder / f"{view}-cond.safetensors"
            if combined and view.startswith(("crop", "detail")):
                conditioning = stage_root / "views" / str(source["index"]) / f"{view}-cond.safetensors"
            if sweep and view == "detail":
                conditioning = stage_root / "views" / f"detail-{source['index']}.safetensors"
            cond = load_file(str(conditioning))
            if continuing and view.startswith(("whole", "crop")):
                folder = stage_root / "views" / str(source["index"])
            batch = load_file(str(folder / (view + ".safetensors")))
            torch.cuda.reset_peak_memory_stats()
            opt.zero_grad(set_to_none=True)
            latent = batch["latent"].unsqueeze(0).to(device)
            marks = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            marks[0].record()
            if continuing or sweep or custom:
                loss = staged.step_loss(driver, model, visit, latent, cond, batch.get("mask"))
            else:
                loss = visit_loss(driver, model, visit, args.arm, latent, cond, source["origin"], batch.get("mask"),
                                  full_hw=source.get("full_hw", (128, 128)), seed=plan["seed"])
            marks[1].record()
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"nonfinite loss at {step}")
            if driver.global_replay:
                driver.backward_training_loss()
            else:
                loss.backward()
            marks[2].record()
            if any(p.grad is None for p in params):
                raise RuntimeError("missing adapter gradients")
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            marks[3].record()
            torch.cuda.synchronize()
            phases = [a.elapsed_time(b) for a, b in zip(marks, marks[1:])]
            record = dict(step=step, source=visit.source, view=view, sigma=visit.sigma,
                          loss=loss.item(), grad_norm=norm.item(), seconds=perf_counter() - t0,
                          forward_ms=phases[0], backward_ms=phases[1], optimizer_ms=phases[2],
                          allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
            if continuing or sweep or custom:
                record.update(epoch=visit.epoch+1, swap=model.blocks_to_swap, switch_seconds=switch_seconds, width=latent.shape[-1]*8, height=latent.shape[-2]*8)
            if custom:
                record.update(stage=stage, mp=mp, optimizer=optimizer_name, lr=opt.param_groups[0]["lr"])
                last_seconds = record["seconds"]
            if graph is not None:
                rate = opt.param_groups[0]["lr"]
                # Keep both ends of constant-rate segments when the UI downsamples long runs.
                sample_rate = (rate != previous_rate or step == offset + 2 or step % 20 == 0
                               or (custom and step in boundaries) or step == limit)
                graph.add(step, visit.epoch + 1, record["loss"], rate if sample_rate else None)
                graph.flush()
                previous_rate = rate
            fork = sweep and step == reinforcement.FORK * per_epoch
            boundary = (custom and step in boundaries) or fork or (continuing and step == 10 * per_epoch)
            if boundary or step % (4 * per_epoch) == 0 or step == limit:
                print(f"[FaPS] Saving checkpoint at step {step}/{limit}", flush=True)
                net.save(str(args.output / f"step-{step}.safetensors"), {"ss_steps": step})
                tmp = args.output / "pending.pt"
                torch.save(dict(config=config, step=step, optimizer_name=optimizer_name, weights=dict(net.named_parameters()),
                                optimizer=opt.state_dict(), cpu=torch.get_rng_state(),
                                cuda=torch.cuda.get_rng_state()), tmp)
                tmp.replace(args.output / ("epoch10.pt" if fork else "resume.pt"))
                if fork:
                    print("Shared epoch 10 weights, optimizer and RNG state saved.", flush=True)
            record.update(elapsed=perf_counter() - start, training_elapsed=perf_counter() - train_start)
            line = json.dumps(record, allow_nan=False)
            print(line, file=log, flush=True)
            seconds = record["seconds"]
            eta = int((limit-step) * record["training_elapsed"] / (step-offset))
            print(f'{view} steps: {step}/{limit} [00:00<{eta//60:02d}:{eta%60:02d}, {seconds:.3f}s/it, '
                  f'avr_loss={record["loss"]:.7g}, lr={opt.param_groups[0]["lr"]}, gn={record["grad_norm"]:.5g}]', flush=True)
    if getattr(args, "queue_name", None):
        print(f"[FaPS] Training updates complete · {limit-offset}/{limit-offset} this run", flush=True)
        from fizgig.krea2.patch_experiment import render
        opt.zero_grad(set_to_none=True)
        del opt, loss, latent, cond
        torch.cuda.empty_cache()
        if custom and args.swap and model.blocks_to_swap != args.swap:
            swap_calibration.change_swap(driver, model, params, args.swap, device)
        if continuing or sweep:
            if profile:
                restore = swap_calibration.change_swap(driver, model, params, args.swap, device)
                write(args.output / "restore.json", dict(seconds=restore))
            return staged.evaluate(driver, model, net, args, per_epoch, stage_info, stage_data, device)
        if ratio:
            plan["prompts"] = [pair[1:] for pair in ratio_data["pairs"]]
            args.cache = args.output.parent.parent / "conditioning"
        render(driver, model, net, args, limit, plan)


@torch.no_grad()
def review(root, driver):
    """Re-encode image tags and reuse final exports. Never open optimizer state."""
    from fizgig.krea2.patch_experiment import dataset_prompts, read, save

    source = root.parent
    cache = source / "cache"
    ready = cache / "ready.json"
    plan = json.loads(read(ready))
    cfg = json.loads(read(source / "experiment.json"))
    previous = json.loads(read(source / "comparison.json"))
    models = cfg["models"]
    reference = json.loads(read(source / "A/work/config.json"))
    if (reference["plan"] != digest(ready) or reference["base"] != digest(models["krea2_raw_dit"])
            or not Path(models["krea2_vae"]).is_file() or reference["precision"] != "int8"):
        raise ValueError("Original FaPS base, VAE or cache is missing or changed")
    original = plan["prompts"]
    if not original or original != previous["prompts"]:
        raise ValueError("FaPS prompts changed since training")
    seeds = [seed for _, seed in original]
    if len(seeds) == 1:
        seeds.append((seeds[0] + 1) % (2**63))
    prompts = dataset_prompts(source, cfg, root, seeds)
    exports = {}
    updates = len(plan["visits"])
    for arm in "ABCD":
        work = source / arm / "work"
        if (json.loads(read(work / "config.json")) != {**reference, "arm": arm}
                or previous["arms"][arm]["updates"] != updates):
            raise ValueError(f"Mismatched training run for {arm}")
        exports[arm] = work / f"step-{updates}.safetensors"
    pairs = []
    used = {seed for _, seed in prompts}
    for i, (text, seed) in enumerate(prompts, 1):
        for repeat in range(3):
            fresh = seed_for("FaPS-review", seed, i, repeat) % (2**31)
            while fresh in used:
                fresh = (fresh + 1) % (2**31)
            used.add(fresh)
            pairs.append([i, text, fresh])
    save(root / "review.json", dict(source=source.name, pairs=pairs, steps=28, cfg=4.5,
                                   updates=updates, base=reference["base"], plan=reference["plan"],
                                   exports={a: digest(p) for a, p in exports.items()},
                                   arms={a: previous["arms"][a] for a in exports}))
    render_review(root, driver, models, reference, prompts, pairs, exports, ["base", *exports])


@torch.no_grad()
def render_review(root, driver, models, reference, prompts, pairs, exports, groups):
    from fizgig.families.quant import load_base
    from fizgig.krea2.patch_experiment import encode_prompts

    print(f"[FaPS] Loading text encoder for {len(prompts)} review prompts", flush=True)
    encoder = driver.load_text_encoder(models["krea2_text_encoder"], "cuda")
    try:
        encode_prompts(driver, encoder, root, prompts)
    finally:
        driver.unload_text_encoder(encoder)
    del encoder
    gc.collect()
    torch.cuda.empty_cache()
    device = torch.device("cuda")
    driver.set_options({"training_method": reference["method"]})
    swap = reference["swap"]
    print("[FaPS] Loading base model for matched previews", flush=True)
    model, swapped = load_base(driver, models["krea2_raw_dit"], device, "int8", swap,
                               send_only=bool(swap and driver.global_replay))
    if swapped != swap:
        raise ValueError("Block swap count differs from pilot")
    model.requires_grad_(False)
    net = FamilyLoRA(model, driver, device=device)
    net.add_trainable(reference["rank"], reference["rank"], blocks={b.id for b in driver.block_map(model)[0].blocks})
    model.eval()
    if swap:
        driver.block_swap_mode(model, True)
    negative = load_file(str(root / "prompt-0.safetensors"))
    for j, group in enumerate(groups):
        if group != "base" and net.load_trainable(str(exports[group])) != len(net.parameters()) // 2:
            raise ValueError(f"Incomplete adapter {group}")
        net.set_trainable_multiplier(0. if group == "base" else 1.)
        for n, (i, _, seed) in enumerate(pairs, 1):
            preview = f"Preview {j*len(pairs)+n}/{len(groups)*len(pairs)} · {group} · seed {seed}"
            print(f"[FaPS] Rendering {preview}", flush=True)

            def on_step(i, total):
                if i and i % 7 == 0:
                    print(f"[FaPS] {preview} · denoising {i}/{total}", flush=True)

            cond = load_file(str(root / f"prompt-{i}.safetensors"))
            z = driver.generate(model, cond, 1024, 1024, steps=28, seed=seed, cfg=4.5,
                                neg_cond=negative, on_step=on_step)
            if not torch.isfinite(z).all():
                raise ValueError("Nonfinite review preview")
            save_file({"z": z.cpu().contiguous()}, str(root / f"{group}-{n}.safetensors"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("sources", type=Path)
    prep.add_argument("cache", type=Path)
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--cycles", type=int, choices=(1, 2), default=1)
    prep.add_argument("--preview", action="store_true")
    prep.add_argument("--reviewed", type=Path)
    prep.add_argument("--vae", type=Path)
    prep.add_argument("--encoder", type=Path)
    run = sub.add_parser("train")
    run.add_argument("cache", type=Path)
    run.add_argument("dit", type=Path)
    run.add_argument("arm", choices=list("ABMCD") + ["C25", "C75", "C100", *staged.ARMS, *staged.COMBINED[1:], *reinforcement.RATES, *reinforcement.RETENTION, "Progressive"])
    run.add_argument("output", type=Path)
    run.add_argument("--method", choices=("global_replay", "standard"), default="global_replay")
    run.add_argument("--swap", type=int, choices=range(27), default=26)
    run.add_argument("--rank", type=int, default=32)
    run.add_argument("--lr", type=float, default=.00045)
    run.add_argument("--steps", type=int)
    run.add_argument("--resume", type=Path)
    run.add_argument("--queue-name")
    sub.add_parser("combined-crops").add_argument("root", type=Path)
    swap_prep = sub.add_parser("swap-prepare")
    swap_prep.add_argument("root", type=Path)
    swap_prep.add_argument("--reuse", action="store_true")
    bench = sub.add_parser("swap-test")
    bench.add_argument("root", type=Path)
    bench.add_argument("--reuse", action="store_true")
    bench.add_argument("trial", choices=[str(n) for n in swap_calibration.COUNTS] + ["verify"])
    prep_stages = sub.add_parser("stage-prepare")
    prep_stages.add_argument("root", type=Path)
    prep_stages.add_argument("review")
    sub.add_parser("stage-report").add_argument("out", type=Path)
    rp = sub.add_parser("ratio-prepare")
    rp.add_argument("root", type=Path)
    rp.add_argument("review")
    for action in ("retention-check", "retention-render", "retention-report"):
        sub.add_parser(action).add_argument("root", type=Path)
    sub.add_parser("progressive-prepare").add_argument("root", type=Path)
    custom_report = sub.add_parser("progressive-report")
    custom_report.add_argument("root", type=Path)
    custom_report.add_argument("name")
    sub.add_parser("reinforcement-prepare").add_argument("root", type=Path)
    sub.add_parser("reinforcement-report").add_argument("out", type=Path)
    qp = sub.add_parser("queue-prepare")
    qp.add_argument("root", type=Path)
    qr = sub.add_parser("queue-report")
    qr.add_argument("root", type=Path)
    qr.add_argument("arm", choices=list("ABMCD") + ["C25", "C75", "C100"])
    qr.add_argument("name")
    for command in ("review", "review-report"):
        sub.add_parser(command).add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "combined-crops":
        from fizgig.krea2 import combined_crops
        return combined_crops.prepare(args.root, KREA2.load_driver())
    if args.command == "swap-prepare":
        if args.reuse:
            work = args.root.parent / "A/work"
            profile = swap_calibration.profile_for(args.root.parent, json.loads((work / "config.json").read_text()),
                                                   digest(work / "resume.pt"))
            if profile:
                print(f"Reusing swap settings from {profile['folder']}", flush=True)
                return write(args.root / "reuse.json", profile)
        return swap_calibration.prepare(args.root, KREA2.load_driver())
    if args.command == "swap-test":
        if args.reuse and (args.root / "reuse.json").is_file():
            return
        return swap_calibration.run(args.root, args.trial, KREA2.load_driver())
    if args.command == "stage-prepare":
        return staged.prepare(args.root, args.review, KREA2.load_driver())
    if args.command == "stage-report":
        return staged.report(args.out, KREA2.load_driver())
    if args.command == "ratio-prepare":
        from fizgig.krea2.patch_ratios import prepare_ratios
        return prepare_ratios(args.root, args.review)
    if args.command == "review":
        return review(args.root, KREA2.load_driver())
    if args.command == "review-report":
        from fizgig.krea2.patch_experiment import review_report
        return review_report(args.root, KREA2.load_driver())
    if args.command == "queue-report":
        from fizgig.krea2.patch_experiment import report
        return report(args.root, args.arm, args.name, KREA2.load_driver())
    if args.command.startswith("retention-"):
        from fizgig.krea2 import detail_retention as detail
        if args.command == "retention-check":
            return detail.check(args.root)
        if args.command == "retention-report":
            return detail.report(args.root, KREA2.load_driver())
        return detail.render(args.root, KREA2.load_driver(), render_review)
    if args.command in ("progressive-prepare", "progressive-report"):
        from fizgig.krea2 import progressive_cache
        if args.command == "progressive-prepare":
            return progressive_cache.prepare(args.root, KREA2.load_driver())
        return progressive_cache.report(args.root, args.name, KREA2.load_driver())
    if args.command == "reinforcement-report":
        from fizgig.krea2 import reinforcement_report
        return reinforcement_report.report(args.out, KREA2.load_driver())
    if args.command in ("queue-prepare", "reinforcement-prepare"):
        sweep = args.command == "reinforcement-prepare"
        from fizgig.krea2.patch_experiment import dataset_prompts, make_sources
        cfg = json.loads((args.root / "experiment.json").read_text(encoding="utf8"))
        make_sources(args.root, cfg)
        seed = cfg.get("sample_seed", 1234)
        prompts = dataset_prompts(args.root, cfg, args.root, [seed, seed + 1])
        driver = KREA2.load_driver()
        prepare(argparse.Namespace(sources=args.root / "sources.json", cache=args.root / "cache",
                       seed=42, cycles=2 if sweep else 1, preview=False, prompts=prompts,
                       vae=cfg["models"]["krea2_vae"], encoder=cfg["models"]["krea2_text_encoder"]),
                       driver)
        if sweep:
            from fizgig.krea2 import reinforcement_report
            reinforcement_report.prepare(args.root, driver)
        return
    if args.command == "prepare":
        if not args.preview and not (args.vae and args.encoder):
            parser.error("provide --vae and --encoder or use --preview")
        prepare(args, KREA2.load_driver())
    else:
        if args.rank < 1 or not 0 < args.lr < float("inf") or (args.steps is not None and args.steps < 1):
            parser.error("rank, learning rate and steps must be positive")
        print(f"[FaPS] Loading Krea 2 trainer for {args.arm}", flush=True)
        train(args, KREA2.load_driver())


if __name__ == "__main__":
    main()
