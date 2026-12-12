"""Opt-in Krea 2 TREAD pilot. Run from a Fizgig environment, see docs/research/TREAD_TOKEN_ROUTING.md."""
import argparse
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from PIL import Image, ImageOps
from safetensors.torch import load_file, save_file
import torch

from fizgig.families.krea2 import KREA2
from fizgig.families.lora import FamilyLoRA
from fizgig.krea2.tread_sampling import Visit, schedule, visit_loss
from fizgig.training.muon_me import MuonME


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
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
    tokens = {}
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
        w, h = image.size
        if w % 16 or h % 16 or (mask is not None and (mask.size != image.size or not mask.convert("L").getbbox())):
            raise ValueError(f"Need aligned pixels and a matching nonempty mask for {src}")
        tokens[src] = w*h//256
        image.convert("RGB").save(folder / "native.png")
        if mask is not None:
            mask.convert("L").save(folder / "mask.png")
        sources[src] = dict(index=i, pixels=key, caption=row["caption"], full_hw=[h//8, w//8],
                            mask=digest(root / row["mask"]) if mask else None)
    visits = list(schedule(ids, args.seed, args.cycles, tokens))
    plan = dict(version=1, experiment="tread", seed=args.seed, sources=sources,
                visits=[asdict(v) for v in visits], tokens=tokens)
    if queued:
        plan["prompts"] = args.prompts
    write(args.cache / "plan.json", plan)
    if args.preview:
        print(f"Inspect {args.cache} and confirm source selection and captions before encoding.")
        return
    torch.manual_seed(args.seed)
    plan.update(vae=digest(args.vae), encoder=digest(args.encoder))
    vae = driver.load_vae(str(args.vae), "cuda")
    for row in rows:
        src = row["image"]
        info = sources[src]
        folder = args.cache / str(info["index"])
        pixels = np.array(picture(folder / "native.png"))
        latent, = driver.encode_images(vae, [pixels])
        if not torch.isfinite(latent).all() or list(latent.shape[-2:]) != info["full_hw"]:
            raise ValueError(f"Invalid latent for {src}")
        tensors = {"latent": latent.contiguous()}
        if info["mask"]:
            mask = picture(folder / "mask.png").resize(tuple(reversed(info["full_hw"])), Image.Resampling.BOX)
            weight = torch.from_numpy(np.array(mask)).float()[None, None] / 255
            if not weight.any():
                raise ValueError(f"Empty latent mask for {src}")
            tensors["mask"] = weight
        save_file(tensors, str(folder / "native.safetensors"))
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
        from fizgig.krea2.tread_experiment import encode_prompts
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
    if plan.get("experiment") != "tread" or plan["version"] != 1 or not plan.get("sources"):
        raise ValueError("unknown pilot version")
    expected = {f"{i}/{view}.safetensors" for i in range(len(plan["sources"]))
                for view in ("native", "cond")}
    if plan.get("prompts"):
        expected.update(f"prompt-{i}.safetensors" for i in range(len(plan["prompts"])+1))
    if set(plan["files"]) != expected or sorted(s["index"] for s in plan["sources"].values()) != list(range(len(plan["sources"]))):
        raise ValueError("invalid cache inventory")
    for name, checksum in plan["files"].items():
        if digest(args.cache / name) != checksum:
            raise ValueError(f"cache changed: {name}")
    visits = [Visit(**r) for r in plan["visits"]]
    cycles, remainder = divmod(len(visits), 8 * len(plan["sources"]))
    if remainder or visits != list(schedule(plan["sources"], plan["seed"], cycles, plan.get("tokens", 4096))):
        raise ValueError("schedule does not reproduce from cache manifest")
    if args.steps and args.steps > len(visits):
        raise ValueError("step budget exceeds prepared schedule")
    limit = args.steps or len(visits)
    args.output.mkdir(parents=True, exist_ok=False)
    config = dict(plan=digest(ready), base=digest(args.dit), arm=args.arm,
                  rank=args.rank, lr=args.lr, swap=args.swap, method=args.method,
                  precision="int8", optimizer="MuonME", torch=str(torch.__version__))
    if getattr(args, "queue_name", None) and args.arm != "A":
        reference = json.loads((args.cache.parent / "A/work/config.json").read_text(encoding="utf8"))
        if {**config, "arm": "A"} != reference:
            raise ValueError("Base model, cache or training configuration changed since A")
    write(args.output / "config.json", config)
    device = torch.device("cuda")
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
    opt = MuonME(params, lr=args.lr, weight_decay=.01)
    # Freeze every visit's actual ordered indices, including the future resume suffix.
    routes = [v.route(args.arm, plan["tokens"][v.source], len(model.blocks)) for v in visits]
    route_data = [asdict(r) if r is not None else None for r in routes]
    route_path = args.output / "routes.json"
    route_path.write_text(json.dumps(route_data, separators=(",", ":")), encoding="utf8")
    route_hash = digest(route_path)
    offset = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["routes"] != route_data:
            raise ValueError("TREAD route indices changed since checkpoint")
        if state["config"] != config or not 0 < state["step"] < limit:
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
    train_start = perf_counter()
    with (args.output / "steps.jsonl").open("x", encoding="utf8") as log:
        for step, visit in enumerate(visits[offset:limit], offset + 1):
            per_epoch = len(plan["sources"])
            if (step - 1) % per_epoch == 0:
                print(f"[training-progress] epoch {visit.epoch+1}/{cycles*8} start step "
                      f"{step-1}/{limit}, 0/{per_epoch} in epoch", flush=True)
            t0 = perf_counter()
            source = plan["sources"][visit.source]
            folder = args.cache / str(source["index"])
            route = routes[step-1]
            batch = load_file(str(folder / "native.safetensors"))
            cond = load_file(str(folder / "cond.safetensors"))
            torch.cuda.reset_peak_memory_stats()
            opt.zero_grad(set_to_none=True)
            latent = batch["latent"].unsqueeze(0).to(device)
            marks = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            marks[0].record()
            loss = visit_loss(driver, model, visit, route, latent, cond, batch.get("mask"))
            marks[1].record()
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"nonfinite loss at {step}")
            lengths = {}
            if driver.global_replay:
                inputs = driver._pending_block_local["block_inputs"]
                full = inputs[0].shape[1]
                lengths = dict(full_sequence=full, active_sequence=inputs[route.start].shape[1] if route else full,
                               processed_rows=sum(x.shape[1] for x in inputs), reference_rows=len(inputs)*full)
                del inputs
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
            record = dict(**lengths, step=step, source=visit.source, sigma=visit.sigma,
                          span=[route.start, route.end] if route else None, routes_sha256=route_hash,
                          tokens=plan["tokens"][visit.source],
                          bypass_fraction=1-len(route.keep)/route.image_tokens if route else 0.,
                          loss=loss.item(), grad_norm=norm.item(), seconds=perf_counter() - t0,
                          forward_ms=phases[0], backward_ms=phases[1], optimizer_ms=phases[2],
                          allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
            if step % (4 * len(plan["sources"])) == 0 or step == limit:
                net.save(str(args.output / f"step-{step}.safetensors"), {"ss_steps": step})
                tmp = args.output / "pending.pt"
                torch.save(dict(config=config, step=step, routes=route_data, weights=dict(net.named_parameters()),
                                optimizer=opt.state_dict(), cpu=torch.get_rng_state(),
                                cuda=torch.cuda.get_rng_state()), tmp)
                tmp.replace(args.output / "resume.pt")
            record.update(elapsed=perf_counter() - start, training_elapsed=perf_counter() - train_start)
            line = json.dumps(record, allow_nan=False)
            print(line, file=log, flush=True)
            seconds = record["seconds"]
            eta = int((limit-step) * record["training_elapsed"] / (step-offset))
            print(f'TREAD {args.arm} {step}/{limit} [00:00<{eta//60:02d}:{eta%60:02d}, {seconds:.3f}s/it, '
                  f'avr_loss={record["loss"]:.7g}, lr={args.lr}, gn={record["grad_norm"]:.5g}]', flush=True)
    if getattr(args, "queue_name", None):
        from fizgig.krea2.tread_experiment import render
        opt.zero_grad(set_to_none=True)
        del opt, loss, latent, cond
        torch.cuda.empty_cache()
        render(driver, model, net, args, limit, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("sources", type=Path)
    prep.add_argument("cache", type=Path)
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--cycles", type=int, choices=(1, 2), default=1)
    prep.add_argument("--preview", action="store_true")
    prep.add_argument("--vae", type=Path)
    prep.add_argument("--encoder", type=Path)
    run = sub.add_parser("train")
    run.add_argument("cache", type=Path)
    run.add_argument("dit", type=Path)
    run.add_argument("arm", choices=list("ABCDE"))
    run.add_argument("output", type=Path)
    run.add_argument("--method", choices=("global_replay", "standard"), default="global_replay")
    run.add_argument("--swap", type=int, choices=range(27), default=26)
    run.add_argument("--rank", type=int, default=32)
    run.add_argument("--lr", type=float, default=.00045)
    run.add_argument("--steps", type=int)
    run.add_argument("--resume", type=Path)
    run.add_argument("--queue-name")
    qp = sub.add_parser("queue-prepare")
    qp.add_argument("root", type=Path)
    qr = sub.add_parser("queue-report")
    qr.add_argument("root", type=Path)
    qr.add_argument("arm", choices=list("ABCDE"))
    qr.add_argument("name")
    args = parser.parse_args()
    if args.command == "queue-report":
        from fizgig.krea2.tread_experiment import report
        return report(args.root, args.arm, args.name, KREA2.load_driver())
    if args.command == "queue-prepare":
        from fizgig.krea2.tread_experiment import make_sources
        cfg = json.loads((args.root / "experiment.json").read_text(encoding="utf8"))
        make_sources(args.root, cfg)
        return prepare(argparse.Namespace(sources=args.root / "sources.json", cache=args.root / "cache",
                       seed=42, cycles=1, preview=False, prompts=cfg["prompts"],
                       vae=cfg["models"]["krea2_vae"], encoder=cfg["models"]["krea2_text_encoder"]),
                       KREA2.load_driver())
    if args.command == "prepare":
        if not args.preview and not (args.vae and args.encoder):
            parser.error("provide --vae and --encoder or use --preview")
        prepare(args, KREA2.load_driver())
    else:
        if args.rank < 1 or not 0 < args.lr < float("inf") or (args.steps is not None and args.steps < 1):
            parser.error("rank, learning rate and steps must be positive")
        train(args, KREA2.load_driver())


if __name__ == "__main__":
    main()
