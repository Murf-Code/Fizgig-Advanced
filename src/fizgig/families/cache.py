"""Standard-layer caching for any described family: VAE latents or text conditioning, through the family driver.

    python src/fizgig/families/cache.py --family qwen_image21 --stage latents --dataset_config X.toml --model VAE
    python src/fizgig/families/cache.py --family qwen_image21 --stage text    --dataset_config X.toml --model TE

Uses Fizgig's dataset framework (bucketing, stale-cache cleanup, --skip_existing) exactly like the per-family
scripts. Latents are stored as `latent_{h}x{w}`; conditioning as `cond__<driver key>` (passed through verbatim by
the dataset loader and handed back to the driver as the same dict).

Edit pairs (a dataset with `control_directory`, for a driver with supports_references; up to the description's
edit_references before-images per after-image): the before-images are cached
beside each target as `latent_control_{i}_{h}x{w}`, the first at the target's bucket and extra references at their own
shape and the target's pixel count, and the text stage encodes every caption
WITH its before-images at that same size (the text encoder sees the references, and its image tokens must line up
with their latents). The text cache records that size, so a changed Target Megapixels re-encodes it.
"""
import argparse
import hashlib
import logging
import os
import sys
import time
from contextlib import contextmanager

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from safetensors.torch import save_file  # noqa: E402

from fizgig.dataset.config import (BlueprintGenerator, ConfigSanitizer,  # noqa: E402
                                   generate_dataset_group_by_blueprint, load_user_config)
from fizgig.dataset.image_dataset import dtype_to_str, source_stamp  # noqa: E402
from fizgig.families.registry import get  # noqa: E402

logger = logging.getLogger(__name__)


def release_between_pictures():
    """On AMD (ROCm) hand the allocator's cache back after each picture's encode (#389). Each picture is encoded at its
    own bucket shape, and AMD's convolutions take large work buffers sized to the shape, so the cache keeps a new set
    per shape and grows through a recache: measured with cuDNN off (the nearest NVIDIA stand-in), the FLUX.2 VAE at
    0.75 MP over 22 bucket shapes reserved 11.4 GB and still growing, against 8.2 GB at most when emptied after each
    picture. Windows then spills it to shared memory until the PC stalls. The latents are unchanged; NVIDIA keeps its
    cache as before."""
    if getattr(torch.version, "hip", None) and torch.cuda.is_available():
        torch.cuda.empty_cache()
logging.basicConfig(level=logging.INFO)
FORMAT_VERSION = "1.0.0"


@contextmanager
def _cache_phase(label):
    start = time.monotonic()
    logger.info("[cache] %s...", label)
    yield
    logger.info("[cache] %s complete (%.2fs)", label, time.monotonic() - start)


def _clean(t, what, key, *, strict=False):
    t = t.detach().cpu().contiguous()
    if strict and t.is_floating_point():
        if not torch.isfinite(t).all():
            raise ValueError(f"Nonfinite {what} for {key}; cache not written. Check model and encoder.")
        return t
    if t.is_floating_point() and torch.isnan(t).any():
        logger.warning(f"NaN in {what} for {key} - replaced with 0")
        t[torch.isnan(t)] = 0
    return t


def _latent_key(latent):
    """A still (C, h, w) -> latent_{h}x{w}; a clip (C, T, h, w) -> latent_{T}x{h}x{w} (H3's rule - both start
    `latent_`, which is all the dataset collate looks at)."""
    return "latent_" + "x".join(str(d) for d in latent.shape[1:])


def _source_mtime_ns(path):
    """Nanosecond timestamp alongside the legacy second-resolution source stamp."""
    try:
        return str(os.stat(path).st_mtime_ns)
    except (OSError, TypeError):
        return ""


def save_latents(desc, item, latent, controls=(), extra=None, vae_encoder=""):
    """extra: further tensors the driver stores beside the latent (e.g. a clip's audio rows), keyed as given."""
    os.makedirs(os.path.dirname(item.latent_cache_path), exist_ok=True)
    sd = {_latent_key(latent): _clean(latent, "latent", item.item_key, strict=desc.arch_id == "krea2drv")}
    for k, v in (extra or {}).items():
        sd[k] = _clean(v, k, item.item_key, strict=desc.arch_id == "krea2drv")
    for i, c in enumerate(controls):
        sd[f"latent_control_{i}_{c.shape[-2]}x{c.shape[-1]}"] = _clean(c, "control latent", item.item_key, strict=desc.arch_id == "krea2drv")
    ns = _source_mtime_ns(item.item_key)
    from fizgig.training.numerical_safety import save_finite_safetensors
    save_finite_safetensors(sd, item.latent_cache_path, metadata={
        "architecture": desc.arch_id, "width": str(item.original_size[0]), "height": str(item.original_size[1]),
        "dtype": dtype_to_str(latent.dtype), "format_version": FORMAT_VERSION, "source": source_stamp(item.item_key),
        **({"alpha": item.alpha} if getattr(item, "alpha", "") else {}),
        **({"source_mtime_ns": ns} if ns else {}),
        **({"vae_encoder": vae_encoder} if vae_encoder else {})})


def _ref_sizes(item):
    """'WxH,WxH' of an item's before-images as cached (the text cache is only valid at these)."""
    return ",".join(f"{c.shape[1]}x{c.shape[0]}" for c in (item.control_content or []))


def save_cond(desc, item, cond, refs="", encoder="", *, strict=False):
    os.makedirs(os.path.dirname(item.text_encoder_output_cache_path), exist_ok=True)
    md = {"architecture": desc.arch_id, "caption1": item.caption, "format_version": FORMAT_VERSION}
    if refs:
        md["reference_sizes"] = refs
    if desc.arch_id == "krea2drv" and not str(encoder).startswith("sha256:"):
        raise ValueError("Krea 2 text cache requires a content fingerprint.")
    if encoder:
        md["text_encoder"] = encoder        # the encoder file it came from (--skip_existing re-encodes on a new one)
    from fizgig.dataset import compact_text      # Krea 2: only the real tokens on disk (the padding is never read)
    compact_text.save({f"cond__{k}": _clean(v, k, item.item_key, strict=strict or desc.arch_id == "krea2drv") for k, v in cond.items()},
                      item.text_encoder_output_cache_path, md, getattr(desc, "text_cache_trim", False))


def save_cond_file(desc, path, caption, cond, key="", *, encoder=None):
    """A text encoding at a path of its own, in the text cache's format (DOP's trigger-free captions sit beside each
    item's own cache)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    md = {"architecture": desc.arch_id, "caption1": caption, "format_version": FORMAT_VERSION}
    if desc.arch_id == "krea2drv" and not str(encoder or "").startswith("sha256:"):
        raise ValueError("Krea 2 auxiliary text cache requires a content fingerprint.")
    if encoder:
        md["text_encoder"] = encoder
    from fizgig.dataset import compact_text
    compact_text.save({f"cond__{k}": _clean(v, k, key, strict=desc.arch_id == "krea2drv") for k, v in cond.items()}, path, md,
                      getattr(desc, "text_cache_trim", False))


def cond_file_matches(path, caption, *, encoder=None):
    """An existing text encoding written from this caption."""
    if not _cached_matches(path, caption, "", encoder):
        return False
    if str(encoder or "").startswith("sha256:"):
        from fizgig.dataset import cache_validation
        try:
            cache_validation.read(path, expected=encoder)
        except Exception:
            return False
    return True


def _cached_matches(path, caption, refs, encoder=None):
    """An existing text cache that still fits: same caption and same before-image sizes (and, when encoder is given,
    written by that text encoder file: see encoder_stamp)."""
    from safetensors import safe_open
    try:
        with safe_open(path, framework="pt") as f:
            md = f.metadata() or {}
    except Exception:
        return False
    strict = str(encoder or "").startswith("sha256:")
    return (md.get("caption1") == caption and md.get("reference_sizes", "") == refs
            and (encoder is None or md.get("text_encoder") == encoder
                 or (not strict and not md.get("text_encoder"))))


_ENCODER_HASHES = {}

def encoder_stamp(model, *, strict=False):
    """The text encoder file as a text cache records it (name and size): a cache another encoder wrote (a new
    quantisation, a different file in Preferences) is not kept by --skip_existing."""
    if strict:
        path = os.path.realpath(model)
        def identity():
            st = os.stat(path)
            return path, st.st_size, st.st_mtime_ns, st.st_ctime_ns
        key = identity()
        if key not in _ENCODER_HASHES:
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                    h.update(chunk)
            if identity() != key:
                raise ValueError("Text encoder changed while hashing; retry cache preparation.")
            _ENCODER_HASHES[key] = "sha256:" + h.hexdigest()
        return _ENCODER_HASHES[key]
    try:
        return f"{os.path.basename(str(model))}:{os.path.getsize(model)}"
    except (OSError, TypeError):
        return os.path.basename(str(model or ""))


def vae_stamp(model, *, strict=False):
    """Provenance for *new* latent caches: a replaced VAE invalidates its old latents.

    Old latent caches predate this field and remain usable (their image-stamp and bucket
    validation are unchanged). This avoids forcibly recaching a whole legacy dataset.
    """
    if strict:
        return encoder_stamp(model, strict=True)
    try:
        st = os.stat(model)
        return f"{os.path.basename(str(model))}:{st.st_size}:{st.st_mtime_ns}"
    except (OSError, TypeError):
        return ""


def _vae_changed(path, stamp):
    """Only an explicitly stamped latent cache can prove it came from a different VAE."""
    try:
        from safetensors import safe_open
        with safe_open(path, framework="pt") as f:
            was = (f.metadata() or {}).get("vae_encoder")
        return (was != stamp if str(stamp or "").startswith("sha256:") else bool(was and stamp and was != stamp))
    except Exception:
        return True


def _has_controls(path):
    from safetensors import safe_open
    try:
        with safe_open(path, framework="pt") as f:
            return any(k.startswith("latent_control_") for k in f.keys())
    except Exception:
        return False


def _encode_text_with_references(args, datasets, driver, te, desc):
    """The text stage for edit pairs: walks the latent batches (they carry the bucket-sized before-images)."""
    from fizgig.scripts.cache_text import post_process, prepare_cache_files_and_paths
    files, paths = prepare_cache_files_and_paths(datasets)
    enc = encoder_stamp(args.model, strict=desc.arch_id == "krea2drv")
    workers = args.num_workers if args.num_workers is not None else max(1, os.cpu_count() - 1)
    for i, ds in enumerate(datasets):
        logger.info(f"Encoding dataset [{i}] with its before-images")
        for _, batch in ds.retrieve_latent_cache_batches(workers):
            for it in batch:
                p, refs = os.path.normpath(it.text_encoder_output_cache_path), _ref_sizes(it)
                paths[i].add(p)
                if args.skip_existing and p in files[i] and _cached_matches(p, it.caption, refs, enc):
                    continue
                c = driver.encode_text_with_references(te(), [it.caption], [it.control_content])[0]
                logger.info(f"text cache: {it.item_key} with {len(it.control_content)} before-image(s) at {refs}")
                save_cond(desc, it, c, refs, enc)
    with _cache_phase("Finalizing text cache files"):
        with _cache_phase("Finalizing text cache files"):
            post_process(datasets, files, paths, args.keep_cache)


def _encode_tag_variants(args, datasets, driver, te, desc):
    """Tag shuffle / tag dropout / caption dropout (dataset/tag_variants.py): each caption's cached variants, with
    the encoder still loaded. Only the variant texts not already cached are encoded."""
    from fizgig.dataset.tag_variants import build_for_datasets, settings_of
    if not any(settings_of(ds) for ds in datasets):
        return
    workers = args.num_workers if args.num_workers is not None else max(1, os.cpu_count() - 1)
    with _cache_phase("Preparing caption variants"):
        build_for_datasets(datasets, lambda caps: driver.encode_text(te(), caps), arch=desc.arch_id, num_workers=workers,
                           batch=min(int(args.batch_size or 8), 64), clean=lambda v, k: _clean(v, k, "caption variant", strict=desc.arch_id == "krea2drv"),
                           compact=getattr(desc, "text_cache_trim", False))


def main():
    p = argparse.ArgumentParser(description="Cache latents or text conditioning for a described model family")
    p.add_argument("--family", required=True, help="family key, e.g. qwen_image21")
    p.add_argument("--stage", required=True, choices=["latents", "text"])
    p.add_argument("--dataset_config", required=True)
    p.add_argument("--tcr_prepared", default=None)
    p.add_argument("--tcr_ready_sha256", default=None)
    p.add_argument("--model", required=True, help="the VAE (latents) or text encoder (text) file")
    p.add_argument("--device", default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--keep_cache", action="store_true")
    p.add_argument("--slider", action="store_true",
                   help="the control_directory holds a slider's other pole: cache its latents, encode captions "
                        "plainly (not as edit pairs)")
    p.add_argument("--holdout_cache", action="store_true",
                   help="also cache the validation hold-out's pictures (the TOML's holdout_file), for validation only")
    p.add_argument("--aux", action="append", default=[], metavar="KEY=VALUE",
                   help="a further model file or option for the family's own caching (e.g. audio_vae=PATH)")
    args = p.parse_args()
    from fizgig.families.quant import apply_vram_cap
    apply_vram_cap()                # FIZGIG_SIM_VRAM_GB: behave like a smaller card

    desc = get(args.family)
    if desc is None or not desc.training_ready:
        raise SystemExit(f"unknown or untrainable family {args.family!r}")
    driver = desc.load_driver()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    blueprint = BlueprintGenerator(ConfigSanitizer()).generate(load_user_config(args.dataset_config), args,
                                                               architecture=desc.arch_id)
    datasets = generate_dataset_group_by_blueprint(blueprint.dataset_group).datasets
    pairs = any(getattr(ds, "has_control", False) for ds in datasets)
    if pairs and args.slider and not desc.slider_training:
        raise SystemExit(f"{desc.display_name} has no slider training")
    if pairs and not args.slider and not driver.supports_references:
        raise SystemExit(f"{desc.display_name} has no edit training: remove control_directory from the dataset")
    limit = 1 if args.slider else max(1, getattr(desc, "edit_references", 1))
    for ds in datasets:        # a slider pairs one photo with one; an edit takes up to the family's references
        many = [os.path.basename(p) for p, m in getattr(ds.datasource, "control_paths", {}).items() if len(m) > limit]
        if many:
            raise SystemExit(f"{len(many)} after-image(s) match more than {limit} before-image(s) (e.g. "
                             f"{', '.join(many[:3])}): {desc.display_name} takes "
                             + ("one before-image per after-image, named the same" if limit == 1 else
                                f"up to {limit} (photo.png, then photo_1.png, photo_2.png ...)"))

    aux = dict(a.split("=", 1) for a in args.aux if "=" in a)
    _cache_started = time.monotonic()
    _stage(args, desc, driver, datasets, device, aux, pairs)
    if args.holdout_cache:
        # the validation hold-out's pictures (training/holdout.py): left out above, cached here on their own - plain
        # captions, in the cache folder's _fizgig_holdout/ - for validation only
        held = [ds for ds in generate_dataset_group_by_blueprint(
            BlueprintGenerator(ConfigSanitizer()).generate(load_user_config(args.dataset_config), args,
                                                           architecture=desc.arch_id, holdout_only=True)
            .dataset_group).datasets if len(ds.datasource)]
        if held:
            logger.info(f"[validation] caching the {sum(len(ds.datasource) for ds in held)} picture(s) set aside "
                        "for validation (never trained)")
            for ds in held:
                os.makedirs(ds.cache_directory, exist_ok=True)
            _stage(args, desc, driver, held, device, aux, pairs, variants=False)
    logger.info("[cache] %s caching complete (%.2fs); shutting down cache process",
                args.stage, time.monotonic() - _cache_started)


def _stage(args, desc, driver, datasets, device, aux, pairs, variants=True):
    """This stage (latents or text) for these datasets. variants: the tag shuffle / dropout variants too.

    The VAE / text encoder loads only when a picture or caption needs encoding: a pass over a cache that is all
    there (a resume that checks it) reads it and loads no model."""
    from fizgig.dataset import planned_captions as _tcr
    pilot=None
    if _tcr.requested(getattr(args, "tcr_prepared", None), getattr(args, "tcr_ready_sha256", None)):
        binding = dict(prepared=getattr(args, "tcr_prepared", None), ready_hash=getattr(args, "tcr_ready_sha256", None))
        if not variants or pairs or args.slider or args.holdout_cache or aux:
            raise ValueError("TCR pilot does not support paired/holdout-cache/custom-aux modes")
        # For the latent pass the model is the VAE; verify prepared identity
        # using the supplied text encoder only on the text pass.
        if args.stage=="text":
            pilot=_tcr.PreparedPilot(datasets,args.model,desc.arch_id,**binding)
        else:
            _tcr.PreparedPilot(datasets,None,desc.arch_id,layout_only=True,**binding)
    skip = args.skip_existing
    if args.stage == "text":
        # a family's own text layout keeps the skip it had: --skip_existing is the shared text stage's, caption-checked
        args.skip_existing = False
    try:
        own = driver.cache_stage(args.stage, datasets, args, device, aux)
    finally:
        args.skip_existing = skip
    if own:
        if pilot is not None:
            raise ValueError("TCR pilot requires the shared native text cache path")
        return                              # the family caches in its own layout (H3)
    if args.stage == "latents":
        from fizgig.scripts.cache_latents import encode_datasets
        vae = _Lazy(lambda: driver.load_vae(args.model, device))
        # a cache from before the pairs were added (or after they were removed) no longer fits: re-encode it
        enc = vae_stamp(args.model, strict=desc.arch_id == "krea2drv")
        args.needs_reencode = lambda path: _has_controls(path) != pairs or _vae_changed(path, enc)
        args.keep_alpha = desc.rgba

        def encode(batch):
            imgs = [(it.content[0] if isinstance(it.content, list) else it.content) for it in batch]
            for it, z in zip(batch, driver.encode_images(vae(), imgs)):
                # one at a time: a multi-reference edit's extra pictures have their own shapes, and a driver may
                # stack its batch (Klein)
                ctrl = [driver.encode_images(vae(), [c])[0] for c in (it.control_content or [])]
                logger.info(f"latent cache: {it.item_key} -> {tuple(z.shape)}"
                            + (f" + {len(ctrl)} before-image(s)" if ctrl else ""))
                save_latents(desc, it, z, ctrl, vae_encoder=enc)
            release_between_pictures()
        encode_datasets(datasets, encode, args)
    else:
        from fizgig.scripts.cache_text import post_process, prepare_cache_files_and_paths, process_batches
        enc = encoder_stamp(args.model, strict=desc.arch_id == "krea2drv" or pilot is not None)
        if pairs and not args.slider:
            te = _Lazy(lambda: driver.load_reference_text_encoder(args.model, device))
            _encode_text_with_references(args, datasets, driver, te, desc)
            if te.loaded:
                with _cache_phase("Releasing text encoder"):
                    te.unload(driver.unload_text_encoder)
            return
        if args.batch_size is None:
            args.batch_size = 8
        files, paths = prepare_cache_files_and_paths(datasets)
        te = _Lazy(lambda: driver.load_text_encoder(args.model, device))
        # --skip_existing keeps a caption's cache only when it was encoded from this caption by this encoder: an
        # edited caption (or a new encoder file) is encoded again
        args.text_matches = lambda path, caption: _cached_matches(path, caption, "", enc)

        def encode(batch):
            for it, c in zip(batch, driver.encode_text(te(), [it.caption for it in batch])):
                save_cond(desc, it, c, encoder=enc, strict=pilot is not None)
        try:
            process_batches(args, datasets, files, paths, encode)
        finally:
            args.text_matches = None
        post_process(datasets, files, paths, args.keep_cache)
        if pilot is not None:
            workers=args.num_workers if args.num_workers is not None else 1
            items=(it for b in datasets[0].retrieve_text_encoder_output_cache_batches(workers) for it in b)
            with _cache_phase("Preparing planned caption variants"):
                n=pilot.build(items,lambda caps: driver.encode_text(te(),caps),
                              compact=getattr(desc,"text_cache_trim",False),
                              clean=lambda v,k: _clean(v,k,"planned caption variant",strict=True))
            logger.info(f"[TCR] encoded {n} new planned variants")
        elif variants:
            _encode_tag_variants(args, datasets, driver, te, desc)
        if te.loaded:
            with _cache_phase("Releasing text encoder"):
                te.unload(driver.unload_text_encoder)


class _Lazy:
    """A model loaded on its first use (call it for the model); unload(fn) hands it to fn only if it was loaded."""

    def __init__(self, load):
        self._load, self._m, self.loaded = load, None, False

    def __call__(self):
        if not self.loaded:
            self._m, self.loaded = self._load(), True
        return self._m

    def unload(self, fn):
        if self.loaded:
            fn(self._m)
            self._m, self.loaded = None, False


if __name__ == "__main__":
    main()
