"""Krea 2 driver for Fizgig's standard layer (families/driver.py).

The original Krea 2 trainer's rules behind the FamilyDriver interface, so the generic cache / train / preview code
trains Krea 2 the way src/fizgig/krea2/trainer.py does:
* latents: Qwen-Image VAE (16 channels, 8x), normalised with its latents_mean / std, (16, h, w)
* conditioning: Qwen3-VL-4B multi-layer hidden stack + validity mask, padded to max_length
  -> {"hidden_states": (seq, layers, dim), "attention_mask": (seq,)}; valid tokens are gathered per forward
* training: flow matching, x_t = (1 - t) x0 + t noise, target = noise - x0; t logit-normal with the resolution-
  dependent shift exp(mu), mu linear in the image-token count (0.5 at 256 to 1.15 at 6400); unweighted MSE
* sampling: Euler on the same schedule (sampling.timesteps), mu pinned at 1.15 for the turbo previews
* LoRA: every Linear in the DiT (264: the 28 blocks, the text-fusion stack, the input / timestep / output layers);
  quantisation (INT8 / NF4) covers the blocks' Linears only, as the original's fp8 / int8 / NF4 paths
"""
import logging
import re

import numpy as np

import torch
import torch.nn.functional as F

from fizgig.families.driver import Block, BlockGroup, FamilyDriver, picture_losses, prior_base, weighted_loss, with_prior
from fizgig.training import timestep_spread as TS
from fizgig.krea2.generation_attention import configured_generation

DTYPE = torch.bfloat16
_BLOCK_MODULES = ("attn.wq", "attn.wk", "attn.wv", "attn.gate", "attn.wo", "mlp.gate", "mlp.up", "mlp.down")
_IO = ("first", "tmlp.0", "tmlp.2", "txtmlp.1", "txtmlp.3", "tproj.1", "last.linear")


def _mu(num_img_tokens):
    """musubi's get_lin_function through (256, 0.5) and (6400, 1.15): the flow shift's log for this token count."""
    m = (1.15 - 0.5) / (6400 - 256)
    return m * num_img_tokens + (0.5 - m * 256)


class Krea2Driver(FamilyDriver):

    # INT8 scales computed in bf16, exactly as the original trainer's apply_int8_training quantises Krea 2 - so a
    # driver run starts from the same INT8 weights as a Krea 2 run.
    int8_fp32_scales = False

    def set_options(self, options):
        from fizgig.families.thinning import parse_background_kept

        super().set_options(options)
        self._background_kept = parse_background_kept(options.get("background_kept"))
        self._background_steps = 0

    def ft_spec(self, dit):
        # the original's component windows (balanced: attention ~30% of a block, the MLP split in its three
        # matrices), text fusion trained throughout, and its measured NF4-trunk planner calibration
        from fizgig.families.ft import FTSpec
        return FTSpec(blocks="blocks", components=("attn", "mlp.gate", "mlp.up", "mlp.down"),
                      always_on=("txtfusion",), overhead_gb=9.5, trunk_gb_per_block=0.217,
                      stream_base_gb=3.2,      # measured 30 Sep: 2.7 GB worst window (12 GB card) + 0.5 slack
                      calib_mp=0.25, act_gb_per_mp=3.2)   # 0.25 -> 0.98 MP measured +2.2 GB (3.0 GB/MP)

    def compile_targets(self, dit):
        return dit.blocks

    compile_send_only_swap = True

    def compile_blocks(self, dit, boundary="inside", blocks_to_swap=0, *, stream_swap=False, replay_precision=None):
        """Compile the requested block path; the scheduler and transfers remain eager."""
        if self.global_replay:
            if replay_precision not in ("int8", "bf16") or getattr(dit, "_refined_int4", False):
                return False
            from fizgig.krea2.offloading import LoRAStreamOffloader
            swapped = max(int(getattr(dit, "blocks_to_swap", 0) or 0), blocks_to_swap)
            if swapped:
                offloader = getattr(dit, "offloader", None)
                if not (isinstance(offloader, LoRAStreamOffloader) and offloader.supports_backward
                        and not offloader.forward_only):
                    logging.getLogger(__name__).warning(
                        "[compile] Global Replay compilation requires actual H2D-only swap; running eager.")
                    return False
            from fizgig.families.compile import compile_replay_blocks
            return compile_replay_blocks(dit, self.compile_targets(dit), swapped, self.description.compile_fullgraph)
        if replay_precision is not None:
            return False
        if stream_swap and blocks_to_swap > 0:
            from fizgig.krea2.offloading import LoRAStreamOffloader
            offloader = getattr(dit, "offloader", None)
            stream_swap = (isinstance(offloader, LoRAStreamOffloader) and offloader.supports_backward
                           and not offloader.forward_only and not self.global_replay
                           and not getattr(dit, "_refined_int4", False))
        compiled = super().compile_blocks(dit, boundary=boundary, blocks_to_swap=blocks_to_swap,
                                          stream_swap=stream_swap)
        from fizgig.krea2 import attention as _attn
        _attn.COMPILED_BLOCKS = compiled
        return compiled

    def compile_plan(self, mode, total_steps, precision, blocks_to_swap, mp=0.25):
        """Krea 2's own measured rule (utils/capabilities: should_compile / compile_boundary) - its compiled-memory
        figures place the checkpoint inside the graph where it fits and outside where it does not."""
        from fizgig.utils.capabilities import compile_boundary, should_compile
        q4, q8 = precision == "nf4", ("int8" if precision == "int8" else "")
        if mode == "auto":
            return should_compile(total_steps, q4, q8, blocks_to_swap, mp=mp)
        if mode == "outside":
            return "outside", ""
        b = compile_boundary(q4, q8, mp=mp)
        return b, ("on: inside-the-graph won't fit at this token load - compiling with the checkpoint OUTSIDE the "
                   "region instead." if b == "outside" else "")

    # ---- models ---------------------------------------------------------------------------------
    def load_dit(self, path, device):
        from fizgig.krea2.utils import load_krea2_dit
        dit = load_krea2_dit(path, device=device, dtype=DTYPE, fp8_scaled=False, loading_device=device)
        return dit.eval().requires_grad_(False)

    def stream_dit(self, path):
        """For a short-RAM load (families/quant.py _stream_load): the model on meta, the open file and the dtype
        load_dit reads it at. None for a pre-quantised fp8 file, which load_dit keeps fp8. An int8 / older fp8
        ComfyUI build is decoded a tensor at a time as it is read."""
        from fizgig.krea2.model import SingleStreamDiT
        from fizgig.krea2.utils import ComfyDecodeReader, dit_layout, single_mmdit_large_wide
        from fizgig.utils.safetensors import warm_file_cache
        if dit_layout(path) == "fp8":
            return None
        warm_file_cache(path)
        with torch.device("meta"):
            dit = SingleStreamDiT(single_mmdit_large_wide, attn_mode="torch", split_attn=False)
        return dit, ComfyDecodeReader(path, dit.state_dict().keys()), DTYPE

    def dit_gb(self, path):
        """An int8 / older fp8 ComfyUI build is decoded to bf16 at load: about twice its file."""
        from fizgig.krea2.utils import dit_layout
        size = super().dit_gb(path)
        return size * 2 if dit_layout(path) == "decode" else size

    def max_blocks_to_swap(self, dit=None):
        return (len(dit.blocks) if dit is not None else self.description.n_blocks) - 2

    send_only_block_swap = True

    def enable_block_swap(self, dit, num_blocks, device, supports_backward=True, send_only=False):
        from fizgig.krea2.offloading import BlockSwapConfig
        dit.enable_block_swap(num_blocks, BlockSwapConfig(torch.device(device), supports_backward=supports_backward,
                                                          h2d_only=bool(send_only)))
        dit.move_to_device_except_swap_blocks(torch.device(device))
        if supports_backward:
            dit.switch_block_swap_for_training()
        else:
            dit.switch_block_swap_for_inference()

    def block_swap_mode(self, dit, inference):
        if inference:
            dit.switch_block_swap_for_inference()
        else:
            dit.switch_block_swap_for_training()

    def load_vae(self, path, device):
        from fizgig.krea2.vae_loader import load_vae
        vae = load_vae(path, input_channels=3, device=device, disable_mmap=True)
        return vae.to(device)

    def load_text_encoder(self, path, device):
        from fizgig.krea2.utils import load_krea2_text_encoder
        return load_krea2_text_encoder(path, dtype=DTYPE, device=device)

    def unload_text_encoder(self, te):
        # Upstream #380 (@xGnome): free encoder weights in-place instead of copying
        # gigabytes to CPU merely to discard them. Skip conversion for file-backed
        # inference (its owner controls storage); retain CPU fallback when needed.
        if not getattr(self, "_file_backed_inference", False):
            try:
                te.to("meta")
            except Exception:
                try:
                    te.to("cpu")
                except Exception:
                    pass
        del te
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def enable_gradient_checkpointing(self, dit, on=True):
        if on:
            dit.enable_gradient_checkpointing()
        else:
            dit.disable_gradient_checkpointing()

    # ---- encoding (the original's caching.py, per item) -----------------------------------------
    @torch.no_grad()
    def encode_images(self, vae, images):
        x = torch.stack([torch.from_numpy(np.ascontiguousarray(a[..., :3])) for a in images])
        x = x.permute(0, 3, 1, 2).unsqueeze(2) / 127.5 - 1.0                      # (B, C, 1, H, W)
        z = vae.encode_pixels_to_latents(x.to(vae.device, dtype=vae.dtype))
        return [(zi.squeeze(1) if zi.dim() == 4 else zi).cpu() for zi in z]

    @torch.no_grad()
    def encode_text(self, te, captions):
        """One caption per forward, as the original cache script: a batched forward rounds a bf16 step or two
        differently, so a caption's conditioning would depend on which captions shared its batch."""
        out = []
        for cap in captions:
            hiddens, mask = te([cap])                                            # (1, seq, L, D), (1, seq)
            out.append({"hidden_states": hiddens[0].cpu(), "attention_mask": mask[0].cpu().to(torch.bool)})
        return out

    def encode_text_with_image(self, te, captions, image, megapixels=1.0):
        """The original's preview reference: the image through Qwen3-VL's vision path (1 MP for training previews;
        the workbench passes its MP setting), one caption per forward."""
        out = []
        for cap in captions:
            hiddens, mask = te([cap], images=[[image]], vision_megapixels=float(megapixels))
            out.append({"hidden_states": hiddens[0].cpu(), "attention_mask": mask[0].cpu().to(torch.bool)})
        return out

    # ---- training -------------------------------------------------------------------------------
    @staticmethod
    def _sample_t(num_img_tokens, generator, min_t=0.0, max_t=1.0, spread="default"):
        """sample_krea2_timesteps: logit-normal base, shift exp(mu), rescaled INTO the window (never clamped). spread:
        the Timestep focus preset (fizgig.training.timestep_spread; "default" = exactly the above)."""
        shift = float(np.exp(_mu(num_img_tokens)))
        t = TS.logit_normal(torch.randn(1, generator=generator), spread, min_t, max_t)
        t = (t * shift) / (1.0 + (shift - 1.0) * t)
        if min_t > 0.0 or max_t < 1.0:
            lo, hi = max(0.0, float(min_t)), min(1.0, float(max_t))
            t = lo + t * max(hi - lo, 1e-6)
        return t

    @staticmethod
    def _text(cond, device):
        from fizgig.krea2.sampling import gather_valid_text
        h, m = cond["hidden_states"], cond["attention_mask"]
        if h.dim() == 3:                      # one caption as encoded (previews); training batches carry a batch dim
            h, m = h[None], m[None]
        return gather_valid_text(h.to(device=device, dtype=DTYPE), m.to(device).bool())

    def _forward(self, dit, noised, t, cond, *, keep=None, gathered=None):
        """The DiT's velocity for a noised latent (B, 16, h, w) at t (B,), image tokens only."""
        from fizgig.krea2.sampling import prepare
        from fizgig.families.thinning import gather_tokens
        device = noised.device
        txt, txtmask = self._text(cond, device) if gathered is None else gathered
        img, pos, mask = prepare(noised, txt.shape[1], dit.config.patch, txtmask)
        if keep is not None:
            n = img.shape[1]
            img = gather_tokens(img, keep)
            pos = torch.cat((gather_tokens(pos[:, :n], keep), pos[:, n:]), dim=1)
            mask = torch.cat((gather_tokens(mask[:, :n], keep), mask[:, n:]), dim=1)
        with torch.autocast(device_type=device.type, dtype=DTYPE):
            return dit(img=img, context=txt, t=t.to(DTYPE), pos=pos, mask=mask)

    @property
    def global_replay(self):
        """Krea 2 Global replay: a no-grad forward, then the exact global-loss gradient replayed one main block at a
        time (H2D-only block swap when blocks swap). The test build's "selective_global_replay(_h2d)" names are
        this method with the Selective block check on."""
        method = str(getattr(self, "options", {}).get("training_method", "") or "").lower()
        return method in ("global_replay", "selective_global_replay", "selective_global_replay_h2d")

    @property
    def selective_global_replay(self):
        """Global replay with the Selective block check (skip blocks whose recent updates overshot)."""
        options = getattr(self, "options", {})
        method = str(options.get("training_method", "") or "").lower()
        if method in ("selective_global_replay", "selective_global_replay_h2d"):
            return True
        return method == "global_replay" and str(options.get("selective_block_check", "") or "").lower() in (
            "1", "true", "on", "yes")

    @property
    def manual_loss_backward(self):
        """The generic trainer must call backward_training_loss after applying its per-image scale."""
        return self.global_replay

    def configure_selective_global_replay(self, dit, net, *, warmup_updates=8, reactivate_every=8, score_decay=0.5,
                                         effective_score=False):
        """Track the direction of each block's actual optimizer update and selectively compute adapter gradients.

        All blocks participate in the initial probe window. At each later probe update, all blocks are briefly
        reactivated and each block's displacement since its previous probe is scored against the fresh global-loss
        gradient at the probe, before the probe's own step: cos(-g_now, theta_now - theta_last_probe). A negative
        score means the block's recent updates carried it past where the loss now wants it (uphill); such blocks
        are skipped between probes. (Scoring a step against the gradient that produced it is always positive for
        SGD, Adam or Muon, so it can never find an uphill block.) The frozen block's input gradient is still
        propagated during replay, preserving the exact chain rule for earlier blocks.
        """
        from fizgig.families.lora import TRAINABLE

        if not self.selective_global_replay:
            raise RuntimeError("Selective replay can only be configured for Selective global replay training.")
        n = len(dit.blocks)
        by_block = {i: [] for i in range(n)}
        pair_specs = {i: [] for i in range(n)}
        identities = {i: [] for i in range(n)}
        for full, wrapped in net.wrapped.items():
            if TRAINABLE not in wrapped.adapters:
                continue
            name = str(full)
            if not name.startswith("blocks."):
                continue
            parts = name.split(".", 2)
            if len(parts) < 3 or not parts[1].isdigit():
                continue
            index = int(parts[1])
            if index in by_block:
                ad = wrapped.adapters[TRAINABLE]
                ps = list(ad.parameters())
                if effective_score:
                    if len(ps) != 2 or not isinstance(ad, torch.nn.Sequential) or len(ad) != 2 or ps[0] is not ad[0].weight or ps[1] is not ad[1].weight:
                        raise RuntimeError("Effective Selective research requires ordered linear A/B pairs")
                    pair_specs[index].append((len(by_block[index]), float(wrapped.scales[TRAINABLE])))
                by_block[index].extend(ps)
                identities[index].extend([[name, j, list(p.shape), str(p.dtype)] for j, p in enumerate(ps)])
        missing = [i for i, values in by_block.items() if not values]
        if missing:
            raise RuntimeError("Selective global replay could not find trainable LoRA parameters in transformer "
                               f"blocks: {missing}.")

        self._selective_params_by_block = by_block
        self._selective_identity = [identities[i] for i in range(n)]
        self._selective_effective_score = bool(effective_score)
        self._selective_pair_specs = pair_specs
        self._selective_block_count = n
        self._selective_warmup_updates = max(1, int(warmup_updates))
        self._selective_reactivate_every = max(1, int(reactivate_every))
        self._selective_score_decay = min(0.99, max(0.0, float(score_decay)))
        self._selective_optimizer_steps = 0
        self._selective_scores = [None] * n
        self._selective_active = set(range(n))
        # each block's weights at its last probe (CPU), the start of the displacement the next probe scores
        self._selective_anchor = {i: self._selective_flat(by_block[i]) for i in range(n)}
        self._set_selective_active_parameters()

    @staticmethod
    def _selective_flat(params):
        return torch.cat([p.detach().float().reshape(-1) for p in params]).cpu()

    def _set_selective_active_parameters(self):
        active = getattr(self, "_selective_active", set())
        for index, parameters in getattr(self, "_selective_params_by_block", {}).items():
            enabled = index in active
            for parameter in parameters:
                parameter.requires_grad_(enabled)

    @property
    def selective_probe_due(self):
        """Whether the optimizer update about to happen is a full-block probe that should be scored."""
        if not self.selective_global_replay or not hasattr(self, "_selective_optimizer_steps"):
            return False
        upcoming = self._selective_optimizer_steps + 1
        warmup = self._selective_warmup_updates
        if upcoming < warmup:
            return False
        return upcoming == warmup or (upcoming > warmup
                                      and (upcoming - warmup) % self._selective_reactivate_every == 0)

    def selective_snapshot_before_step(self):
        """At a probe, score each block's displacement since its last probe against this probe's fresh gradient
        (before the step), on CPU so the check does not increase VRAM use. Then re-anchor at the current weights."""
        if not self.selective_probe_due:
            return None
        if getattr(self, "_selective_effective_score", False):
            return self._effective_snapshot_before_step()
        cosines = {}
        for index in range(self._selective_block_count):
            block_params = self._selective_params_by_block[index]
            if not all(p.requires_grad and p.grad is not None for p in block_params):
                continue
            now = self._selective_flat(block_params)
            grad = torch.cat([p.grad.detach().float().reshape(-1) for p in block_params]).cpu()
            anchor = self._selective_anchor.get(index)
            self._selective_anchor[index] = now
            if anchor is None or anchor.shape != now.shape:
                continue                     # just resumed: this probe only sets the anchor
            delta = now - anchor
            denom = grad.norm() * delta.norm()
            if not torch.isfinite(denom) or float(denom) <= 1e-20:
                continue
            cosine = float((-torch.dot(grad, delta) / denom).clamp(-1.0, 1.0))
            if np.isfinite(cosine):
                cosines[index] = cosine
        return {"cosines": cosines}

    def _effective_snapshot_before_step(self):
        from fizgig.training.selective_effective_score import pair_terms, block_score
        import time

        start = time.perf_counter()
        cosines, diagnostics = {}, {}
        limit = getattr(self, "_vesper_shadow_limit", 24)
        shadow = (getattr(self, "_effective_speed_shadow", False) or
                  (getattr(self, "_vesper_shadow", False) and (limit is None or self._selective_optimizer_steps + 1 <= limit)))
        fast = getattr(self, "_vesper_fast", False)
        fast_metrics = {}
        capture_path = None
        if shadow and getattr(self, "_vesper_shadow", False) and not fast:
            from fizgig.training.vesper_timing import capture_requested
            capture_path = capture_requested(self._selective_optimizer_steps+1,shadow)
        captured_pairs = {} if capture_path else None
        if fast:
            from fizgig.training.selective_effective_fast import pair_terms as fast_pair_terms
        if shadow:
            from fizgig.training.selective_effective_shadow import ProbeAudit
            audit = ProbeAudit(self._selective_optimizer_steps + 1)
        for index, params in self._selective_params_by_block.items():
            now = self._selective_flat(params)
            anchor = self._selective_anchor.get(index)
            self._selective_anchor[index] = now
            if anchor is None or anchor.shape != now.shape or not all(p.requires_grad and p.grad is not None for p in params):
                diagnostics[index] = {"score": None, "observability": None, "reason": "missing_anchor_or_gradient"}
                if shadow:
                    audit.missing(index)
                continue
            grad = torch.cat([p.grad.detach().float().reshape(-1) for p in params]).cpu()
            delta = now-anchor
            denom = grad.norm()*delta.norm()
            factor = float((-torch.dot(grad,delta)/denom).clamp(-1.,1.)) if torch.isfinite(denom) and float(denom)>1e-20 else None
            offsets = [0]
            for p in params:
                offsets.append(offsets[-1]+p.numel())
            def part(flat,j):
                return flat[offsets[j]:offsets[j+1]].view(params[j].shape)
            terms = []
            fast_terms = []
            for j, scale in self._selective_pair_specs[index]:
                args = (part(now,j),part(now,j+1),part(anchor,j),part(anchor,j+1),
                        part(grad,j),part(grad,j+1),scale)
                if captured_pairs is not None:
                    captured_pairs.setdefault(index,[]).append(args)
                if shadow:
                    original, candidate = audit.pair(args)
                    terms.append(original)
                    fast_terms.append(candidate)
                else:
                    try:
                        terms.append(fast_pair_terms(*args, metrics=fast_metrics) if fast else pair_terms(*args))
                    except torch.linalg.LinAlgError:
                        terms.append(None)
            result = block_score(terms)
            if result["observability"] is not None and result["observability"] <= 1e-12:
                result.update(score=None, reason="unobservable_displacement")
            result["factor_cosine"] = factor if factor is not None and np.isfinite(factor) else None
            diagnostics[index] = result
            if result["score"] is not None:
                cosines[index] = result["score"]
            if shadow:
                audit.block(index, result, fast_terms)
        snapshot = {"cosines": cosines, "effective_diagnostics": diagnostics,
                    "effective_probe_seconds": time.perf_counter()-start}
        if fast:
            snapshot["effective_fast_fallbacks"] = fast_metrics.get("fallbacks", 0)
        if shadow:
            same_state = fast and getattr(self, "_vesper_same_state_gate", False)
            result, self._effective_shadow_ema = audit.finish(
                self._selective_scores, self._selective_scores if same_state else getattr(self, "_effective_shadow_ema", None),
                self._selective_score_decay, snapshot["effective_probe_seconds"])
            snapshot["speed_shadow"] = result
            if same_state:
                snapshot["same_state_fast_gate"] = True
                snapshot["same_state_prior_ema"] = list(self._selective_scores)
                snapshot["same_state_decay"] = self._selective_score_decay
                snapshot["cosines"] = {i:b["candidate"]["score"] for i,b in result["blocks"].items()
                                       if b["candidate"] is not None and b["candidate"]["score"] is not None}
                snapshot["effective_fast_fallbacks"] = result["fallbacks"]
            if capture_path:
                from fizgig.training.vesper_timing import write_capture
                write_capture(capture_path,self._selective_optimizer_steps+1,captured_pairs,
                              self._selective_scores,self._selective_score_decay,result)
        return snapshot

    def finish_selective_optimizer_step(self, snapshot):
        """Score a probe and choose active blocks for the next optimizer window. Returns a status for logging."""
        if not self.selective_global_replay:
            return None
        self._selective_optimizer_steps += 1
        step = self._selective_optimizer_steps
        if snapshot is not None:
            if getattr(self, "_selective_effective_score", False):
                # Unknown current evidence must not keep a stale negative EMA frozen.
                for i in range(self._selective_block_count):
                    if i not in snapshot.get("cosines", {}):
                        self._selective_scores[i] = None
            for index, cosine in snapshot.get("cosines", {}).items():
                old = self._selective_scores[index]
                decay = self._selective_score_decay
                self._selective_scores[index] = cosine if old is None else decay * old + (1.0 - decay) * cosine
            # Keep unknown blocks active; only a measured uphill direction is eligible to be skipped. If every
            # measured score is uphill, keep the least harmful block alive.
            active = {i for i, score in enumerate(self._selective_scores) if score is None or score > 0.0}
            if not active and self._selective_scores:
                known = [(score, i) for i, score in enumerate(self._selective_scores) if score is not None]
                active = {max(known)[1]} if known else set(range(self._selective_block_count))
            self._selective_active = active or set(range(self._selective_block_count))
            self._set_selective_active_parameters()
            return {"kind": "probe", "active": len(self._selective_active), "total": self._selective_block_count,
                    "scores": list(self._selective_scores)}

        # Wake every block for the next update immediately before a scheduled probe. That probe then refreshes
        # the scores and selects the following window.
        if (step > self._selective_warmup_updates
                and (step - self._selective_warmup_updates) % self._selective_reactivate_every
                == self._selective_reactivate_every - 1):
            self._selective_active = set(range(self._selective_block_count))
            self._set_selective_active_parameters()
            return {"kind": "reactivation", "active": self._selective_block_count,
                    "total": self._selective_block_count, "scores": list(self._selective_scores)}
        return None

    def selective_state_dict(self, *, include_anchors=False):
        if not self.selective_global_replay or not hasattr(self, "_selective_optimizer_steps"):
            return None
        state = {"version": 2, "effective_score": getattr(self, "_selective_effective_score", False),
                 "optimizer_steps": self._selective_optimizer_steps,
                 "warmup_updates": self._selective_warmup_updates,
                 "reactivate_every": self._selective_reactivate_every,
                 "score_decay": self._selective_score_decay,
                 "scores": list(self._selective_scores), "active_blocks": sorted(self._selective_active),
                 "identity": self._selective_identity, "probe_due": self.selective_probe_due}
        if not include_anchors:
            # Preserve metadata-only v1 consumers, including Vesper sidecars.
            state["version"] = 1
            state.pop("identity")
            state.pop("probe_due")
        if include_anchors:
            state["anchors"] = {str(i): a.clone() for i, a in self._selective_anchor.items() if a is not None}
        return state

    def load_selective_state_dict(self, state):
        import warnings
        if not self.selective_global_replay or not isinstance(state, dict) or state.get("version") not in (1, 2):
            raise RuntimeError("The saved Selective global replay state is missing or unsupported.")
        if bool(state.get("effective_score", False)) != getattr(self, "_selective_effective_score", False):
            raise RuntimeError("Selective score mode differs from saved run state.")
        if (state.get("warmup_updates") != self._selective_warmup_updates
                or state.get("reactivate_every") != self._selective_reactivate_every
                or state.get("score_decay") != self._selective_score_decay):
            raise RuntimeError("Selective global replay settings differ from the saved run state.")
        n = self._selective_block_count
        scores, active, step = state.get("scores"), state.get("active_blocks"), state.get("optimizer_steps")
        if (not isinstance(scores, list) or len(scores) != n or
                any(v is not None and (type(v) not in (float, int) or not np.isfinite(v) or abs(v) > 1.) for v in scores)):
            raise RuntimeError("Invalid saved Selective scores")
        if (not isinstance(active, list) or not active or any(type(i) is not int or not 0 <= i < n for i in active)
                or len(set(active)) != len(active) or type(step) is not int or step < 0):
            raise RuntimeError("Invalid saved Selective active mask or update count")
        warmup, period = self._selective_warmup_updates, self._selective_reactivate_every
        probe = step + 1 >= warmup and (step + 1 - warmup) % period == 0
        if (step < warmup or probe) and set(active) != set(range(n)):
            raise RuntimeError("Saved Selective mask is partial at a required full probe/warmup")
        if state["version"] == 2:
            if state.get("identity") != self._selective_identity or state.get("probe_due") is not probe:
                raise RuntimeError("Saved Selective anchor identity or probe phase differs")
            payload = state.get("anchors")
            if not isinstance(payload, dict) or set(payload) != {str(i) for i in range(n)}:
                raise RuntimeError("Saved Selective anchors are missing")
            anchors = {}
            for i, ps in self._selective_params_by_block.items():
                a = payload[str(i)]
                if (not torch.is_tensor(a) or a.dtype != torch.float32 or a.ndim != 1
                        or a.numel() != sum(p.numel() for p in ps) or not bool(torch.isfinite(a).all())):
                    raise RuntimeError(f"Invalid saved Selective anchor for block {i}")
                anchors[i] = a.detach().cpu().clone()
        else:
            warnings.warn("Legacy Selective state lacks anchors; re-anchoring at loaded weights is best effort, not exact continuation.",
                          RuntimeWarning, stacklevel=2)
            anchors = {i: self._selective_flat(ps) for i, ps in self._selective_params_by_block.items()}
        self._selective_scores = [None if v is None else float(v) for v in scores]
        self._selective_active = set(active)
        self._selective_optimizer_steps = step
        self._selective_anchor = anchors
        self._set_selective_active_parameters()

    def selective_active_blocks(self):
        return sorted(getattr(self, "_selective_active", set()))

    def validate_selective_compensation_optimizer(self, optimizer):
        # The experiment covered only the main transformer adapters.
        expected = {id(p) for ps in self._selective_params_by_block.values() for p in ps}
        actual = [id(p) for group in optimizer.param_groups for p in group["params"]]
        if len(actual) != len(expected) or set(actual) != expected or self._selective_block_count != 28:
            raise RuntimeError("Selective compensation requires exactly the adapters of all 28 Krea 2 blocks.")

    def selective_learning_multiplier(self):
        from fizgig.training.selective_compensation import active_count_multiplier
        active = self._selective_active
        for block, ps in self._selective_params_by_block.items():
            if any((p.grad is not None) != (block in active) for p in ps):
                raise RuntimeError("Selective compensation: adapter-gradient mask differs from active block mask")
        return active_count_multiplier(len(active), self._selective_block_count)

    @staticmethod
    def _block_local_objective(pred, target, mask_weight=None, base=None, prior=None):
        """Same token-weighted Krea 2 loss as loss_at, evaluated on the saved replay readout.

        Both the no-grad forward and the differentiable final-readout replay use this objective,
        so a mask (and optional prior preservation) affects the exact gradient sent into every
        transformer block, independent of which optimizer subsequently steps its parameters.
        """
        if mask_weight is None:
            loss = F.mse_loss(pred.float(), target.float())
        else:
            loss = weighted_loss((pred.float() - target.float()).pow(2).mean(dim=-1), mask_weight)
        if base is not None:
            loss = with_prior(loss, prior, base, (pred.float() - base).pow(2).mean(dim=-1), mask_weight)
        return loss

    def _block_local_training_loss(self, dit, latents, noise, t, cond, *, loss_mask=None, prior=None, per=False,
                                   keep=None, gathered=None):
        """Run a no-grad Krea 2 forward and save CPU activations for one-block-at-a-time backward replay.

        The returned loss is the ordinary full-model Krea 2 flow-matching loss from ``dit.last``;
        backward_training_loss then computes its exact gradient by replaying the transformer blocks in reverse.
        """
        from fizgig.krea2.attention import AttentionParams
        from fizgig.krea2.model import temb
        from fizgig.krea2.sampling import patchify_block, prepare
        from fizgig.families.thinning import gather_tokens

        if getattr(self, "_pending_block_local", None) is not None:
            raise RuntimeError("A previous block-local loss has not been backpropagated.")

        device = latents.device
        patch = dit.config.patch
        latent = latents.to(dtype=DTYPE)
        noise = noise.to(device=device, dtype=DTYPE)
        t = t.to(device)
        t_ = t.view(-1, 1, 1, 1).to(DTYPE)
        noised = (1.0 - t_) * latent + t_ * noise
        target, _, _ = patchify_block(noise - latent, patch)
        mask_weight = (None if loss_mask is None else
                       patchify_block(loss_mask.to(device=device).float(), patch)[0].mean(dim=-1))
        extra = {"keep": keep, "gathered": gathered} if keep is not None or gathered is not None else {}
        base = prior_base(prior, loss_mask, lambda: self._forward(dit, noised, t, cond, **extra))
        txt, txtmask = self._text(cond, device) if gathered is None else gathered
        img, pos, mask = prepare(noised, txt.shape[1], patch, txtmask)
        if keep is not None:
            # Preserve original positions and text; backward reuses compact boundaries.
            n = img.shape[1]
            img = gather_tokens(img, keep)
            pos = torch.cat((gather_tokens(pos[:, :n], keep), pos[:, n:]), dim=1)
            mask = torch.cat((gather_tokens(mask[:, :n], keep), mask[:, n:]), dim=1)
            target = gather_tokens(target, keep)
            if mask_weight is not None:
                mask_weight = gather_tokens(mask_weight, keep)

        block_inputs = []
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=DTYPE):
            img = dit.first(img)
            # Match _forward / SingleStreamDiT.forward exactly: Krea 2 casts t to BF16 before temb.
            # Building temb from the FP32 sampler value changes t_emb/tvec and every block's activations.
            t_emb = dit.tmlp(temb(t.to(DTYPE), dit.config.tdim, device=img.device, dtype=img.dtype))
            tvec = dit.tproj(t_emb)
            imglen = img.shape[1]
            txtmask = mask[:, imglen:]
            txt_attn_params_nomask = AttentionParams.create_attention_params_from_mask(
                dit.attn_mode, dit.split_attn, 0, None)
            txt_attn_params = AttentionParams.create_attention_params_from_mask(
                dit.attn_mode, dit.split_attn, 0, txtmask)
            context = dit.txtfusion(txt, txt_attn_params_nomask, txt_attn_params)
            context = dit.txtmlp(context)
            combined = torch.cat((img, context), dim=1)
            combined, pos, attn_params = dit._prepare_main_attention(combined, pos, imglen, txtmask)
            freqs = dit.posemb(pos)

            for index, block in enumerate(dit.blocks):
                if dit.blocks_to_swap:
                    dit.offloader.wait_for_block(index)
                block_inputs.append(combined.detach().to("cpu").contiguous())
                # Keep grad mode enabled for the block's forward so attention chooses the same kernels as the
                # ordinary LoRA training forward. Immediately detach the output: the next block gets the exact
                # activation but no cross-block graph is retained in VRAM.
                with torch.enable_grad():
                    combined = block(combined.detach(), tvec, freqs, attn_params).detach()
                if dit.blocks_to_swap:
                    dit.offloader.submit_move_blocks_forward(dit.blocks, index)

            # This is the exact readout used by normal training, validation, and sampling.
            pred = dit.last(combined, t_emb)[:, :imglen, :]
            if per:
                if base is not None:
                    raise RuntimeError("Batched replay does not support masked prior preservation")
                loss = picture_losses((pred.float() - target.float()).pow(2).mean(dim=-1), mask_weight).detach()
            else:
                loss = self._block_local_objective(pred, target, mask_weight, base, prior).detach()
            final_hidden = combined.detach().to("cpu").contiguous()

        self._pending_block_local = {
            "dit": dit,
            "block_inputs": block_inputs,
            "final_hidden": final_hidden,
            "tvec": tvec.detach(),
            "t_emb": t_emb.detach(),
            "freqs": freqs.detach(),
            "attn_params": attn_params,
            "target": target.detach(),
            "mask_weight": mask_weight.detach() if mask_weight is not None else None,
            "prior_base": base.detach() if base is not None else None,
            "prior": prior if base is not None else None,
            "imglen": imglen,
            "device": device,
            "per": per,
        }
        return loss

    def discard_training_loss(self):
        self._pending_block_local = None

    def backward_training_loss(self, scale=1.0, *, coefficients=None):
        """Exact global-loss gradient, replayed one transformer block at a time in reverse."""
        state = getattr(self, "_pending_block_local", None)
        if state is None:
            raise RuntimeError("No pending block-local flow loss is available for backward.")
        dit = state["dit"]
        n = len(dit.blocks)
        try:
            inputs = state["block_inputs"]
            if n == 0 or len(inputs) != n or state["final_hidden"] is None:
                raise RuntimeError("Global block-replay state does not match the Krea 2 block count.")

            # Start at the actual frozen Krea 2 readout. Its input requires grad, so autograd computes the exact
            # gradient that must enter the final transformer block, without retaining the model's full graph.
            final_hidden = state["final_hidden"].to(state["device"], non_blocking=True).detach().requires_grad_(True)
            with torch.autocast(device_type=state["device"].type, dtype=DTYPE):
                pred = dit.last(final_hidden, state["t_emb"])[:, :state["imglen"], :]
                if state.get("per"):
                    per = picture_losses((pred.float() - state["target"].float()).pow(2).mean(dim=-1), state["mask_weight"])
                    if coefficients is None:
                        global_loss = per.mean()
                    else:
                        coeff = torch.as_tensor(coefficients, device=per.device, dtype=per.dtype)
                        if coeff.shape != per.shape or not bool(torch.isfinite(coeff).all()):
                            raise ValueError("Invalid batched replay loss coefficients")
                        global_loss = (per * coeff).sum()
                else:
                    if coefficients is not None:
                        raise ValueError("Per-image coefficients require batched replay")
                    global_loss = self._block_local_objective(
                        pred, state["target"], state["mask_weight"], state["prior_base"], state["prior"])
            (global_loss * float(scale)).backward()
            grad = final_hidden.grad
            if grad is None:
                raise RuntimeError("Krea 2 final readout did not produce a gradient for its input.")

            # Recompute one block at a time in reverse order. Each replay receives the downstream gradient, so the
            # LoRA gradients are the same chain-rule gradients as an ordinary full-model backward pass.
            from contextlib import nullcontext
            scope = nullcontext
            if getattr(dit, "_refined_int4", False):
                from fizgig.krea2.refined_int4_runtime import replay_scope
                scope = replay_scope
            for index in range(n - 1, -1, -1):
                if dit.blocks_to_swap:
                    dit.offloader.wait_for_block(index)
                x = inputs[index].to(state["device"], non_blocking=True).detach().requires_grad_(True)
                # A fresh bounded cache for this block only, spanning forward and backward.
                with scope():
                    with torch.autocast(device_type=state["device"].type, dtype=DTYPE):
                        hidden = dit.blocks[index](x, state["tvec"], state["freqs"], state["attn_params"])
                    torch.autograd.backward(hidden, grad)
                grad = x.grad
                if grad is None:
                    raise RuntimeError(f"Krea 2 block {index} did not propagate a gradient to its input.")
        finally:
            self._pending_block_local = None

    def loss_at(self, dit, latents, noise, t, cond, *, diff_ref=None, diff_weight=0.0, loss_mask=None, prior=None,
                per=False, keep=None, gathered=None):
        """The training loss for a given latent, noise and t - the original compute_loss's arithmetic, in the same
        dtype order. training_loss draws noise and t; tests call this directly to compare with the original. per:
        each picture's own loss, (B,) (training_loss_batch)."""
        from fizgig.krea2.sampling import patchify_block
        from fizgig.families.thinning import gather_tokens
        patch = dit.config.patch
        latent = latents.to(dtype=DTYPE)
        noise = noise.to(device=latent.device, dtype=DTYPE)
        t = t.to(latent.device)
        t_ = t.view(-1, 1, 1, 1).to(DTYPE)
        noised = (1.0 - t_) * latent + t_ * noise
        target, _, _ = patchify_block(noise - latent, patch)
        if keep is not None:
            if loss_mask is None or diff_ref is not None or diff_weight:
                raise ValueError("Krea 2 background thinning needs masked, unpaired images.")
            target = gather_tokens(target, keep)
        extra = {"keep": keep, "gathered": gathered} if keep is not None or gathered is not None else {}
        base = prior_base(prior, loss_mask, lambda: self._forward(dit, noised, t, cond, **extra))
        pred = self._forward(dit, noised, t, cond, **extra)
        w = None
        if diff_ref is not None and diff_weight > 0.0:
            d, _, _ = patchify_block((latent - diff_ref.to(device=latent.device, dtype=DTYPE)).abs(), patch)
            d = d.float().mean(dim=-1)
            dm = d.mean(dim=1, keepdim=True)
            r = (d / dm.clamp_min(1e-8)).clamp(max=8.0)
            w = (1.0 - float(diff_weight)) + float(diff_weight) * r
            w = w / w.mean(dim=1, keepdim=True).clamp_min(1e-8)
            w = torch.where(dm > 1e-6, w, torch.ones_like(w))      # identical pair: uniform, never all-zero
        mw = None
        if loss_mask is not None:                                  # a token's weight: its patch's average
            mw = patchify_block(loss_mask.to(latent.device).float(), patch)[0].mean(dim=-1)
            if keep is not None:
                mw = gather_tokens(mw, keep)
        if per:
            return picture_losses((pred.float() - target.float()).pow(2).mean(dim=-1), w, mw)
        if w is None and mw is None:
            return F.mse_loss(pred.float(), target.float())
        loss = weighted_loss((pred.float() - target.float()).pow(2).mean(dim=-1), w, mw)
        if base is not None:
            loss = with_prior(loss, prior, base, (pred.float() - base).pow(2).mean(dim=-1), mw, w)
        return loss

    def training_loss(self, dit, latents, cond, generator, *, min_t=0.0, max_t=1.0, refs=None, diff_ref=None,
                      diff_weight=0.0, loss_mask=None, prior=None, thinning_mask=None):
        if refs:
            raise RuntimeError("Krea 2 has no edit training (its DiT takes no reference latents)")
        thin = getattr(self, "_background_kept", 1.0) < 1 and torch.is_grad_enabled()
        if thin and (latents.shape[0] != 1 or diff_ref is not None or diff_weight):
            raise ValueError("Krea 2 background thinning requires one unpaired image.")
        patch = dit.config.patch
        n_tokens = (latents.shape[-2] // patch) * (latents.shape[-1] // patch)
        noise = torch.randn(latents.shape, generator=generator)
        t = self._sample_t(n_tokens, generator, min_t, max_t, self.timestep_spread)
        thin_args = {}
        if thin:
            # Validation uses no_grad and remains full. An unmasked training
            # image also stays full, even in a mixed masked/unmasked dataset.
            keep = None
            reason = "no loss mask"
            if loss_mask is not None:
                from fizgig.families.thinning import select_tokens

                gathered = self._text(cond, latents.device)
                # The training loss floor can flatten faint positive mask
                # pixels down to the background. Use original mask coverage
                # to select tokens, while the loss keeps its adjusted weights.
                selection = loss_mask if thinning_mask is None else thinning_mask
                keep, total = select_tokens(selection.to(latents.device), patch, gathered[0].shape[1],
                                            generator, self._background_kept)
                thin_args = {"keep": keep, "gathered": gathered}
                reason = "mask coverage or shape rounding kept the full grid"
                if keep is not None:
                    reason = f"{keep.numel()}/{total} image tokens (+{gathered[0].shape[1]} text positions)"
            self._background_steps += 1
            if self._background_steps in (1, 10) or self._background_steps % 100 == 0:
                logging.getLogger(__name__).info(
                    "[masks] Krea 2 background kept %.0f%%, step %d: %s",
                    100 * self._background_kept, self._background_steps, reason)
        if self.global_replay and torch.is_grad_enabled():
            if diff_ref is not None or diff_weight:
                raise RuntimeError("Global replay does not support paired/difference loss yet.")
            loss = self._block_local_training_loss(
                dit, latents, noise, t, cond, loss_mask=loss_mask, prior=prior, **thin_args)
            return loss, {"t": float(t.mean()), "block_local": True, "block_local_phase": "global_replay"}
        loss = self.loss_at(dit, latents, noise, t, cond, diff_ref=diff_ref, diff_weight=diff_weight,
                            loss_mask=loss_mask, prior=prior, **thin_args)
        return loss, {"t": float(t.mean())}

    def training_loss_batch(self, dit, latents, cond, generator, *, min_t=0.0, max_t=1.0, loss_mask=None,
                            thinning_mask=None):
        """Batch Size above 1: each picture's noise and t drawn as training_loss draws them, picture by picture, then
        one loss_at over the batch. Captions stack as encoded (512 tokens + validity mask each); _text gathers each
        one's valid tokens and pads to the batch's longest with a mask, as the shared attention expects."""
        patch = dit.config.patch
        n_tokens = (latents.shape[-2] // patch) * (latents.shape[-1] // patch)
        from fizgig.families.thinning import select_tokens, equalize_token_counts
        thin = getattr(self, "_background_kept", 1.0) < 1 and torch.is_grad_enabled() and loss_mask is not None
        gathered = self._text(cond, latents.device) if thin else None
        selection = loss_mask if thinning_mask is None else thinning_mask
        if thin and selection.shape[0] != latents.shape[0]:
            raise ValueError("Background masks must match the training batch.")
        noises, ts, selections = [], [], []
        for i in range(latents.shape[0]):
            noises.append(torch.randn(latents[i:i + 1].shape, generator=generator))
            ts.append(self._sample_t(n_tokens, generator, min_t, max_t, self.timestep_spread))
            if thin:
                keep, _ = select_tokens(selection[i:i+1].to(latents.device), patch,
                                        gathered[0].shape[1], generator, self._background_kept)
                selections.append(keep)
        t = torch.cat(ts)
        keep = equalize_token_counts(selections, n_tokens, latents.device) if thin else None
        extra = {"keep": keep, "gathered": gathered} if thin else {}
        if self.global_replay and torch.is_grad_enabled():
            per = self._block_local_training_loss(dit, latents, torch.cat(noises), t, cond, loss_mask=loss_mask, per=True, **extra)
        else:
            per = self.loss_at(dit, latents, torch.cat(noises), t, cond, loss_mask=loss_mask, per=True, **extra)
        return per.mean(), {"t": float(t.mean()), "per": per, "ts": [float(v) for v in t]}

    def latent_forge_validate_stream(self, dit, device):
        from fizgig.krea2.offloading import LoRAStreamOffloader
        off = getattr(dit, "offloader", None)
        if off is None:
            return super().latent_forge_validate_stream(dit, device)
        if (not isinstance(off, LoRAStreamOffloader) or not dit.blocks_to_swap
                or getattr(dit, "_frozen_block_stream", None) is not None
                or not off.forward_only or off.supports_backward or off.ring_param is None
                or off.copier is None or off.device != torch.device(device)
                or dit.gradient_checkpointing):
            raise ValueError("Latent Forge requires a prepared forward-only H2D ring without checkpointing")
        off._assert_epoch_ring()

    def _latent_forge_stream_scope(self, dit, start):
        from contextlib import nullcontext
        return dit.offloader.latent_forge_forward(start) if dit.blocks_to_swap else nullcontext()

    def latent_forge_predict(self, dit, state, cond):
        with self._latent_forge_stream_scope(dit, 0):
            return self.predict(dit, state, cond)

    def latent_forge_prefix_boundary(self, dit, names):
        # Only main block descendants have a qualified resume boundary.
        # Shared/aliased modules are rejected by the backend.
        if dit.attn_mode != "torch":
            return None
        indices = []
        for name in names:
            parts = name.split(".")
            if len(parts) < 3 or parts[0] != "blocks" or not parts[1].isdigit():
                return None
            index = int(parts[1])
            if not 0 <= index < len(dit.blocks):
                return None
            indices.append(index)
        return min(indices) if indices else None

    def latent_forge_prefix_predict(self, dit, state, cond, boundary, cache=None):
        from fizgig.krea2.model import KreaActivationCacheEntry
        from fizgig.krea2.sampling import prepare
        import copy
        device = state["xt"].device
        with torch.autocast(device_type=device.type, dtype=DTYPE):
            if cache is None:
                txt, txtmask = self._text(cond, device)
                img, pos, mask = prepare(state["xt"], txt.shape[1], dit.config.patch, txtmask)
                entry = KreaActivationCacheEntry([])
                with self._latent_forge_stream_scope(dit, 0):
                    prediction = dit.forward_cached(img, txt, state["t"].to(DTYPE), pos, mask,
                                                    new_cache=entry, capture_only=boundary)
                # Only one prefix boundary, plus the exact attention metadata.
                # Keep on CPU, not a persistent accelerator allocation.
                def cpu(t):
                    return t.detach().to("cpu", copy=True)
                entry.block_inputs = [cpu(t) if t is not None else None for t in entry.block_inputs]
                entry.tvec, entry.t_emb, entry.freqs = map(cpu, (entry.tvec, entry.t_emb, entry.freqs))
                entry.attn_params = copy.copy(entry.attn_params)
                for key, value in vars(entry.attn_params).items():
                    if torch.is_tensor(value):
                        setattr(entry.attn_params, key, cpu(value))
                    elif not isinstance(value, (str, int, float, bool, type(None))):
                        raise ValueError("unsupported cached attention metadata")
                tensors = [entry.block_inputs[boundary], entry.tvec, entry.t_emb, entry.freqs]
                tensors += [v for v in vars(entry.attn_params).values() if torch.is_tensor(v)]
                size = sum(t.numel() * t.element_size() for t in tensors)
                return prediction, entry, size
            if len(cache.block_inputs) != len(dit.blocks) or cache.block_inputs[boundary] is None:
                raise ValueError("missing exact prefix boundary")
            entry = copy.copy(cache)
            entry.attn_params = copy.copy(cache.attn_params)
            for key, value in vars(entry.attn_params).items():
                if torch.is_tensor(value):
                    setattr(entry.attn_params, key, value.to(device))
            # Setup inputs are intentionally absent: the exact boundary
            # and all setup tensors were captured on the same challenge.
            with self._latent_forge_stream_scope(dit, boundary):
                prediction = dit.forward_cached(None, None, None, None,
                                                resume_from=boundary, cached=entry)
            return prediction, cache, 0

    def latent_forge_readout_rows(self, dit, name, features, output, prediction):
        if name != "last.linear":
            raise ValueError("Krea 2 direct readout requires last.linear")
        if prediction.ndim != 3 or output.ndim != 3 or features.ndim != 3:
            raise ValueError("unexpected Krea 2 readout layout")
        n = prediction.shape[1]
        if output.shape[0] != prediction.shape[0] or output.shape[1] < n or features.shape[:2] != output.shape[:2]:
            raise ValueError("unaligned Krea 2 readout rows")
        # Model.forward returns only the image prefix, never text/padding.
        return features[:, :n], output[:, :n]

    def latent_forge_case(self, dit, latents, generator, *, min_t=0.0, max_t=1.0):
        from fizgig.krea2.sampling import patchify_block
        patch = dit.config.patch
        n = (latents.shape[-2] // patch) * (latents.shape[-1] // patch)
        # Match training_loss and loss_at, including noise-before-t draw and BF16 arithmetic.
        noise = torch.randn(latents.shape, generator=generator).to(latents.device, DTYPE)
        t = self._sample_t(n, generator, min_t, max_t, self.timestep_spread).to(latents.device)
        x0 = latents.to(DTYPE)
        tb = t.view(-1, 1, 1, 1).to(DTYPE)
        return {"xt": (1 - tb) * x0 + tb * noise, "t": t}, patchify_block(noise - x0, patch)[0], "flow_velocity", 1.0

    def noise_latents(self, latents, generator, *, min_t=0.0, max_t=1.0):
        patch = 2
        n_tokens = (latents.shape[-2] // patch) * (latents.shape[-1] // patch)
        noise = torch.randn(latents.shape, generator=generator).to(latents.device, DTYPE)
        t = self._sample_t(n_tokens, generator, min_t, max_t, self.timestep_spread).to(latents.device)
        t_ = t.view(-1, 1, 1, 1).to(DTYPE)
        return {"xt": (1.0 - t_) * latents.to(DTYPE) + t_ * noise, "t": t}

    def map_target(self, latents, state):
        """The target in predict()'s layout (training maps): noise - x0, patchified as loss_at does."""
        from fizgig.krea2.sampling import patchify_block
        t = state["t"].float().view(-1, 1, 1, 1).to(latents.device)
        return patchify_block((state["xt"].float() - latents.float()) / t, 2)[0]

    def predict(self, dit, state, cond):
        return self._forward(dit, state["xt"], state["t"], cond)

    def trigger_text(self, tokenizer, caption):
        """The encoder's system + user prefix (dropped: its 34 tokens never reach the DiT), the caption, the suffix
        (krea2/embedder.py: prompt_template_encode_prefix / _suffix)."""
        from fizgig.krea2.caption_text import ENCODE_SYSTEM_DESCRIPTOR
        prefix = "<|im_start|>system\n" + ENCODE_SYSTEM_DESCRIPTOR + "<|im_end|>\n<|im_start|>user\n"
        return prefix + caption + "<|im_end|>\n<|im_start|>assistant\n", prefix

    # ---- sampling (sampling.sample, split at the decode) ----------------------------------------
    @staticmethod
    def _grid(width, height):
        from fizgig.krea2.sampling import roundup
        align = 16                                                      # VAE 8 x patch 2
        return roundup(width, align, "width"), roundup(height, align, "height")

    def pad_conditioning(self, conds):
        """Prompt travel: every Krea 2 prompt is already the encoder's fixed 512 tokens with a validity mask, so the
        shapes match as they are; blending the masks (as weights) fades in the tokens only one prompt has."""
        return [dict(c) for c in conds]

    @torch.no_grad()
    def initial_noise(self, seed, width, height):
        width, height = self._grid(width, height)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        g = torch.Generator(device=dev).manual_seed(int(seed))
        return torch.randn(1, 16, height // 8, width // 8, device=dev, dtype=DTYPE, generator=g).float().cpu()

    @torch.no_grad()
    @configured_generation
    def generate(self, dit, cond, width, height, *, steps, seed, cfg=1.0, neg_cond=None, sigmas=None, options=(),
                 noise=None, on_step=None, refs=None):
        from fizgig.krea2.sampling import prepare, timesteps
        device = next(p for p in dit.parameters() if p.device.type != "meta").device
        if device.type == "cpu" and torch.cuda.is_available():
            device = torch.device("cuda")
        width, height = self._grid(width, height)
        opts = dict(options)
        patch = dit.config.patch
        txt, txtmask = self._text(cond, device)
        guided = cfg > 1.0 and neg_cond is not None
        if guided:
            untxt, untxtmask = self._text(neg_cond, device)
        x0 = (noise if noise is not None else self.initial_noise(seed, width, height)).to(device, DTYPE)
        img, pos, mask = prepare(x0, txt.shape[1], patch, txtmask)
        # Report the first packed preview's actual denoising rather than
        # assuming that finite RGB pixels imply a working base model.
        diagnose = bool(getattr(dit, "_refined_int4", False) and not getattr(self, "_packed_sample_reported", False))
        initial = img if diagnose else None
        first_velocity = None
        if guided:
            _, unpos, unmask = prepare(x0, untxt.shape[1], patch, untxtmask)
        x1, x2 = (256 // 16) ** 2, (1280 // 16) ** 2
        ts = list(sigmas) + [0.0] if sigmas is not None and len(sigmas) == steps else \
            timesteps(img.shape[1], steps, x1, x2, mu=opts.get("mu"))
        with torch.autocast(device_type=device.type, dtype=DTYPE):
            for i, (tc, tp) in enumerate(zip(ts[:-1], ts[1:])):
                if on_step is not None:
                    on_step(i, len(ts) - 1)
                t = torch.full((1,), tc, dtype=img.dtype, device=device)
                v = dit(img=img, context=txt, t=t, pos=pos, mask=mask)
                if guided:
                    u = dit(img=img, context=untxt, t=t, pos=unpos, mask=unmask)
                    v = u + cfg * (v - u)
                if diagnose and i == 0:
                    first_velocity = float(v.detach().float().square().mean().sqrt())
                img = img + (tp - tc) * v
        if diagnose:
            from fizgig.training.numerical_safety import require_finite, NumericalError
            require_finite(img, "Refined INT4 preview latents")
            delta = float((img.float() - initial.float()).square().mean().sqrt())
            logging.getLogger(__name__).info(
                "[refined-int4 sample] steps=%d cfg=%g guided=%s sigma=%g->%g first velocity RMS=%g latent change RMS=%g",
                steps, cfg, guided, ts[0], ts[-1], first_velocity or 0., delta)
            if len(ts) > 1 and ts[0] != ts[-1] and delta == 0.:
                raise NumericalError("[numerical safety] Refined INT4 preview did not change its initial noise")
            self._packed_sample_reported = True
        from einops import rearrange
        return rearrange(img, "b (h w) (c ph pw) -> b c 1 (h ph) (w pw)", ph=patch, pw=patch,
                         h=height // 16, w=width // 16)

    @torch.no_grad()
    def decode(self, vae, latents, width, height):
        from PIL import Image
        dev = next(vae.parameters()).device
        pixels = vae.decode_to_pixels(latents.to(dev, torch.bfloat16))                # [0, 1], (B, C, H, W)
        arr = (pixels[0].float().permute(1, 2, 0).clamp(0, 1) * 255.0).byte().cpu().numpy()
        return Image.fromarray(arr)

    # ---- LoRA and the block map -------------------------------------------------------------------
    def block_map(self, dit=None):
        names = {n for n, _ in dit.named_modules()} if dit is not None else None

        def keep(mods):
            return [m for m in mods if names is None or m in names]
        blocks = [Block(f"block_{i}", f"Block {i}", keep([f"blocks.{i}.{m}" for m in _BLOCK_MODULES]))
                  for i in range(self.description.n_blocks)]
        # the text-fusion stack as the original's four sliders (its layerwise and refiner blocks); its projector
        # rides with the input / output layers
        fusion = [Block(f"txt_{short}_{i}", f"Text fusion {name} {i}",
                        keep([f"txtfusion.{stack}_blocks.{i}.{m}" for m in _BLOCK_MODULES]))
                  for short, name, stack in (("lw", "layerwise", "layerwise"), ("rf", "refiner", "refiner"))
                  for i in range(2)]
        return [BlockGroup("Blocks", blocks),
                BlockGroup("Text fusion", fusion),
                BlockGroup("Input and output", [Block("io", "Input, timestep and output layers",
                                                      keep(list(_IO) + ["txtfusion.projector"]))])]

    # diffusers naming (OneTrainer, AI-Toolkit, diffusers exports) -> Krea 2's own, on flattened names; the same
    # table the original Krea 2 loader used (networks.lora._KREA2_DIFFUSERS_RENAMES, issue #50)
    _ALIASES = ((r"^transformer_blocks_(\d+)_", r"blocks_\1_"), (r"^text_fusion_", "txtfusion_"),
                (r"_attn_to_out_0$", "_attn_wo"), (r"_attn_to_gate$", "_attn_gate"), (r"_attn_to_q$", "_attn_wq"),
                (r"_attn_to_k$", "_attn_wk"), (r"_attn_to_v$", "_attn_wv"), (r"_ff_up$", "_mlp_up"),
                (r"_ff_gate$", "_mlp_gate"), (r"_ff_down$", "_mlp_down"), (r"^img_in$", "first"),
                (r"^final_layer_linear$", "last_linear"), (r"^txt_in_linear_1$", "txtmlp_1"),
                (r"^txt_in_linear_2$", "txtmlp_3"), (r"^time_embed_linear_1$", "tmlp_0"),
                (r"^time_embed_linear_2$", "tmlp_2"), (r"^time_mod_proj$", "tproj_1"))

    def alias_flat(self, flat):
        out = flat
        for pat, new in self._ALIASES:
            out = re.sub(pat, new, out)
        return out if out != flat else None

    def quant_target_names(self, dit):
        """The blocks' Linears only: the text-fusion stack and the I/O layers stay bf16, as in the original."""
        return [m for b in self.block_map(dit)[0].blocks for m in b.modules]
