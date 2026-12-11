# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) comfyanonymous and the ComfyUI contributors.
# Spatial tiling and blending derived from ComfyUI's comfy/ldm/minimax/vae.py
# via Fizgig's MiniMax H3 VAE, adapted to Wan 2.2 by Hell-Bent-Fox
# (shootthesound/Fizgig PR #425, commit 32229bea414d7e5d5f8889da990afc5032f53963).
# This module remains GPL-3.0. See LICENSES/GPL-3.0.txt and docs/THIRD_PARTY_NOTICES.md.
"""Overlapping spatial tiles for the Vimoo VAE preview OOM retry."""

import math

import torch

RATIO = 16            # Wan 2.2's spatial compression (latent H/16, W/16)
_TILE_PX = 256        # the retry's tile edge in pixels (a multiple of RATIO)
_TILE_OVERLAP = 64    # the cross-fade band between neighbours (a multiple of RATIO)


def _split_tiles(input_len):
    """Tile starts/lengths/overlaps in PIXELS, the reference's layout (overlaps RATIO-aligned so a
    tile's latent crop stays integer)."""
    tile = _TILE_PX
    if tile >= input_len:
        return [0], [input_len], []
    n = math.ceil(input_len / tile)
    while True:
        overlaps = [_TILE_OVERLAP] * (n - 1)
        remaining = tile * n - sum(overlaps) - input_len
        if remaining < 0:
            n += 1
        else:
            break
    for i in range(remaining // RATIO):
        overlaps[i % (n - 1)] += RATIO
    starts = [0]
    for i in range(n - 1):
        starts.append(starts[-1] + tile - overlaps[i])
    return starts, [tile] * n, overlaps


def _blend(a, b, extent, dim):
    """Cross-fade a's last `extent` slices into b's first `extent` slices; the rest of b is kept."""
    extent = min(a.shape[dim], b.shape[dim], extent)
    pos = torch.arange(extent, device=b.device, dtype=b.dtype)
    shape = [1] * a.ndim
    shape[dim] = extent
    wa, wb = (1 - pos / extent).view(shape), (pos / extent).view(shape)
    sa = [slice(None)] * a.ndim; sa[dim] = slice(-extent, None)
    sb = [slice(None)] * b.ndim; sb[dim] = slice(0, extent)
    blended = a[tuple(sa)] * wa + b[tuple(sb)] * wb
    if extent < b.shape[dim]:
        rest = [slice(None)] * b.ndim; rest[dim] = slice(extent, None)
        return torch.cat([blended, b[tuple(rest)]], dim=dim)
    return blended


def _tiled_decode(vae, z, scale, *, output_device=None, output_dtype=None):
    """Decode the clip in overlapping tiles onto a canvas. Collapses to the single pass (no seams
    to blend) whenever the clip already fits one tile."""
    height, width = z.shape[-2] * RATIO, z.shape[-1] * RATIO
    y_idx, y_len, y_ov = _split_tiles(height)
    x_idx, x_len, x_ov = _split_tiles(width)
    if len(y_idx) == 1 and len(x_idx) == 1:
        single = vae.decode(z, scale)
        if output_device is not None:
            single = single.to(device=output_device)
        return single.to(dtype=output_dtype) if output_dtype is not None else single
    canvas, row_tails, out_y = None, [], 0
    for i, (ip, il) in enumerate(zip(y_idx, y_len)):
        zi, zl = ip // RATIO, il // RATIO
        new_tails, left_tail, out_x = [], None, 0
        for j, (jp, jl) in enumerate(zip(x_idx, x_len)):
            zj, zw = jp // RATIO, jl // RATIO
            tile = vae.decode(z[..., zi:zi + zl, zj:zj + zw], scale)
            # Transfer before blending or allocating the full canvas; keep
            # the blend dtype identical to the original tiled decoder.
            if output_device is not None:
                tile = tile.to(device=output_device)
            if i < len(y_idx) - 1:
                new_tails.append(tile[..., -y_ov[i]:, :].clone())
            next_left = tile[..., :, -x_ov[j]:].clone() if j < len(x_idx) - 1 else None
            if i > 0:
                tile = _blend(row_tails[j], tile, y_ov[i - 1], dim=-2)
                row_tails[j] = None
            if j > 0:
                tile = _blend(left_tail, tile, x_ov[j - 1], dim=-1)
            left_tail = next_left
            if i < len(y_idx) - 1:
                tile = tile[..., :-y_ov[i], :]
            if j < len(x_idx) - 1:
                tile = tile[..., :, :-x_ov[j]]
            if canvas is None:
                canvas = torch.empty(*tile.shape[:-2], height, width,
                                      dtype=output_dtype or tile.dtype, device=tile.device)
            canvas[..., out_y:out_y + tile.shape[-2], out_x:out_x + tile.shape[-1]].copy_(tile)
            out_x += tile.shape[-1]
            row_height = tile.shape[-2]
            del tile  # drop the previous full tile before the next decode allocates
        row_tails = new_tails
        out_y += row_height
    return canvas
