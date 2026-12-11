"""Block-transfer storage accounting, independent of calibrated training peaks.

Header estimates are advisory: checkpoint remapping, quantization, temporary
device copies, allocator overhead and preview rebuilds can change actual use.
Byte counts never include the same physical storage twice in one inventory.
"""
import math
import os

GIB = 2**30


def read_swap_header(path):
    """Read a single file or a loader-compatible shard directory, headers only.

    An index names the authoritative shards and tensors; do not accidentally
    count unrelated checkpoints or metadata. Without an index, ambiguous
    duplicate tensor names are unknown rather than silently overwritten.
    """
    import json
    from fizgig.utils.st_meta import read_header

    if not os.path.isdir(path):
        return read_header(path)
    entries = sorted(os.listdir(path))
    indexes = [name for name in entries if name.endswith(".safetensors.index.json")]
    if indexes:
        if len(indexes) != 1:
            raise ValueError("Ambiguous safetensors indexes")
        with open(os.path.join(path, indexes[0]), "rb") as stream:
            raw = stream.read((16 << 20)+1)
        if len(raw) > 16 << 20:
            raise ValueError("Oversized safetensors index")
        mapping = json.loads(raw)["weight_map"]
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("Invalid safetensors index")
        grouped = {}
        for name, shard in mapping.items():
            if (not isinstance(shard, str) or shard != os.path.basename(shard)
                    or not shard.endswith(".safetensors") or shard not in entries):
                raise ValueError("Invalid safetensors shard path")
            grouped.setdefault(shard, []).append(name)
        out = {}
        for shard, names in grouped.items():
            head = read_header(os.path.join(path, shard))
            for name in names:
                if name == "__metadata__" or name not in head:
                    raise ValueError("Incomplete safetensors index")
                out[name] = head[name]
        return out
    out = {}
    shards = [name for name in entries if name.endswith(".safetensors")]
    if not shards:
        raise ValueError("No safetensors shards")
    for shard in shards:
        for name, meta in read_header(os.path.join(path, shard)).items():
            if name == "__metadata__":
                continue
            if name in out:
                raise ValueError("Ambiguous safetensors tensor names")
            out[name] = meta
    return out


def exchange_storage(blocks, swap, *, pinned=False, previews=False):
    """Plan the shared classic exchange offloader for one ordered block group.

    Each block is an insertion-ordered mapping of relative Linear name to
    (shape, itemsize). The staging cache is keyed by the ordered matching
    shapes/dtypes, not the largest block or the number of blocks swapped.
    Distinct layouts remain allocated concurrently.
    """
    n = len(blocks)
    if not 0 <= swap <= n:
        raise ValueError("invalid exchange swap count")
    sizes = [sum(math.prod(shape)*item for shape, item in b.values()) for b in blocks]
    total = sum(sizes)
    if not swap:
        return dict(host_min_bytes=0, host_max_bytes=0, staging_bytes=0,
                    gpu_resident_max_bytes=total, gpu_transfer_bytes=0, layouts=0)
    pairs = {(i, (n-swap+i) % n) for i in range(swap)}
    pairs |= {(b, a) for a, b in pairs}
    if previews and swap >= n//2:
        pairs |= {(i, (n-swap+i) % n) for i in range(n)}
    layouts = set()
    extra = 0
    for a, b in pairs:
        left, right = blocks[a], blocks[b]
        matching = {k for k in right if k in left and left[k] == right[k]}
        key = tuple(right[k] for k in right if k in matching)
        if key:
            layouts.add(key)
        # Incoming unmatched weights are placed before outgoing unmatched
        # weights are released. This storage overlaps the resident set.
        extra = max(extra, sum(math.prod(shape)*item for k,(shape,item) in right.items() if k not in matching))
    staging = sum(sum(math.prod(shape)*item for shape,item in layout) for layout in layouts)
    # Full pinning rotates CPU masters into the spare cache and can transiently
    # allocate a replacement before the first transfer finishes.
    staging *= 2
    lo = sum(sorted(sizes)[:swap])
    hi = sum(sorted(sizes)[-swap:])
    return dict(host_min_bytes=lo, host_max_bytes=hi, staging_bytes=staging,
                gpu_resident_max_bytes=total-lo, gpu_transfer_bytes=extra, layouts=len(layouts))


def frozen_storage(blocks, swap, *, ring=1):
    """H2D-only net swap: extra CPU masters pay for the live device slots.

    Synchronous materialization can have different shapes; a reused ring
    requires identical layouts. Model only weight storage, not recomputation.
    """
    n = len(blocks)
    if not 0 < swap <= n-2 or ring < 1:
        raise ValueError("invalid frozen swap count")
    ring = min(ring, n-swap)
    sizes = [sum(math.prod(shape)*item for shape,item in block.values()) for block in blocks]
    streamed = swap+ring
    masters = sum(sizes[-streamed:])
    slot = max(sizes[-streamed:])*ring
    return dict(host_min_bytes=masters, host_max_bytes=masters, staging_bytes=slot if ring>1 else 0,
                gpu_resident_max_bytes=sum(sizes[:-streamed]), gpu_transfer_bytes=slot,
                layouts=1, streamed_blocks=streamed, ring_slots=ring)


def klein_split(swap, doubles, singles):
    """Mirror KleinDiT's normal training ratio, not the preview override."""
    if not swap:
        return 0, 0
    if not doubles or not singles:
        return (swap, 0) if doubles else (0, swap)
    ratio = singles/doubles
    d = round(swap/(1+ratio/2))
    s = round(d*ratio)
    if doubles*2 < singles:
        while d >= 1 and d > doubles-2:
            d -= 1
            s += 2
    else:
        while s >= 2 and s > singles-2:
            s -= 2
            d += 1
    if not d and not s:
        d, s = (0, 1) if singles >= doubles else (1, 0)
    if d > doubles-2 or s > singles-2:
        raise ValueError("invalid Klein split")
    return d, s


def _block_group(header, prefixes, precision, targets):
    """A complete unambiguous set of named block prefixes or unknown."""
    blocks = []
    for prefix in prefixes:
        matches = {}
        marker = prefix + "."
        for name, meta in header.items():
            if not name.endswith(".weight") or not isinstance(meta, dict):
                continue
            # Only exact segment boundaries; do not match text-encoder or
            # refiner blocks by an arbitrary trailing substring.
            if name.startswith(marker):
                outer, rel = "", name[len(marker):-7]
            else:
                pos = name.find("." + marker)
                if pos < 0:
                    continue
                outer, rel = name[:pos+1], name[pos+1+len(marker):-7]
            if outer not in ("", "model.", "model.diffusion_model.", "diffusion_model.", "transformer.", "unet."):
                continue
            shape = meta.get("shape")
            if not isinstance(shape, list) or len(shape) != 2 or min(shape) <= 0:
                continue
            if meta.get("dtype") not in ("BF16", "F16", "F32"):
                return None
            module = prefix + "." + rel
            item = 1 if precision == "int8" and module in targets else 2
            if rel in matches:
                return None
            matches[rel] = (tuple(shape), item)
        if not matches:
            return None
        blocks.append(dict(sorted(matches.items())))
    return blocks


# Runtime SDXL stream order: the six ten-layer attention modules.
_SDXL_STREAM_ROOTS = (
    ("down_blocks.2.attentions.0", "input_blocks.7.1"),
    ("down_blocks.2.attentions.1", "input_blocks.8.1"),
    ("mid_block.attentions.0", "middle_block.1"),
    ("up_blocks.0.attentions.0", "output_blocks.0.1"),
    ("up_blocks.0.attentions.1", "output_blocks.1.1"),
    ("up_blocks.0.attentions.2", "output_blocks.2.1"),
)


def _sdxl_stream_header(header):
    """Normalize original LDM UNet names without matching unrelated encoders."""
    mapped = {}
    for name, meta in header.items():
        if not isinstance(meta, dict):
            continue
        key = name
        for outer in ("model.diffusion_model.", "diffusion_model.", "unet.", "model."):
            if key.startswith(outer):
                key = key[len(outer):]
                break
        for canonical, ldm in _SDXL_STREAM_ROOTS:
            for root in (canonical, ldm):
                if key.startswith(root + ".transformer_blocks."):
                    target = canonical + key[len(root):]
                    if target in mapped:
                        return None  # mixed aliases: no double counting
                    mapped[target] = meta
                    break
    return mapped


_H3_LINEAR_NAMES = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
_H3_ADALN = "adaln_proj.linear"


def _aligned_bytes(sizes):
    total = 0
    for size in sizes:
        total = ((total + 255)//256)*256 + size
    return total


def _h3_quant_payload(shape, precision):
    """Individual ring tensor sizes; NF4 uses a conservative scale bound.

    HQQ streams the four actual buffers, including its FP32 row table.
    NF4 includes codebooks and bounds nested or nonnested block-64 scales;
    alignment is charged separately, just as the flat-buffer rings do.
    """
    out, width = shape
    n = out*width
    if precision == "int8":
        return [n, 4*out]
    if precision == "hqq":
        return [n//2, n//8, n//8, 16*out] if n % 32 == 0 and width % 8 == 0 else None
    blocks = (n+63)//64
    return [(n+1)//2, 4*blocks, 16*4, 4, 4*((blocks+255)//256), 256*4]


def minimax_swap_estimate(header, n_blocks, swap, precision, *, previews=False, ring=2):
    """Advisory H3/H3-Image tensor storage from an ordinary checkpoint header.

    Both families use the same loader and last-n-block ring. The ring keeps
    nonstreamed tensors on device. Classic parking may be used on fallback,
    so host and GPU components bound either mode independently, not an
    additive phase peak. No dequant workspace/activation/allocator claim.
    """
    if precision not in ("int8", "nf4", "hqq") or not 0 < swap <= n_blocks-2 or ring < 1:
        return None
    pruned = "adaln_t_table" in header
    groups = [{} for _ in range(n_blocks)]
    for key, meta in header.items():
        if not key.startswith("blocks.") or not isinstance(meta, dict):
            continue
        parts = key.split(".", 2)
        if len(parts) != 3 or not parts[1].isdigit() or int(parts[1]) >= n_blocks:
            return None
        groups[int(parts[1])][parts[2]] = meta
    if precision == "int8" and not pruned:
        return None  # loader may resolve a full checkpoint to NF4
    packed, full, layouts = [], [], []
    for group in groups:
        if any(name+".weight" not in group for name in _H3_LINEAR_NAMES+(_H3_ADALN,)):
            return None
        tensors, static, classic = [], 0, 0
        layout = []
        for name, meta in sorted(group.items()):
            if name.endswith((".comfy_quant", ".weight_scale")):
                if precision == "int8" and name.rsplit(".", 1)[0] not in _H3_LINEAR_NAMES:
                    return None  # custom prequantized targets need marker payload inspection
                continue
            shape, dtype = meta.get("shape"), meta.get("dtype")
            if (not isinstance(shape, list) or any(type(x) is not int or x <= 0 for x in shape)):
                return None
            module = name[:-7] if name.endswith(".weight") else None
            target = module in _H3_LINEAR_NAMES or (module == _H3_ADALN and not pruned and precision != "int8")
            if target and len(shape) != 2:
                return None
            if target and dtype not in ("BF16", "F16", "F32", "I8", "F8_E4M3", "F8_E5M2"):
                return None
            if target and dtype not in ("BF16", "F16", "F32") and module+".comfy_quant" not in group:
                return None
            payload = _h3_quant_payload(shape, precision) if target else None
            if payload is not None:
                tensors.extend(payload)
                layout.append((name, tuple(shape), tuple(payload)))
                classic += sum(payload)
            else:
                if dtype not in ("BF16", "F16", "F32"):
                    return None
                # Dense Linears may promote to the dtype of their bias.
                # Include the FP32 AdaLN on the pruned checkpoint.
                item = 4 if dtype == "F32" or (pruned and name.startswith(_H3_ADALN+".")) else 2
                if module and group.get(module+".bias", {}).get("dtype") == "F32":
                    item = 4
                if name.endswith(".bias") and group.get(name[:-5]+".weight", {}).get("dtype") == "F32":
                    item = 4
                size = math.prod(shape)*item
                static += size
                classic += size
        if not tensors:
            return None
        packed.append(sum(tensors) if precision == "hqq" else _aligned_bytes(tensors))
        full.append(classic)
        layouts.append(tuple(layout))
    tail = packed[-swap:]
    if len(set(layouts[-swap:])) != 1:
        return None  # no shared slot shape guaranteed
    slots = min(ring, swap)
    ring_bytes = max(tail)*slots
    ring_masters = sum(tail)
    classic_masters = sum(full[-swap:])
    # A rebuild/pin conversion can overlap the old master for one block;
    # report separately, rather than counting pinned masters twice.
    staging = max(tail)
    ring_resident = sum(full)-sum(full[i] for i in range(n_blocks-swap,n_blocks)) + sum(
        full[i]-sum(size for _,_,sizes in layouts[i] for size in sizes)
        for i in range(n_blocks-swap,n_blocks))
    classic_resident = sum(full[:-swap])
    return dict(mode="packed H2D ring or classic parking fallback",
                qualification="header_component_estimate", layouts=1, ring_slots=slots,
                host_min_gib=min(ring_masters,classic_masters)/GIB,
                host_max_gib=max(ring_masters,classic_masters)/GIB,
                staging_gib=staging/GIB,
                gpu_resident_max_gib=max(ring_resident,classic_resident)/GIB,
                gpu_transfer_gib=max(ring_bytes,max(full[-swap:]))/GIB,
                ring_host_master_gib=ring_masters/GIB, ring_gpu_slots_gib=ring_bytes/GIB,
                classic_host_payload_gib=classic_masters/GIB,
                preview_rebuild_reserve_gib=staging/GIB if previews else None)


def header_swap_estimate(desc, driver, header, precision, swap, *, previews=False, send_only=False):
    """Partial transfer inventory for supported ordinary FP/BF16→INT8 loaders.

    Unknown/packed headers and unmapped model variants do not become zero.
    The shared exchange retains FP32 quant scales on device; they are not
    included in these weight-only components or counted as host transfers.
    """
    family = desc.key
    n = desc.n_blocks
    if family in ("minimax", "minimax_image"):
        return minimax_swap_estimate(header,n,swap,precision,previews=previews) if isinstance(swap,int) else None
    if precision not in ("bf16", "int8") or not isinstance(swap, int) or swap <= 0:
        return None
    try:
        targets = set(driver.quant_target_names(None)) if precision == "int8" else set()
    except Exception:
        # Unknown quant targets cannot justify a smaller modeled payload.
        return None
    if precision == "int8" and not targets:
        return None
    if family == "klein":
        groups = [(["double_blocks.%d" % i for i in range(8)], 0),
                  (["single_blocks.%d" % i for i in range(24)], 0)]
        d,s = klein_split(swap,8,24)
        groups = [(groups[0][0],d),(groups[1][0],s)]
    elif family == "sdxl":
        # Six 10-layer attentions are the only streamed SDXL modules.
        header = _sdxl_stream_header(header)
        if header is None:
            return None
        roots = [root for root, _ in _SDXL_STREAM_ROOTS]
        groups = [([root+".transformer_blocks."+str(i) for root in roots for i in range(10)], swap)]
    elif family in ("anima","anima_29b","fibo2","zimage","zimage_base","moss_image","qwen_image21","flux3"):
        root = {"anima":"blocks","anima_29b":"blocks","qwen_image21":"transformer_blocks",
                "flux3":"single_blocks"}.get(family,"layers")
        groups = [([root+"."+str(i) for i in range(n)],swap)]
    else:
        return None
    out = []
    mode = "exchange"
    for prefixes, count in groups:
        if not count:
            continue
        blocks = _block_group(header,prefixes,precision,targets)
        if blocks is None or count > len(blocks)-2:
            return None
        if getattr(driver,"synchronous_frozen_swap",False):
            mode = "synchronous H2D"
            out.append(frozen_storage(blocks,count))
        elif family == "moss_image" and send_only:
            mode = "H2D ring or classic fallback"
            try:
                ring = int(os.environ.get("FIZGIG_EXPERIMENTAL_STREAM_RING","2"))
            except ValueError:
                ring = 2
            ring = ring if 2 <= ring <= 4 else 2
            classic = exchange_storage(blocks,count,previews=previews)
            streamed = frozen_storage(blocks,count,ring=ring)
            # Eligibility is checked by the loader; show conservative maxima
            # for either mode rather than pretending the ring is guaranteed.
            out.append({k:max(classic.get(k,0),streamed.get(k,0)) for k in classic.keys()|streamed.keys()})
        else:
            out.append(exchange_storage(blocks,count,previews=previews))
    if not out:
        return None
    return dict(mode=mode, qualification="header_component_estimate",
                **{k.removesuffix("_bytes")+"_gib":sum(x.get(k,0) for x in out)/GIB for k in
                   ("host_min_bytes","host_max_bytes","staging_bytes","gpu_resident_max_bytes","gpu_transfer_bytes")},
                layouts=sum(x["layouts"] for x in out))


def tensor_storage_bytes(tensors):
    """Unique live backing storage by device and pinning, including flat views."""
    seen = set()
    totals = {"cpu_bytes":0,"pinned_bytes":0,"gpu_bytes":0}
    for tensor in tensors:
        if tensor is None or tensor.is_meta:
            continue
        st = tensor.untyped_storage()
        key = (tensor.device, st._cdata)
        if key in seen:
            continue
        seen.add(key)
        if tensor.device.type == "cpu":
            totals["cpu_bytes"] += st.nbytes()
            if tensor.is_pinned():
                totals["pinned_bytes"] += st.nbytes()
        else:
            totals["gpu_bytes"] += st.nbytes()
    return totals


def _tensor_leaves(value):
    import torch
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _tensor_leaves(item)
    elif isinstance(value, (tuple,list)):
        for item in value:
            yield from _tensor_leaves(item)


def ring_storage_snapshot(offloader):
    """Live storage of the H2D implementations, after preparation or fencing.

    Krea/MOSS and MiniMax INT8/NF4 use flat backing stores. MiniMax HQQ uses
    individual tensor triples. Pinned bytes are a subset of CPU bytes, not
    an additional memory charge. H3's pinned masters are not staging copies.
    """
    if hasattr(offloader, "cpu_flat"):
        masters = offloader.cpu_flat
        slots = getattr(offloader, "ring_flat", None)
    elif hasattr(offloader,"cpu_data") and hasattr(offloader,"gpu_data"):
        masters = offloader.cpu_data
        slots = offloader.gpu_data
    else:
        return None
    copier = getattr(offloader, "copier", None)
    staging = getattr(copier, "_staging", None)
    m = tensor_storage_bytes(_tensor_leaves(masters))
    g = tensor_storage_bytes(_tensor_leaves(slots))
    st = tensor_storage_bytes(_tensor_leaves(staging))
    all_storage = tensor_storage_bytes(_tensor_leaves((masters,slots,staging)))
    return dict(mode="H2D ring", host_master_bytes=m["cpu_bytes"], host_staging_bytes=st["cpu_bytes"],
                gpu_ring_bytes=g["gpu_bytes"], host_unique_bytes=all_storage["cpu_bytes"],
                pinned_host_bytes=all_storage["pinned_bytes"],
                allocated_slots=sum(x is not None for x in (slots or ())))


def model_swap_snapshot(model):
    """Read already allocated transfer storage without creating tensor copies."""
    out = {}
    seen = set()
    for name in ("offloader","offloader_double","offloader_single","_h2d_offloader"):
        off = getattr(model,name,None)
        if off is None or id(off) in seen:
            continue
        seen.add(id(off))
        row = ring_storage_snapshot(off)
        if row is None and callable(getattr(off,"staging_memory",None)):
            row = {"mode":"exchange", **off.staging_memory()}
        if row is not None:
            out[name] = row
    stream = getattr(model,"_frozen_block_stream",None)
    if stream is not None:
        out["frozen_stream"] = dict(mode="synchronous H2D", host_master_bytes=stream.host_bytes,
                                    gpu_materialization_bytes=stream.transfer_bytes,
                                    host_staging_bytes=0)
    return out
