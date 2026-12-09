import pytest
import torch
from types import SimpleNamespace
from fizgig.families.swap_memory import exchange_storage, frozen_storage, klein_split, tensor_storage_bytes, header_swap_estimate


def block(extra=False):
    b = {"q": ((32,32),2), "out": ((32,32),2)}
    if extra:
        b["cross"] = ((32,48),2)
    return b


def test_distinct_exchange_layouts_coexist():
    blocks = [block(),block(True),block(),block(True)]
    plan = exchange_storage(blocks,2)
    assert plan["layouts"] == 2
    assert plan["staging_bytes"] == 2*(4096+7168)
    assert plan["host_min_bytes"] == 8192
    assert plan["host_max_bytes"] == 14336
    assert plan["gpu_transfer_bytes"] == 0


def test_unmatched_weights_overlap_resident_storage():
    plan = exchange_storage([block(),block(),block(),block(True)],1)
    assert plan["layouts"] == 1
    assert plan["staging_bytes"] == 8192
    assert plan["gpu_transfer_bytes"] == 3072


@pytest.mark.parametrize("ring", [1,2,3,4])
def test_frozen_slots_replace_resident_blocks(ring):
    result = frozen_storage([block() for _ in range(28)],22,ring=ring)
    assert result["host_max_bytes"] == (22+ring)*4096
    assert result["gpu_resident_max_bytes"]+result["gpu_transfer_bytes"] == 6*4096
    assert result["staging_bytes"] == (ring*4096 if ring>1 else 0)


def test_klein_split_matches_training_ratios():
    assert klein_split(10,8,24) == (4,12)
    assert klein_split(16,8,24) == (6,18)
    with pytest.raises(ValueError):
        klein_split(24,8,24)
    assert klein_split(1,8,24) == (0,1)


def test_tensor_storage_counts_aliases_once():
    base = torch.empty(128,dtype=torch.float32)
    data = tensor_storage_bytes([base,base[:3],base.view(16,8),base.clone(),None])
    assert data["cpu_bytes"] == 1024
    assert data["pinned_bytes"] == data["gpu_bytes"] == 0


@pytest.mark.parametrize("family,root", [("anima","blocks"),("anima_29b","blocks"),("flux3","single_blocks"),
    ("zimage","layers"),("zimage_base","layers"),("fibo2","layers"),("moss_image","layers"),
    ("qwen_image21","transformer_blocks")])
@pytest.mark.parametrize("precision", ["bf16","int8"])
def test_header_inventory_and_missing_block(family,root,precision):
    desc = SimpleNamespace(key=family,n_blocks=4)
    names = [f"{root}.{i}.q" for i in range(4)]
    driver = SimpleNamespace(quant_target_names=lambda _: names,synchronous_frozen_swap=family.startswith("anima"))
    header = {n+".weight":dict(shape=[32,32],dtype="BF16") for n in names}
    result = header_swap_estimate(desc,driver,header,precision,2)
    assert result is not None
    expected = (3 if family.startswith("anima") else 2)*1024*(1 if precision=="int8" else 2)
    assert result["host_max_gib"]*2**30 == expected
    header.pop(names[0]+".weight")
    assert header_swap_estimate(desc,driver,header,precision,2) is None


@pytest.mark.parametrize("packed", [False,True])
def test_ring_inventory_counts_flat_views_or_hqq_triples(packed):
    from fizgig.families.swap_memory import ring_storage_snapshot, model_swap_snapshot
    master = torch.empty(512,dtype=torch.uint8)
    second = torch.empty_like(master)
    staging = torch.empty(256,dtype=torch.uint8)
    if packed:
        off = SimpleNamespace(cpu_data={1:[(master[:256],master[256:],second)]},
                              gpu_data=[None,None])
    else:
        off = SimpleNamespace(cpu_flat={1:master,2:second},ring_flat=None,
                              copier=SimpleNamespace(_staging=[staging,staging[:10]]))
    result = ring_storage_snapshot(off)
    assert result["host_master_bytes"] == 1024
    assert result["host_staging_bytes"] == (0 if packed else 256)
    assert result["host_unique_bytes"] == 1024 + result["host_staging_bytes"]
    assert result["allocated_slots"] == 0
    model = SimpleNamespace(offloader=off,_h2d_offloader=off)
    assert model_swap_snapshot(model) == {"offloader":result}


@pytest.mark.parametrize("precision", ["bf16","int8"])
def test_sdxl_original_checkpoint_matches_diffusers_stream_inventory(precision):
    from fizgig.families.swap_memory import _SDXL_STREAM_ROOTS
    desc = SimpleNamespace(key="sdxl",n_blocks=60)
    names = [root+".transformer_blocks."+str(i)+".attn1.to_q"
             for root,_ in _SDXL_STREAM_ROOTS for i in range(10)]
    driver = SimpleNamespace(quant_target_names=lambda _: names,synchronous_frozen_swap=True)
    meta = dict(shape=[1280,1280],dtype="BF16")
    modern = {name+".weight":meta for name in names}
    original = {"model.diffusion_model."+ldm+name[len(root):]+".weight":meta
                for root,ldm in _SDXL_STREAM_ROOTS for name in names if name.startswith(root+".")}
    original["conditioner.embedders.0.input_blocks.7.1.transformer_blocks.0.attn1.to_q.weight"] = meta
    expected = header_swap_estimate(desc,driver,modern,precision,58)
    assert expected is not None
    assert header_swap_estimate(desc,driver,original,precision,58) == expected
    assert header_swap_estimate(desc,driver,{**original,**modern},precision,58) is None


@pytest.mark.parametrize("precision", ["int8","nf4","hqq"])
@pytest.mark.parametrize("swap", [1,2,40])
def test_h3_packed_ring_inventory_includes_quant_metadata_and_classic_fallback(precision,swap):
    from fizgig.families.swap_memory import minimax_swap_estimate, _H3_LINEAR_NAMES, GIB
    header = {"adaln_t_table":dict(shape=[1],dtype="F32")}
    for i in range(50):
        for name in _H3_LINEAR_NAMES:
            header[f"blocks.{i}.{name}.weight"] = dict(shape=[32,64],dtype="BF16")
        header[f"blocks.{i}.adaln_proj.linear.weight"] = dict(shape=[32,8],dtype="BF16")
        header[f"blocks.{i}.norm.weight"] = dict(shape=[32],dtype="BF16")
    result = minimax_swap_estimate(header,50,swap,precision,previews=True)
    assert result is not None
    slots = min(2,swap)
    assert result["ring_slots"] == slots
    payload = result["ring_host_master_gib"]*GIB/swap
    assert payload > 4*32*64*(1 if precision=="int8" else .5)
    if precision=="hqq":
        assert payload == 4*(32*64//2+2*32*64//8+16*32)
    assert result["ring_gpu_slots_gib"]*GIB == payload*slots
    assert result["host_max_gib"] >= result["ring_host_master_gib"]
    assert result["host_max_gib"] >= result["classic_host_payload_gib"]
    assert result["preview_rebuild_reserve_gib"]*GIB == payload
    header.pop("blocks.49.mlp.fc2.weight")
    assert minimax_swap_estimate(header,50,swap,precision) is None


def test_swap_header_supports_indexed_and_unindexed_shards(tmp_path):
    import json
    from safetensors.torch import save_file
    from fizgig.families.swap_memory import read_swap_header

    first = tmp_path / "model-00001-of-00002.safetensors"
    second = tmp_path / "model-00002-of-00002.safetensors"
    save_file({"blocks.0.q.weight":torch.empty(8,16,dtype=torch.bfloat16)},str(first))
    save_file({"blocks.1.q.weight":torch.empty(8,16,dtype=torch.bfloat16)},str(second))
    expected = read_swap_header(tmp_path)
    assert set(expected) == {"blocks.0.q.weight","blocks.1.q.weight"}
    assert expected["blocks.0.q.weight"]["shape"] == [8,16]
    save_file({"blocks.0.q.weight":torch.empty(2,2)},str(tmp_path/"other.safetensors"))
    with pytest.raises(ValueError,match="Ambiguous"):
        read_swap_header(tmp_path)
    index = tmp_path / "model.safetensors.index.json"
    mapping = {"blocks.0.q.weight":first.name,"blocks.1.q.weight":second.name}
    index.write_text(json.dumps({"weight_map":mapping}))
    assert read_swap_header(tmp_path) == expected
    index.write_text(json.dumps({"weight_map":{**mapping,"missing":second.name}}))
    with pytest.raises(ValueError,match="Incomplete"):
        read_swap_header(tmp_path)
    index.write_text(json.dumps({"weight_map":{**mapping,"blocks.1.q.weight":"../outside.safetensors"}}))
    with pytest.raises(ValueError,match="Invalid"):
        read_swap_header(tmp_path)
