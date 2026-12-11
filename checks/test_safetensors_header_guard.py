"""Adapted from shootthesound/Fizgig commit 9ac00cd (9.8.4), tests original shared header reader.\n"""
import builtins
import json
import struct

import pytest
import torch
from safetensors.torch import save_file

GGUF_HEAD = b"GGUF" + struct.pack("<I", 3)          # read as <Q: 14,064,895,815


@pytest.fixture
def gguf(tmp_path):
    p = tmp_path / "model-Q4_K_M.gguf"
    p.write_bytes(GGUF_HEAD + b"\0" * 4096)
    return str(p)


@pytest.fixture
def asked(monkeypatch, gguf):
    """Every read size requested from the GGUF file."""
    sizes, real_open = [], builtins.open

    class Rec:
        def __init__(self, f):
            self.f = f

        def read(self, n=-1):
            sizes.append(n)
            return self.f.read(n)

        def __getattr__(self, a):
            return getattr(self.f, a)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.f.close()

    def opener(file, *a, **k):
        f = real_open(file, *a, **k)
        return Rec(f) if str(file) == gguf else f

    monkeypatch.setattr(builtins, "open", opener)
    return sizes


def _small(sizes):
    assert sizes, "the file was never read"
    assert max(sizes) <= 8, f"asked for {max(sizes):,} bytes of a file that isn't a safetensors file"


def test_planning_reads_refuse_a_gguf(gguf, asked):
    from fizgig.families import launch
    from fizgig.minimax import common
    from fizgig.minimax_image.model import PDD_SIGMAS, file_pdd_sigmas
    assert common.adapter_param_count(gguf, []) == 0
    assert common.frozen_lora_vram_gb(gguf) == 0.0
    assert common.is_pruned_checkpoint(gguf) is False
    assert common.has_int8_codes(gguf) is False
    assert common.int8_loadable(gguf) is False
    assert launch.ft_continuation(gguf) == (0, 0, 0)
    assert file_pdd_sigmas(gguf) == PDD_SIGMAS
    _small(asked)


def test_target_shapes_refuse_a_gguf(gguf, asked):
    from fizgig.families import quant

    class Driver:
        def block_map(self, _):
            return []

    assert quant._target_shapes(Driver(), gguf) == []
    _small(asked)


@pytest.mark.parametrize("mod", ["fizgig.utils.safetensors", "fizgig.krea2.safetensors_utils"])
def test_loaders_refuse_a_gguf(gguf, asked, mod):
    import importlib
    with pytest.raises(ValueError):
        importlib.import_module(mod).MemoryEfficientSafeOpen(gguf)
    _small(asked)


def test_a_length_past_the_end_is_refused(tmp_path):
    """A header length under the 100 MB cap but longer than the file: a cut-off download, or another format."""
    from fizgig.utils.st_meta import read_header
    p = tmp_path / "cut.safetensors"
    p.write_bytes(struct.pack("<Q", 5000) + b"{}")
    with pytest.raises(ValueError):
        read_header(str(p))


def test_real_files_still_read(tmp_path):
    from fizgig.minimax import common
    from fizgig.minimax_image.model import file_pdd_sigmas
    from fizgig.utils.safetensors import MemoryEfficientSafeOpen
    from fizgig.utils.st_meta import read_header
    p = str(tmp_path / "m.safetensors")
    save_file({"adaln_t_table": torch.zeros(2, 3), "x.weight": torch.zeros(4, 4)}, p,
              metadata={"config": json.dumps({"transformer": {"pdd_sigmas": [1.0, 0.5, 0.0]}})})
    assert set(read_header(p)) >= {"adaln_t_table", "x.weight", "__metadata__"}
    assert common.is_pruned_checkpoint(p) is True
    assert file_pdd_sigmas(p) == (1.0, 0.5, 0.0)
    with MemoryEfficientSafeOpen(p) as f:
        assert sorted(f.keys()) == ["adaln_t_table", "x.weight"]
        assert f.get_tensor("x.weight").shape == (4, 4)


def test_web_checkpoint_metadata_reuses_header_and_invalidates(tmp_path, monkeypatch):
    from fizgig.web import server

    p = tmp_path / "model.safetensors"
    save_file({"x": torch.zeros(2)}, str(p), metadata={"ss_network_module": "fizgig"})
    server._read_safetensors_meta.cache_clear()
    opens, real_open = [], builtins.open

    def opener(file, *args, **kwargs):
        if str(file) == str(p):
            opens.append(file)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", opener)
    assert server._safetensors_meta(p)["ss_network_module"] == "fizgig"
    for _ in range(20):
        assert server._checkpoint_kind(p) == "lora"
        assert server._safetensors_meta(p, p.stat())["ss_network_module"] == "fizgig"
    assert len(opens) == 1

    replacement = tmp_path / "replacement.safetensors"
    save_file({"x": torch.zeros(3)}, str(replacement), metadata={"fizgig_finetune": "yes"})
    replacement.replace(p)
    assert server._checkpoint_kind(p) == "finetune"
    assert len(opens) == 2
    p.unlink()
    assert server._checkpoint_kind(p) == "lora"
    assert len(opens) == 2


def test_web_checkpoint_metadata_does_not_cache_failed_headers(tmp_path):
    from fizgig.web import server

    p = tmp_path / "cut.safetensors"
    p.write_bytes(struct.pack("<Q", 5000) + b"{}")
    server._read_safetensors_meta.cache_clear()
    for _ in range(3):
        assert server._safetensors_meta(p) == {}
    info = server._read_safetensors_meta.cache_info()
    assert info.currsize == 0 and info.misses == 3
    save_file({"x": torch.zeros(1)}, str(p), metadata={"fizgig_finetune": "1"})
    assert server._checkpoint_kind(p) == "finetune"


def test_web_output_listing_resolves_folders_once(tmp_path, monkeypatch):
    from fizgig.web import server
    import time
    import os

    p = tmp_path / "model.safetensors"
    save_file({"x": torch.zeros(1)}, str(p), metadata={"ss_network_module": "fizgig"})
    os.utime(p, (time.time() - 10, time.time() - 10))
    calls = []

    def folders():
        calls.append(1)
        return [str(tmp_path)]

    monkeypatch.setattr(server, "output_folders", folders)
    result = server.list_outputs()
    assert calls == [1]
    assert result["folders"] == [str(tmp_path)]
    assert result["runs"][0]["files"][0]["name"] == p.name


def test_web_checkpoint_metadata_rejects_stale_scan_revision(tmp_path):
    from fizgig.web import server

    path = tmp_path / "model.safetensors"
    save_file({"x": torch.zeros(1)}, str(path), metadata={"ss_network_module": "fizgig"})
    scanned = path.stat()
    replacement = tmp_path / "replacement.safetensors"
    save_file({"x": torch.zeros(2)}, str(replacement), metadata={"fizgig_finetune": "yes"})
    replacement.replace(path)
    server._read_safetensors_meta.cache_clear()
    assert server._safetensors_meta(path, scanned) == {}
    assert server._read_safetensors_meta.cache_info().currsize == 0
    assert server._checkpoint_kind(path) == "finetune"


def test_web_checkpoint_metadata_accepts_windows_stat_kind_difference(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace
    from fizgig.web import server

    path = tmp_path / "model.safetensors"
    save_file({"x": torch.zeros(1)}, str(path), metadata={"ss_network_module": "fizgig"})
    real_fstat = os.fstat

    def different_handle_fields(fd):
        st = real_fstat(fd)
        return SimpleNamespace(st_dev=st.st_dev, st_ino=st.st_ino + 1,
                               st_size=st.st_size, st_mtime_ns=st.st_mtime_ns,
                               st_ctime_ns=st.st_ctime_ns)

    server._read_safetensors_meta.cache_clear()
    monkeypatch.setattr(os, "fstat", different_handle_fields)
    assert server._safetensors_meta(path)["ss_network_module"] == "fizgig"
