"""Model files: a Preferences row pointing at another model's file is found by its header and moved to the right one."""
import json
import os
import struct

from fizgig.scripts import fetch_models as fm

FLUX2 = [512, 32, 3, 3]          # Klein 9B's (and Flux 3's, Fibo 2.0's) VAE
FLUX1 = [512, 16, 3, 3]          # Z-Image's


def _vae(path, shape):
    hdr = json.dumps({"decoder.conv_in.weight": {"dtype": "F16", "shape": shape, "data_offsets": [0, 2]}}).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr)) + hdr + b"\0\0")
    return str(path)


def test_klein_then_zimage_ae_is_renamed_and_zimage_fetches_its_own(tmp_path):
    """Klein downloaded first saved FLUX.2 as ae.safetensors, then Z-Image linked it: the file becomes
    flux2-vae.safetensors with Klein's row on it, and Z-Image's rows are cleared for its own download."""
    ae = _vae(tmp_path / "ae.safetensors", FLUX2)
    prefs = {"vae": ae, "zimage_vae": ae, "zimage_base_vae": ae, "other": "x"}
    assert fm.repair_links(prefs, str(tmp_path), log=lambda m: None)
    flux2 = str(tmp_path / "flux2-vae.safetensors")
    assert os.path.isfile(flux2) and not os.path.exists(ae)
    assert prefs == {"vae": flux2, "zimage_vae": "", "zimage_base_vae": "", "other": "x"}
    assert not fm.repair_links(prefs, str(tmp_path), log=lambda m: None)          # nothing left to do


def test_klein_then_zimage_with_flux2_vae_already_there(tmp_path):
    """The same with Flux 3's flux2-vae.safetensors already downloaded: Klein moves to it, and the stray ae is left
    for Z-Image's download to replace (no row points at it)."""
    ae = _vae(tmp_path / "ae.safetensors", FLUX2)
    flux2 = _vae(tmp_path / "flux2-vae.safetensors", FLUX2)
    prefs = {"vae": ae, "zimage_vae": ae, "flux3_vae": flux2}
    assert fm.repair_links(prefs, str(tmp_path), log=lambda m: None)
    assert prefs == {"vae": flux2, "zimage_vae": "", "flux3_vae": flux2}
    w = fm.Weight("zimage_vae", "r", "split_files/vae/ae.safetensors", 0.0, "")
    w.signature = ("decoder.conv_in.weight", tuple(FLUX1))
    assert fm.is_other_file(ae, w.signature)        # fetch_weight downloads over it instead of linking it


def test_zimage_then_klein_klein_moves_to_a_flux2_file(tmp_path):
    """Z-Image downloaded first saved FLUX.1 as ae.safetensors, then Klein linked it: Klein's row goes to a FLUX.2
    file another model has (else it is cleared); Z-Image's stays."""
    ae = _vae(tmp_path / "ae.safetensors", FLUX1)
    elsewhere = _vae(tmp_path / "fibo_vae.safetensors", FLUX2)
    prefs = {"vae": ae, "zimage_vae": ae, "flux3_vae": elsewhere}
    assert fm.repair_links(prefs, str(tmp_path), log=lambda m: None)
    assert prefs == {"vae": elsewhere, "zimage_vae": ae, "flux3_vae": elsewhere}
    prefs = {"vae": ae, "zimage_vae": ae}
    assert fm.repair_links(prefs, str(tmp_path), log=lambda m: None)
    assert prefs == {"vae": "", "zimage_vae": ae}


def test_files_it_cannot_tell_apart_are_left_alone(tmp_path):
    """A file without the tensor (another format), an unreadable one, or the right one: no change."""
    other = tmp_path / "diffusers_vae.safetensors"
    hdr = json.dumps({"something.else": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}).encode()
    other.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\0\0")
    junk = tmp_path / "junk.safetensors"
    junk.write_bytes(b"not a model")
    right = _vae(tmp_path / "mine.safetensors", FLUX2)
    prefs = {"vae": str(other), "zimage_vae": str(junk), "flux3_vae": right}
    before = dict(prefs)
    assert not fm.repair_links(prefs, str(tmp_path), log=lambda m: None)
    assert prefs == before


def test_refined_download_is_opt_in_and_locked(tmp_path, monkeypatch):
    from fizgig.krea2 import refined_int4_archive as a
    from fizgig.families.krea2 import KREA2
    import hashlib
    payload = b"verified test archive"
    monkeypatch.setattr(a, "ARCHIVE_BYTES", len(payload))
    monkeypatch.setattr(a, "ARCHIVE_SHA256", hashlib.sha256(payload).hexdigest())
    desc = next(f for f in KREA2.model_files if f.pref_key == "krea2_refined_int4")
    assert desc.repo == a.ARCHIVE_REPO and desc.path == a.ARCHIVE_FILENAME
    assert not desc.bulk_fetch and not desc.required and not desc.gated
    assert not any(w.pref_key == desc.pref_key for w in fm.FAMILIES["krea2"])
    from fizgig.utils import hf_public
    monkeypatch.setattr(fm, "EMIT_PROGRESS", False)
    def offline(**kw):
        raise OSError("offline test")
    monkeypatch.setattr(hf_public, "download", offline)
    models = tmp_path / "models"
    models.mkdir()
    prefs = tmp_path / "prefs.json"
    prefs.write_text(json.dumps({"other":"keep"}))
    assert not fm.fetch_refined_int4(str(models), str(prefs), log=lambda _:None)
    assert json.loads(prefs.read_text()) == {"other":"keep"}
    local = models / a.ARCHIVE_LOCAL_NAMES[1]
    local.write_bytes(payload)
    assert fm.fetch_refined_int4(str(models), str(prefs), log=lambda _:None)
    assert json.loads(prefs.read_text()) == {"other":"keep", "krea2_refined_int4":str(local)}
    local.write_bytes(b"x" * len(payload))
    assert not fm.fetch_refined_int4(str(models), str(prefs), log=lambda _:None)


def test_refined_download_verifies_before_publish(tmp_path, monkeypatch):
    from fizgig.krea2 import refined_int4_archive as a
    from fizgig.utils import hf_public
    import hashlib
    payload = b"verified test archive"
    monkeypatch.setattr(a, "ARCHIVE_BYTES", len(payload))
    monkeypatch.setattr(a, "ARCHIVE_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(fm, "EMIT_PROGRESS", False)
    models = tmp_path / "models"
    prefs = tmp_path / "prefs.json"
    prefs.write_text(json.dumps({"other":"keep"}))
    calls = []
    def download(**kw):
        calls.append(kw)
        path = os.path.join(kw["local_dir"], kw["filename"])
        with open(path, "wb") as f:
            f.write(b"x" * len(payload) if len(calls)==1 else payload)
        return path
    monkeypatch.setattr(hf_public, "download", download)
    assert not fm.fetch_refined_int4(str(models), str(prefs), token="test-token", log=lambda _:None)
    assert not (models / a.ARCHIVE_FILENAME).exists()
    assert not (models / ".refined_int4_download" / a.ARCHIVE_FILENAME).exists()
    assert json.loads(prefs.read_text()) == {"other":"keep"}
    assert fm.fetch_refined_int4(str(models), str(prefs), token="test-token", log=lambda _:None)
    assert (models / a.ARCHIVE_FILENAME).read_bytes() == payload
    assert json.loads(prefs.read_text())["krea2_refined_int4"] == str(models / a.ARCHIVE_FILENAME)
    assert all(c["repo_id"] == a.ARCHIVE_REPO for c in calls)
    assert fm.fetch_refined_int4(str(models), str(prefs), log=lambda _:None)
    assert len(calls) == 2

def test_refined_public_download_does_not_require_token(tmp_path, monkeypatch):
    from fizgig.krea2 import refined_int4_archive as a
    from fizgig.utils import hf_public
    import hashlib
    payload = b"verified public archive"
    monkeypatch.setattr(a, "ARCHIVE_BYTES", len(payload))
    monkeypatch.setattr(a, "ARCHIVE_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(fm, "EMIT_PROGRESS", False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    calls = []
    def download(**kw):
        calls.append(kw)
        path = os.path.join(kw["local_dir"], kw["filename"])
        with open(path, "wb") as f:
            f.write(payload)
        return path
    monkeypatch.setattr(hf_public, "download", download)
    prefs = tmp_path / "prefs.json"
    assert fm.fetch_refined_int4(str(tmp_path / "models"), str(prefs), log=lambda _:None)
    assert len(calls) == 1 and calls[0]["token"] is None
    assert json.loads(prefs.read_text())["krea2_refined_int4"].endswith(a.ARCHIVE_FILENAME)
