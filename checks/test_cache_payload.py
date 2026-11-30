import os
import pytest
import torch
from safetensors.torch import save_file
from fizgig.dataset import cache_validation as cv, compact_text
from fizgig.training.numerical_safety import NumericalError

STAMP = "sha256:" + "a"*64
META = {"architecture": "krea2drv", "text_encoder": STAMP}

def conditioning():
    return {"cond__hidden_states": torch.ones(4, 12, 2560),
            "cond__attention_mask": torch.tensor([True, False, True, True])}

@pytest.mark.parametrize("problem", ["missing_mask", "mask_length", "mask_dtype", "empty_mask", "nan", "shape"])
def test_bad_text_is_rejected(tmp_path, problem):
    path = tmp_path / "one_krea2drv_te.safetensors"
    sd = conditioning()
    if problem == "missing_mask":
        del sd["cond__attention_mask"]
    elif problem == "mask_length":
        sd["cond__attention_mask"] = torch.ones(3, dtype=torch.bool)
    elif problem == "mask_dtype":
        sd["cond__attention_mask"] = torch.ones(4)
    elif problem == "empty_mask":
        sd["cond__attention_mask"].zero_()
    elif problem == "nan":
        sd["cond__hidden_states"][0,0,0] = float("nan")
    else:
        sd["cond__hidden_states"] = torch.ones(4, 8)
    save_file(sd, path, metadata=META)
    with pytest.raises(NumericalError, match="one_krea2drv_te"):
        cv.read(path, expected=STAMP)

def test_compact_and_replacement(tmp_path):
    path = tmp_path / "one_krea2drv_te.safetensors"
    sd = conditioning()
    compact_text.save(sd, str(path), META)
    got = cv.read(path, expected=STAMP)
    assert torch.equal(got["cond__hidden_states"][sd["cond__attention_mask"]],
                       sd["cond__hidden_states"][sd["cond__attention_mask"]])
    cv.read(path, expected=STAMP)
    st = path.stat()
    other = tmp_path / "other"
    sd["cond__hidden_states"][0,0,0] = float("inf")
    save_file(sd, other, metadata=META)
    os.replace(other, path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    with pytest.raises(NumericalError):
        cv.read(path, expected=STAMP)

def test_latent_schema_and_provenance(tmp_path):
    path = tmp_path / "latent.safetensors"
    md = {"architecture":"krea2drv", "vae_encoder":STAMP}
    save_file({"latent_8x8": torch.ones(16,8,8)}, path, metadata=md)
    assert cv.read(path, kind="latent", expected=STAMP)["latent_8x8"].shape == (16,8,8)
    with pytest.raises(NumericalError, match="fingerprint"):
        cv.read(path, kind="latent", expected="sha256:"+"b"*64)
    save_file({"latent_9x8": torch.ones(16,8,8)}, path, metadata=md)
    with pytest.raises(NumericalError, match="shape/key"):
        cv.read(path, kind="latent", expected=STAMP)


def test_sol_wrong_channel_and_bucket_rejected(tmp_path):
    path = tmp_path / "latent.safetensors"
    md = {"architecture": "krea2drv", "vae_encoder": STAMP}
    save_file({"latent_8x8": torch.ones(1,8,8)}, path, metadata=md)
    with pytest.raises(NumericalError, match="shape/key"):
        cv.read(path, kind="latent", expected=STAMP)
    save_file({"latent_8x8": torch.ones(16,8,8)}, path, metadata=md)
    with pytest.raises(NumericalError, match="bucket"):
        cv.read(path, kind="latent", expected=STAMP, expected_spatial=(16,8))


def test_sol_wrong_text_axes_rejected(tmp_path):
    path = tmp_path / "text.safetensors"
    sd = conditioning()
    sd["cond__hidden_states"] = torch.ones(4, 3, 8)
    save_file(sd, path, metadata=META)
    with pytest.raises(NumericalError, match="conditioning shape"):
        cv.read(path, expected=STAMP)
