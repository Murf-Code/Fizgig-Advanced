"""Small CPU fixture: no historical Q4 archive or preparation report."""
import json
from pathlib import Path
import sys
import torch
from safetensors.torch import save_file
from safetensors import safe_open

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit"))
import prepare_precision_retest as prep


def test_shared_archives_before_training(tmp_path,monkeypatch):
    key="blocks.0.attn.wk.weight"
    monkeypatch.setattr(prep,"KEYS",{key})
    monkeypatch.setattr(prep.codec,"ELIGIBLE",{key})
    monkeypatch.setattr(prep,"BINARY_RANK",16)
    raw=tmp_path/"raw.safetensors"
    torch.manual_seed(42)
    save_file({key:torch.randn(128,64).bfloat16()},str(raw))
    hold=tmp_path/"holdout.json"
    hold.write_text(json.dumps({"paths":["held.png"]}),encoding="utf-8")
    dataset=tmp_path/"dataset.toml"
    dataset.write_text("[general]\nholdout_file = "+json.dumps(hold.as_posix())+"\n",encoding="utf-8")
    root=tmp_path/"comparison"
    root.mkdir()
    def run(case):
        monkeypatch.setattr(sys,"argv",["prepare_precision_retest","--raw",str(raw),"--dataset",str(dataset),
            "--out",str(root/case),"--archives",str(tmp_path/"absent"),"--case",case])
        prep.main()
        return json.loads((root/case/"prepare.json").read_text(encoding="utf-8"))
    stock=run("stock")
    assert stock["status"]=="stock_verified"
    assert set(stock["shared_archives"])==set(prep.NAMES)
    (root/"littlebit-report.json").write_text(json.dumps({"cases":{"stock":{"status":"finished"}}}),encoding="utf-8")
    # FP32 arm deliberately runs first: sibling directory need not exist.
    for base in prep.NAMES:
        second=run(base+"-fp32")
        assert not (root/base).exists()
        first=run(base)
        assert first["status"]==second["status"]=="ready"
        assert first["archive_origin"]=="fresh raw BF16 encoding"
        assert first["reused"] and second["reused"]
        assert first["archive_sha256"]==second["archive_sha256"]
        assert first["archive_sha256"]==stock["shared_archives"][base]["archive_sha256"]
        assert (root/base/"compact.safetensors").read_bytes()==(root/(base+"-fp32")/"compact.safetensors").read_bytes()
        with safe_open(str(root/base/"compact.safetensors"),framework="pt",device="cpu") as f:
            assert set(f.keys())=={key}
            prep.codec.validate(f.get_tensor(key),prep.codec.manifest(f)[key])
    assert stock["shared_archives"]["lb1-r512"]["packed_bytes"]==stock["shared_archives"]["lb2-r512"]["packed_bytes"]
    # A changed shared digest must be rejected, not silently re-encoded.
    import pytest
    source,_=prep.shared_paths(root,"q4-had")
    with source.open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError,match="identity mismatch"):
        prep.verify_shared(root,"q4-had",stock["raw_sha256"],{key:[128,64]},stock["shared_archives"]["q4-had"]["archive_sha256"])
