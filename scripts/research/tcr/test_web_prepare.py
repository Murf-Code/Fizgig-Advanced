"""In-app preparation bridge, exercised with real Node exporter and image files."""
import hashlib
from pathlib import Path
import tempfile
from PIL import Image
from fizgig.web.dataset_balance import prepare, busy

repo = Path(__file__).resolve().parents[3]
with tempfile.TemporaryDirectory(prefix="balance test ") as tmp:
    root = Path(tmp)
    source = root / "source images"
    source.mkdir()
    rows = []
    for i in range(10):
        name = f"image{i}.png"
        Image.new("RGB", (32, 32), (80, 100, 120)).save(source / name)
        tags = ["trigger", "rare" if i < 2 else "common", "background"]
        (source / f"image{i}.txt").write_text(", ".join(tags) + "\n", encoding="utf-8")
        rows.append(dict(id=name, tags=tags, optionalTags=["background"], eligible=True, group=name))
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}
    body = {"schema": "tcr-workbench-recipe-v1", "sourceFolder": str(source),
            "input": {"images": rows}, "options": {"mode": "control", "epochs": 3,
            "plan": {"strength": 100, "targetTags": ["rare"]},
            "suppression": {"strength": 30, "tags": ["background"], "scope": "prepared-all",
                            "maxVariants": 4, "reserveEmpty": False}}}
    result = prepare(body, repo)
    assert result["ok"] and result["baseline"] == 10 and result["epochs"] == 3
    prepared = Path(result["root"])
    assert prepared.parent == source.parent and prepared != source
    assert Path(result["train"]) == prepared / "train"
    assert result["readySha256"] == hashlib.sha256((prepared / "READY.json").read_bytes()).hexdigest()
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()} == before
    assert not busy()
    bad = {**body, "input": {"images": rows[:-1]}}
    try:
        prepare(bad, repo)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Missing reviewed image must fail")
    assert not busy()
print("In-app preparation bridge, source preservation, READY identity and incomplete-review rejection passed")
