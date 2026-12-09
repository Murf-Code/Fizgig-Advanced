"""CPU-only compatibility tests for the actual native cache writer and loader."""
import hashlib
import json
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file
from fizgig.dataset import tag_variants as tv
from cache_bridge import PlannedCache, from_schedule


def raises(fn):
    try:
        fn()
    except (ValueError, RuntimeError):
        return
    raise AssertionError("expected rejection")


def run():
    base = "trigger, wolf, anthro, blue eyes"
    texts = [base, "trigger, wolf, blue eyes", "trigger, anthro, blue eyes"]
    entry = {"id": "original:example.png", "variants": [{"caption": t} for t in texts]}
    seq = [0, 1, 2, 1, 0, 2]
    settings = tv.TagSettings.from_params(variants=4, cap=4)
    stamp = "sha256:" + "a" * 64
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for arch in ("anima", "sdxl", "krea2drv", "minimax"):
            # Synthetic encoders: schema-compatible Krea shape; representative
            # multi-field tensors for other families, not actual encoder outputs.
            calls = []
            def one(t):
                v = float(int.from_bytes(hashlib.sha256(t.encode()).digest()[:2], "big") % 100)
                shape = (4, 12, 2560) if arch == "krea2drv" else (4, 8)
                h = torch.zeros(shape)
                h[:2] = v
                d = {"hidden_states": h, "attention_mask": torch.tensor([1, 1, 0, 0], dtype=torch.bool)}
                if arch == "sdxl":
                    d["pooled_output"] = torch.full((3,), v)
                return d
            def encode(ts):
                calls.extend(ts)
                return [one(t) for t in ts]
            te = str(Path(tmp) / f"img_{arch}_te.safetensors")
            def save_base(caption=base, encoder=stamp):
                save_file({"cond__" + k: v for k, v in one(caption).items()}, te,
                          metadata={"caption1": caption, "architecture": arch, "text_encoder": encoder})
            save_base()
            adapter = PlannedCache(entry, seq, settings, stamp, architecture=arch)
            assert adapter.build(encode, te, compact=True) == 2
            assert calls == texts[1:]
            assert adapter.build(encode, te, compact=True) == 0
            resumed = PlannedCache(entry, seq, settings, stamp, architecture=arch)
            for e, index in enumerate(seq, 1):
                want = {"cond__" + k: v for k, v in one(texts[index]).items()}
                got = resumed.load(te, e)
                assert set(got) == set(want)
                assert all(torch.equal(want[k], got[k]) for k in want)
            # Existing random picker must not accidentally use planned pools.
            regular = tv.VariantPicker(tv.TagSettings.from_params(shuffle=True, variants=4))
            assert all(regular.choose("img", te, e) == tv.ORIG for e in range(1, 15))
            raises(lambda: resumed.choose(te, 0))
            raises(lambda: resumed.choose(te, len(seq) + 1))
            wrong = PlannedCache(entry, list(reversed(seq)), settings, stamp, architecture=arch)
            raises(lambda: wrong.choose(te, 1))
            save_base("edited caption")
            raises(lambda: resumed.choose(te, 1))
            save_base(encoder="sha256:" + "b" * 64)
            raises(lambda: resumed.choose(te, 1))
            save_base()
            assert resumed.build(encode, te, compact=True) == 0
            # Normal variant generation replaces planned metadata only through
            # its ordinary explicit writer, and never trusts planned reuse.
            tv.write_variants(encode, te, base, tv.TagSettings.from_params(shuffle=True, variants=2), arch=arch)
            raises(lambda: resumed.choose(te, 1))
            raises(lambda: resumed.build(encode, te))
            results.append({"architecture": arch, "epochs": len(seq), "new_encodings": 2,
                            "repeat_encodings": 0, "passed": True})
        schedule = {"schema": "tcr-unified-pool-v1", "reserveEmpty": 0, "epochs": len(seq),
                    "entries": [entry], "snapshots": [{"epoch": i + 1, "assignment": [j]}
                                                        for i, j in enumerate(seq)]}
        assert from_schedule(schedule, settings, stamp, architecture="anima")[entry["id"]].assignments == tuple(seq)
        raises(lambda: PlannedCache(entry, seq, tv.TagSettings.from_params(variants=2), stamp, architecture="anima"))
        raises(lambda: PlannedCache(entry, seq, tv.TagSettings.from_params(shuffle=True), stamp, architecture="anima"))
    print(json.dumps(results))


if __name__ == "__main__":
    run()
