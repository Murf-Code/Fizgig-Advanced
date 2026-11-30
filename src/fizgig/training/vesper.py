"""Research-only Vesper-ME integration contracts.

Round 13 source is the exact user-installed compact optimizer from the matrix
closeout, not a reimplementation. Existing LoRA-TSD and Astra defaults remain.
"""
import hashlib
import importlib
import json
from pathlib import Path

SOURCE_SHA256 = "7cfe16e9ec3915813c9b16fed2a75e1d0629b066b42a62f4d4bdd0c670e2fe3c"
SOURCE_NAME = "lora_tsd_r13_compact"
LEGACY_BLOB = "481f974d24df96354130683beda7c0e86daa4937"
LEGACY = "vesper-legacy-effective"
FULL = "vesper-compact-full"
REFERENCE = "vesper-compact-effective"
FAST = "vesper-fast-effective"
CASES = (LEGACY, FULL, REFERENCE, FAST)
COMPACT_CASES = (FULL, REFERENCE, FAST)
EPOCHS = 6
COMPACT_ARGS = ("magnitude_scale=3 balance=False max_delta_norm=0.1 ball_iters=1 "
                "tangent_lr_scale=2 budget=snr_inv tangent_clip=1.0 research_r13=compact")

def verify_sources():
    folder = Path(__file__).parent
    path = folder / (SOURCE_NAME + ".py")
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Vesper requires the exact compact Round 13 file from your completed ME closeout. "
                         "Copy lora_tsd_r13_compact.py into src/fizgig/training; SHA256 must match.")
    old = (folder / "lora_tsd_legacy.py").read_bytes().replace(b"\r\n", b"\n")
    blob = hashlib.sha1(b"blob " + str(len(old)).encode() + b"\0" + old).hexdigest()
    if blob != LEGACY_BLOB:
        raise ValueError("Vesper historical LoRA-TSD control source changed.")
    return path

def load_compact():
    verify_sources()
    return importlib.import_module("fizgig.training." + SOURCE_NAME).LoRATSD

def shadow_gate(rows):
    """Only real, complete, same-input probes qualify the accelerated path."""
    probes = [r["selective_probe"]["speed_shadow"] for r in rows
              if r.get("selective_probe", {}).get("speed_shadow")]
    parity = (len(probes) == 3 and [p["step"] for p in probes] == [8,16,24]
              and all(p["pairs"] == 224 and len(p["blocks"]) == 28
                      and p["valid_reference_blocks"] > 0
                      and not p["invalid_pairs"] and not p["pair_mismatches"]
                      and p["mask_match"]
                      and all(b["matched"] and not b["missing"] for b in p["blocks"].values())
                      for p in probes))
    ref = sum(p["reference_pair_seconds"] for p in probes)
    fast = sum(p["candidate_pair_seconds"] for p in probes)
    return {"passed": bool(parity), "probes": len(probes),
            "pairs": sum(p["pairs"] for p in probes),
            "fallbacks": sum(p["fallbacks"] for p in probes),
            "reference_pair_seconds": ref, "candidate_pair_seconds": fast,
            "pair_speedup": ref / fast if fast > 0 else None}

def require_fast_gate(output_dir):
    p = Path(output_dir).parent / REFERENCE / "optimizer-match-audit.json"
    if not p.is_file():
        raise RuntimeError("Vesper accelerated arm requires its completed compact/reference Astra control.")
    manifest = json.loads((p.parent.parent / "optimizer-match-manifest.json").read_text(encoding="utf-8"))
    count = manifest.get("expected_updates")
    contract = manifest.get("dataset_contract")
    if (type(count) is not int or count < 24 or not isinstance(contract, dict)
            or count != EPOCHS * contract.get("steps_per_epoch", 0)):
        raise RuntimeError("Vesper accelerated arm requires a verified dataset contract.")
    a = json.loads(p.read_text(encoding="utf-8"))
    rows = a.get("steps", [])
    if (a.get("case") != REFERENCE or a.get("status") != "measured"
            or len(rows) != count or [r.get("update") for r in rows] != list(range(1, count+1))
            or a.get("dataset_contract") != contract
            or not all(r.get("inactive_state_unchanged") is True for r in rows)
            or not shadow_gate(rows)["passed"]):
        raise RuntimeError("Vesper accelerated arm blocked: reference shadow or inactive-state gate failed.")
