"""Isolated full-model memory simulation; never run inside the live app.

Examples (from the repository root):
  python checks/run_memsim.py krea2 --card 12 --others 1.3 --values '{"NETWORK_DIM":"32","BATCH_SIZE":"1"}'
  python checks/run_memsim.py anima --card 24 --expandable

The simulator uses fake model tensors, but requires an NVIDIA CUDA context.
The pure CPU allocator checks do not. Reported numbers are experimental.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family")
    parser.add_argument("--card", type=float, default=32)
    parser.add_argument("--others", type=float, default=0)
    parser.add_argument("--megapixels", type=float, default=1)
    parser.add_argument("--expandable", action="store_true")
    parser.add_argument("--uncapped", action="store_true")
    parser.add_argument("--without-margin", action="store_true")
    parser.add_argument("--values", default="{}", help="JSON object of Training form settings")
    parser.add_argument("--output", type=Path, help="Write the JSON report here")
    args = parser.parse_args()
    values = json.loads(args.values)
    if not isinstance(values, dict):
        parser.error("--values must be a JSON object")
    if (not all(math.isfinite(x) for x in (args.card, args.others, args.megapixels))
            or not 0 <= args.others < args.card or args.megapixels <= 0):
        parser.error("Invalid simulated capacity or image size")
    forbidden = {"LORA_OUTPUT_DIR", "DATASET_CONFIG", "RESUME_STATE", "RESUME_STATE_DIR", "RESUME_TRAINING",
                 "CONTEXT_LORA_PATH", "SAMPLE_CHECKPOINT", "SAVE_STATE", "SAVE_STATE_ON_TRAIN_END",
                 "LORA_NAME", "MAX_TRAIN_EPOCHS", "DATASET_MEGAPIXELS", "COMPILE_BLOCKS"}
    if forbidden & values.keys() or any(k.endswith(("_PATH", "_DIR", "_FOLDER", "_FILE")) for k in values):
        parser.error("External input/output paths and resume settings are not supported by the isolated simulator")
    with tempfile.TemporaryDirectory(prefix="fizgig-memsim-") as root:
        # The real trainer has a different simulated-card environment cap.
        # It must not override the allocator and capacity modeled here.
        os.environ.pop("FIZGIG_SIM_VRAM_GB", None)
        os.environ["FIZGIG_MEMSIM_ISOLATED"] = "1"
        os.environ["FIZGIG_USER_DATA"] = os.path.join(root, "user_data")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from memsim import CAN_RUN, run_launch
        if not CAN_RUN:
            parser.error("CUDA-enabled PyTorch and an NVIDIA device are required for full-model simulation")
        try:
            result = run_launch(args.family, root, values, megapixels=args.megapixels,
                                card_gb=args.card, others_gb=args.others, capped=not args.uncapped,
                                expandable=args.expandable, with_room=not args.without_margin)
            report = dict(vars(result))
            report["error"] = repr(result.error) if result.error is not None else None
        except Exception as exc:
            # A rejected launch is a reported failure, not a missing report.
            report = dict(error=repr(exc), stages={}, ooms=0, lines=[], stand_ins={})
        report["simulated"] = True
        report["qualified"] = False
        report["family"] = args.family
        report["settings"] = values
        report["capped"] = not args.uncapped
        report["expandable"] = args.expandable
        report["megapixels"] = args.megapixels
        report["card_gib"] = args.card
        report["external_gib"] = args.others
        report["preview_failed"] = any("preview failed" in line.lower() or "previews are off" in line.lower()
                                       for line in report["lines"])
        payload = json.dumps(report, indent=2)
        if args.output:
            args.output.write_text(payload + "\n", encoding="utf-8")
        else:
            print(payload)
        return int(bool(report["error"] or report["ooms"] or report["preview_failed"]
                        or not report.get("stages") or any("nothing fits" in line.lower() for line in report["lines"])))


if __name__ == "__main__":
    sys.exit(main())
