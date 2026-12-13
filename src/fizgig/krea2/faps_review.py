"""Portable FaPS results. Only collect named research outputs, never training state."""
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from fizgig.krea2.reinforcement import RATES
from fizgig.user_data import user_file


def _collect(archive, root, comparison):
    prefix = "reinforcement" if comparison else "progressive"

    def add(rel):
        path = root / rel
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Review file outside experiment directory")
        archive.write(path, f"{prefix}/{rel}")

    config = json.loads((root / "experiment.json").read_text(encoding="utf8"))
    settings = {k: config[k] for k in ("sample_seed", "masked", "ext", "progressive") if k in config}
    settings["run"] = root.name
    archive.writestr(f"{prefix}/settings.json", json.dumps(settings, indent=2))
    for name in ("selection.json", "sources.json", "prompt-sources.json"):
        add(name)
    if comparison:
        for name in ("comparison.json", "crop-audit.json", "stages.json", "unblind-key.json"):
            add(name)
        # Preserve blind filenames and scoring sheet without duplicating the samples.
        with ZipFile(root / "images.zip") as blind:
            for name in blind.namelist():
                if re.fullmatch(r"pair-\d+/image-\d+\.png|prompts\.json|scores\.csv|README\.txt", name):
                    archive.writestr(f"{prefix}/{name}", blind.read(name))
    else:
        add("result.json")
        ready = json.loads((root / "cache/ready.json").read_text(encoding="utf8"))
        audit = {k: ready[k] for k in ("tagger", "threshold", "sources") if k in ready}
        archive.writestr(f"{prefix}/crop-audit.json", json.dumps(audit))
        for path in sorted((root / "Progressive/sample").glob(f"{root.name}_e*.png")):
            add(path.relative_to(root).as_posix())
    for arm in (RATES if comparison else ("Progressive",)):
        if comparison:
            add(f"{arm}/result.json")
        for name in ("config.json", "steps.jsonl", "validation.json" if comparison else "render.json"):
            add(f"{arm}/work/{name}")
        lora = f"{root.name}-{arm}" if comparison else root.name
        logs = sorted(Path(user_file("logs")).glob(f"????-??-??_??????_{lora}.log"))
        if logs and not logs[-1].is_symlink():
            archive.write(logs[-1], f"{prefix}/{arm}/console.log")


def bundle(root, *, comparison=False, previous=None):
    """Publish one verified ZIP beside the output folders, even for a standalone run."""
    if previous and not re.fullmatch(r"Reinforcement-\d{8}-\d{6}-[a-f0-9]{6}", previous):
        raise ValueError("Unexpected reinforcement run name")
    target = root.parent / ("FaPS-review-" + root.name.split("-", 1)[1] + ".zip")
    print(f"Collecting FaPS results in {target}", flush=True)
    with NamedTemporaryFile(dir=root.parent, delete=False, suffix=".tmp") as tmp:
        path = Path(tmp.name)
    try:
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            if previous:
                _collect(archive, root.parent / previous, True)
            _collect(archive, root, comparison)
        with ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError("Damaged FaPS review archive")
        path.replace(target)
    finally:
        path.unlink(missing_ok=True)
    print(f"FaPS review ZIP ready · {target}", flush=True)
    return target
