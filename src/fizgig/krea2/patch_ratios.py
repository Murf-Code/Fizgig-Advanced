"""Reuse the original static pilot and its dataset-tag review without changing either."""
import hashlib
import io
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

from PIL import Image

from fizgig.krea2.patch_experiment import blind_archive, read, save
from fizgig.krea2.patch_sampling import seed_for


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_ratios(root, review_name):
    if Path(review_name).name != review_name or not review_name.startswith("Review-"):
        raise ValueError("Invalid dataset-tag review directory")
    source = root.parent
    review = source / review_name
    prior = json.loads(read(review / "review.json"))
    tags = json.loads(read(review / "prompt-sources.json"))
    ready = source / "cache/ready.json"
    plan = json.loads(read(ready))
    reference = json.loads(read(source / "A/work/config.json"))
    if (prior["source"] != source.name or prior["plan"] != checksum(ready)
            or reference["plan"] != prior["plan"] or prior["base"] != reference["base"]
            or prior["updates"] != len(plan["visits"]) or prior["steps"] != 28 or prior["cfg"] != 4.5):
        raise ValueError("Review and training cache do not match")
    old = {"A": "A", "B": "B", "C50": "C"}
    for label in old.values():
        work = source / label / "work"
        if (json.loads(read(work / "config.json")) != {**reference, "arm": label}
                or checksum(work / f"step-{prior['updates']}.safetensors") != prior["exports"][label]):
            raise ValueError(f"Original {label} checkpoint or settings changed")

    sources = {row["source"] for row in json.loads(read(source / "sources.json"))}
    if len(tags) != 2 or any(t["source"] not in sources for t in tags):
        raise ValueError("Two tagged training images are needed. Run Compare FaPS exports with two distinct captions.")
    pairs = prior["pairs"]
    used = {seed for _, seed in plan["prompts"]}
    expected = []
    for i, row in enumerate(tags, 1):
        for repeat in range(3):
            seed = seed_for("FaPS-review", row["seed"], i, repeat) % (2**31)
            while seed in used:
                seed = (seed + 1) % (2**31)
            used.add(seed)
            expected.append([i, row["caption"], seed])
    if pairs != expected:
        raise ValueError("Review captions or seeds do not match the dataset-tag comparison")
    dest = root / "conditioning"
    dest.mkdir()
    shutil.copyfile(review / "prompt-0.safetensors", dest / "prompt-0.safetensors")
    key = json.loads(read(review / "unblind-key.json"))
    with ZipFile(review / "images.zip") as archive:
        prompts = json.loads(archive.read("prompts.json"))
        for n, (idx, text, seed) in enumerate(pairs, 1):
            folder = f"pair-{n:02d}"
            if prompts[folder] != {"prompt": text, "seed": seed}:
                raise ValueError("Archive prompt or seed mismatch")
            shutil.copyfile(review / f"prompt-{idx}.safetensors", dest / f"prompt-{n}.safetensors")
            files = {key[f"{folder}/image-{j}.png"]: f"{folder}/image-{j}.png" for j in range(1, 6)}
            if set(files) != {"base", *"ABCD"}:
                raise ValueError("Incomplete or duplicate review mapping")
            for label, arm in old.items():
                raw = archive.read(files[arm])
                with Image.open(io.BytesIO(raw)) as im:
                    im.verify()
                (dest / f"{label}-{n}.png").write_bytes(raw)
    save(root / "prompt-sources.json", tags)
    save(root / "references.json", dict(review=review_name, source=source.name, pairs=pairs,
         plan=prior["plan"], base=prior["base"], updates=prior["updates"], steps=28, cfg=4.5,
         arms={label: dict(prior["arms"][arm], arm=label) for label, arm in old.items()},
         exports={label: prior["exports"][arm] for label, arm in old.items()},
         files={p.name: checksum(p) for p in dest.iterdir()}))
    print(f"Verified {review_name}. Reusing 18 matched images and six prompt/seed pairs.", flush=True)


def load_ratio(root, plan_hash):
    data = json.loads(read(root / "references.json"))
    if data["plan"] != plan_hash or any(checksum(root / "conditioning" / name) != sha
                                        for name, sha in data["files"].items()):
        raise ValueError("Ratio comparison inputs changed")
    return data


def bundle_ratios(root, data):
    for arm in ("C25", "C75", "C100"):
        result = root / arm / "result.json"
        if result.is_file():
            data["arms"][arm] = json.loads(read(result))
            data["exports"][arm] = checksum(root / arm / "work" / f"step-{data['updates']}.safetensors")
    for arm, result in data["arms"].items():
        result["reused"] = arm in ("A", "B", "C50")
        result["training_savings_pct"] = 100 * (1 - result["training_elapsed"] / data["arms"]["A"]["training_elapsed"])
    save(root / "comparison.json", data)
    if len(data["arms"]) != 6:
        return

    def image(arm, n):
        if data["arms"][arm]["reused"]:
            path = root / "conditioning" / f"{arm}-{n}.png"
        else:
            path, = (root / arm / "sample").glob(f"*_e000008_{n-1:02d}_*.png")
        with Image.open(path) as im:
            return im.copy()

    blind_archive(root, data["pairs"], data["arms"], image)
