"""Local workbench preparation bridge. No global training state or source writes."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid

_lock = threading.Lock()


def busy():
    return _lock.locked()


def prepare(recipe, repo_dir):
    if not isinstance(recipe, dict) or recipe.get("schema") != "tcr-workbench-recipe-v1":
        raise ValueError("Invalid Dataset Balance recipe.")
    raw = recipe.get("sourceFolder")
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Choose a source dataset.")
    source = Path(raw).resolve(strict=True)
    if not source.is_dir() or source == source.parent:
        raise ValueError("Choose a non-root dataset folder.")
    opts = recipe.get("options")
    if not isinstance(opts, dict) or opts.get("mode") not in ("control", "photometric"):
        raise ValueError("Unsupported Dataset Balance preparation mode.")
    if not isinstance(recipe.get("input"), dict) or not isinstance(recipe["input"].get("images"), list):
        raise ValueError("Source review is required.")
    node = shutil.which("node")
    if not node:
        raise RuntimeError("Dataset Balance preparation requires Node.js on PATH in this research build.")
    cli = Path(repo_dir) / "scripts" / "research" / "tcr" / "prepare_cli.mjs"
    if not cli.is_file():
        raise RuntimeError("Dataset Balance preparation scripts are missing.")
    if not _lock.acquire(blocking=False):
        raise RuntimeError("A Dataset Balance preparation is already running.")
    try:
        # The exporter exclusively creates this sibling directory and never
        # overwrites a destination. No caller-supplied executable or shell.
        dest = source.parent / ("balanced-" + uuid.uuid4().hex)
        data = {**recipe, "sourceFolder": str(source)}
        with tempfile.TemporaryDirectory(prefix="fizgig-balance-") as tmp:
            recipe_path = Path(tmp) / "recipe.json"
            recipe_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            env = dict(os.environ, TCR_PYTHON=sys.executable)
            try:
                proc = subprocess.run([node, str(cli), "prepare-recipe", str(recipe_path), str(dest)],
                                      cwd=str(repo_dir), env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                                      timeout=1800, check=False,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("Dataset Balance preparation timed out; no training was activated.") from exc
        if proc.returncode:
            raise RuntimeError("Dataset Balance preparation failed: " + proc.stdout[-4000:].strip())
        ready_bytes = (dest / "READY.json").read_bytes()
        ready = json.loads(ready_bytes)
        manifest_bytes = (dest / "tcr" / "manifest.json").read_bytes()
        manifest = json.loads(manifest_bytes)
        if (ready.get("schema") != "tcr-ready-v1" or
                hashlib.sha256(manifest_bytes).hexdigest() != ready.get("manifestSha256")):
            raise RuntimeError("Prepared export metadata failed verification.")
        return {"ok": True, "source": str(source), "root": str(dest), "train": str(dest / "train"),
                "readySha256": hashlib.sha256(ready_bytes).hexdigest(),
                "baseline": manifest["baseline"], "added": manifest["added"], "epochs": manifest["epochs"]}
    finally:
        _lock.release()
