"""Exercise the Apple Silicon installer and launcher boundaries without installing packages."""
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

from packaging.requirements import Requirement
import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(os.name != "posix", reason="Mac launcher uses bash")
def test_first_launch_and_reopen(tmp_path):
    app = tmp_path / "Fizgig Advanced"
    app.mkdir()
    launcher = app / "Fizgig.command"
    launcher.write_bytes((ROOT / "Fizgig.command").read_bytes())
    # Simulate Finder launching in another working directory with a fresh install.
    for name, script in {
        "uname": "echo Darwin",
        "python3.12": """echo "$@" >> calls
mkdir -p venv/bin
touch venv/.mps-ready
cp "$TOOLS/runner" venv/bin/python""",
        "runner": 'echo "$@" >> calls',
    }.items():
        program = tmp_path / name
        program.write_text("#!/bin/bash\nset -e\n" + script + "\n")
        program.chmod(0o755)
    env = dict(os.environ, TOOLS=str(tmp_path), PATH=f"{tmp_path}:{os.environ['PATH']}")
    for args in (["--check"], ["--validate", "--checkpoint", "sdxl.safetensors"],
                 ["--validate", "--family", "anima"], ["--anima-root", str(app), "--port", "8082"]):
        subprocess.run(["bash", str(launcher), *args], env=env, cwd=tmp_path, check=True)
    assert (app / "calls").read_text().splitlines() == [
        "install_fizgig.py", "checks/macos_sdxl_smoke.py",
        "checks/macos_e2e.py --checkpoint sdxl.safetensors", "checks/macos_e2e.py --family anima",
        "fizgig.py --web --open --port 8082"]


@pytest.fixture
def mac(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    import install_fizgig
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(install_fizgig.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(install_fizgig.platform, "mac_ver", lambda: ("14.0", (), "arm64"))
    return install_fizgig


def test_requirements_for_mac_and_cuda(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT))
    import uv_install_deps as deps
    commands = []
    requirements = set()

    def capture(cmd, **kwargs):
        commands.append(cmd)
        if "-r" in cmd:
            lines = Path(cmd[-1]).read_text(encoding="utf-8").splitlines()
            for line in lines:
                spec = line.partition("#")[0].strip()
                if spec:
                    req = Requirement(spec)
                    if not req.marker or req.marker.evaluate({"sys_platform": sys.platform}):
                        requirements.add(req.name)

    monkeypatch.setattr(deps, "_link_mode_args", lambda *_: [])
    monkeypatch.setattr(deps.subprocess, "run", capture)
    monkeypatch.setattr(sys, "platform", "darwin")
    assert deps.install_requirements(ROOT / "requirements.txt", tmp_path)
    assert len(commands) == 1 and "--extra-index-url" not in commands[0]
    assert "--only-binary" in commands[0]
    assert {"torch", "torchvision", "diffusers", "transformers", "opencv-python"} <= requirements
    excluded = {"bitsandbytes", "comfy-kitchen", "nvidia-ml-py", "hqq", "pywebview"}
    assert not (excluded | {"triton-windows"}) & requirements

    commands.clear()
    requirements.clear()
    monkeypatch.setattr(sys, "platform", "linux")
    assert deps.install_requirements(ROOT / "requirements.txt", tmp_path)
    assert len(commands) == 2 and "--extra-index-url" in commands[0]
    assert excluded <= requirements


def test_unsupported_mac_exits_before_creating_venv(mac, monkeypatch):
    monkeypatch.setattr(mac, "create_venv", lambda: pytest.fail("created a venv"))
    monkeypatch.setattr(mac.platform, "mac_ver", lambda: ("13.7", (), "arm64"))
    with pytest.raises(SystemExit, match="macOS 14"):
        mac.main()
    monkeypatch.setattr(mac.platform, "machine", lambda: "x86_64")
    with pytest.raises(SystemExit, match="Rosetta"):
        mac.main()


def test_incompatible_venv_stops_before_pip(mac, monkeypatch):
    monkeypatch.setattr(mac, "get_python_path", lambda: Path(sys.executable))
    monkeypatch.setattr(mac.subprocess, "call", lambda *_: 1)
    monkeypatch.setattr(mac.subprocess, "run", lambda *args, **kwargs: pytest.fail("called pip"))
    assert not mac.install_dependencies()


def test_mac_install_checks_metal(mac, monkeypatch, tmp_path):
    monkeypatch.setattr(mac, "SCRIPT_DIR", tmp_path)
    monkeypatch.setattr(mac, "VENV_DIR", tmp_path / "venv")
    mac.VENV_DIR.mkdir()
    monkeypatch.setattr(mac, "check_not_conda", lambda: True)
    monkeypatch.setattr(mac, "check_python_version", lambda: True)
    monkeypatch.setattr(mac, "create_venv", lambda: True)
    monkeypatch.setattr(mac, "install_dependencies", lambda: True)
    monkeypatch.setattr(mac, "verify_cuda", lambda: pytest.fail("called CUDA probe"))
    monkeypatch.setattr(mac.subprocess, "call", lambda *args: 1)
    with pytest.raises(SystemExit, match="Metal test failed"):
        mac.main()

    assert not (mac.VENV_DIR / ".mps-ready").exists()
    launchers = [tmp_path / name for name in ("Fizgig.command", "launch_fizgig.sh", "launch_fizgig_browser.sh", "update_fizgig.sh")]
    for script in launchers:
        script.touch()
    calls = []
    monkeypatch.setattr(mac.subprocess, "call", lambda cmd: calls.append(cmd))
    mac.main()
    assert len(calls) == 1 and calls[0][0] == str(mac.get_python_path())
    compile(calls[0][-1], "<MPS probe>", "exec")
    assert (mac.VENV_DIR / ".mps-ready").is_file()
    if os.name == "posix":
        assert all(script.stat().st_mode & 0o100 for script in launchers)


def test_mac_archive_update_needs_no_git(mac, monkeypatch, tmp_path):
    import update_fizgig
    monkeypatch.setattr(update_fizgig, "HERE", str(tmp_path))
    monkeypatch.setattr(update_fizgig, "run", lambda *_: pytest.fail("called Git or CUDA updater"))
    monkeypatch.setattr(mac, "install_macos", lambda: "refreshed")
    assert update_fizgig.main() == "refreshed"


@pytest.mark.parametrize("args, expected", [([], ["--web", "--open"]), (["--web"], ["--web"])])
def test_mac_launcher_prefers_browser(mac, monkeypatch, args, expected):
    monkeypatch.setattr(os, "environ", {})
    monkeypatch.setattr(sys, "argv", ["fizgig.py", *args])
    monkeypatch.setitem(sys.modules, "fizgig", SimpleNamespace(
        user_data=SimpleNamespace(migrate=lambda: None), startup_profile=SimpleNamespace(mark=lambda _: None)))
    monkeypatch.setitem(sys.modules, "fizgig.web.server", SimpleNamespace(main=lambda: sys.argv[1:]))
    launcher = runpy.run_path(str(ROOT / "fizgig.py"))
    assert launcher["main"]() == expected
    assert os.environ["FIZGIG_GPU_BACKEND"] == "mps"
    assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
