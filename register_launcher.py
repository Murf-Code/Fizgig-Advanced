"""Register the bundled native launcher for this user without administrator access."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    if os.name == "nt":
        exe = ROOT / "Fizgig.exe"
        if not exe.is_file():
            return
        # Use the icon embedded in the launcher, just as Explorer and taskbar pins do.
        env = dict(os.environ, FIZGIG_LAUNCH_EXE=str(exe), FIZGIG_LAUNCH_ICON=str(exe) + ",0", FIZGIG_LAUNCH_DIR=str(ROOT))
        script = "$s=New-Object -ComObject WScript.Shell; $p=Join-Path ([Environment]::GetFolderPath('Programs')) 'Fizgig Advanced.lnk'; $l=$s.CreateShortcut($p); $l.TargetPath=$env:FIZGIG_LAUNCH_EXE; $l.IconLocation=$env:FIZGIG_LAUNCH_ICON; $l.WorkingDirectory=$env:FIZGIG_LAUNCH_DIR; $l.Save()"
        subprocess.run(["powershell.exe","-NoProfile","-NonInteractive","-Command",script], env=env, check=True)
        # Use the real Start menu folder, including redirected user profiles.
        script = "[Environment]::GetFolderPath('Programs')"
        programs = subprocess.check_output(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                                           text=True).strip()
        sys.path.insert(0, str(ROOT / "src"))
        from fizgig.web.windows_taskbar import set_shortcut_identity
        set_shortcut_identity(Path(programs) / "Fizgig Advanced.lnk")
    elif sys.platform.startswith("linux"):
        import platform
        exe = ROOT / "fizgig"
        if not exe.is_file() or platform.machine().lower() not in ("x86_64","amd64"):
            print("Native launcher is x64; use the shell launcher or build native/build.sh.")
            return
        exe.chmod(exe.stat().st_mode | 0o111)
        apps = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "applications"
        apps.mkdir(parents=True, exist_ok=True)
        def quote(path):
            s = str(path).replace("\\", "\\\\").replace('"','\\"').replace('$','\\$').replace('`','\\`').replace('%','%%')
            return '"' + s + '"'
        icon = ROOT / "src/fizgig/web/static/icon.png"
        (apps / "fizgig-advanced.desktop").write_text(
            "[Desktop Entry]\nType=Application\nName=Fizgig Advanced\nExec=" + quote(exe) +
            "\nIcon=" + str(icon) + "\nTerminal=false\nCategories=Graphics;\n", encoding="utf-8")
    else:
        return
    print("Fizgig Advanced native launcher registered.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("Optional native launcher registration failed:", exc)
