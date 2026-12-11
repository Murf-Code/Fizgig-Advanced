"""Native launcher bootstrap. No torch imports; delegates server ownership to Fizgig."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODES = ('desktop', 'browser', 'headless')
_profile = None


def _profile_mark(phase):
    if _profile is not None:
        _profile.mark(phase)


def launcher_prefs():
    try:
        data = Path(os.environ.get('FIZGIG_USER_DATA') or ROOT / 'user_data')
        prefs = json.loads((data / 'prefs.json').read_text(encoding='utf-8'))
        return prefs if isinstance(prefs, dict) else {}
    except (OSError, ValueError):
        return {}


def default_mode(prefs=None):
    mode = (launcher_prefs() if prefs is None else prefs).get('launch_mode')
    return mode if mode in MODES else 'desktop'


def command(mode, extra):
    exe = Path(sys.executable)
    if os.name == 'nt':
        exe = exe.with_name('pythonw.exe' if mode == 'desktop' else 'python.exe')
    return [str(exe), str(ROOT / 'fizgig.py')] + ([] if mode == 'desktop' else ['--web'] + (['--open'] if mode == 'browser' else [])) + extra


def is_rocm():
    # Check the installed package, not a potentially stale config from an old venv.
    from importlib.util import find_spec
    spec = find_spec('torch')
    if spec and spec.origin:
        try:
            import re
            version = Path(spec.origin).with_name('version.py').read_text(encoding='utf-8')
            return bool(re.search(r"^hip\s*(?::[^=\n]+)?\s*=\s*['\"]", version, re.M))
        except OSError:
            pass
    return False


def prepared():
    mode, extra = json.loads(os.environ.pop('FIZGIG_NATIVE_ARGS'))
    cmd = command(mode, extra)
    if os.name != 'nt':
        os.execv(cmd[0], cmd)
    return subprocess.call(cmd, cwd=ROOT)


def main():
    if sys.argv[1:] == ['--prepared'] and 'FIZGIG_NATIVE_ARGS' in os.environ:
        return prepared()
    global _profile
    if os.environ.get("FIZGIG_STARTUP_PROFILE") == "1":
        # Load the standalone stdlib profiler without importing Fizgig's ROCm
        # initialization before the native launcher selects its GPU backend.
        import importlib.util
        spec = importlib.util.spec_from_file_location("_native_startup_profile", ROOT / "src/fizgig/startup_profile.py")
        _profile = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_profile)
        _profile.mark("launcher.entry")
    parser = argparse.ArgumentParser(description='Fizgig Advanced native launcher')
    group = parser.add_mutually_exclusive_group()
    for mode in MODES:
        group.add_argument('--'+mode, dest='mode', action='store_const', const=mode)
    # Compatibility with existing shortcuts; there is no separate splash now.
    parser.add_argument('--no-splash', action='store_true', help=argparse.SUPPRESS)
    args, extra = parser.parse_known_args()
    prefs = launcher_prefs()
    mode = args.mode or default_mode(prefs)
    _profile_mark("launcher.preferences-read")
    if mode == 'desktop' and extra:
        parser.error('Server options require --browser or --headless')
    env = dict(os.environ)
    env.pop('FIZGIG_SPLASH_READY', None)
    env.pop('FIZGIG_PARALLEL_WEBVIEW', None)
    cmd = command(mode, extra)
    rocm = is_rocm()
    _profile_mark("launcher.backend-detected")
    if rocm:
        env['FIZGIG_NATIVE_ARGS'] = json.dumps([mode, extra])
        if os.name == 'nt':
            cmd = [os.environ.get('COMSPEC', 'cmd.exe'), '/d', '/c', 'Launch Fizgig AMD.bat']
        else:
            cmd = ['bash', str(ROOT / 'launch_fizgig_amd.sh')]
    if mode == 'headless':
        if _profile is not None:
            _profile.mark("launcher.headless-exec")
            _profile.flush()
        if os.name != 'nt':
            os.execvpe(cmd[0], cmd, env)
        return subprocess.call(cmd, cwd=ROOT, env=env, creationflags=subprocess.CREATE_NEW_CONSOLE)
    data_dir = ROOT / 'user_data'; data_dir.mkdir(exist_ok=True)
    log = data_dir / 'native-launch.log'
    flags = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {'start_new_session': True}
    with log.open('ab') as output:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=output, stderr=output, **flags)
    _profile_mark("launcher.child-launched")
    if _profile is not None:
        _profile.flush()
    if proc.poll() not in (None, 0):
        raise RuntimeError('Fizgig could not start. See '+str(log))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        if os.name == 'nt':
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, str(exc), 'Fizgig Advanced', 0x10)
        else:
            print(str(exc), file=sys.stderr)
        sys.exit(1)
