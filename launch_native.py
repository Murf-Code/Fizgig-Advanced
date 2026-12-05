"""Native launcher bootstrap. No torch imports; delegates server ownership to Fizgig."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / 'src/fizgig/web/static'
MODES = ('desktop', 'browser', 'headless')


def default_mode():
    try:
        data = Path(os.environ.get('FIZGIG_USER_DATA') or ROOT / 'user_data')
        mode = json.loads((data / 'prefs.json').read_text(encoding='utf-8')).get('launch_mode')
        return mode if mode in MODES else 'desktop'
    except (OSError, ValueError, AttributeError):
        return 'desktop'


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


def splash(proc, ready):
    """Best effort. The child keeps running if Tk/display is unavailable or the splash is dismissed."""
    try:
        import tkinter as tk
        import tkinter.font as tkfont
        data = json.loads((STATIC / 'pigeon-frames.json').read_text(encoding='utf-8'))
        window = tk.Tk()
    except Exception:
        return
    try:
        window.title('Starting Fizgig Advanced')
        window.configure(bg='#0e0d11')
        window.resizable(False, False)
        window.geometry('430x475+%d+%d' % (max(0, (window.winfo_screenwidth()-430)//2), max(0, (window.winfo_screenheight()-475)//2)))
        font = tkfont.Font(family='Consolas' if os.name == 'nt' else 'DejaVu Sans Mono', size=-10)
        canvas = tk.Canvas(window, width=410, height=400, bg='#0e0d11', highlightthickness=0)
        canvas.pack(pady=(15,0))
        tk.Label(window, text='Starting Fizgig Advanced...', bg='#0e0d11', fg='#c7bfcf', font=('TkDefaultFont', 11)).pack(pady=8)
        frames = data['frames']; palette = data['palette']; cw = font.measure('0'); rh = font.metrics('linespace')
        # Fit the original character grid without changing its proportions.
        rh = min(rh, 10); x0 = (410-cw*data['cols'])/2; y0 = (400-rh*data['rows'])/2
        cells = [[canvas.create_text(x0+c*cw, y0+r*rh, anchor='nw', font=font, text='') for c in range(data['cols'])] for r in range(data['rows'])]
        start = time.monotonic()
        def tick():
            if ready.exists() or proc.poll() is not None or time.monotonic()-start > 150:
                window.destroy(); return
            frame = frames[int((time.monotonic()-start)*1000/data['duration_ms']) % len(frames)]
            for r, row in enumerate(frame['text']):
                for c, ch in enumerate(row):
                    canvas.itemconfigure(cells[r][c], text=ch if ch != ' ' else '', fill=palette[frame['colors'][r][c]])
            window.after(data['duration_ms'], tick)
        tick(); window.mainloop()
    except Exception:
        try: window.destroy()
        except Exception: pass


def main():
    if sys.argv[1:] == ['--prepared'] and 'FIZGIG_NATIVE_ARGS' in os.environ:
        return prepared()
    parser = argparse.ArgumentParser(description='Fizgig Advanced native launcher')
    group = parser.add_mutually_exclusive_group()
    for mode in MODES:
        group.add_argument('--'+mode, dest='mode', action='store_const', const=mode)
    parser.add_argument('--no-splash', action='store_true')
    args, extra = parser.parse_known_args()
    mode = args.mode or default_mode()
    if mode == 'desktop' and extra:
        parser.error('Server options require --browser or --headless')
    env = dict(os.environ)
    env.pop('FIZGIG_SPLASH_READY', None)
    cmd = command(mode, extra)
    if is_rocm():
        env['FIZGIG_NATIVE_ARGS'] = json.dumps([mode, extra])
        if os.name == 'nt':
            cmd = [os.environ.get('COMSPEC', 'cmd.exe'), '/d', '/c', 'Launch Fizgig AMD.bat']
        else:
            cmd = ['bash', str(ROOT / 'launch_fizgig_amd.sh')]
    if mode == 'headless':
        if os.name != 'nt':
            os.execvpe(cmd[0], cmd, env)
        return subprocess.call(cmd, cwd=ROOT, env=env, creationflags=subprocess.CREATE_NEW_CONSOLE)
    data_dir = ROOT / 'user_data'; data_dir.mkdir(exist_ok=True)
    log = data_dir / 'native-launch.log'
    with tempfile.TemporaryDirectory(prefix='fizgig-start-') as tmp:
        ready = Path(tmp) / 'ready'
        # Desktop draws its own splash inside the real WebView; no separate Tk window.
        external_splash = mode == 'browser' and not args.no_splash
        if external_splash:
            env['FIZGIG_SPLASH_READY'] = str(ready)
        flags = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {'start_new_session': True}
        with log.open('ab') as output:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=output, stderr=output, **flags)
        if external_splash:
            splash(proc, ready)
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
