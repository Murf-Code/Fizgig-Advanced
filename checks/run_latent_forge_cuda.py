"""Run CUDA-only Latent Forge qualification and retain evidence locally."""
from datetime import datetime
from pathlib import Path
import importlib.util
import os
import subprocess
import sys
import xml.etree.ElementTree as ET


def main():
    root=Path(__file__).resolve().parents[1]
    logs=root/"user_data"/"logs"
    logs.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
    log=logs/f"latent_forge_cuda_{stamp}.log"
    xml=logs/f"latent_forge_cuda_{stamp}.xml"
    with log.open("w",encoding="utf-8",errors="replace") as f:
        def emit(message):
            print(message,flush=True)
            f.write(message+"\n")
            f.flush()
        emit("Latent Forge CUDA transfer qualification — miniature models only")
        emit(f"Log: {log}")
        if importlib.util.find_spec("pytest") is None:
            emit("BLOCKED: pytest is not installed in this Fizgig Python environment.")
            emit("Install the repository's test dependencies (checks/requirements.txt) into the venv.")
            return 2
        try:
            import torch
            if not torch.cuda.is_available():
                emit("BLOCKED: no usable CUDA device. CPU/skipped tests do not qualify CUDA transfers.")
                return 2
            emit(f"PyTorch {torch.__version__}; CUDA {torch.version.cuda}; GPU {torch.cuda.get_device_name()}")
        except Exception as exc:
            emit(f"BLOCKED: CUDA initialization failed: {exc}")
            return 2
        if os.environ.get("CUDA_LAUNCH_BLOCKING","0")=="1":
            emit("BLOCKED: CUDA_LAUNCH_BLOCKING=1 would mask asynchronous scheduling defects.")
            return 2
        env=dict(os.environ,PYTHONUNBUFFERED="1",PYTHONIOENCODING="utf-8")
        args=[sys.executable,"-m","pytest","-q","-s","-ra",
              "checks/test_latent_forge_cuda_transfer.py",f"--junitxml={xml}"]
        with subprocess.Popen(args,cwd=root,env=env,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True,encoding="utf-8",
                              errors="replace") as proc:
            for line in proc.stdout:
                emit(line.rstrip("\r\n"))
            rc=proc.wait()
        try:
            report=ET.parse(xml).getroot()
            cases=list(report.iter("testcase"))
            passed=sum(not any(c.find(tag) is not None for tag in ("skipped","failure","error")) for c in cases)
            emit(f"Hardware qualification: {passed}/{len(cases)} cases passed.")
            if rc or len(cases)!=10 or passed!=10:
                emit("NOT QUALIFIED: incomplete, skipped or failed CUDA cases.")
                return rc or 1
        except (OSError,ET.ParseError) as exc:
            emit(f"NOT QUALIFIED: missing/invalid results: {exc}")
            return rc or 1
        emit("PASS: all ten CUDA transfer cases executed successfully on this device.")
        emit("This does not qualify full-size models, INT8/INT4, or production VRAM.")
        return 0


if __name__=="__main__":
    raise SystemExit(main())
