"""Pure scheduling regression checks; no CUDA or model checkpoint required."""
import importlib.util
from pathlib import Path

spec=importlib.util.spec_from_file_location(
    "qh_fit_queue",Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit/fit_queue.py")
fit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(fit)

GPU={"name":"NVIDIA GeForce RTX 4070 Ti","total_mib":12282}

def test_4070ti_conservative_headroom():
    for case,start in (("stock",22),("q6-had",20),("q4-had",12),
                       ("qh3",8),("qh-mix25",4),("qh2",4)):
        schedule,policy=fit.qh_schedule(case,GPU)
        assert schedule==tuple(n for n in fit.SWAP_STEPS if n>=start)
        assert policy["skipped_lower_counts"]==[n for n in fit.SWAP_STEPS if n<start]
        assert policy["start_swaps"]==start
        assert policy["name"]=="qh-headroom-v2"
        assert "not measured optimal counts" in policy["reason"]

def test_other_devices_start_resident():
    for case in ("stock","q6-had","qh2","qh3","qh-mix25","q4-had"):
        for gpu in (None,{"name":"NVIDIA GeForce RTX 3090","total_mib":24576},
                    {"name":GPU["name"],"total_mib":8192}):
            assert fit.qh_schedule(case,gpu)[0]==fit.SWAP_STEPS
