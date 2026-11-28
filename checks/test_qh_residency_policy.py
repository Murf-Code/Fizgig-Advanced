"""Pure scheduling regression checks; no CUDA or model checkpoint required."""
import importlib.util
from pathlib import Path

spec=importlib.util.spec_from_file_location(
    "qh_fit_queue",Path(__file__).resolve().parents[1]/"scripts/research/krea2_littlebit/fit_queue.py")
fit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(fit)

GPU={"name":"NVIDIA GeForce RTX 4070 Ti","total_mib":12282}

def test_heavy_4070ti_measured_priors():
    for case,start in (("stock",16),("q6-had",12)):
        schedule,policy=fit.qh_schedule(case,GPU)
        assert schedule==tuple(n for n in fit.SWAP_STEPS if n>=start)
        assert policy["skipped_lower_counts"]==[n for n in fit.SWAP_STEPS if n<start]
        assert policy["start_swaps"]==start
        assert "not a proven minimum" in policy["reason"]

def test_small_codecs_and_other_devices_start_resident():
    for case in ("qh2","qh3","qh-mix25","q4-had"):
        assert fit.qh_schedule(case,GPU)[0]==fit.SWAP_STEPS
    for case in ("stock","q6-had"):
        for gpu in (None,{"name":"NVIDIA GeForce RTX 3090","total_mib":24576},
                    {"name":GPU["name"],"total_mib":8192}):
            assert fit.qh_schedule(case,gpu)[0]==fit.SWAP_STEPS
