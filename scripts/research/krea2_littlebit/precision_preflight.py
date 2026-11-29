"""Reduced synthetic numerical gate before the real paired training queue."""
import argparse
import gc
from pathlib import Path
import sys
import torch
from cuda_equivalence import run,compare_runs,decide
from fit_queue import atomic_json
from precision_muon import precision_mode

def summary(rows):
    flat=[v for row in rows for v in row.values()]
    return {"comparisons":len(flat),"bitwise":sum(v["bitwise"] for v in flat),
            "max_relative_l2":max(v["relative_l2"] for v in flat),
            "max_absolute_l2":max(v["absolute_l2"] for v in flat)}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    sys.path.insert(0,str(a.repo/"src"))
    if a.out.exists(): ap.error("fresh output required")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available(): ap.error("CUDA required")
    torch.set_num_threads(4)
    report={"status":"running","scope":"reduced random Krea2, width256, rank4 LoRA, Q4 group64 or rank64 binary, two updates",
            "device":torch.cuda.get_device_name(),"torch":torch.__version__,"arms":{}}
    try:
        for name in ("q4-had","littlebit","littlebit2"):
            for mode in ("native","fp32"):
                label=name+"/"+mode
                print("[Precision preflight]",label,flush=True)
                with precision_mode(mode=="fp32"):
                    def trial(swaps):
                        rec=run(swaps,name,False,256,binary_rank=0 if name=="q4-had" else 64)
                        gc.collect()
                        torch.cuda.empty_cache()
                        return rec
                    base=trial(0)
                    repeated=trial(0)
                    swapped=trial(22)
                rep=compare_runs(repeated,base); sw=compare_runs(swapped,base)
                failures=decide(rep,sw)
                report["arms"][label]={"resident_repeat":summary(rep),"swapped":summary(sw),"failures":failures,
                                        "status":"failed" if failures else "passed"}
                del base,repeated,swapped,rep,sw
                atomic_json(a.out,report)
        report["status"]="passed" if all(r["status"]=="passed" for r in report["arms"].values()) else "failed"
    except Exception as e:
        report.update(status="error",error=str(e))
        raise
    finally:
        atomic_json(a.out,report)
    return int(report["status"]!="passed")

if __name__=="__main__":
    sys.exit(main())
