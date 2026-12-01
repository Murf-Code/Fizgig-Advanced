"""Compare a resumed Selective trace segment with an uninterrupted control log."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from fizgig.training.selective_resume_trace import MARKER, VERSION

REQUIRED={"version","update","input","backend","active","probe","pre_gradients",
          "group_lr_decay","inactive_unchanged","raw","optimizer","ema","private_rng",
          "selector","next_active","scores","scheduler"}

def read_trace(path):
    rows={}
    for line in Path(path).read_text(encoding="utf-8",errors="replace").splitlines():
        if MARKER not in line:
            continue
        payload=line.split(MARKER,1)[1].strip()
        if not payload.startswith("{"):
            continue
        r=json.loads(payload)
        step=r.get("update")
        if (not REQUIRED<=set(r) or type(step) is not int or step<=0 or step in rows
                or r["version"]!=VERSION or r["inactive_unchanged"] is not True
                or (r["probe"] and not r.get("anchors"))):
            raise ValueError(f"Malformed or duplicate trace row in {path}: {step}")
        rows[step]=r
    if not rows or list(rows)!=list(range(min(rows),max(rows)+1)):
        raise ValueError(f"Missing or noncontiguous update trace in {path}")
    return rows

def compare(control,resumed):
    c,r=read_trace(control),read_trace(resumed)
    start,end=min(r),max(r)
    if min(c)!=1 or start<=1 or not set(r)<=set(c):
        raise ValueError("Expected a complete fresh control and a contained resumed segment starting after update 1")
    mismatches=[]
    for step,row in r.items():
        expected=c[step]
        fields=sorted(k for k in expected.keys()|row.keys()
                      if k not in expected or k not in row or expected[k]!=row[k])
        if fields: mismatches.append({"update":step,"fields":fields})
    return {"start":start,"end":end,"compared_updates":len(r),"trace_match":not mismatches,
            "first_mismatch":mismatches[0] if mismatches else None,
            "mismatched_updates":len(mismatches),"probe_compared":any(x["probe"] for x in r.values()),
            "suspension_compared":any(len(x["active"])<len(x["scores"]) for x in r.values()),
            "reactivation_compared":any(set(x["active"])-set(c[i-1]["active"]) for i,x in r.items()),
            "note":"Only logged optimizer boundaries are compared; verify sealed checkpoints separately."}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("control_log")
    p.add_argument("resumed_log")
    a=p.parse_args()
    result=compare(a.control_log,a.resumed_log)
    print(json.dumps(result,indent=2))
    return 0 if result["trace_match"] else 1

if __name__=="__main__":
    raise SystemExit(main())
