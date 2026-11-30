"""Diagnostic-only exact byte fingerprints; never store full tensors in the report."""
def factor_hashes(net, optimizer, *, gradients):
    from fizgig.families.lora import TRAINABLE
    from fizgig.web.optimizer_match import input_hash
    out = {}
    for name, wrapped in sorted(net.wrapped.items()):
        if TRAINABLE not in wrapped.adapters:
            continue
        a,b = (module.weight for module in wrapped.adapters[TRAINABLE])
        row = {"weights":input_hash(a,b,float(wrapped.scales[TRAINABLE])),
               "state":input_hash(optimizer.state.get(a,{}),optimizer.state.get(b,{}))}
        if gradients:
            row["gradients"] = input_hash(a.grad,b.grad)
        out[name] = row
    if not out:
        raise RuntimeError("No diagnostic LoRA factors")
    return out


def compare_runs(runs):
    """Report first differing stage without declaring differing trajectories unsafe."""
    if not runs:
        return []
    out = []
    for ref,other in ((a,b) for i,a in enumerate(runs) for b in runs[i+1:]):
        result = {"reference":ref["case"],"case":other["case"],
                  "complete":ref.get("status")==other.get("status")=="diagnostic_complete",
                  "updates":[]}
        for a,b in zip(ref.get("steps",[]),other.get("steps",[])):
            if a.get("update") != b.get("update") or not a.get("trajectory") or not b.get("trajectory"):
                break
            x,y=a["trajectory"],b["trajectory"]
            def differing(left,right):
                return sorted(k for k in left.keys() | right.keys() if left.get(k)!=right.get(k))
            before={k:differing({n:r.get(k) for n,r in x["before"].items()},
                                {n:r.get(k) for n,r in y["before"].items()})
                    for k in ("weights","state","gradients")}
            after={k:differing({n:r.get(k) for n,r in x["after"].items()},
                               {n:r.get(k) for n,r in y["after"].items()})
                   for k in ("weights","state")}
            replay=x["replay"],y["replay"]
            row={"update":a["update"],"inputs_match":a.get("input_hash")==b.get("input_hash"),
                 "conditioning_match":replay[0]["conditioning"]==replay[1]["conditioning"],
                 "forward_blocks":differing(replay[0]["forward"],replay[1]["forward"]),
                 "readout_match":replay[0]["readout"]==replay[1]["readout"],
                 "backward_blocks":differing(replay[0]["backward"],replay[1]["backward"]),
                 "before":before,"after":after}
            result["updates"].append(row)
        for row in result["updates"]:
            if (not row["inputs_match"] or not row["conditioning_match"] or row["forward_blocks"]
                    or not row["readout_match"] or row["backward_blocks"]
                    or any(row["before"].values()) or any(row["after"].values())):
                result["first_difference"] = row
                break
        out.append(result)
    return out
