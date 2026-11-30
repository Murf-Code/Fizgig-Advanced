"""Compare both Astra formulations on identical real-probe inputs.

Reference alone controls training; independent shadow EMA never modifies it.
"""
import math
import time
import torch
from fizgig.training.selective_effective_score import pair_terms as reference, block_score
from fizgig.training.selective_effective_fast import pair_terms as candidate


def advance(old, scores, decay):
    values = [None if i not in scores else scores[i] if v is None else
              decay*v+(1.-decay)*scores[i] for i,v in enumerate(old)]
    active = [i for i,v in enumerate(values) if v is None or v>0.]
    if not active:
        known = [(v,i) for i,v in enumerate(values) if v is not None]
        active = [max(known)[1]] if known else list(range(len(values)))
    return values, active


def guarded_decision(old, reference_blocks, candidate_blocks, decay, *, tolerance=1e-9):
    """Shadow-only policy comparison using the authoritative reference EMA history.

    Reference terms are already available in shadow mode. Substitute them for
    ambiguous score/observability decisions, including an all-uphill tie.
    This tolerance is a diagnostic, not a proven bound on arbitrary inputs.
    """
    refs = {i: b["score"] for i, b in reference_blocks.items() if b["score"] is not None}
    candidates = {i: b["score"] for i, b in candidate_blocks.items() if b["score"] is not None}
    fallback = set()
    for i in range(len(old)):
        r, c = reference_blocks.get(i, {}), candidate_blocks.get(i, {})
        rv, cv = r.get("score"), c.get("score")
        obs = c.get("observability")
        ema = cv if old[i] is None or cv is None else decay*old[i]+(1.-decay)*cv
        if ((rv is None) != (cv is None) or r.get("reason") != c.get("reason")
                or (obs is not None and abs(obs-1e-12) <= tolerance)
                or (cv is not None and (abs(cv) <= tolerance or abs(ema) <= tolerance))):
            fallback.add(i)
    def substitute():
        for i in fallback:
            if i in refs:
                candidates[i] = refs[i]
            else:
                candidates.pop(i, None)
    substitute()
    values, active = advance(old, candidates, decay)
    if values and all(v is not None and v <= 0. for v in values):
        ranked = sorted(((v, i) for i,v in enumerate(values)), reverse=True)
        if len(ranked) > 1 and ranked[0][0] - ranked[1][0] <= 2*tolerance:
            fallback.update(i for _,i in ranked)
            substitute()
            values, active = advance(old, candidates, decay)
    return values, active, sorted(fallback)


class ProbeAudit:
    def __init__(self, step):
        self.step=step
        self.metrics={}
        self.seconds=[0.,0.]
        self.pairs=0
        self.pair_mismatches=0
        self.invalid_pairs=0
        self.blocks={}
        self.max_term_relative_error=0.

    def pair(self,args):
        out=[None,None]
        # Alternate order between pairs and probes to reduce warm-cache bias.
        order=(0,1) if (self.pairs+self.step//8)%2==0 else (1,0)
        for j in order:
            start=time.perf_counter()
            try:
                out[j]=reference(*args) if j==0 else candidate(*args,metrics=self.metrics)
            except torch.linalg.LinAlgError:
                pass
            finally:
                self.seconds[j]+=time.perf_counter()-start
        self.pairs+=1
        a,b=out
        if a is None or b is None:
            self.invalid_pairs+=1
            self.pair_mismatches+=int((a is None)!=(b is None))
        else:
            match=a["compatible"]==b["compatible"]
            for key in ("dot","d2","z2","p2","consistency_error"):
                x,y=a[key],b[key]
                self.max_term_relative_error=max(self.max_term_relative_error,
                    abs(x-y)/max(abs(x),abs(y),1e-12))
                match=match and math.isclose(x,y,rel_tol=1e-7,abs_tol=1e-12)
            self.pair_mismatches+=int(not match)
        return tuple(out)

    def missing(self,index):
        self.blocks[index]={"reference":None,"candidate":None,"matched":True,"missing":True}

    def block(self,index,original,terms):
        fast=block_score(terms)
        if fast["observability"] is not None and fast["observability"]<=1e-12:
            fast.update(score=None,reason="unobservable_displacement")
        x,y=original["score"],fast["score"]
        match=original["reason"]==fast["reason"] and (x is None)==(y is None)
        if x is not None and y is not None:
            match=match and abs(x-y)<=1e-9 and (x>0)==(y>0)
        u,v=original["observability"],fast["observability"]
        match=match and (u is None)==(v is None)
        if u is not None and v is not None:
            match=match and abs(u-v)<=1e-8
        self.blocks[index]={"reference":original,"candidate":fast,"matched":match,"missing":False}

    def finish(self,original_ema,shadow_ema,decay,elapsed):
        refs={i:b["reference"]["score"] for i,b in self.blocks.items()
              if b["reference"] is not None and b["reference"]["score"] is not None}
        fast={i:b["candidate"]["score"] for i,b in self.blocks.items()
              if b["candidate"] is not None and b["candidate"]["score"] is not None}
        re,ra=advance(original_ema,refs,decay)
        fe,fa=advance([None]*len(original_ema) if shadow_ema is None else shadow_ema,fast,decay)
        rb={i:b["reference"] for i,b in self.blocks.items() if b["reference"] is not None}
        cb={i:b["candidate"] for i,b in self.blocks.items() if b["candidate"] is not None}
        guarded_ema, guarded_active, block_fallbacks = guarded_decision(original_ema,rb,cb,decay)
        shared=max(0.,elapsed-sum(self.seconds))
        return {"step":self.step,"pairs":self.pairs,"fallbacks":self.metrics.get("fallbacks",0),
                "invalid_pairs":self.invalid_pairs,"pair_mismatches":self.pair_mismatches,
                "max_term_relative_error":self.max_term_relative_error,
                "reference_pair_seconds":self.seconds[0],"candidate_pair_seconds":self.seconds[1],
                "shared_and_audit_seconds":shared,"observed_dual_seconds":elapsed,
                "reference_ema":re,"candidate_ema":fe,"reference_active":ra,"candidate_active":fa,
                "mask_match":ra==fa,"guarded_mask_match":ra==guarded_active,
                "guarded_ema":guarded_ema,"guarded_active":guarded_active,
                "block_reference_fallbacks":block_fallbacks,
                "valid_reference_blocks":len(refs),"valid_candidate_blocks":len(fast),
                "blocks":self.blocks},fe


def summarize(rows,status):
    probes=[r["selective_probe"]["speed_shadow"] for r in rows
            if r.get("selective_probe",{}).get("speed_shadow")]
    ref=sum(p["reference_pair_seconds"] for p in probes)
    fast=sum(p["candidate_pair_seconds"] for p in probes)
    shared=sum(p["shared_and_audit_seconds"] for p in probes)
    complete=status=="measured" and len(rows)==26 and [p["step"] for p in probes]==[8,16,24]
    parity=bool(probes) and all(p["pairs"]==224 and len(p["blocks"])==28
        and p["valid_reference_blocks"]>0 and not p["invalid_pairs"] and not p["pair_mismatches"]
        and p["mask_match"] and all(b["matched"] and not b["missing"] for b in p["blocks"].values())
        for p in probes)
    return {"status":("passed" if parity else "review_required") if complete else "incomplete",
            "probe_count":len(probes),"pairs":sum(p["pairs"] for p in probes),
            "fallbacks":sum(p["fallbacks"] for p in probes),
            "reference_pair_seconds":ref,"candidate_pair_seconds":fast,
            "pair_speedup":ref/fast if fast>0 else None,
            "estimated_reference_probe_seconds":ref+shared,
            "estimated_candidate_probe_seconds":fast+shared,
            "estimated_probe_speedup":(ref+shared)/(fast+shared) if fast+shared>0 else None,
            "inactive_audit_passed":bool(rows) and all(r.get("inactive_state_unchanged") is True for r in rows),
            "note":"Estimated probe times include shared transfer and comparison overhead; not independently measured full-probe runtimes."}
