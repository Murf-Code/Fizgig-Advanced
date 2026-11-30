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


def guarded_candidate_decision(old, candidate_blocks, recompute_reference, decay, *, tolerance=1e-9):
    """Candidate-only ambiguity guard; calls the reference lazily by block.

    Shadow validation supplies cached reference blocks via the callback. In a
    future accelerated path the callback could recompute those blocks. Neither
    the reference values nor the reference decision are consulted to decide
    whether a block is ambiguous. The margin is empirical, not an error bound.
    """
    candidates = {}
    fallback = set()
    def use_reference(i):
        if i in fallback:
            return
        fallback.add(i)
        value = recompute_reference(i)
        score = None if value is None else value.get("score")
        if score is None:
            candidates.pop(i, None)
        elif not math.isfinite(score) or abs(score) > 1.:
            raise ValueError("Nonfinite or out-of-range reference block score")
        else:
            candidates[i] = score

    for i in range(len(old)):
        c = candidate_blocks.get(i)
        if c is None:
            # Missing input (as opposed to an evaluated unknown) has no usable
            # reference either; keep it active under advance().
            continue
        score, obs = c.get("score"), c.get("observability")
        if score is None or not math.isfinite(score) or abs(score) > 1.:
            use_reference(i)
            continue
        candidates[i] = score
        ema = score if old[i] is None else decay*old[i]+(1.-decay)*score
        dn, zn = c.get("displacement_norm"), c.get("projected_gradient_norm")
        # A near-threshold aggregate may flip known/unknown even when each pair
        # appears well-conditioned. The reference's signal norm cutoff is 1e-20.
        near_signal = any(x is not None and (not math.isfinite(x) or x <= 2e-20)
                          for x in (dn, zn))
        if (obs is None or not math.isfinite(obs) or obs <= 1e-12+tolerance
                or near_signal or abs(score) <= tolerance or abs(ema) <= tolerance):
            use_reference(i)

    values, active = advance(old, candidates, decay)
    if values and all(v is not None and v <= 0. for v in values):
        ranked = sorted(((v, i) for i,v in enumerate(values)), reverse=True)
        # In the all-uphill case, only the maximum EMA remains active. Resolve
        # all contenders in the margin (and repeat after recomputation).
        while len(ranked)>1 and ranked[0][0]-ranked[1][0] <= 2*tolerance:
            ambiguous = [i for v,i in ranked if ranked[0][0]-v <= 2*tolerance and i not in fallback]
            if not ambiguous:
                break
            for i in ambiguous:
                use_reference(i)
            values, active = advance(old, candidates, decay)
            if any(v is None or v > 0. for v in values):
                break
            ranked = sorted(((v,i) for i,v in enumerate(values)), reverse=True)
    return values, active, sorted(fallback)


def guarded_decision(old, reference_blocks, candidate_blocks, decay, *, tolerance=1e-9):
    """Audit wrapper: cached reference is exposed only through a lazy callback."""
    return guarded_candidate_decision(old,candidate_blocks,reference_blocks.get,decay,tolerance=tolerance)


def history_uncertainty(old, old_error, values, fallback, decay, *, tolerance=1e-9):
    """Empirical EMA error envelope, not a certified kernel error bound.

    A reference recomputation fixes only the current score. A prior approximate
    EMA can still cross zero or reverse an all-uphill tie. Flag those cases as
    unresolved even after current-block fallback; never hide them by substituting
    the reference history in an independent candidate trajectory.
    """
    exact=set(fallback)
    error=[]
    for i,v in enumerate(values):
        if v is None:
            error.append(0.)
        else:
            fresh=0. if i in exact else tolerance
            error.append(fresh if old[i] is None else decay*old_error[i]+(1.-decay)*fresh)
    unresolved={i for i,v in enumerate(values) if v is not None and error[i]>0. and abs(v)<=error[i]}
    if values and all(v is not None and v<=0. for v in values):
        _, winner=max((v,i) for i,v in enumerate(values))
        for i,v in enumerate(values):
            if i!=winner and error[i]+error[winner]>0. and values[winner]-v<=error[i]+error[winner]:
                unresolved.update((i,winner))
    return error, sorted(unresolved)


class ProbeAudit:
    def __init__(self, step):
        self.step=step
        self.metrics={}
        self.seconds=[0.,0.]
        self._block_seconds=[0.,0.]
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
                dt=time.perf_counter()-start
                self.seconds[j]+=dt
                self._block_seconds[j]+=dt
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
        self.blocks[index]={"reference":None,"candidate":None,"matched":True,"missing":True,
                            "reference_pair_seconds":0.,"candidate_pair_seconds":0.}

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
        self.blocks[index]={"reference":original,"candidate":fast,"matched":match,"missing":False,
                            "reference_pair_seconds":self._block_seconds[0],
                            "candidate_pair_seconds":self._block_seconds[1]}
        self._block_seconds=[0.,0.]

    def finish(self,original_ema,shadow_ema,decay,elapsed,*,guarded_history=None,guarded_error_history=None):
        refs={i:b["reference"]["score"] for i,b in self.blocks.items()
              if b["reference"] is not None and b["reference"]["score"] is not None}
        fast={i:b["candidate"]["score"] for i,b in self.blocks.items()
              if b["candidate"] is not None and b["candidate"]["score"] is not None}
        re,ra=advance(original_ema,refs,decay)
        fe,fa=advance([None]*len(original_ema) if shadow_ema is None else shadow_ema,fast,decay)
        rb={i:b["reference"] for i,b in self.blocks.items() if b["reference"] is not None}
        cb={i:b["candidate"] for i,b in self.blocks.items() if b["candidate"] is not None}
        guarded_ema, guarded_active, block_fallbacks = guarded_decision(original_ema,rb,cb,decay)
        history_old=[None]*len(original_ema) if guarded_history is None else guarded_history
        history_ema, history_active, history_fallbacks = guarded_decision(history_old,rb,cb,decay)
        history_error, unresolved=history_uncertainty(
            history_old,[0.]*len(history_old) if guarded_error_history is None else guarded_error_history,
            history_ema,history_fallbacks,decay)
        fallback_seconds=sum(self.blocks[i]["reference_pair_seconds"] for i in history_fallbacks)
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
                "guarded_history_ema":history_ema,"guarded_history_active":history_active,
                "guarded_history_mask_match":ra==history_active,
                "guarded_history_reference_fallbacks":history_fallbacks,
                "guarded_history_error_envelope":history_error,
                "guarded_history_unresolved":unresolved,
                "estimated_block_reference_seconds":fallback_seconds,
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
    guarded_parity=bool(probes) and all(
        p.get("guarded_mask_match") is True and p.get("guarded_history_mask_match") is True
        for p in probes)
    evaluated_blocks=sum(len(p["blocks"]) for p in probes)
    guarded_fallbacks=sum(len(p.get("guarded_history_reference_fallbacks",[])) for p in probes)
    guard_metrics_present=bool(probes) and all("guarded_history_reference_fallbacks" in p and
                                                "guarded_history_unresolved" in p for p in probes)
    unresolved_count=sum(len(p.get("guarded_history_unresolved",[])) for p in probes)
    extra=sum(p.get("estimated_block_reference_seconds",0.) for p in probes)
    nonfallback_pairs=sum(p["pairs"]-p["fallbacks"] for p in probes)
    inactive=bool(rows) and all(r.get("inactive_state_unchanged") is True for r in rows)
    exercised=any(len(r.get("active_blocks",[]))<28 and r.get("active_blocks") for r in rows) and any(
        r.get("reactivated_blocks") for r in rows)
    # Raw parity remains a separate conservative result. A corrected mask is
    # not evidence of useful acceleration if everything falls back.
    return {"status":("passed" if parity and guarded_parity and inactive and exercised
                                  and guard_metrics_present and not unresolved_count
                                  and nonfallback_pairs>0 and guarded_fallbacks<evaluated_blocks
                         else "review_required") if complete else "incomplete",
            "raw_parity":parity,"guarded_parity":guarded_parity,
            "guarded_unresolved_history_count":unresolved_count if guard_metrics_present else None,
            "suspension_reactivation_exercised":bool(exercised),
            "pair_nonfallback_count":nonfallback_pairs,
            "guarded_block_fallbacks":guarded_fallbacks if guard_metrics_present else None,
            "guarded_block_nonfallback_count":evaluated_blocks-guarded_fallbacks if guard_metrics_present else None,
            "estimated_guarded_probe_seconds":fast+shared+extra if guard_metrics_present else None,
            "estimated_guarded_probe_speedup":(ref+shared)/(fast+shared+extra) if guard_metrics_present and fast+shared+extra>0 else None,
            "probe_count":len(probes),"pairs":sum(p["pairs"] for p in probes),
            "fallbacks":sum(p["fallbacks"] for p in probes),
            "reference_pair_seconds":ref,"candidate_pair_seconds":fast,
            "pair_speedup":ref/fast if fast>0 else None,
            "estimated_reference_probe_seconds":ref+shared,
            "estimated_candidate_probe_seconds":fast+shared,
            "estimated_probe_speedup":(ref+shared)/(fast+shared) if fast+shared>0 else None,
            "inactive_audit_passed":bool(rows) and all(r.get("inactive_state_unchanged") is True for r in rows),
            "note":"Estimated probe times include shared transfer and comparison overhead; not independently measured full-probe runtimes."}
