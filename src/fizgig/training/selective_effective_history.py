"""Offline candidate-only lazy history experiment, NOT a trainer path.

A reference callback can reconstruct a block score from immutable historical
probe inputs. In shadow mode it can read scores already calculated by the
reference. Decision equivalence is conditional on candidate error bounds and
known/unknown agreement; the empirical tolerance is not a proof of either.

No probe tensors are stored here. A real backend must retain them until the
returned debt is retired, and account for all storage, I/O and recomputation.
"""
import math
from fizgig.training.selective_effective_shadow import guarded_candidate_decision, history_uncertainty

class LazyHistory:
    def __init__(self, n, decay=.5, tolerance=1e-9, max_pending=4):
        if n<1 or not 0<=decay<1 or tolerance<=0 or max_pending<1:
            raise ValueError("Invalid lazy history settings")
        self.n,self.decay,self.tolerance,self.max_pending=n,decay,tolerance,max_pending
        self.values=[None]*n
        self.error=[0.]*n
        self.base=[None]*n
        self.debt=[[] for _ in range(n)]
        self.probe=0

    def _active(self):
        active=[i for i,v in enumerate(self.values) if v is None or v>0.]
        return active or [max((v,i) for i,v in enumerate(self.values))[1]]

    def step(self,candidates,reference_at):
        """reference_at(probe, block) returns the frozen reference block record."""
        self.probe+=1
        probe=self.probe
        cache={}
        calls=[]
        def get(p,i):
            key=(p,i)
            if key not in cache:
                cache[key]=reference_at(p,i)
                calls.append(key)
            return cache[key]
        old=list(self.values)
        vals,_,fallback=guarded_candidate_decision(old,candidates,lambda i:get(probe,i),
                                                  self.decay,tolerance=self.tolerance)
        self.error,_=history_uncertainty(old,self.error,vals,fallback,self.decay,tolerance=self.tolerance)
        exact=set(fallback)
        self.values=vals
        for i,v in enumerate(vals):
            if v is None:
                # Reference unknown resets EMA; candidate evaluated unknown
                # was checked by the current guard, missing data is shared.
                self.base[i]=None
                self.debt[i].clear()
                self.error[i]=0.
                continue
            score=(get(probe,i)["score"] if i in exact else candidates[i]["score"])
            if i in exact and not self.debt[i]:
                self.base[i]=v
                self.error[i]=0.
            else:
                self.debt[i].append((probe,score,i in exact))
            # Include floating EMA rounding in a nonzero empirical envelope.
            if self.error[i]>0.:
                self.error[i]+=4*math.ulp(v)
        def repair(i):
            v=self.base[i]
            for p,score,is_exact in self.debt[i]:
                if not is_exact:
                    item=get(p,i)
                    if item is None or item.get("score") is None:
                        raise RuntimeError("Historical known/unknown assumption failed")
                    score=item["score"]
                    if not math.isfinite(score) or abs(score)>1.:
                        raise RuntimeError("Invalid historical reference score")
                v=score if v is None else self.decay*v+(1.-self.decay)*score
            self.values[i]=self.base[i]=v
            self.error[i]=0.
            self.debt[i].clear()
        def ambiguous():
            u={i for i,v in enumerate(self.values) if v is not None and self.error[i]>0. and abs(v)<=self.error[i]}
            if self.values and all(v is not None and v<=0. for v in self.values):
                _,win=max((v,i) for i,v in enumerate(self.values))
                for i,v in enumerate(self.values):
                    if i!=win and self.error[i]+self.error[win]>0. and self.values[win]-v<=self.error[i]+self.error[win]:
                        u.update((i,win))
            return {i for i in u if self.debt[i]}
        expired={i for i,h in enumerate(self.debt) if len(h)>=self.max_pending}
        repaired=set()
        for i in sorted(expired):
            repair(i); repaired.add(i)
        while True:
            uncertain=ambiguous()
            if not uncertain: break
            for i in sorted(uncertain):
                repair(i); repaired.add(i)
        return {"scores":list(self.values),"active":self._active(),
                "reference_calls":calls,"historical_reference_calls":sum(p!=probe for p,i in calls),
                "repaired_blocks":sorted(repaired),"budget_repairs":sorted(expired),
                "pending_records":sum(len(h) for h in self.debt),
                "pending_inputs":[(p,i) for i,h in enumerate(self.debt) for p,_,exact in h if not exact]}
