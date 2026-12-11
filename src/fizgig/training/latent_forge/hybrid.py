"""Small, forward-response normal equations for protected concept edits.

One case/pair at a time; no autograd, dense weight Jacobian or persistent
activation bank. Response columns are measured from native forwards, not
inferred from local activation correlation.
"""
import math
import torch

from .solvers import _cpu64, _positive


class ResponseFit:
    def __init__(self, directions, *, max_elements=2_000_000):
        if type(directions) is not int or not 1 <= directions <= 8:
            raise ValueError("expected one to eight structured directions")
        if type(max_elements) is not int or max_elements < directions:
            raise ValueError("invalid response budget")
        self.k = directions
        self.max_elements = max_elements
        self.gram = torch.zeros(directions, directions, dtype=torch.float64)
        self.cross = torch.zeros(directions, dtype=torch.float64)
        self.loss = 0.
        self.terms = 0

    def _response(self, response):
        if not torch.is_tensor(response) or response.numel() > self.max_elements:
            raise MemoryError("response exceeds configured per-term budget")
        j = _cpu64(response)
        if j.ndim != 2 or j.shape[1] != self.k or not j.shape[0]:
            raise ValueError("invalid response layout")
        return j

    def add(self, response, target_delta, *, weight=1.):
        """Weighted mean-square target change for one observable."""
        _positive(weight, "weight")
        j = self._response(response)
        r = _cpu64(target_delta).reshape(-1)
        if r.numel() != j.shape[0]:
            raise ValueError("target and response shapes disagree")
        w = float(weight)/r.numel()
        self.gram.addmm_(j.T, j, alpha=w)
        self.cross.addmv_(j.T, r, alpha=w)
        self.loss += w*float(r @ r)
        self.terms += 1

    def add_pair(self, on_response, off_response, on_residual, pair_delta,
                 *, on_weight=1., pair_weight=1., off_weight=1.):
        """Absolute on target, desired CHANGE in on/off contrast, off protection.

        Caller subtracts the incumbent contrast from the teacher contrast.
        Matching native inputs across captions is the caller's responsibility.
        A contrast gain from degrading the off arm is explicitly penalized.
        """
        on, off = self._response(on_response), self._response(off_response)
        on_r, pair_r = _cpu64(on_residual).reshape(-1), _cpu64(pair_delta).reshape(-1)
        if on.shape != off.shape or on_r.numel()!=on.shape[0] or pair_r.numel()!=on.shape[0]:
            raise ValueError("unaligned paired responses")
        for w in (on_weight,pair_weight,off_weight):
            _positive(w, "pair weight")
        self.add(on,on_r,weight=on_weight)
        self.add(on-off,pair_r,weight=pair_weight)
        self.add(off,torch.zeros_like(on_r),weight=off_weight)

    def predicted_loss(self, coefficients):
        c = _cpu64(coefficients)
        if c.shape != (self.k,):
            raise ValueError("invalid coefficient shape")
        return self.loss - 2*float(self.cross @ c) + float(c @ self.gram @ c)

    def solve(self, *, damping=1e-5, radius=1.):
        """Damped solve with functional trust region c^T G c <= radius^2.

        This is the weighted observable-response norm, not the weight/factor
        norm. Native candidate verification is mandatory for nonlinear models.
        """
        _positive(damping,"damping")
        _positive(radius,"radius")
        if not self.terms:
            raise ValueError("empty response fit")
        if not torch.isfinite(self.gram).all() or not torch.isfinite(self.cross).all() or not math.isfinite(self.loss):
            raise ValueError("nonfinite accumulated statistics")
        eye = torch.eye(self.k,dtype=torch.float64)
        def solve(mu):
            c = torch.linalg.solve((1+mu)*self.gram+damping*eye,self.cross)
            return c, math.sqrt(max(0.,float(c @ self.gram @ c)))
        c,n = solve(0.)
        multiplier=0.
        if n>radius:
            lo,hi=0.,1.
            for _ in range(80):
                if solve(hi)[1]<=radius:
                    break
                hi*=2
            else:
                raise ValueError("could not bracket functional trust region")
            for _ in range(64):
                mid=(lo+hi)/2
                if solve(mid)[1]>radius: lo=mid
                else: hi=mid
            multiplier=hi
            c,n=solve(hi)
        if not torch.isfinite(c).all() or not math.isfinite(n):
            raise ValueError("nonfinite hybrid solution")
        return c,dict(predicted_loss=self.predicted_loss(c),baseline_loss=self.loss,
                      response_norm=n,trust_multiplier=multiplier,terms=self.terms)
