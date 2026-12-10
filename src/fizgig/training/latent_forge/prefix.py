"""Bounded, cycle-local family prefix reuse; no persistent model cache."""
import torch

from .family_backend import _tree, factor_address


def _stamp(value):
    if torch.is_tensor(value):
        return (id(value), value._version, tuple(value.shape), value.dtype, value.device)
    if isinstance(value, dict):
        return tuple((k, _stamp(v)) for k,v in value.items())
    if isinstance(value, (list,tuple)):
        return tuple(_stamp(v) for v in value)
    return value


class PrefixPredictor:
    """Single-case cache for declared edits, under exclusive backend ownership.

    Retained tensor budget only, not peak capture or allocator overhead.
    No reuse across different challenge objects, changes to inputs or cycle
    lifetime. External model mutation is forbidden by the backend contract.
    Unsupported families or over-budget entries use normal native prediction.
    """
    def __init__(self, backend, names, *, max_cache_bytes, validation_source_major=True):
        if not isinstance(max_cache_bytes,int) or max_cache_bytes < 0:
            raise ValueError("invalid prefix cache byte budget")
        self.backend = backend
        self.names = tuple(names)
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("unique nonempty prefix edit names required")
        modules = list(backend.model.named_modules(remove_duplicate=False))
        params = list(backend.model.named_parameters(remove_duplicate=False))
        paths = []
        seen = set()
        for name in self.names:
            path, _ = factor_address(name)
            b,_ = backend._factor(name)
            wrapped = backend.network.wrapped[path]
            if [n for n,m in modules if m is wrapped] != [path] or sum(p is b for _,p in params)!=1 or id(b) in seen:
                raise ValueError("prefix edit path is aliased or not canonical")
            seen.add(id(b))
            paths.append(path)
        self.boundary = backend.driver.latent_forge_prefix_boundary(backend.model,tuple(dict.fromkeys(paths)))
        self.max_cache_bytes = max_cache_bytes
        self.validation_source_major = bool(validation_source_major and self.boundary is not None and max_cache_bytes > 0)
        self.cache = self.case = self.stamp = None
        self.retained_bytes = self.peak_retained_bytes = self.hits = self.captures = self.fallbacks = 0
        self.closed = False

    def close(self):
        self.cache = self.case = self.stamp = None
        self.retained_bytes = 0
        self.closed = True

    def __enter__(self):
        if self.closed:
            raise ValueError("prefix predictor is closed")
        return self

    def __exit__(self,*args):
        self.close()

    def __call__(self, factor, case):
        if len(self.names)!=1:
            raise ValueError("use predict_edits for grouped corrections")
        return self.predict_edits({self.names[0]:factor},case)

    def predict_edits(self, edits, case):
        if self.closed:
            raise ValueError("prefix predictor is closed")
        if set(edits)!=set(self.names):
            raise ValueError("prefix edits must match declared target set")
        try:
            return self.backend.predict_many(case,edits,_prefix=self)
        except BaseException:
            self.close()
            raise

    def _forward(self, case, edits):
        b=self.backend
        if self.closed or set(edits)!=set(self.names):
            raise ValueError("invalid prefix session")
        def full():
            self.fallbacks+=1
            return b.driver.latent_forge_predict(b.model,_tree(case.state,b.device),_tree(case.conditioning,"cpu"))
        if self.boundary is None or self.max_cache_bytes==0:
            return full()
        stamp=(_stamp(case.state),_stamp(case.conditioning))
        if case is not self.case or stamp!=self.stamp:
            self.cache=None
            self.retained_bytes=0
            self.case,self.stamp=case,stamp
            prediction,cache,size=b.driver.latent_forge_prefix_predict(
                b.model,_tree(case.state,b.device),_tree(case.conditioning,"cpu"),self.boundary)
            self.captures+=1
            if not isinstance(size,int) or size<=0 or cache is None:
                raise ValueError("invalid family prefix cache accounting")
            if size<=self.max_cache_bytes:
                self.cache,self.retained_bytes=cache,size
                self.peak_retained_bytes=max(self.peak_retained_bytes,size)
            return prediction
        if self.cache is None:
            return full()
        prediction,_,_=b.driver.latent_forge_prefix_predict(
            b.model,_tree(case.state,b.device),
            {},self.boundary,cache=self.cache)
        self.hits+=1
        return prediction
