"""BF16-factor AdamW-ME: bounded FP32 arithmetic, no persistent master weights."""
import torch


class BF16AdamWME(torch.optim.AdamW):
    def __init__(self, params, **kwargs):
        if kwargs.get("capturable") or kwargs.get("differentiable"):
            raise ValueError("BF16 AdamW-ME does not support capturable or differentiable mode")
        super().__init__(params, **kwargs)
        self._check_groups()

    def _check_groups(self):
        for g in self.param_groups:
            if (g.get("capturable") or g.get("differentiable") or g.get("fused")
                    or g.get("foreach") is not True):
                raise ValueError("BF16 AdamW-ME requires ordinary bounded foreach dispatch")
            if any(p.dtype != torch.bfloat16 for p in g["params"]):
                raise ValueError("BF16 AdamW-ME requires BF16 factors")

    @torch.no_grad()
    def step(self, closure=None):
        self._check_groups()
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is not None and p.grad.is_sparse:
                    raise RuntimeError("AdamW does not support sparse gradients")
        for g in self.param_groups:
            active = [p for p in g["params"] if p.grad is not None]
            if not active:
                continue
            # Native AdamW math on one bounded FP32 group; original Parameters
            # retain their identity, storage, gradients and optimizer state keys.
            work = [p.detach().float() for p in active]
            options = {k: v for k, v in g.items() if k != "params"}
            native = torch.optim.AdamW([dict(options, params=work)])
            for p, w in zip(active, work):
                w.grad = p.grad.float()
                native.state[w] = self.state[p]
            native.step()
            for p, w in zip(active, work):
                p.copy_(w)
            # Do not retain a master copy, including through a loop variable.
            del native, work, w
        return loss

    def load_state_dict(self, state_dict):
        # Validate moment shapes/dtypes before the native loader can cast them.
        for old, live in zip(state_dict["param_groups"], self.param_groups):
            if (old.get("capturable") or old.get("differentiable") or old.get("fused")
                    or old.get("foreach") is not True):
                raise ValueError("incompatible BF16 AdamW-ME checkpoint dispatch")
            for idx, p in zip(old["params"], live["params"]):
                state = state_dict["state"].get(idx, {})
                if state:
                    fields = {"step", "exp_avg", "exp_avg_sq"}
                    if old.get("amsgrad"):
                        fields.add("max_exp_avg_sq")
                    if set(state) != fields:
                        raise ValueError("invalid BF16 AdamW-ME checkpoint state")
                    for k in fields - {"step"}:
                        v = state[k]
                        if not torch.is_tensor(v) or v.dtype != torch.float32 or v.shape != p.shape:
                            raise ValueError("BF16 AdamW-ME checkpoint moments must be FP32")
        super().load_state_dict(state_dict)
        for old, live in zip(state_dict["param_groups"], self.param_groups):
            for idx, p in zip(old["params"], live["params"]):
                for k, v in state_dict["state"].get(idx, {}).items():
                    if k != "step":
                        self.state[p][k] = v.to(device=p.device, dtype=torch.float32, copy=True)
        self._check_groups()
