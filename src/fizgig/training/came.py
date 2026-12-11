"""CAME - Confidence-guided Adaptive Memory Efficient optimization (Luo et al., ACL 2023), vendored from the official
implementation (https://github.com/yangluo7/CAME, came_pytorch/CAME.py, commit b368dc01).

Copyright (c) 2023 Yang Luo. Brought in under the MIT License (full text in docs/THIRD_PARTY_NOTICES.md).

How Fizgig uses it: `create_optimizer("came", ...)` in fizgig/training/optimizers.py uses this copy only, never an
installed `came_pytorch` package. It runs at the rate it is given (the Learning Rate box), so Adaptive LR and the
scheduler drive it like AdamW (#416, sam00778; Fizgig integration by Peter Neill / shootthesound).
Advanced adds argument checks, FP32 state preservation on BF16/FP16 resume, device-native state allocation,
and a final confidence-update RMS bound for stable fixed-rate LoRA training.
"""

import torch
import torch.optim

from fizgig.training.optimizer_metadata import validate_came_args


class CAME(torch.optim.Optimizer):
    """Implements CAME algorithm.
    This implementation is based on:
    `CAME: Confidence-guided Adaptive Memory Efficient Optimization`
    Args:
        params (iterable): iterable of parameters to optimize or dicts defining
            parameter groups
        lr (float): explicit external learning rate
        eps (tuple[float, float]): regularization constants for square gradient
            and instability respectively (default: (1e-30, 1e-16))
        clip_threshold (float): threshold of root-mean-square of
            final gradient update (default: 1.0)
        betas (tuple[float, float, float]): coefficient used for computing running averages of
        update, square gradient and instability (default: (0.9, 0.999, 0.9999)))
        weight_decay (float, optional): weight decay (L2 penalty) (default: 0)
    """

    def __init__(
        self,
        params,
        lr,
        eps=(1e-30, 1e-16),
        clip_threshold=1.0,
        betas=(0.9, 0.999, 0.9999),
        weight_decay=0.0,
    ):
        validate_came_args({"eps": eps, "clip_threshold": clip_threshold, "betas": betas,
                            "weight_decay": weight_decay}, lr=lr)

        defaults = dict(
            lr=lr,
            eps=eps,
            clip_threshold=clip_threshold,
            betas=betas,
            weight_decay=weight_decay,
        )
        super(CAME, self).__init__(params, defaults)
        for group in self.param_groups:
            validate_came_args(group, lr=group["lr"])

    def load_state_dict(self, state_dict):
        """Keep the serialized full-precision moments for lower-precision factors.

        Optimizer.load_state_dict normally casts floating state to each
        parameter's dtype, losing momentum precision on a BF16 restart.
        """
        saved_groups = state_dict["param_groups"]
        saved_state = state_dict["state"]
        for saved, live in zip(saved_groups, self.param_groups):
            if not {"lr", "eps", "betas", "clip_threshold", "weight_decay"} <= set(saved):
                raise ValueError("CAME optimizer checkpoint is missing fixed-rate settings.")
            validate_came_args(saved)  # LR can be zero in a checkpoint at the end of a schedule.
            for saved_id, param in zip(saved["params"], live["params"]):
                original = saved_state.get(saved_id)
                if not original:
                    continue
                shape = tuple(param.shape)
                expected = {"exp_avg": shape, "RMS": ()}
                if len(shape) >= 2:
                    for base in ("exp_avg_sq", "exp_avg_res"):
                        expected[base + "_row"] = shape[:-1]
                        expected[base + "_col"] = shape[:-2] + shape[-1:]
                else:
                    expected["exp_avg_sq"] = shape
                if (set(original) != set(expected) | {"step"}
                        or type(original["step"]) is not int or original["step"] < 0):
                    raise ValueError("CAME optimizer checkpoint has invalid state keys or step counter.")
                for key, dims in expected.items():
                    value = original[key]
                    if (not torch.is_tensor(value) or not value.is_floating_point()
                            or tuple(value.shape) != dims):
                        raise ValueError(f"CAME optimizer checkpoint has invalid shape or dtype for {key}.")
        super().load_state_dict(state_dict)
        for saved, live in zip(saved_groups, self.param_groups):
            for saved_id, param in zip(saved["params"], live["params"]):
                if param.dtype not in (torch.float16, torch.bfloat16):
                    continue
                original = saved_state.get(saved_id)
                if not original:
                    continue
                for key, value in original.items():
                    if torch.is_tensor(value) and value.is_floating_point():
                        self.state[param][key] = value.to(device=param.device, dtype=torch.float32, copy=True)

    @property
    def supports_memory_efficient_fp16(self):
        return True

    @property
    def supports_flat_params(self):
        return False


    def _get_options(self, param_shape):
        factored = len(param_shape) >= 2
        return factored

    def _rms(self, tensor):
        return tensor.norm(2) / (tensor.numel() ** 0.5)

    def _approx_sq_grad(self, exp_avg_sq_row, exp_avg_sq_col):
        r_factor = (
            (exp_avg_sq_row / exp_avg_sq_row.mean(dim=-1, keepdim=True))
            .rsqrt_()
            .unsqueeze(-1)
        )
        c_factor = exp_avg_sq_col.unsqueeze(-2).rsqrt()
        return torch.mul(r_factor, c_factor)

    def step(self, closure=None):
        """Performs a single optimization step.
        Args:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.data
                if grad.dtype in {torch.float16, torch.bfloat16}:
                    grad = grad.float()
                if grad.is_sparse:
                    raise RuntimeError("CAME does not support sparse gradients.")

                state = self.state[p]
                grad_shape = grad.shape

                factored = self._get_options(grad_shape)
                # State Initialization
                if len(state) == 0:
                    state["step"] = 0

                    state["exp_avg"] = torch.zeros_like(grad)
                    if factored:
                        state["exp_avg_sq_row"] = grad.new_zeros(grad_shape[:-1])
                        state["exp_avg_sq_col"] = grad.new_zeros(grad_shape[:-2] + grad_shape[-1:])
                        state["exp_avg_res_row"] = grad.new_zeros(grad_shape[:-1])
                        state["exp_avg_res_col"] = grad.new_zeros(grad_shape[:-2] + grad_shape[-1:])
                    else:
                        state["exp_avg_sq"] = torch.zeros_like(grad)

                    state["RMS"] = 0

                state["step"] += 1
                state["RMS"] = self._rms(p.data).to(dtype=grad.dtype)

                update = (grad**2) + group["eps"][0]
                if factored:
                    exp_avg_sq_row = state["exp_avg_sq_row"]
                    exp_avg_sq_col = state["exp_avg_sq_col"]

                    exp_avg_sq_row.mul_(group["betas"][1]).add_(
                        update.mean(dim=-1), alpha=1.0 - group["betas"][1]
                    )
                    exp_avg_sq_col.mul_(group["betas"][1]).add_(
                        update.mean(dim=-2), alpha=1.0 - group["betas"][1]
                    )

                    # Approximation of exponential moving average of square of gradient
                    update = self._approx_sq_grad(exp_avg_sq_row, exp_avg_sq_col)
                    update.mul_(grad)
                else:
                    exp_avg_sq = state["exp_avg_sq"]

                    exp_avg_sq.mul_(group["betas"][1]).add_(update, alpha=1.0 - group["betas"][1])
                    update = exp_avg_sq.rsqrt().mul_(grad)

                update.div_(
                    (self._rms(update) / group["clip_threshold"]).clamp_(min=1.0)
                )

                exp_avg = state["exp_avg"]
                exp_avg.mul_(group["betas"][0]).add_(update, alpha=1 - group["betas"][0])

                # Confidence-guided strategy
                # Calculation of instability
                res = (update - exp_avg)**2 + group["eps"][1]

                if factored:
                    exp_avg_res_row = state["exp_avg_res_row"]
                    exp_avg_res_col = state["exp_avg_res_col"]

                    exp_avg_res_row.mul_(group["betas"][2]).add_(
                        res.mean(dim=-1), alpha=1.0 - group["betas"][2]
                    )
                    exp_avg_res_col.mul_(group["betas"][2]).add_(
                        res.mean(dim=-2), alpha=1.0 - group["betas"][2]
                    )

                    # Approximation of exponential moving average of instability
                    res_approx = self._approx_sq_grad(exp_avg_res_row, exp_avg_res_col)
                    update = res_approx.mul_(exp_avg)
                else:
                    update = exp_avg.clone()

                # The upstream clip occurs *before* confidence weighting.
                # In near-zero residual directions that weighting can amplify
                # the already clipped update by orders of magnitude (LoRA
                # zero-initialized factors are particularly susceptible).
                # Apply the same explicit clip threshold to the final update.
                update.div_((self._rms(update) / group["clip_threshold"]).clamp_(min=1.0))
                if group["weight_decay"] != 0:
                    p.data.add_(
                            p.data, alpha=-group["weight_decay"] * group["lr"]
                        )

                update.mul_(group["lr"])
                p.data.add_(-update)

        return loss
