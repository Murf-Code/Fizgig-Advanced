"""SOAP - Shampoo's preconditioner with Adam run in its eigenbasis (arXiv 2409.11321).

Vendored from https://github.com/nikhilvyas/SOAP (soap.py, commit a1e55353), MIT License,
Copyright (c) 2024 Nikhil Vyas - the licence is in docs/THIRD_PARTY_NOTICES.md. Changes: this header added and an
unused import (torch.nn) removed; checkpoint geometry validation added. Native SOAP is unchanged; PureSOAP has
an equal-beta denominator guard and experimental centered-moment transport. A test option for smaller models' LoRAs (Anima, SDXL): it
keeps two preconditioner matrices per weight (one per side, up to 10000 wide), refreshed by an eigen/QR step every
`precondition_frequency` steps, so it is slower and heavier than AdamW on wide layers.
"""
import logging
import math
import torch
import torch.optim as optim

logger = logging.getLogger(__name__)

from itertools import chain
from fizgig.training.phase_timing import soap_refresh

# Parts of the code are modifications of Pytorch's AdamW optimizer
# Parts of the code are modifications of code from https://github.com/jiaweizzhao/GaLore/blob/master/galore_torch/galore_projector.py


class SOAP(optim.Optimizer):
    """
    Implements SOAP algorithm (https://arxiv.org/abs/2409.11321).

    Parameters:
        params (`Iterable[nn.parameter.Parameter]`):
            Iterable of parameters to optimize or dictionaries defining parameter groups.
        lr (`float`, *optional*, defaults to 0.003):
            The learning rate to use.
        betas (`Tuple[float,float]`, *optional*, defaults to `(0.95, 0.95)`):
            Adam's betas parameters (b1, b2).
        shampoo_beta (`float`, *optional*, defaults to -1):
            If >= 0, use this beta for the preconditioner (L and R in paper, state['GG'] below) moving average instead of betas[1].
        eps (`float`, *optional*, defaults to 1e-08):
            Adam's epsilon for numerical stability.
        weight_decay (`float`, *optional*, defaults to 0.01): weight decay coefficient.
        precondition_frequency (`int`, *optional*, defaults to 10):
            How often to update the preconditioner.
        max_precond_dim (`int`, *optional*, defaults to 10000):
            Maximum dimension of the preconditioner.
            Set to 10000, so that we exclude most common vocab sizes while including layers.
        merge_dims (`bool`, *optional*, defaults to `False`):
            Whether or not to merge dimensions of the preconditioner.
        precondition_1d (`bool`, *optional*, defaults to `False`):
            Whether or not to precondition 1D gradients.
        normalize_grads (`bool`, *optional*, defaults to `False`):
            Whether or not to normalize gradients per layer. 
            Helps at large precondition_frequency (~100 in our experiments), 
            but hurts performance at small precondition_frequency (~10 in our experiments).
        data_format (`str`, *optional*, defaults to `channels_first`):
            Data format of the input for convolutional layers.
            Should be "channels_last" for data_format of NHWC and "channels_first" for NCHW.
        correct_bias (`bool`, *optional*, defaults to `True`):
            Whether or not to use bias correction in Adam.
    """

    def __init__(
        self,
        params,
        lr: float = 3e-3,
        betas=(0.95, 0.95),
        shampoo_beta: float= -1,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        precondition_frequency: int=10,
        max_precond_dim: int=10000, # 
        merge_dims: bool = False, # Merge dimensions till the product of the dimensions is less than or equal to max_precond_dim.
        precondition_1d: bool = False,
        normalize_grads: bool = False,
        data_format: str = "channels_first",
        correct_bias: bool = True,
    ):
        defaults = {
            "lr": lr,
            "betas": betas,
            "shampoo_beta": shampoo_beta,
            "eps": eps,
            "weight_decay": weight_decay,
            "precondition_frequency": precondition_frequency,
            "max_precond_dim": max_precond_dim,
            "merge_dims": merge_dims,
            "precondition_1d": precondition_1d,
            "normalize_grads": normalize_grads,
            "correct_bias": correct_bias,
        }
        super().__init__(params, defaults)
        self._data_format = data_format
        
    def enable_puresoap(self, *, transport="guard", skip_roundtrip=False, telemetry=False):
        """Enable the equal-beta recipe; raw second moments remain the checkpoint format."""
        if transport not in ("guard", "permutation", "overlap"):
            raise ValueError("Unknown PureSOAP moment transport policy")
        if type(skip_roundtrip) is not bool or type(telemetry) is not bool:
            raise ValueError("PureSOAP research flags must be boolean")
        # No optimizer tensors are allocated yet. Reject param-group overrides
        # of the recipe, mixed precision, or unsupported nonmatrix factors.
        if torch.get_default_dtype() != torch.float32:
            raise ValueError("PureSOAP requires FP32 default dtype")
        fixed = {k: v for k, v in self.defaults.items() if k != "lr"}
        if (fixed["betas"][0] != fixed["betas"][1] or not 0 <= fixed["betas"][0] < 1
                or not fixed["correct_bias"] or fixed["normalize_grads"] or fixed["merge_dims"]):
            raise ValueError("PureSOAP requires equal moment decays in [0,1), bias correction, unmerged axes and no gradient normalization")
        if not math.isfinite(fixed["eps"]) or fixed["eps"] <= 0:
            raise ValueError("PureSOAP requires finite positive epsilon")
        from fizgig.training.optimizers import PURESOAP_MAX_PRECOND
        if type(fixed["max_precond_dim"]) is not int or not 1 <= fixed["max_precond_dim"] <= PURESOAP_MAX_PRECOND:
            raise ValueError(f"PureSOAP requires a bounded integer dimension at most {PURESOAP_MAX_PRECOND}")
        for group in self.param_groups:
            if any(type(group.get(k)) is not type(v) or group[k] != v for k, v in fixed.items()):
                raise ValueError("PureSOAP does not accept per-group recipe overrides")
            if any(p.dtype not in (torch.float32, torch.bfloat16) or p.ndim != 2 for p in group["params"]):
                raise ValueError("PureSOAP requires FP32 or BF16 two-dimensional LoRA factors")
        self._puresoap_recipe = fixed
        self._puresoap_telemetry = telemetry
        self._puresoap_calls = 0
        self.last_transport_stats = None
        for group in self.param_groups:
            self._validate_puresoap_lr(group)
            group["puresoap_transport"] = transport
            group["puresoap_skip_roundtrip"] = skip_roundtrip

    @staticmethod
    def _validate_puresoap_lr(group):
        if not math.isfinite(float(group["lr"])) or float(group["lr"]) < 0:
            raise ValueError("PureSOAP learning rate must be finite and nonnegative")

    def puresoap_policy(self):
        return tuple((g.get("puresoap_transport", "guard"),
                      g.get("puresoap_skip_roundtrip", False)) for g in self.param_groups)

    def _wide_puresoap(self, grad, cap):
        # The 512/1024 recipes skip Krea2\'s wide K/V axis. Keep those
        # trajectories and native SOAP unchanged; stabilize only genuinely
        # wide enabled axes in the public bounded recipe.
        return getattr(self, "_puresoap_recipe", None) is not None and any(1024 < d <= cap for d in grad.shape)

    def load_state_dict(self, state_dict):
        """Check native unmerged state geometry before PyTorch installs a checkpoint.

        Legacy merged-axis recipes retain their existing load path. For the
        tested bounded LoRA recipe the skipped axes must remain empty sentinels;
        finite but malformed covariance/basis tensors otherwise fail only on
        a later projection or silently alter which axes get preconditioned.
        """
        if type(self) is not SOAP:  # archived subclasses own different state layouts
            return super().load_state_dict(state_dict)
        import math
        saved = state_dict["param_groups"]
        if len(saved) != len(self.param_groups):
            raise ValueError("SOAP checkpoint group count mismatch")
        recipe = getattr(self, "_puresoap_recipe", None)
        if recipe is not None:
            policies = []
            for group in saved:
                mode = group.get("puresoap_transport", "guard")
                skip = group.get("puresoap_skip_roundtrip", False)
                if mode not in ("guard", "permutation", "overlap") or type(skip) is not bool:
                    raise ValueError("Invalid PureSOAP checkpoint transport policy")
                self._validate_puresoap_lr(group)
                policies.append((mode, skip))
            # torch.optim restores saved group options, including the cap.
            # Never let a native legacy checkpoint silently replace the chosen recipe.
            for group in saved:
                if any(k not in group or type(group[k]) is not type(v) or group[k] != v
                       for k, v in recipe.items()):
                    raise ValueError("PureSOAP checkpoint recipe mismatch; select the original cap, refresh and "
                                     "weight decay, or start a new run from LoRA weights")
        owners = set()
        for old, current in zip(saved, self.param_groups):
            if len(old["params"]) != len(current["params"]):
                raise ValueError("SOAP checkpoint parameter count mismatch")
            for key, p in zip(old["params"], current["params"]):
                if key in owners:
                    raise ValueError("SOAP checkpoint duplicate parameter owner")
                owners.add(key)
                entry = state_dict["state"].get(key, {})
                if not entry or old.get("merge_dims", False):
                    continue
                required = {"step", "exp_avg", "exp_avg_sq", "GG", "Q",
                            "precondition_frequency", "shampoo_beta"}
                if not required.issubset(entry):
                    raise ValueError("SOAP checkpoint incomplete state")
                if type(entry["step"]) is not int or entry["step"] < 0:
                    raise ValueError("SOAP checkpoint invalid moment age")
                if (type(entry["precondition_frequency"]) is not int
                        or entry["precondition_frequency"] <= 0
                        or entry["precondition_frequency"] != old["precondition_frequency"]
                        or not math.isfinite(entry["shampoo_beta"])
                        or not 0 <= entry["shampoo_beta"] <= 1):
                    raise ValueError("SOAP checkpoint invalid refresh configuration")
                if recipe is not None:
                    beta = recipe["shampoo_beta"] if recipe["shampoo_beta"] >= 0 else recipe["betas"][1]
                    if entry["shampoo_beta"] != beta:
                        raise ValueError("PureSOAP checkpoint covariance decay mismatch")
                def tensor_ok(t, shape):
                    return (torch.is_tensor(t) and tuple(t.shape) == tuple(shape)
                            and t.is_floating_point()
                            and (recipe is None and p.dtype != torch.float32 or t.dtype == torch.float32))
                for field in ("exp_avg", "exp_avg_sq"):
                    if not tensor_ok(entry[field], p.shape):
                        raise ValueError("SOAP checkpoint moment shape/dtype mismatch")
                if not bool(torch.isfinite(entry["exp_avg_sq"]).all()) or bool((entry["exp_avg_sq"] < 0).any()):
                    raise ValueError("SOAP checkpoint invalid nonnegative second moment")
                for field in ("GG", "Q"):
                    axes = entry[field]
                    if not isinstance(axes, (list, tuple)) or len(axes) != p.ndim:
                        raise ValueError("SOAP checkpoint axis count mismatch")
                    for d, value in zip(p.shape, axes):
                        enabled = d <= old["max_precond_dim"] and (p.ndim != 1 or old["precondition_1d"])
                        if enabled:
                            if not tensor_ok(value, (d, d)):
                                raise ValueError("SOAP checkpoint covariance/basis shape/dtype mismatch")
                        elif not isinstance(value, list) or value:
                            raise ValueError("SOAP checkpoint skipped axis must be empty")
        if set(state_dict["state"]) - owners:
            raise ValueError("SOAP checkpoint unknown parameter owner")
        result = super().load_state_dict(state_dict)
        if recipe is not None:
            for current, (mode, skip) in zip(self.param_groups, policies):
                current["puresoap_transport"] = mode
                current["puresoap_skip_roundtrip"] = skip
            logger.info("[PureSOAP] restored transport policies: %s", self.puresoap_policy())
            for old, current in zip(saved, self.param_groups):
                for key, p in zip(old["params"], current["params"]):
                    entry = state_dict["state"].get(key, {})
                    if not entry or p.dtype != torch.bfloat16:
                        continue
                    for field in ("exp_avg", "exp_avg_sq"):
                        self.state[p][field] = entry[field].to(device=p.device, dtype=torch.float32, copy=True)
                    for field in ("GG", "Q"):
                        self.state[p][field] = [v.to(device=p.device, dtype=torch.float32, copy=True)
                                                if torch.is_tensor(v) else [] for v in entry[field]]
        return result

    def merge_dims(self, grad, max_precond_dim):
        """
        Merges dimensions of the gradient tensor till the product of the dimensions is less than or equal to max_precond_dim.
        """
        assert self._data_format in ["channels_first", "channels_last"]
        if self._data_format == "channels_last" and grad.dim() == 4:
            grad = grad.permute(0, 3, 1, 2)
        shape = grad.shape
        new_shape = []
        
        curr_shape = 1
        for sh in shape:
            temp_shape = curr_shape * sh
            if temp_shape > max_precond_dim:
                if curr_shape > 1:
                    new_shape.append(curr_shape)
                    curr_shape = sh
                else:
                    new_shape.append(sh)
                    curr_shape = 1
            else:
                curr_shape = temp_shape
        
        if curr_shape > 1 or len(new_shape)==0:
            new_shape.append(curr_shape)
        
        new_grad = grad.reshape(new_shape)
        return new_grad               

    @torch.no_grad()
    def step(self, closure = None):
        """
        Performs a single optimization step.

        Arguments:
            closure (`Callable`, *optional*): A closure that reevaluates the model and returns the loss.
        """
        if closure is None:
            loss = None
        else:
            loss = closure()
        
        pure = getattr(self, "_puresoap_recipe", None) is not None
        telemetry = pure and self._puresoap_telemetry
        stats = {}
        refresh_stats = {}
        if pure:
            self._puresoap_calls += 1
        for group in self.param_groups:
            if pure:
                self._validate_puresoap_lr(group)
                if any(type(group.get(k)) is not type(v) or group[k] != v
                       for k, v in self._puresoap_recipe.items()):
                    raise ValueError("PureSOAP recipe changed after initialization")
            for p in group["params"]:
                if p.grad is None:
                    continue
                bf16_factor = getattr(self, "_puresoap_recipe", None) is not None and p.dtype == torch.bfloat16
                grad = p.grad.float() if bf16_factor else p.grad

                state = self.state[p]
                
                if "step" not in state:
                    state["step"] = 0 
                    
                # State initialization
                if "exp_avg" not in state:
                    # Exponential moving average of gradient values
                    state["exp_avg"] = torch.zeros_like(grad)
                    # Exponential moving average of squared gradient values
                    state["exp_avg_sq"] = torch.zeros_like(grad)
                
                if 'Q' not in state:
                    self.init_preconditioner(
                        grad,
                        state,
                        precondition_frequency=group['precondition_frequency'],
                        precondition_1d=group['precondition_1d'],
                        shampoo_beta=(group['shampoo_beta'] if group['shampoo_beta'] >= 0 else group["betas"][1]),
                        max_precond_dim=group['max_precond_dim'],
                        merge_dims=group["merge_dims"],
                    )
                    self.update_preconditioner(grad, state,
                                               max_precond_dim=group['max_precond_dim'],
                                               merge_dims=group["merge_dims"],
                                               precondition_1d=group["precondition_1d"])
                    continue # first step is skipped so that we never use the current gradients in the projection.
                
                # Projecting gradients to the eigenbases of Shampoo's preconditioner 
                # i.e. projecting to the eigenbases of matrices in state['GG']
                grad_projected = self.project(grad, state, merge_dims=group["merge_dims"], 
                                              max_precond_dim=group['max_precond_dim'])

                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                beta1, beta2 = group["betas"]

                state["step"] += 1

                # Decay the first and second moment running average coefficient
                # In-place operations to update the averages at the same time
                exp_avg.mul_(beta1).add_(grad_projected, alpha=(1.0 - beta1))
                exp_avg_sq.mul_(beta2).add_(grad_projected.square(), alpha=(1.0 - beta2))

                denom = exp_avg_sq.sqrt().add_(group["eps"])
                if getattr(self, "_puresoap_recipe", None) is not None:
                    # PureSOAP fixes beta1 == beta2 and bias correction on.
                    # In one fixed basis, weighted Cauchy-Schwarz gives
                    # m^2 <= (1-beta^t)*v. The native QR refresh rotates m
                    # but merely permutes v, so it can violate that bound
                    # drastically on previously low-variance coordinates.
                    # Restore the denominator's lower bound without
                    # allocating another persistent moment or clipping raw
                    # gradients. Each bias-corrected projected coordinate's
                    # adaptive update is then bounded by the requested LR.
                    correction = (1.0 - beta1 ** state["step"]) ** .5
                    floor = exp_avg.abs().div_(correction)
                    if telemetry:
                        ratio = floor.double() / denom.double()
                        safe_ratio = ratio.clamp(max=1.)
                        stats.setdefault(p.device, []).append(torch.stack((
                            (ratio > 1.).sum().to(torch.float64),
                            (ratio > 1.00001).sum().to(torch.float64),
                            ratio.max().to(torch.float64),
                            ratio.square().sum(dtype=torch.float64),
                            safe_ratio.square().sum(dtype=torch.float64),
                            torch.tensor(ratio.numel(), device=p.device, dtype=torch.float64))))
                    torch.maximum(denom, floor, out=denom)
                
                # Projecting the exponential moving average of gradients to the eigenbases of Shampoo's preconditioner 
                # i.e. projecting to the eigenbases of matrices in state['GG']
                # exp_avg_projected = self.project(exp_avg, state, merge_dims=group["merge_dims"],
                #                                  max_precond_dim=group['max_precond_dim'])
                exp_avg_projected = exp_avg
                
                step_size = group["lr"]
                if group["correct_bias"]:
                    bias_correction1 = 1.0 - beta1 ** (state["step"])
                    bias_correction2 = 1.0 - beta2 ** (state["step"])
                    step_size = step_size * (bias_correction2 ** .5) / bias_correction1

                # Projecting back the preconditioned (by Adam) exponential moving average of gradients
                # to the original space
                norm_grad = self.project_back(exp_avg_projected / denom, state, merge_dims=group["merge_dims"],
                                                 max_precond_dim=group['max_precond_dim'])

                if group["normalize_grads"]:
                    norm_grad = norm_grad / (1e-30+torch.mean(norm_grad**2)**0.5)
                
                if self._wide_puresoap(grad, group["max_precond_dim"]):
                    # With equal betas, Cauchy-Schwarz bounds the bias-corrected
                    # Adam direction RMS by one in an orthonormal basis. A
                    # larger update means projected moment inconsistency.
                    # Limit only the final direction, not the covariance/grad.
                    bound = group["lr"] / step_size if step_size else 1.
                    rms = norm_grad.norm() / (norm_grad.numel() ** .5)
                    norm_grad.div_((rms / max(bound, 1e-30)).clamp_min(1.))
                target = p.float() if bf16_factor else p
                target.add_(norm_grad, alpha=-step_size)
                

                # From AdamW code: Just adding the square of the weights to the loss function is *not*
                # the correct way of using L2 regularization/weight decay with Adam,
                # since that will interact with the m and v parameters in strange ways.
                #
                # Instead we want to decay the weights in a manner that doesn't interact
                # with the m/v parameters. This is equivalent to adding the square
                # of the weights to the loss with plain (non-momentum) SGD.
                # Add weight decay at the end (fixed version)
                if group["weight_decay"] > 0.0:
                    target.add_(target, alpha=(-group["lr"] * group["weight_decay"]))
                if bf16_factor:
                    p.copy_(target)
                    del target
                    
                # Update is done after the gradient step to avoid using current gradients in the projection.
                self.update_preconditioner(grad, state,
                                               max_precond_dim=group['max_precond_dim'],
                                               merge_dims=group["merge_dims"],
                                               precondition_1d=group["precondition_1d"],
                                               **({"transport": group["puresoap_transport"],
                                                   "skip_roundtrip": group["puresoap_skip_roundtrip"],
                                                   "beta": beta1, "refresh_stats": refresh_stats if telemetry else None}
                                                  if pure else {}))
        if telemetry and stats:
            totals = [0., 0., 0., 0., 0., 0.]
            for rows in stats.values():
                values = torch.stack(rows)
                summary = values.sum(0)
                summary[2] = values[:, 2].max()
                for i, v in enumerate(summary.cpu().tolist()):
                    totals[i] = max(totals[i], v) if i == 2 else totals[i] + v
            neg, energy, refreshes = 0., 0., 0
            for rows in refresh_stats.values():
                values = torch.stack(rows).sum(0).cpu().tolist()
                neg += values[0]
                energy += values[1]
                refreshes += len(rows)
            self.last_transport_stats = {
                "calls": self._puresoap_calls, "hits": int(totals[0]),
                "material_hits": int(totals[1]), "max_ratio": totals[2],
                "coordinates": int(totals[5]), "native_energy": totals[3],
                "guarded_energy": totals[4], "negative_variance_mass": neg,
                "refresh_variance_mass": energy, "refreshes": refreshes,
            }
            if self._puresoap_calls % 10 == 0 or totals[1]:
                logger.info("[PureSOAP health] %s", self.last_transport_stats)
        return loss
    
    def init_preconditioner(self, grad, state, precondition_frequency=10, 
                            shampoo_beta=0.95, max_precond_dim=10000, precondition_1d=False,
                            merge_dims=False):
        """
        Initializes the preconditioner matrices (L and R in the paper).
        """
        state['GG'] = [] # Will hold all the preconditioner matrices (L and R in the paper).
        if grad.dim() == 1:
            if not precondition_1d or grad.shape[0] > max_precond_dim:
                state['GG'].append([])
            else:
                state['GG'].append(torch.zeros(grad.shape[0], grad.shape[0], device=grad.device))
        else:
            if merge_dims:
                grad = self.merge_dims(grad, max_precond_dim)

            for sh in grad.shape:
                if sh > max_precond_dim:
                    state['GG'].append([])
                else:
                    state['GG'].append(torch.zeros(sh, sh, device=grad.device))
                    
        state['Q'] = None # Will hold all the eigenbases of the preconditioner.
        state['precondition_frequency'] = precondition_frequency
        state['shampoo_beta'] = shampoo_beta          
        
    def project(self, grad, state, merge_dims=False, max_precond_dim=10000):
        """
        Projects the gradient to the eigenbases of the preconditioner.
        """
        original_shape = grad.shape
        if merge_dims:
            if grad.dim() == 4 and self._data_format == 'channels_last':
                permuted_shape = grad.permute(0, 3, 1, 2).shape
            grad = self.merge_dims(grad, max_precond_dim)

        for mat in state['Q']:
            if len(mat) > 0:
                grad = torch.tensordot(
                        grad,
                        mat,
                        dims=[[0], [0]],
                    )
            else:
                permute_order = list(range(1, len(grad.shape))) + [0]
                grad = grad.permute(permute_order)
        
        if merge_dims:
            if self._data_format == 'channels_last' and len(original_shape) == 4:
                grad = grad.reshape(permuted_shape).permute(0, 2, 3, 1)
            else:
                grad = grad.reshape(original_shape)
        return grad
        
    def update_preconditioner(self, grad, state,
                              max_precond_dim=10000, merge_dims=False, precondition_1d=False,
                              *, transport="guard", skip_roundtrip=False, beta=None, refresh_stats=None):
        """
        Updates the preconditioner matrices and the eigenbases (L, R, Q_L, Q_R in the paper).
        """
        refresh = state["step"] > 0 and state["step"] % state["precondition_frequency"] == 0
        has_basis = state["Q"] is not None
        # Keep the default branch's wide-axis stability path for ordinary
        # guard mode; explicit research transport policies remain independent.
        wide_guard = transport == "guard" and self._wide_puresoap(grad, max_precond_dim)
        rotate = has_basis and (refresh or not (skip_roundtrip or wide_guard))
        old_raw_basis = state["Q"] if refresh and wide_guard else None
        old_raw_variance = state["exp_avg_sq"] if refresh and wide_guard else None
        centered = refresh and transport != "guard"
        old_basis = state["Q"] if centered and transport == "overlap" else None
        centered_old = None
        if centered:
            mass = 1. - beta ** state["step"]
            variance = state["exp_avg_sq"] - state["exp_avg"].square() / mass
            if refresh_stats is not None:
                refresh_stats.setdefault(grad.device, []).append(torch.stack((
                    (-variance.clamp(max=0.)).sum(dtype=torch.float64),
                    state["exp_avg_sq"].sum(dtype=torch.float64))))
            variance.clamp_min_(0.)
            if transport == "overlap":
                centered_old = variance
            # QR already permutes this buffer. For overlap the unpermuted
            # variance is retained separately and replaces that permutation.
            state["exp_avg_sq"] = variance
        if rotate:
            state["exp_avg"] = self.project_back(state["exp_avg"], state, merge_dims=merge_dims, max_precond_dim=max_precond_dim)
        if grad.dim() == 1:
            if precondition_1d and grad.shape[0] <= max_precond_dim:
                state['GG'][0].lerp_(grad.unsqueeze(1) @ grad.unsqueeze(0), 1-state['shampoo_beta'])
        else:
            if merge_dims:
                new_grad = self.merge_dims(grad, max_precond_dim)
                for idx, sh in enumerate(new_grad.shape):
                    if sh <= max_precond_dim:
                        outer_product = torch.tensordot(
                                new_grad,
                                new_grad,
                                dims=[[*chain(range(idx), range(idx + 1, len(new_grad.shape)))]] * 2,
                            )
                        state['GG'][idx].lerp_(outer_product, 1-state['shampoo_beta'])
            else:
                for idx, sh in enumerate(grad.shape):
                    if sh <= max_precond_dim:
                        outer_product = torch.tensordot(
                                grad,
                                grad,
                                # Contracts across all dimensions except for k.
                                dims=[[*chain(range(idx), range(idx + 1, len(grad.shape)))]] * 2,
                            )
                        state['GG'][idx].lerp_(outer_product, 1-state['shampoo_beta'])
                     
        if state['Q'] is None:
            with soap_refresh("eigh", grad.device):
                state['Q'] = self.get_orthogonal_matrix(state['GG'])
        if refresh:
            with soap_refresh("qr", grad.device):
                state['Q'] = self.get_orthogonal_matrix_QR(state, max_precond_dim, merge_dims)
            # state['Q'] = self.get_fast_QR(state, max_precond_dim, merge_dims)             

        if refresh and wide_guard:
            # Transport raw diagonal moments in bounded tiles as in the
            # explicit overlap path, preserving the main branch guard semantics.
            variance = old_raw_variance
            for axis, (new, old) in enumerate(zip(state["Q"], old_raw_basis)):
                if len(new) == 0:
                    continue
                source = variance if axis == 0 else variance.T
                result = torch.empty_like(source)
                for start in range(0, new.shape[1], 128):
                    stop = min(start + 128, new.shape[1])
                    transition = new[:, start:stop].T @ old
                    transition.square_()
                    result[start:stop] = transition @ source
                variance = result if axis == 0 else result.T
            state["exp_avg_sq"] = variance.contiguous().clamp_min_(0.)
        if state["step"] > 0 and rotate:
            state["exp_avg"] = self.project(state["exp_avg"], state, merge_dims=merge_dims, max_precond_dim=max_precond_dim)
            if refresh and wide_guard:
                limit = state["exp_avg_sq"].sqrt()
                state["exp_avg"].clamp_(min=-limit, max=limit)
        if centered:
            if transport == "overlap":
                variance = centered_old
                for axis, (new, old) in enumerate(zip(state["Q"], old_basis)):
                    if len(new) == 0:
                        continue
                    # Tile rows of the transition, never allocate a full
                    # additional wide-axis matrix. Work on the thin factor.
                    source = variance if axis == 0 else variance.T
                    result = torch.empty_like(source)
                    for start in range(0, new.shape[1], 128):
                        stop = min(start + 128, new.shape[1])
                        transition = new[:, start:stop].T @ old
                        transition.square_()
                        result[start:stop] = transition @ source
                    variance = result if axis == 0 else result.T
                state["exp_avg_sq"] = variance.contiguous()
            state["exp_avg_sq"].add_(state["exp_avg"].square(), alpha=1. / mass)

    def project_back(self, grad, state, merge_dims=False, max_precond_dim=10000):
        """
        Projects the gradient back to the original space.
        """
        original_shape = grad.shape
        if merge_dims:
            if self._data_format == 'channels_last' and grad.dim() == 4:
                permuted_shape = grad.permute(0, 3, 1, 2).shape
            grad = self.merge_dims(grad, max_precond_dim)
        for mat in state['Q']:
            if len(mat) > 0:
                grad = torch.tensordot(
                        grad,
                        mat,
                        dims=[[0], [1]],
                    )
            else:
                permute_order = list(range(1, len(grad.shape))) + [0]
                grad = grad.permute(permute_order)
                
        if merge_dims:
            if self._data_format == 'channels_last' and len(original_shape) == 4:
                grad = grad.reshape(permuted_shape).permute(0, 2, 3, 1)
            else:
                grad = grad.reshape(original_shape)
        return grad
        

    def get_orthogonal_matrix(self, mat):
        """
        Computes the eigenbases of the preconditioner using torch.linalg.eigh decomposition.
        """
        matrix = []
        for m in mat:
            if len(m) == 0:
                matrix.append([])
                continue
            if m.data.dtype != torch.float:
                float_data = False
                original_type = m.data.dtype
                original_device = m.data.device
                matrix.append(m.data.float())
            else:
                float_data = True
                matrix.append(m.data)
        
        final = []
        for m in matrix:
            if len(m) == 0:
                final.append([])
                continue
            try:
                _, Q = torch.linalg.eigh(m+1e-30*torch.eye(m.shape[0], device=m.device))
            except:
                _, Q = torch.linalg.eigh(m.to(torch.float64)+1e-30*torch.eye(m.shape[0], device=m.device))
                Q = Q.to(m.dtype)
            Q = torch.flip(Q, [1])

            if not float_data:
                Q = Q.to(original_device).type(original_type)
            final.append(Q)
        return final
        

    def get_orthogonal_matrix_QR(self, state, max_precond_dim=10000, merge_dims=False):
        """
        Computes the eigenbases of the preconditioner using one round of power iteration 
        followed by torch.linalg.qr decomposition.
        """
        precond_list = state['GG']
        orth_list = state['Q']

        matrix = []
        orth_matrix = []
        for m,o in zip(precond_list, orth_list):
            if len(m) == 0:
                matrix.append([])
                orth_matrix.append([])
                continue
            if m.data.dtype != torch.float:
                float_data = False
                original_type = m.data.dtype
                original_device = m.data.device
                matrix.append(m.data.float())
                orth_matrix.append(o.data.float())
            else:
                float_data = True
                matrix.append(m.data.float())
                orth_matrix.append(o.data.float())
        
        orig_shape = state['exp_avg_sq'].shape
        if self._data_format == 'channels_last' and len(orig_shape) == 4:
            permuted_shape = state['exp_avg_sq'].permute(0, 3, 1, 2).shape
        if merge_dims:
            exp_avg_sq = self.merge_dims(state['exp_avg_sq'], max_precond_dim)
        else:
            exp_avg_sq = state['exp_avg_sq']
            
        final = []
        for ind, (m,o) in enumerate(zip(matrix, orth_matrix)):
            if len(m)==0:
                final.append([])
                continue
            est_eig = torch.diag(o.T @ m @ o)
            sort_idx = torch.argsort(est_eig, descending=True)
            exp_avg_sq = exp_avg_sq.index_select(ind, sort_idx)
            o = o[:,sort_idx]
            power_iter = m @ o
            Q, _ = torch.linalg.qr(power_iter)

            if not float_data:
                Q = Q.to(original_device).type(original_type)
            final.append(Q)
        
        if merge_dims:
            if self._data_format == 'channels_last' and len(orig_shape) == 4:
                exp_avg_sq = exp_avg_sq.reshape(permuted_shape).permute(0, 2, 3, 1)
            else:
                exp_avg_sq = exp_avg_sq.reshape(orig_shape)
                
        state['exp_avg_sq'] = exp_avg_sq
        return final
    
    