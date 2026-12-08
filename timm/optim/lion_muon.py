""" LionMuon Optimizer

LionMuon: Alternating Spectral and Sign Descent for Efficient Training.

LionMuon alternates between a full Muon update (Newton-Schulz orthogonalization) and a cheap Lion
update (elementwise sign) for 2D parameters, sharing a single momentum buffer. The direction is a
Lion-style interpolation of the momentum buffer and the gradient, and the buffer is updated with a
beta2 EMA after the direction is formed. Non-2D parameters (biases, norms, etc.) and parameter groups
with 'simple=True' set always use an AdamW fallback.

Based on the reference implementation:
- https://github.com/kv-wang/... (LionMuon) / the `lion-muon` repo (fork of llm-baselines)
- Keller Jordan's Muon https://github.com/KellerJordan/Muon

Hacked together for timm.
"""
import logging
from typing import List, Optional, Tuple

import torch

from ._types import ParamsT
from .adamw import adamw
from .muon import (
    DEFAULT_NS_STEPS,
    MUON_EPS,
    NSCoeff,
    _COEFFICIENTS,
    _is_suitable_for_muon,
    get_lr_scale,
    resolve_ns_coefficients,
)

_logger = logging.getLogger(__name__)


def zeropower_via_newtonschulz5(
        G: torch.Tensor,
        steps: int,
        coefficients: List[Tuple[float, float, float]],
        eps: float = MUON_EPS,
) -> torch.Tensor:
    """Newton-Schulz quintic orthogonalization matching the LionMuon reference implementation.

    The reference normalizes by the Frobenius norm (`X.norm()`), unlike timm's shared Muon helper
    which uses the spectral norm. Supports 2D and batched 3D (per-matrix Frobenius norm) inputs.
    """
    assert G.ndim in (2, 3), f"Input must be 2D or 3D, got {G.ndim}D."
    num_cs = len(coefficients)
    coeff_sequence = coefficients[:steps] if steps <= num_cs else \
        coefficients + [coefficients[-1]] * (steps - num_cs)

    X = G.bfloat16()
    if G.ndim == 2:
        transposed = G.size(0) > G.size(1)
        if transposed:
            X = X.T
        X = X / (X.norm() + eps)
    else:
        transposed = G.size(-2) > G.size(-1)
        if transposed:
            X = X.mT
        X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)

    for a, b, c in coeff_sequence:
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X

    if transposed:
        X = X.mT if G.ndim != 2 else X.T
    return X


def lion_muon(
        params: List[torch.Tensor],
        grads: List[torch.Tensor],
        momentum_bufs: List[torch.Tensor],
        *,
        lr: float,
        lion_lr_ratio: float,
        weight_decay: float,
        beta1: float,
        beta2: float,
        ns_steps: int,
        ns_coefficients: NSCoeff,
        adjust_lr_fn: Optional[str],
        is_muon_step: bool,
) -> None:
    """Functional API that performs the LionMuon algorithm computation."""
    _single_tensor_lion_muon(
        params,
        grads,
        momentum_bufs,
        lr=lr,
        lion_lr_ratio=lion_lr_ratio,
        weight_decay=weight_decay,
        beta1=beta1,
        beta2=beta2,
        ns_steps=ns_steps,
        ns_coefficients=ns_coefficients,
        adjust_lr_fn=adjust_lr_fn,
        is_muon_step=is_muon_step,
    )


def _single_tensor_lion_muon(
        params: List[torch.Tensor],
        grads: List[torch.Tensor],
        momentum_bufs: List[torch.Tensor],
        *,
        lr: float,
        lion_lr_ratio: float,
        weight_decay: float,
        beta1: float,
        beta2: float,
        ns_steps: int,
        ns_coefficients: NSCoeff,
        adjust_lr_fn: Optional[str],
        is_muon_step: bool,
) -> None:
    """Single tensor LionMuon update."""
    ns_coefficients = resolve_ns_coefficients(ns_coefficients, _COEFFICIENTS)
    plr = lr if is_muon_step else lion_lr_ratio * lr

    for i, param in enumerate(params):
        grad = grads[i]
        momentum_buf = momentum_bufs[i]

        # flatten to 2D (matches the reference; conv weights -> (out, -1))
        g = grad.reshape(grad.size(0), -1) if grad.ndim > 2 else grad

        # Lion interpolation direction (uses the pre-update momentum buffer)
        direction = momentum_buf * beta1 + g * (1 - beta1)

        if is_muon_step:
            # Newton-Schulz orthogonalization + Moonshot RMS-matching scaling
            update = zeropower_via_newtonschulz5(direction, ns_steps, ns_coefficients, eps=MUON_EPS)
            update = update * get_lr_scale(update.shape, adjust_lr_fn)
        else:
            # Lion: pure sign
            update = torch.sign(direction)

        update = update.reshape(param.shape).to(param.dtype)

        # apply weight decay and update
        if weight_decay > 0:
            param.mul_(1 - plr * weight_decay)
        param.add_(update, alpha=-plr)

        # update momentum (beta2 EMA) after forming the direction
        momentum_buf.mul_(beta2).add_(g, alpha=1 - beta2)


class LionMuon(torch.optim.Optimizer):
    """LionMuon - Alternating Spectral and Sign Descent

    Combines LionMuon for 2D+ parameters (weight matrices) with AdamW for 1D parameters (biases, norms)
    and parameter groups with 'simple=True' set. Every `muon_every_k` steps a full Newton-Schulz (Muon)
    update is used; all other steps use a cheap elementwise sign (Lion) update.
    """

    def __init__(
            self,
            params: ParamsT,
            lr: float = 2e-3,
            lion_lr_ratio: float = 0.01,
            weight_decay: float = 0.0,
            betas: Tuple[float, float] = (0.95, 0.99),
            ns_steps: int = DEFAULT_NS_STEPS,
            ns_coefficients: NSCoeff = "original",
            muon_every_k: int = 5,
            adjust_lr_fn: Optional[str] = "match_rms_adamw",
            adamw_lr_ratio: Optional[float] = 1.0,
            adamw_betas: Tuple[float, float] = (0.8, 0.999),
            adamw_eps: float = 1e-8,
            adamw_wd: Optional[float] = None,
            verbose: bool = False,
    ):
        """ Create LionMuon optimizer.
        Args:
            params: Iterable of parameters or dicts defining parameter groups
            lr: Learning rate for Muon (Newton-Schulz) steps (default: 2e-3)
            lion_lr_ratio: Lion (sign) step lr as a fraction of `lr` (default: 0.01)
            weight_decay: Weight decay coefficient for the Muon/Lion branch
            betas: (beta1, beta2) - beta1 interpolation for the direction, beta2 EMA for the buffer.
                Setting beta1 == beta2 gives the SignMuon (single-momentum) special case.
            ns_steps: Number of Newton-Schulz iterations for Muon steps
            ns_coefficients: Coefficients for the NS iteration ("original" matches the reference)
            muon_every_k: Use a full Muon step every K steps, Lion (sign) for the rest
                (K=1: pure Muon; use a very large K for pure Lion/Signum)
            adjust_lr_fn: Shape-based lr scale for Muon steps ("match_rms_adamw" = 0.2*sqrt(max(dim)))
            adamw_lr_ratio: lr multiplier for the AdamW fallback
            adamw_betas: AdamW beta coefficients for the fallback
            adamw_eps: AdamW epsilon for the fallback
            adamw_wd: AdamW weight decay for the fallback (defaults to `weight_decay`)
            verbose: Log parameter routing decisions (Muon vs AdamW)
        """
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        beta1, beta2 = betas
        if not 0.0 <= beta1 < 1.0:
            raise ValueError(f"Invalid beta1 value: {beta1}")
        if not 0.0 <= beta2 < 1.0:
            raise ValueError(f"Invalid beta2 value: {beta2}")
        if muon_every_k < 1:
            raise ValueError(f"Invalid muon_every_k: {muon_every_k}")

        if adamw_wd is None:
            adamw_wd = weight_decay

        defaults = dict(
            lr=lr,
            lion_lr_ratio=lion_lr_ratio,
            weight_decay=weight_decay,
            betas=betas,
            ns_steps=ns_steps,
            ns_coefficients=ns_coefficients,
            muon_every_k=muon_every_k,
            adjust_lr_fn=adjust_lr_fn,
            adamw_lr_ratio=adamw_lr_ratio,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
            adamw_wd=adamw_wd,
            verbose=verbose,
        )
        super().__init__(params, defaults)

        self._step_count = 0

    def _is_muon_step(self) -> bool:
        k = self.param_groups[0]["muon_every_k"]
        return k <= 1 or (self._step_count % k) == 0

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        is_muon_step = self._is_muon_step()
        self._step_count += 1

        verbose = self.defaults.get("verbose", False)
        muon_count = 0
        adamw_count = 0
        routing_reasons = {} if verbose else None

        for group in self.param_groups:
            muon_params = []
            muon_grads = []
            muon_momentum_bufs = []

            adamw_params = []
            adamw_grads = []
            adamw_exp_avgs = []
            adamw_exp_avg_sqs = []
            adamw_state_steps = []

            for p in group["params"]:
                if p.grad is None:
                    continue

                if p.grad.is_sparse:
                    raise RuntimeError("LionMuon does not support sparse gradients")

                state = self.state[p]

                if "use_muon" not in state:
                    reason = None
                    if group.get("simple", False):
                        state["use_muon"] = False
                        if verbose:
                            reason = "simple_flag"
                    else:
                        if verbose:
                            suitable, reason = _is_suitable_for_muon(p, return_reason=True)
                        else:
                            suitable = _is_suitable_for_muon(p, return_reason=False)
                        state["use_muon"] = suitable

                    if routing_reasons is not None and reason is not None:
                        shape_str = "x".join(str(s) for s in p.shape)
                        routing_reasons.setdefault(shape_str, []).append(reason)

                use_muon = state["use_muon"]
                if use_muon:
                    muon_params.append(p)
                    muon_grads.append(p.grad)
                    muon_count += 1

                    if "momentum_buffer" not in state:
                        n = p.reshape(p.size(0), -1).size(1) if p.ndim > 2 else p.size(1)
                        state["momentum_buffer"] = torch.zeros(
                            (p.size(0), n), device=p.device, dtype=p.dtype)
                    muon_momentum_bufs.append(state["momentum_buffer"])
                else:
                    adamw_params.append(p)
                    adamw_grads.append(p.grad)
                    adamw_count += 1

                    if "step" not in state:
                        state["step"] = torch.tensor(0.)
                        state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)

                    adamw_exp_avgs.append(state["exp_avg"])
                    adamw_exp_avg_sqs.append(state["exp_avg_sq"])
                    adamw_state_steps.append(state["step"])

            if muon_params:
                beta1, beta2 = group["betas"]
                lion_muon(
                    muon_params,
                    muon_grads,
                    muon_momentum_bufs,
                    lr=group["lr"],
                    lion_lr_ratio=group["lion_lr_ratio"],
                    weight_decay=group["weight_decay"],
                    beta1=beta1,
                    beta2=beta2,
                    ns_steps=group["ns_steps"],
                    ns_coefficients=group["ns_coefficients"],
                    adjust_lr_fn=group["adjust_lr_fn"],
                    is_muon_step=is_muon_step,
                )

            if adamw_params:
                beta1, beta2 = group["adamw_betas"]
                adamw(
                    adamw_params,
                    adamw_grads,
                    adamw_exp_avgs,
                    adamw_exp_avg_sqs,
                    [],
                    adamw_state_steps,
                    foreach=None,
                    amsgrad=False,
                    beta1=beta1,
                    beta2=beta2,
                    lr=group["adamw_lr_ratio"] * group["lr"],
                    weight_decay=group["adamw_wd"],
                    eps=group["adamw_eps"],
                    caution=False,
                    maximize=False,
                    capturable=False,
                    max_lr=None,
                )

        if routing_reasons and len(routing_reasons) > 0:
            _logger.info(
                f"LionMuon parameter routing: {muon_count} LionMuon, {adamw_count} AdamW "
                f"({'Muon' if is_muon_step else 'Lion'} step)")

        return loss

    def bind_model(self, model: torch.nn.Module):
        """Bind model (kept for interface parity with other timm optimizers)."""
        self._model_named_parameters = lambda: model.named_parameters()
