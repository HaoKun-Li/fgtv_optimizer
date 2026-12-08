""" OLion Optimizer

OLion (Orthogonal Lion): Approaching the Hadamard Ideal by Intersecting Spectral and l-inf Implicit Biases.

OLion combines spectral control (from Muon: orthogonalized update directions via Newton-Schulz) with
l-inf-style coordinate control (from Lion: elementwise sign updates). For matrix parameters it forms a
double-momentum direction, orthogonalizes it with a few Newton-Schulz iterations, applies an elementwise
sign, and optionally rescales for magnitude alignment. It preserves Muon's memory efficiency (momentum-level
state only) while adding sign-based updates, and pairs with an AdamW fallback for 1D / scalar parameters
(biases, norms, etc.) and parameter groups with 'simple=True' set.

Based on the reference implementation (nanoGPT / SiT / Llama variants in the OLion repo):
- https://github.com/kv-wang/OLion
- Keller Jordan's Muon https://github.com/KellerJordan/Muon

This is the paper variant (Newton-Schulz orthogonalization followed by sign), with the scaling semantics
of the SiT/Llama implementations.

Hacked together for timm.
"""
import logging
import math
from typing import List, Optional, Tuple

import torch

from ._types import ParamsT
from .adamw import adamw
from .nadamw import nadamw
from .muon import (
    DEFAULT_NS_STEPS,
    MUON_EPS,
    NSCoeff,
    _COEFFICIENTS,
    _is_suitable_for_muon,
    reshape_for_muon,
    resolve_ns_coefficients,
)

_logger = logging.getLogger(__name__)


def zeropower_via_newtonschulz5(
        G: torch.Tensor,
        steps: int,
        coefficients: List[Tuple[float, float, float]],
        eps: float = MUON_EPS,
) -> torch.Tensor:
    """Newton-Schulz quintic orthogonalization matching the OLion reference implementation.

    The reference normalizes by the Frobenius norm (`X.norm(dim=(-2, -1))`), unlike timm's shared Muon
    helper which uses the spectral norm. Supports 2D and batched 3D (per-matrix Frobenius norm) inputs.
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


def apply_scaling(update: torch.Tensor, rms_scale: bool = True) -> torch.Tensor:
    """Magnitude alignment applied after sign (matches SiT/Llama OLion `apply_scaling`)."""
    if rms_scale:
        # https://github.com/MoonshotAI/Moonlight (rms scale)
        update *= 0.2 * math.sqrt(max(update.size(-2), update.size(-1)))
    else:
        # https://github.com/KellerJordan/Muon
        update *= math.sqrt(max(1.0, update.size(-2) / update.size(-1)))
    return update


def olion(
        params: List[torch.Tensor],
        grads: List[torch.Tensor],
        momentum_bufs: List[torch.Tensor],
        *,
        lr: float,
        weight_decay: float,
        momentum: float,
        momentum_2: float,
        nesterov: bool,
        ns_steps: int,
        ns_coefficients: NSCoeff,
        eps: float,
        rms_scale: bool,
        use_scale: bool,
        conv_mode: str,
        normalize_spatial: bool,
) -> None:
    """Functional API that performs the OLion algorithm computation."""
    _single_tensor_olion(
        params,
        grads,
        momentum_bufs,
        lr=lr,
        weight_decay=weight_decay,
        momentum=momentum,
        momentum_2=momentum_2,
        nesterov=nesterov,
        ns_steps=ns_steps,
        ns_coefficients=ns_coefficients,
        eps=eps,
        rms_scale=rms_scale,
        use_scale=use_scale,
        conv_mode=conv_mode,
        normalize_spatial=normalize_spatial,
    )


def _single_tensor_olion(
        params: List[torch.Tensor],
        grads: List[torch.Tensor],
        momentum_bufs: List[torch.Tensor],
        *,
        lr: float,
        weight_decay: float,
        momentum: float,
        momentum_2: float,
        nesterov: bool,
        ns_steps: int,
        ns_coefficients: NSCoeff,
        eps: float,
        rms_scale: bool,
        use_scale: bool,
        conv_mode: str,
        normalize_spatial: bool,
) -> None:
    """Single tensor OLion update."""
    ns_coefficients = resolve_ns_coefficients(ns_coefficients, _COEFFICIENTS)

    for i, param in enumerate(params):
        grad = grads[i]
        momentum_buf = momentum_bufs[i]

        # double momentum: buffer uses momentum_2, update blend uses momentum (nesterov)
        momentum_buf.lerp_(grad, 1 - momentum_2)
        if nesterov:
            update = grad.lerp(momentum_buf, momentum)
        else:
            update = momentum_buf

        # reshape for processing (handle 3D+ tensors like conv weights)
        if update.ndim >= 3:
            update_reshaped, original_shape = reshape_for_muon(update, mode=conv_mode)
        else:
            update_reshaped = update
            original_shape = update.shape

        # Newton-Schulz orthogonalization
        update_ortho = zeropower_via_newtonschulz5(
            update_reshaped,
            ns_steps,
            ns_coefficients,
            eps=MUON_EPS,
        )

        # elementwise sign (OLion-specific, l-inf coordinate control)
        update_ortho = torch.sign(update_ortho)

        # RMS-aligned rescaling (min-dim)
        if use_scale:
            scale = math.sqrt(min(update_ortho.size(-2), update_ortho.size(-1))) / (update_ortho.norm() + eps)
            update_ortho = update_ortho * scale

        # magnitude alignment (applied on the reshaped matrix)
        update_ortho = apply_scaling(update_ortho, rms_scale)

        # permute back for batched conv mode and restore original shape
        if conv_mode == "batched" and update_ortho.ndim >= 3:
            if normalize_spatial:
                update_ortho = update_ortho * (update_ortho.shape[0] ** -0.5)
            update_ortho = update_ortho.permute(1, 2, 0)
        update_ortho = update_ortho.reshape(original_shape)

        # apply weight decay and update
        param.mul_(1 - lr * weight_decay)
        param.add_(update_ortho, alpha=-lr)


class OLion(torch.optim.Optimizer):
    """OLion - Orthogonal Lion

    Combines OLion for 2D+ parameters (weight matrices) with AdamW for 1D parameters (biases, norms) and
    parameter groups with 'simple=True' set.
    """

    def __init__(
            self,
            params: ParamsT,
            lr: float = 0.02,
            weight_decay: float = 0.0,
            momentum: float = 0.95,
            momentum_2: float = 0.98,
            nesterov: bool = True,
            ns_steps: int = DEFAULT_NS_STEPS,
            ns_coefficients: NSCoeff = "original",
            eps: float = 1e-8,
            rms_scale: bool = True,
            use_scale: bool = True,
            conv_mode: str = "flatten",
            normalize_spatial: bool = True,
            adamw_lr_ratio: Optional[float] = 1.0,
            betas: Tuple[float, float] = (0.9, 0.95),
            adamw_eps: Optional[float] = None,
            verbose: bool = False,
    ):
        """ Create OLion optimizer.
        Args:
            params: Iterable of parameters or dicts defining parameter groups
            lr: Learning rate (default: 0.02 for OLion parameters)
            weight_decay: Weight decay coefficient for OLion parameters
            momentum: Momentum factor for the Nesterov update blend (default: 0.95)
            momentum_2: EMA coefficient for the momentum buffer (double momentum, default: 0.98)
            nesterov: Whether to use Nesterov-style momentum
            ns_steps: Number of Newton-Schulz iterations
            ns_coefficients: Coefficients for NS iteration ("original" matches the OLion reference)
            eps: Numerical stability epsilon for the RMS-alignment scaling
            rms_scale: Apply Moonlight-style magnitude alignment (0.2 * sqrt(max(dim))); if False use
                the original Muon scaling sqrt(max(1, out/in))
            use_scale: Apply min-dim RMS-aligned rescaling after the sign
            conv_mode: How to handle convolutions - "flatten" or "batched"
            normalize_spatial: Whether to normalize by sqrt(spatial_size) in batched mode
            adamw_lr_ratio: lr multiplier for the AdamW fallback
            betas: AdamW beta coefficients
            adamw_eps: Epsilon for the AdamW fallback (defaults to `eps`)
            verbose: Log parameter routing decisions (OLion vs AdamW)
        """
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if not 0.0 <= momentum_2 < 1.0:
            raise ValueError(f"Invalid momentum_2 value: {momentum_2}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if conv_mode not in ["flatten", "batched"]:
            raise ValueError(f"Invalid conv_mode: {conv_mode}")

        if adamw_eps is None:
            adamw_eps = eps

        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            momentum_2=momentum_2,
            nesterov=nesterov,
            ns_steps=ns_steps,
            ns_coefficients=ns_coefficients,
            eps=eps,
            rms_scale=rms_scale,
            use_scale=use_scale,
            conv_mode=conv_mode,
            normalize_spatial=normalize_spatial,
            adamw_lr_ratio=adamw_lr_ratio,
            betas=betas,
            adamw_eps=adamw_eps,
            verbose=verbose,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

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
                    raise RuntimeError("OLion does not support sparse gradients")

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
                        state["momentum_buffer"] = torch.zeros_like(p, memory_format=torch.preserve_format)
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
                olion(
                    muon_params,
                    muon_grads,
                    muon_momentum_bufs,
                    lr=group["lr"],
                    weight_decay=group["weight_decay"],
                    momentum=group["momentum"],
                    momentum_2=group["momentum_2"],
                    nesterov=group["nesterov"],
                    ns_steps=group["ns_steps"],
                    ns_coefficients=group["ns_coefficients"],
                    eps=group["eps"],
                    rms_scale=group["rms_scale"],
                    use_scale=group["use_scale"],
                    conv_mode=group["conv_mode"],
                    normalize_spatial=group["normalize_spatial"],
                )

            if adamw_params:
                beta1, beta2 = group["betas"]
                if group["nesterov"]:
                    nadamw(
                        adamw_params,
                        adamw_grads,
                        adamw_exp_avgs,
                        adamw_exp_avg_sqs,
                        adamw_state_steps,
                        foreach=None,
                        beta1=beta1,
                        beta2=beta2,
                        lr=group["adamw_lr_ratio"] * group["lr"],
                        weight_decay=group["weight_decay"],
                        eps=group["adamw_eps"],
                        caution=False,
                        maximize=False,
                        capturable=False,
                        max_lr=None,
                    )
                else:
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
                        weight_decay=group["weight_decay"],
                        eps=group["adamw_eps"],
                        caution=False,
                        maximize=False,
                        capturable=False,
                        max_lr=None,
                    )

        if routing_reasons and len(routing_reasons) > 0:
            _logger.info(f"OLion parameter routing: {muon_count} OLion, {adamw_count} AdamW")

        return loss

    def bind_model(self, model: torch.nn.Module):
        """Bind model (kept for interface parity with other timm optimizers)."""
        self._model_named_parameters = lambda: model.named_parameters()
