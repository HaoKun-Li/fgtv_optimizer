""" NAMO and NAMO-D Optimizers

Adaptive Moment Estimation with Orthogonalized Momentum (NAMO) and its column-wise variant (NAMO-D).

NAMO combines Muon-style orthogonalized momentum with an Adam-style adaptive learning rate derived from
accumulated gradient norms, paired with an AdamW fallback for 1D / scalar parameters (biases, norms, etc.)
and parameter groups with 'simple=True' set. NAMO-D applies the same adaptation in a column-wise fashion.

Based on:
- The reference NAMO implementation (Zhang, Liu, Schaeffer)
- Keller Jordan's Muon https://github.com/KellerJordan/Muon
- Existing timm Muon / AdaMuonAdam implementations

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
        safety_factor: float = 1.0,
) -> torch.Tensor:
    """Newton-Schulz quintic orthogonalization matching the reference NAMO implementation.

    Unlike timm's shared Muon helper (which normalizes by the spectral norm), this divides by the
    Frobenius norm (`X.norm()`) exactly as the reference NAMO code does, so results match bit-for-bit
    (up to bf16 rounding). Supports 2D and batched 3D (per-matrix Frobenius norm) inputs.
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
        X = X / (X.norm() * safety_factor + eps)
    else:
        transposed = G.size(-2) > G.size(-1)
        if transposed:
            X = X.mT
        X = X / (X.norm(dim=(-2, -1), keepdim=True) * safety_factor + eps)

    for a, b, c in coeff_sequence:
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X

    if transposed:
        X = X.mT if G.ndim != 2 else X.T
    return X



def zeropower_via_svd(G: torch.Tensor) -> torch.Tensor:
    """Compute the exact orthogonalization of G (UV^T where USV^T = G is the SVD).

    More accurate than Newton-Schulz but potentially slower.
    """
    assert G.ndim == 2, "Exact SVD orthogonalization only supports 2D tensors"
    original_dtype = G.dtype
    G_float = G.float()
    U, _S, Vt = torch.linalg.svd(G_float, full_matrices=False)
    return (U @ Vt).to(original_dtype)


def _nanmean(x: torch.Tensor) -> torch.Tensor:
    mask = ~torch.isnan(x)
    count = mask.sum()
    mean = torch.where(mask, x, torch.zeros_like(x)).sum() / count.clamp(min=1)
    return torch.where(count > 0, mean, torch.full_like(mean, float("nan")))


def _col_norms(x_2d: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(x_2d, dim=0)  # [n]


def adjust_lr_for_muon(lr, param_shape: torch.Size, scale_coeff: float):
    """Scale lr by sqrt(max(A, B)) with a tunable coefficient (matches reference NAMO).

    ``lr`` may be a float or a 0-d tensor; the return type follows the input.
    """
    A, B = param_shape[:2]
    return lr * (scale_coeff * math.sqrt(max(A, B)))


def namo(
        params: List[torch.Tensor],
        grads: List[torch.Tensor],
        momentum_bufs: List[torch.Tensor],
        v_squareds: List[torch.Tensor],
        state_steps: List[torch.Tensor],
        *,
        lr: float,
        weight_decay: float,
        momentum: float,
        mu2: float,
        adamnorm_eps: float,
        nesterov: bool,
        ns_steps: int,
        ns_coefficients: NSCoeff,
        eps: float,
        safety_factor: float,
        scale_coeff: float,
        use_exact_svd: bool,
        conv_mode: str,
        normalize_spatial: bool,
) -> None:
    """Functional API that performs the NAMO algorithm computation."""
    _single_tensor_namo(
        params,
        grads,
        momentum_bufs,
        v_squareds,
        state_steps,
        lr=lr,
        weight_decay=weight_decay,
        momentum=momentum,
        mu2=mu2,
        adamnorm_eps=adamnorm_eps,
        nesterov=nesterov,
        ns_steps=ns_steps,
        ns_coefficients=ns_coefficients,
        eps=eps,
        safety_factor=safety_factor,
        scale_coeff=scale_coeff,
        use_exact_svd=use_exact_svd,
        conv_mode=conv_mode,
        normalize_spatial=normalize_spatial,
    )


def _single_tensor_namo(
        params: List[torch.Tensor],
        grads: List[torch.Tensor],
        momentum_bufs: List[torch.Tensor],
        v_squareds: List[torch.Tensor],
        state_steps: List[torch.Tensor],
        *,
        lr: float,
        weight_decay: float,
        momentum: float,
        mu2: float,
        adamnorm_eps: float,
        nesterov: bool,
        ns_steps: int,
        ns_coefficients: NSCoeff,
        eps: float,
        safety_factor: float,
        scale_coeff: float,
        use_exact_svd: bool,
        conv_mode: str,
        normalize_spatial: bool,
) -> None:
    """Single tensor NAMO update."""
    ns_coefficients = resolve_ns_coefficients(ns_coefficients, _COEFFICIENTS)

    for i, param in enumerate(params):
        grad = grads[i]
        momentum_buf = momentum_bufs[i]
        v_squared = v_squareds[i]
        step_t = state_steps[i]

        # gradient norm of the raw gradient (AdamNorm-style denominator accumulation)
        gn = torch.linalg.vector_norm(grad)

        # momentum update
        momentum_buf.lerp_(grad, 1 - momentum)
        if nesterov:
            update = grad.lerp(momentum_buf, momentum)
        else:
            update = momentum_buf.clone()
        gn_m = torch.linalg.vector_norm(update)

        # EMA of squared grad norm
        v_squared.mul_(mu2).add_(gn * gn, alpha=(1.0 - mu2))

        # reshape for processing (handle 3D+ tensors like conv weights)
        if update.ndim >= 3:
            update_reshaped, original_shape = reshape_for_muon(update, mode=conv_mode)
        else:
            update_reshaped = update
            original_shape = update.shape

        # orthogonalization
        if use_exact_svd:
            u = zeropower_via_svd(update_reshaped)
        else:
            u = zeropower_via_newtonschulz5(
                update_reshaped,
                ns_steps,
                ns_coefficients,
                eps=eps,
                safety_factor=safety_factor,
            )

        # AdamNorm-style bias-corrected adaptive lr
        step_t += 1
        bc1 = 1.0 - momentum ** step_t
        bc2 = 1.0 - mu2 ** step_t
        v_t = v_squared.sqrt() + adamnorm_eps
        adaptive_lr = (lr * bc2.sqrt() / (bc1 + 1e-12)) * (gn_m / v_t)
        adaptive_lr_clamped = adaptive_lr.clamp(max=1.0)

        # spatial normalization for batched conv mode
        if conv_mode == "batched" and u.ndim >= 3:
            if normalize_spatial:
                u = u * (u.shape[0] ** -0.5)
            u = u.permute(1, 2, 0)
        u = u.reshape(original_shape)

        # scale update with tunable coeff
        adjusted_lr = adjust_lr_for_muon(adaptive_lr, param.shape, scale_coeff).clamp(max=1.0)

        # apply weight decay
        param.mul_(1.0 - weight_decay * adaptive_lr_clamped)

        # apply update
        param.add_(u * adjusted_lr.to(u.dtype), alpha=-1.0)


def namo_d(
        params: List[torch.Tensor],
        grads: List[torch.Tensor],
        momentum_bufs: List[torch.Tensor],
        Vs: List[torch.Tensor],
        state_steps: List[torch.Tensor],
        *,
        lr: float,
        weight_decay: float,
        momentum: float,
        mu2: float,
        adamnorm_eps: float,
        nesterov: bool,
        ns_steps: int,
        ns_coefficients: NSCoeff,
        eps: float,
        safety_factor: float,
        scale_coeff: float,
        col_state_clamp_c: float,
        use_exact_svd: bool,
) -> None:
    """Functional API that performs the NAMO-D algorithm computation."""
    _single_tensor_namo_d(
        params,
        grads,
        momentum_bufs,
        Vs,
        state_steps,
        lr=lr,
        weight_decay=weight_decay,
        momentum=momentum,
        mu2=mu2,
        adamnorm_eps=adamnorm_eps,
        nesterov=nesterov,
        ns_steps=ns_steps,
        ns_coefficients=ns_coefficients,
        eps=eps,
        safety_factor=safety_factor,
        scale_coeff=scale_coeff,
        col_state_clamp_c=col_state_clamp_c,
        use_exact_svd=use_exact_svd,
    )


def _single_tensor_namo_d(
        params: List[torch.Tensor],
        grads: List[torch.Tensor],
        momentum_bufs: List[torch.Tensor],
        Vs: List[torch.Tensor],
        state_steps: List[torch.Tensor],
        *,
        lr: float,
        weight_decay: float,
        momentum: float,
        mu2: float,
        adamnorm_eps: float,
        nesterov: bool,
        ns_steps: int,
        ns_coefficients: NSCoeff,
        eps: float,
        safety_factor: float,
        scale_coeff: float,
        col_state_clamp_c: float,
        use_exact_svd: bool,
) -> None:
    """Single tensor NAMO-D (column-wise) update."""
    ns_coefficients = resolve_ns_coefficients(ns_coefficients, _COEFFICIENTS)

    for i, param in enumerate(params):
        grad = grads[i]
        momentum_buf = momentum_bufs[i]
        V = Vs[i]  # float32 [n]
        step_t = state_steps[i]

        # flatten to 2D: [m, n]
        g2 = grad.reshape(grad.size(0), -1) if grad.ndim > 2 else grad

        # update V with column-wise grad norms
        nc_G = _col_norms(g2).to(dtype=V.dtype)
        V.mul_(mu2).addcmul_(nc_G, nc_G, value=(1.0 - mu2))

        # momentum update: buf = mu * buf + (1 - mu) * g2
        momentum_buf.lerp_(g2, 1.0 - momentum)

        # choose M for update (Nesterov or not)
        if nesterov:
            M = g2.lerp(momentum_buf, momentum)
        else:
            M = momentum_buf.clone()

        # orthogonal direction O = Orth(M)
        if use_exact_svd:
            O2 = zeropower_via_svd(M)
        else:
            O2 = zeropower_via_newtonschulz5(
                M,
                ns_steps,
                ns_coefficients,
                eps=eps,
                safety_factor=safety_factor,
            )

        # bias-correction scalars (Adam-style)
        step_t += 1
        bc1 = 1.0 - momentum ** step_t
        bc2 = 1.0 - mu2 ** step_t
        base_lr = lr * bc2.sqrt() / (bc1 + 1e-12)

        # per-col scale: ||M_col|| / (sqrt(V) + eps)
        nc_M = _col_norms(M).to(dtype=V.dtype)
        denom = V.sqrt() + adamnorm_eps
        col_scale = nc_M / denom

        # clamp toward the average
        if 0.0 < float(col_state_clamp_c) <= 1.0:
            c = float(col_state_clamp_c)
            mu = _nanmean(col_scale)
            floor = torch.where(
                torch.isfinite(mu) & (mu > 0),
                mu * c,
                col_scale.new_zeros(()),
            )
            ceil = torch.where(
                torch.isfinite(mu) & (mu > 0),
                mu / c,
                col_scale.new_full((), float("inf")),
            )
            torch.clamp(col_scale, min=floor, max=ceil, out=col_scale)

        # weight decay uses un-shaped per-col lr
        col_lr_wd = (col_scale * base_lr).clamp(max=1.0)
        decay = col_lr_wd.mul(-weight_decay).add_(1.0).clamp_min_(0.0)

        # apply per-column decay to parameters
        p2 = param.reshape(param.size(0), -1) if param.ndim > 2 else param
        p2.mul_(decay.to(dtype=p2.dtype).unsqueeze(0))

        # update uses shaped per-col lr
        shape_lr = adjust_lr_for_muon(base_lr, param.shape, scale_coeff)
        col_lr_up = (col_scale * shape_lr).clamp(max=1.0)
        p2.addcmul_(O2.to(dtype=p2.dtype), col_lr_up.to(dtype=p2.dtype).unsqueeze(0), value=-1.0)


class NAMO(torch.optim.Optimizer):
    """NAMO - Adaptive Moment Estimation with Orthogonalized Momentum

    Combines NAMO for 2D+ parameters (weight matrices) with AdamW for 1D parameters (biases, norms) and
    parameter groups with 'simple=True' set.
    """

    def __init__(
            self,
            params: ParamsT,
            lr: float = 1e-2,
            weight_decay: float = 0.1,
            momentum: float = 0.95,
            mu2: float = 0.99,
            adamnorm_eps: float = 1e-8,
            adamw_eps: Optional[float] = None,
            nesterov: bool = True,
            ns_steps: int = DEFAULT_NS_STEPS,
            ns_coefficients: NSCoeff = "original",
            use_exact_svd: bool = False,
            scale_coeff: float = 0.2,
            eps: float = MUON_EPS,
            safety_factor: float = 1.0,
            conv_mode: str = "flatten",
            normalize_spatial: bool = True,
            adamw_lr_ratio: Optional[float] = 1.0,
            betas: Tuple[float, float] = (0.9, 0.95),
            verbose: bool = False,
    ):
        """ Create NAMO optimizer.
        Args:
            params: Iterable of parameters or dicts defining parameter groups
            lr: Learning rate (default: 1e-2 for NAMO parameters)
            weight_decay: Weight decay coefficient for NAMO parameters
            momentum: Momentum factor for NAMO
            mu2: EMA coefficient for the squared gradient norm (AdamNorm-style second moment)
            adamnorm_eps: Epsilon added to sqrt(v) in the adaptive lr denominator
            adamw_eps: Epsilon for the AdamW fallback (defaults to adamnorm_eps)
            nesterov: Whether to use Nesterov momentum
            ns_steps: Number of Newton-Schulz iterations
            ns_coefficients: Coefficients for NS iteration ("original" matches reference NAMO)
            use_exact_svd: Use exact SVD orthogonalization instead of Newton-Schulz
            scale_coeff: Tunable coefficient in the shape-based lr adjustment (0.2 in the paper)
            eps: Numerical stability epsilon for NS norm
            safety_factor: Multiplicative safety factor for NS norm
            conv_mode: How to handle convolutions - "flatten" or "batched"
            normalize_spatial: Whether to normalize by sqrt(spatial_size) in batched mode
            adamw_lr_ratio: lr multiplier for the AdamW fallback
            betas: AdamW beta coefficients
            verbose: Log parameter routing decisions (NAMO vs AdamW)
        """
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if not 0.0 <= mu2 < 1.0:
            raise ValueError(f"Invalid mu2 value: {mu2}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if conv_mode not in ["flatten", "batched"]:
            raise ValueError(f"Invalid conv_mode: {conv_mode}")

        if adamw_eps is None:
            adamw_eps = adamnorm_eps

        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            mu2=mu2,
            adamnorm_eps=adamnorm_eps,
            adamw_eps=adamw_eps,
            nesterov=nesterov,
            ns_steps=ns_steps,
            ns_coefficients=ns_coefficients,
            use_exact_svd=use_exact_svd,
            scale_coeff=scale_coeff,
            eps=eps,
            safety_factor=safety_factor,
            conv_mode=conv_mode,
            normalize_spatial=normalize_spatial,
            adamw_lr_ratio=adamw_lr_ratio,
            betas=betas,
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
            muon_v_squareds = []
            muon_state_steps = []

            adamw_params = []
            adamw_grads = []
            adamw_exp_avgs = []
            adamw_exp_avg_sqs = []
            adamw_state_steps = []

            for p in group["params"]:
                if p.grad is None:
                    continue

                if p.grad.is_sparse:
                    raise RuntimeError("NAMO does not support sparse gradients")

                state = self.state[p]

                # Determine routing on first encounter (cache in state)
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
                    if "v_squared" not in state:
                        state["v_squared"] = torch.zeros((), device=p.device, dtype=torch.float32)
                    if "step" not in state:
                        state["step"] = torch.tensor(0.)

                    muon_momentum_bufs.append(state["momentum_buffer"])
                    muon_v_squareds.append(state["v_squared"])
                    muon_state_steps.append(state["step"])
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
                namo(
                    muon_params,
                    muon_grads,
                    muon_momentum_bufs,
                    muon_v_squareds,
                    muon_state_steps,
                    lr=group["lr"],
                    weight_decay=group["weight_decay"],
                    momentum=group["momentum"],
                    mu2=group["mu2"],
                    adamnorm_eps=group["adamnorm_eps"],
                    nesterov=group["nesterov"],
                    ns_steps=group["ns_steps"],
                    ns_coefficients=group["ns_coefficients"],
                    eps=group["eps"],
                    safety_factor=group["safety_factor"],
                    scale_coeff=group["scale_coeff"],
                    use_exact_svd=group["use_exact_svd"],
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
            _logger.info(f"NAMO parameter routing: {muon_count} NAMO, {adamw_count} AdamW")

        return loss

    def bind_model(self, model: torch.nn.Module):
        """Bind model (kept for interface parity with other timm optimizers)."""
        self._model_named_parameters = lambda: model.named_parameters()


class NAMO_D(torch.optim.Optimizer):
    """NAMO-D - column-wise NAMO scaling for Muon-style orthogonal updates.

    Combines NAMO-D for 2D+ parameters (weight matrices) with AdamW for 1D parameters (biases, norms) and
    parameter groups with 'simple=True' set.
    """

    def __init__(
            self,
            params: ParamsT,
            lr: float = 1e-2,
            weight_decay: float = 0.1,
            momentum: float = 0.95,
            mu2: float = 0.99,
            adamnorm_eps: float = 1e-8,
            adamw_eps: Optional[float] = None,
            nesterov: bool = True,
            ns_steps: int = DEFAULT_NS_STEPS,
            ns_coefficients: NSCoeff = "original",
            use_exact_svd: bool = False,
            scale_coeff: float = 0.2,
            col_state_clamp_c: float = 0.75,
            eps: float = MUON_EPS,
            safety_factor: float = 1.0,
            adamw_lr_ratio: Optional[float] = 1.0,
            betas: Tuple[float, float] = (0.9, 0.95),
            verbose: bool = False,
    ):
        """ Create NAMO-D optimizer.
        Args:
            params: Iterable of parameters or dicts defining parameter groups
            lr: Learning rate (default: 1e-2 for NAMO-D parameters)
            weight_decay: Weight decay coefficient for NAMO-D parameters
            momentum: Momentum factor for NAMO-D
            mu2: EMA coefficient for the squared column-wise gradient norm
            adamnorm_eps: Epsilon added to sqrt(V) in the column scale denominator
            adamw_eps: Epsilon for the AdamW fallback (defaults to adamnorm_eps)
            nesterov: Whether to use Nesterov momentum
            ns_steps: Number of Newton-Schulz iterations
            ns_coefficients: Coefficients for NS iteration ("original" matches reference NAMO)
            use_exact_svd: Use exact SVD orthogonalization instead of Newton-Schulz
            scale_coeff: Tunable coefficient in the shape-based lr adjustment
            col_state_clamp_c: Clamp per-column scale toward its mean in [mean*c, mean/c] (0 disables)
            eps: Numerical stability epsilon for NS norm
            safety_factor: Multiplicative safety factor for NS norm
            adamw_lr_ratio: lr multiplier for the AdamW fallback
            betas: AdamW beta coefficients
            verbose: Log parameter routing decisions (NAMO-D vs AdamW)
        """
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if not 0.0 <= mu2 < 1.0:
            raise ValueError(f"Invalid mu2 value: {mu2}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")

        if adamw_eps is None:
            adamw_eps = adamnorm_eps

        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            mu2=mu2,
            adamnorm_eps=adamnorm_eps,
            adamw_eps=adamw_eps,
            nesterov=nesterov,
            ns_steps=ns_steps,
            ns_coefficients=ns_coefficients,
            use_exact_svd=use_exact_svd,
            scale_coeff=scale_coeff,
            col_state_clamp_c=col_state_clamp_c,
            eps=eps,
            safety_factor=safety_factor,
            adamw_lr_ratio=adamw_lr_ratio,
            betas=betas,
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
            muon_Vs = []
            muon_state_steps = []

            adamw_params = []
            adamw_grads = []
            adamw_exp_avgs = []
            adamw_exp_avg_sqs = []
            adamw_state_steps = []

            for p in group["params"]:
                if p.grad is None:
                    continue

                if p.grad.is_sparse:
                    raise RuntimeError("NAMO-D does not support sparse gradients")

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
                        state["V"] = torch.zeros(n, device=p.device, dtype=torch.float32)
                        state["step"] = torch.tensor(0.)

                    muon_momentum_bufs.append(state["momentum_buffer"])
                    muon_Vs.append(state["V"])
                    muon_state_steps.append(state["step"])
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
                namo_d(
                    muon_params,
                    muon_grads,
                    muon_momentum_bufs,
                    muon_Vs,
                    muon_state_steps,
                    lr=group["lr"],
                    weight_decay=group["weight_decay"],
                    momentum=group["momentum"],
                    mu2=group["mu2"],
                    adamnorm_eps=group["adamnorm_eps"],
                    nesterov=group["nesterov"],
                    ns_steps=group["ns_steps"],
                    ns_coefficients=group["ns_coefficients"],
                    eps=group["eps"],
                    safety_factor=group["safety_factor"],
                    scale_coeff=group["scale_coeff"],
                    col_state_clamp_c=group["col_state_clamp_c"],
                    use_exact_svd=group["use_exact_svd"],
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
            _logger.info(f"NAMO-D parameter routing: {muon_count} NAMO-D, {adamw_count} AdamW")

        return loss

    def bind_model(self, model: torch.nn.Module):
        """Bind model (kept for interface parity with other timm optimizers)."""
        self._model_named_parameters = lambda: model.named_parameters()
