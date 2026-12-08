"""FgTV: Frequency-Guided Time-Varying Optimizer.

Reference:
    Frequency-Guided Time-Varying Optimizer for Training Vision Transformers
    https://openreview.net/forum?id=GBRtCuZs65

FgTV maintains two complementary update branches and interpolates between them with a
cosine schedule that follows the low-to-high frequency progression of training:

- an orthogonal branch (Muon-style Newton-Schulz) for isotropic early exploration,
- an adaptive branch (AdamW-style element-wise rescaling) for anisotropic late refinement.

The interpolation coefficient follows Eq. (5) of the paper::

    alpha_t = alpha_min + (alpha_0 - alpha_min) * (1 + cos(pi * (t / T) ** k)) / 2

The fused update at iteration ``t`` is::

    update = alpha_t * lr_m * O_t * scale + (1 - alpha_t) * lr_a * A_t
    scale  = s * sqrt(max(out_features, in_features))

with decoupled weight decay using the mean of the two branch learning rates, matching
Algorithm 1 in the paper.

This implementation reuses the Newton-Schulz iteration and parameter routing helpers from
:mod:`timm.optim.muon`. Matrix-like parameters (2D and higher) use both branches, while
1D parameters (biases, normalization affine weights) fall back to the adaptive branch.
"""
import math
import warnings
from typing import Optional, Tuple

import torch
from torch.optim.optimizer import Optimizer

from ._types import ParamsT
from .muon import (
    _COEFFICIENTS,
    DEFAULT_NS_STEPS,
    MUON_EPS,
    NSCoeff,
    _is_suitable_for_muon,
    get_lr_scale,
    reshape_for_muon,
    resolve_ns_coefficients,
    zeropower_via_newtonschulz,
)

__all__ = ['FgTV', 'fgtv_alpha']


def fgtv_alpha(
        step: float,
        total_steps: int,
        alpha_0: float = 1.0,
        alpha_min: float = 0.1,
        k: float = 3.0,
) -> float:
    """Cosine interpolation coefficient from Eq. (5) of the FgTV paper.

    Args:
        step: Current optimization step (1-based).
        total_steps: Total number of optimization steps ``T``.
        alpha_0: Initial weight of the orthogonal branch.
        alpha_min: Final weight of the orthogonal branch.
        k: Curvature exponent controlling the transition shape.

    Returns:
        The interpolation coefficient ``alpha_t`` in ``[alpha_min, alpha_0]``.
    """
    if total_steps is None or total_steps <= 0:
        raise ValueError(
            'FgTV needs the total number of iterations T; pass `total_steps` to the constructor '
            'or call `optimizer.set_total_steps(T)` before training.'
        )
    progress = min(max(float(step) / float(total_steps), 0.0), 1.0)
    cos_factor = 0.5 * (1.0 + math.cos(math.pi * progress ** k))
    return alpha_min + (alpha_0 - alpha_min) * cos_factor


class FgTV(Optimizer):
    """Frequency-Guided Time-Varying Optimizer (FgTV).

    Combines a Muon-style orthogonal branch with an AdamW-style adaptive branch, fused by
    a cosine schedule ``alpha_t``. Matrix parameters are updated by both branches; 1D
    parameters (biases, norm weights) and parameters in groups with ``simple=True`` use
    the adaptive branch only.

    Args:
        params: Iterable of parameters or parameter groups.
        lr: Learning rate for the orthogonal branch ``eta_m``.
        weight_decay: Decoupled weight decay coefficient.
        momentum: Momentum coefficient ``beta_1`` shared by both branches.
        betas: ``(beta_1, beta_2)`` pair. ``beta_1`` is only used if ``momentum`` is
            not explicitly given; ``beta_2`` is the second-moment decay.
        eps: Numerical stability constant for the adaptive branch.
        nesterov: Whether to use the Nesterov-style momentum update.
        ns_steps: Number of Newton-Schulz iterations.
        ns_coefficients: Newton-Schulz coefficients, either a preset name
            (``"quintic"``, ``"original"``, ``"polar_express"``) or an explicit list.
        alpha_0: Initial orthogonal-branch weight.
        alpha_min: Final orthogonal-branch weight.
        k_decay: Curvature exponent ``k`` of the cosine schedule.
        rms_scale: RMS alignment constant ``s`` (0.2 in the paper).
        adamw_lr_ratio: ``eta_a / eta_m`` ratio for the adaptive branch.
        conv_mode: How to handle conv weights, ``"flatten"`` or ``"batched"``.
        normalize_spatial: Whether to normalize by ``sqrt(spatial_size)`` in batched mode.
        safety_factor: Multiplicative safety factor for Newton-Schulz normalization.
        total_steps: Total number of optimization iterations ``T``. Can also be set later
            through :meth:`set_total_steps`.
        ns_dtype: Computation dtype for the Newton-Schulz iteration.

    Example:
        ```python
        optimizer = FgTV(
            model.parameters(),
            lr=2e-3,
            weight_decay=0.05,
            total_steps=len(loader) * epochs,
        )
        ```
    """

    def __init__(
            self,
            params: ParamsT,
            lr: float = 2e-3,
            weight_decay: float = 0.0,
            momentum: float = 0.95,
            betas: Tuple[float, float] = (0.95, 0.999),
            eps: float = 1e-8,
            nesterov: bool = True,
            ns_steps: int = DEFAULT_NS_STEPS,
            ns_coefficients: NSCoeff = 'quintic',
            alpha_0: float = 1.0,
            alpha_min: float = 0.1,
            k_decay: float = 3.0,
            rms_scale: float = 0.2,
            adamw_lr_ratio: float = 1.0,
            conv_mode: str = 'flatten',
            normalize_spatial: bool = True,
            safety_factor: float = 1.0,
            total_steps: Optional[int] = None,
            ns_dtype: Optional[torch.dtype] = torch.bfloat16,
    ):
        if not 0.0 <= lr:
            raise ValueError(f'Invalid learning rate: {lr}')
        if not 0.0 <= weight_decay:
            raise ValueError(f'Invalid weight decay: {weight_decay}')
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f'Invalid momentum value: {momentum}')
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f'Invalid beta_1 value: {betas[0]}')
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f'Invalid beta_2 value: {betas[1]}')
        if not 0.0 <= eps:
            raise ValueError(f'Invalid epsilon value: {eps}')
        if not 0.0 < alpha_min <= alpha_0 <= 1.0:
            raise ValueError(f'Expected 0 < alpha_min <= alpha_0 <= 1, got {alpha_min}, {alpha_0}')
        if not k_decay > 0:
            raise ValueError(f'Invalid k_decay value: {k_decay}')
        if conv_mode not in ('flatten', 'batched'):
            raise ValueError(f'Invalid conv_mode: {conv_mode}')
        if total_steps is not None and total_steps <= 0:
            raise ValueError(f'Invalid total_steps: {total_steps}')

        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            betas=betas,
            eps=eps,
            nesterov=nesterov,
            ns_steps=ns_steps,
            ns_coefficients=ns_coefficients,
            alpha_0=alpha_0,
            alpha_min=alpha_min,
            k_decay=k_decay,
            rms_scale=rms_scale,
            adamw_lr_ratio=adamw_lr_ratio,
            conv_mode=conv_mode,
            normalize_spatial=normalize_spatial,
            safety_factor=safety_factor,
            total_steps=total_steps,
            ns_dtype=ns_dtype,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def set_total_steps(self, total_steps: int) -> None:
        """Set the total number of iterations used by the cosine schedule."""
        if total_steps <= 0:
            raise ValueError(f'Invalid total_steps: {total_steps}')
        self.total_steps = int(total_steps)
        for group in self.param_groups:
            group['total_steps'] = int(total_steps)

    @torch.no_grad()
    def get_alpha(self) -> Optional[float]:
        """Return the current interpolation coefficient (useful for logging)."""
        step = 0
        for group in self.param_groups:
            for param in group['params']:
                state = self.state.get(param, None)
                if state:
                    step = max(step, int(state['step']))
        if step == 0:
            return None
        total_steps = self._get_total_steps()
        group = self.param_groups[0]
        if total_steps is None:
            return group['alpha_0']
        return fgtv_alpha(
            step,
            total_steps,
            alpha_0=group['alpha_0'],
            alpha_min=group['alpha_min'],
            k=group['k_decay'],
        )

    def _get_total_steps(self) -> Optional[int]:
        total_steps = getattr(self, 'total_steps', None)
        if total_steps is None:
            total_steps = self.defaults.get('total_steps')
        if total_steps is None:
            for group in self.param_groups:
                if group.get('total_steps') is not None:
                    total_steps = group['total_steps']
                    break
        return total_steps

    @torch.no_grad()
    def step(self, closure=None):
        """Perform a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        total_steps = self._get_total_steps()

        for group in self.param_groups:
            lr = group['lr']
            lr_adaptive = lr * group['adamw_lr_ratio']
            weight_decay = group['weight_decay']
            momentum = group['momentum']
            beta2 = group['betas'][1]
            eps = group['eps']
            nesterov = group['nesterov']
            ns_steps = group['ns_steps']
            ns_coefficients = resolve_ns_coefficients(group['ns_coefficients'], _COEFFICIENTS)
            alpha_0 = group['alpha_0']
            alpha_min = group['alpha_min']
            k_decay = group['k_decay']
            rms_scale = group['rms_scale']
            conv_mode = group['conv_mode']
            normalize_spatial = group['normalize_spatial']
            safety_factor = group['safety_factor']
            ns_dtype = group['ns_dtype']

            for param in group['params']:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError('FgTV does not support sparse gradients')

                state = self.state[param]
                if not state:
                    state['step'] = 0
                    state['momentum_buffer'] = torch.zeros_like(param)
                    state['exp_avg_sq'] = torch.zeros_like(param)
                    state['use_orthogonal'] = (
                        not group.get('simple', False) and _is_suitable_for_muon(param)
                    )
                state['step'] += 1
                step = state['step']

                momentum_buffer = state['momentum_buffer']
                exp_avg_sq = state['exp_avg_sq']

                # Decoupled weight decay with the mean of the two branch learning rates.
                if weight_decay != 0:
                    param.mul_(1.0 - 0.5 * (lr + lr_adaptive) * weight_decay)

                # Shared first moment (Nesterov-style update for the orthogonal branch).
                momentum_buffer.lerp_(grad, 1.0 - momentum)
                update = grad.lerp(momentum_buffer, momentum) if nesterov else momentum_buffer.clone()

                # Adaptive branch second moment and bias-corrected Adam direction.
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                m_hat = momentum_buffer / (1.0 - momentum ** step)
                v_hat = exp_avg_sq / (1.0 - beta2 ** step)
                adaptive_update = m_hat / (v_hat.sqrt() + eps)

                if state['use_orthogonal']:
                    if total_steps is not None:
                        alpha = fgtv_alpha(
                            step,
                            total_steps,
                            alpha_0=alpha_0,
                            alpha_min=alpha_min,
                            k=k_decay,
                        )
                    else:
                        if not getattr(self, '_warned_total_steps', False):
                            warnings.warn(
                                'FgTV was not given `total_steps`, so alpha stays at alpha_0 and the '
                                'time-varying schedule is disabled. Pass `total_steps` to the constructor '
                                'or call `optimizer.set_total_steps(T)` before training.'
                            )
                            self._warned_total_steps = True
                        alpha = alpha_0
                    update_reshaped, original_shape = reshape_for_muon(update, mode=conv_mode)
                    orthogonal_update = zeropower_via_newtonschulz(
                        update_reshaped,
                        ns_steps,
                        ns_coefficients,
                        eps=MUON_EPS,
                        safety_factor=safety_factor,
                        dtype=ns_dtype,
                    )
                    adaptive_update, _ = reshape_for_muon(adaptive_update, mode=conv_mode)

                    scale = get_lr_scale(orthogonal_update.shape, 'match_rms_adamw')
                    scale *= rms_scale / 0.2
                    if conv_mode == 'batched' and orthogonal_update.ndim >= 3:
                        if normalize_spatial:
                            scale *= orthogonal_update.shape[0] ** -0.5
                        orthogonal_update = orthogonal_update.permute(1, 2, 0)
                        adaptive_update = adaptive_update.permute(1, 2, 0)

                    update = (
                        orthogonal_update * (alpha * lr * scale)
                        + adaptive_update * ((1.0 - alpha) * lr_adaptive)
                    )
                    update = update.reshape(original_shape)
                else:
                    # 1D / fallback parameters follow the adaptive branch only.
                    update = adaptive_update * lr_adaptive

                param.add_(update, alpha=-1.0)

        return loss
