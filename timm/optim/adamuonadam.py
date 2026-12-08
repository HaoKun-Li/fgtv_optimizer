""" Muon Optimizer

Improved Muon optimizer implementation with flexible handling of high-dimensional tensors.

Combines PyTorch-style structure with options for:
- Batched spatial processing for convolutions in addition to flatten
- Optional spatial normalization
- Selectable coefficient presets
- Automatic fallback to AdamW for 1D / scalar parameters (biases, norms, etc.) and optional fallback via param groups

Based on implementation by Keller Jordan, see
- https://github.com/KellerJordan/Muon/blob/master/muon.py
- https://github.com/KellerJordan/modded-nanogpt/blob/master/train_gpt.py
- https://github.com/KellerJordan/modded-nanogpt/blob/master/train_gpt_medium.py
- https://github.com/NoahAmsel/PolarExpress/blob/main/polar_express.py

Hacked together by Ross Wightman
"""
import logging
import numbers
import os
from typing import List, Mapping, Optional, Sequence, Tuple, Union

import torch
import math

from ._types import ParamsT
from .adamw import adamw
from .nadamw import nadamw

_logger = logging.getLogger(__name__)

# Constants from Keller Jordan's Muon
MUON_EPS = 1e-7
DEFAULT_NS_STEPS = 5


# 1. 梯度G与更新方向M（含/不含weight decay）的余弦相似度；
# 2. 参数总更新量的l2norm（含/不含weight_decay，并且乘了学习率）
# 3. 当前参数总更新量与上一迭代参数总更新量的余弦相似度（含/不含weight_decay，并且乘了学习率）
LOG_COSINE_L2NORM = False
monitor_param_patterns = [
                            "blocks.3.attn.qkv.weight",
                            "blocks.3.attn.proj.weight",
                            "blocks.3.mlp.fc1.weight",
                            "blocks.3.mlp.fc2.weight",
                            "blocks.7.attn.qkv.weight",
                            "blocks.7.attn.proj.weight",
                            "blocks.7.mlp.fc1.weight",
                            "blocks.7.mlp.fc2.weight",
                        ]
# monitor_log_file = "logs/muon_debug.jsonl"
# monitor_log_file = "logs/adamuonadam_300epoch_6metric_debug.jsonl"
# monitor_log_file = "logs/adamuonadam_4000epoch_6metric_debug.jsonl"
# monitor_log_file = "logs/adamuonadam_4000epoch_1metric_debug.jsonl"


if LOG_COSINE_L2NORM:
    import fnmatch
    import json

def _param_name_matches(name: str) -> bool:
    for pattern in monitor_param_patterns:
        if fnmatch.fnmatch(name, pattern):
            return True
    return False


def _log_monitor_metrics(step: int, metric: dict):
    if not monitor_log_file or not metric:
        return
    os.makedirs(os.path.dirname(monitor_log_file) if os.path.dirname(monitor_log_file) else '.', exist_ok=True)
    with open(monitor_log_file, 'a', encoding='utf-8') as f:
        metric['step'] = step
        f.write(json.dumps(metric, ensure_ascii=False) + '\n')
        f.flush()


def _write_update_norm_row(
        path: str,
        step: int,
        muon_norm: float,
        adam_norm: float,
        combined_norm: float,
        alphat: Optional[float] = None,
):
    """Append a single step's branch/combined update norms to a CSV file."""
    if not path:
        return
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    write_header = not os.path.exists(path) or os.path.getsize(path) == 0
    alphat_str = '' if alphat is None else f'{float(alphat):.6f}'
    with open(path, 'a', encoding='utf-8') as f:
        if write_header:
            f.write('step,muon_update_norm,adam_update_norm,combined_update_norm,alphat\n')
        f.write(f'{step},{muon_norm:.6e},{adam_norm:.6e},{combined_norm:.6e},{alphat_str}\n')


_COEFFICIENTS = {
    "original": [
        # Keller Jordan's Muon https://kellerjordan.github.io/posts/muon/
        (3.4445, -4.7750, 2.0315),
    ],
    "quintic": [
        # https://leloykun.github.io/ponder/muon-opt-coeffs/#how-do-we-optimize-the-coefficients
        # From https://github.com/KellerJordan/modded-nanogpt/blob/master/train_gpt_medium.py#L44
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    ],
    "polar_express": [
        # Polar Express https://arxiv.org/abs/2505.16932
        # From https://github.com/NoahAmsel/PolarExpress/tree/main with safety 1e-2
        (8.237312490495555, -23.157747414558198, 16.680568411445915),
        (4.082441999064835, -2.893047735332586, 0.5252849256975648),
        (3.9263479922546582, -2.8547468034765298, 0.5318022422894988),
        (3.2982187133085143, -2.424541981026706, 0.48632008358844075),
        (2.2970369434552573, -1.63662558125903, 0.4002628455953627),
        (1.8763805351440397, -1.2347896577722228, 0.35891887501668385),
        (1.8564423485617974, -1.2132449880935525, 0.3568003487825883),
        (1.8749994008682747, -1.2499988017229169, 0.3749994008546422),
    ],
    "polar_express_safer": [
        # from https://github.com/KellerJordan/modded-nanogpt/blob/master/train_gpt.py
        # w/ safety 2e-2
        (8.156554524902461, -22.48329292557795, 15.878769915207462),
        (4.0429299351667245, -2.808917465908704, 0.5000178451051299),
        (3.8916678022926563, -2.7724841532176825, 0.5060648178503389),
        (3.285753657755658, -2.3681294933425394, 0.46449024233003117),
        (2.3005307116270983, -1.6111665557258408, 0.3833374427545273),
        (1.8631210546382593, -1.2042160621002727, 0.3421879560523383),
        (1.8382572152247512, -1.1779263289537742, 0.3396513038637379),
        (1.8749999923301852, -1.2499999836060613, 0.374999991275876),
    ],
}


NSCoeff = Union[str, Tuple[float, float, float], List[Tuple[float, float, float]]]


def zeropower_via_newtonschulz(
        G: torch.Tensor,
        steps: int,
        coefficients: List[Tuple[float, float, float]],
        eps: float = MUON_EPS,
        safety_factor: float = 1.0,
        dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Newton-Schulz quintic iteration to compute the zeroth power / orthogonalization of gradient.

    Supports batched operation over leading dimensions.

    See
    - https://github.com/KellerJordan/Muon/blob/master/muon.py
    - https://github.com/NoahAmsel/PolarExpress/blob/main/polar_express.py
    - https://github.com/KellerJordan/modded-nanogpt/blob/master/train_gpt.py

    Args:
        G: Input gradient tensor of shape (m, n) or (batch, m, n)
        steps: Number of Newton-Schulz iterations
        coefficients: Coefficients (a, b, c) for the iteration
        eps: Numerical stability epsilon for norm
        safety_factor: Multiplicative safety factor for norm (1.01 is common safety value in 'polar express' variants)
        dtype: Computation dtype

    Returns:
        Orthogonalized tensor of same shape as G
    """
    assert G.ndim in (2, 3), f"Input must be 2D or 3D, got {G.ndim}D. Flatten batch dims first."
    num_cs = len(coefficients)
    assert num_cs >= 1 and len(coefficients[0]) == 3
    # match coefficients with # of steps, truncate or repeat last
    coeff_sequence = coefficients[:steps] if steps <= num_cs else \
        coefficients + [coefficients[-1]] * (steps - num_cs)

    X = G.to(dtype=dtype, copy=True)

    # Transpose if needed (operate on dimension with fewer elements)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT

    # Normalize spectral norm to at most 1
    X.div_(X.norm(2, dim=(-2, -1), keepdim=True).mul(safety_factor).clamp_min(eps))

    # Batched vs unbatched fused MM
    mm_fn = torch.baddbmm if X.ndim > 2 else torch.addmm

    # Pre-allocate
    X = X.contiguous()
    A = torch.empty((*X.shape[:-1], X.size(-2)), device=X.device, dtype=X.dtype)
    B = torch.empty_like(A)
    C = torch.empty_like(X)

    # Perform Newton-Schulz iterations
    for a, b, c in coeff_sequence:
        mm_fn(A, X, X.mT, beta=0.0, alpha=1.0, out=A)  # A = X @ X.mT
        mm_fn(A, A, A, beta=b, alpha=c, out=B)  # B = b * A + c * A @ A
        mm_fn(X, B, X, beta=a, alpha=1.0, out=C)  # C = a * X + B @ X
        X, C = C, X  # swap refs to avoid copy

    if transposed:
        X = X.mT

    return X


def get_lr_scale(
        param_shape: torch.Size,
        update_ortho_hat = None,
        adjust_lr_fn: str = "match_rms_adamw",
        eps: float=MUON_EPS,
) -> float:
    """Adjust learning rate based on parameter shape."""
    out_chs, in_chs = (param_shape[-2], param_shape[-1]) if len(param_shape) > 1 else (1., 1.)

    if adjust_lr_fn == "original":
        # Original Muon impl (https://kellerjordan.github.io/posts/muon/)
        return max(1, out_chs / in_chs) ** 0.5
    elif adjust_lr_fn == "match_rms_adamw":
        # Kimi (https://arxiv.org/abs/2502.16982)
        return 0.2 * max(out_chs, in_chs) ** 0.5
    elif adjust_lr_fn == "rms_to_rms":
        # Scion (https://arxiv.org/abs/2502.07529, https://github.com/LIONS-EPFL/scion)
        # Bernstein et al. (https://jeremybernste.in/writing/deriving-muon)
        return (out_chs / in_chs) ** 0.5
    elif adjust_lr_fn == "match_rms_adamw_second_momentum":
        # https://github.com/Chongjie-Si/AdaMuon/blob/main/adamuon.py
        return 0.2 * (out_chs *in_chs)**0.5 / (update_ortho_hat.norm() + eps)
    else:
        assert False, f'Invalid scaling function "{adjust_lr_fn}"'


def _is_suitable_for_muon(
        param: torch.Tensor,
        min_dim_size: int = 4,
        max_aspect_ratio: float = 128.,
        return_reason: bool = False,
) -> Union[bool, Tuple[bool, str]]:
    """Check if a parameter is suitable for Muon optimization.

    Args:
        param: Parameter tensor
        min_dim_size: Minimum size for non-unit dimensions
        max_aspect_ratio: Maximum allowed aspect ratio
        return_reason: If True, return (bool, reason_string), else just bool (faster)

    Returns:
        If return_reason=False: bool indicating suitability
        If return_reason=True: Tuple of (is_suitable, reason_string)

    Examples:
        (64, 128) -> True (or (True, "ok") if return_reason=True)
        (96, 3, 4, 4) -> True - will be flattened to (96, 48)
        (4, 2048) -> False - extreme aspect ratio
        (64,) -> False - insufficient dims
        (1, 196, 768) -> False - leading unit dims

    NOTE: these rules were created to balance complexity with covering common timm model cases
    Please let me know if there are non-optimal cases that you run into.
    """

    s = param.shape
    # Must have at least 2 non-unit dimensions
    if param.ndim < 2 or sum(1 for dim_size in s if dim_size > 1) < 2:
        return (False, "insufficient_dims") if return_reason else False

    # Unit dimension in first two positions indicates:
    # - Position embeddings (1, seq, dim)
    # - Depthwise convs (out, 1, h, w)
    # - Other degenerate cases possibly not caught by first rule
    if s[0] == 1 or s[1] == 1:
        return (False, "leading_unit_dims") if return_reason else False

    if param.ndim >= 3:
        # For 3D+ tensors, check what dimensions will be AFTER flattening
        # since that's what gets passed to Newton-Schulz iteration
        # Flatten mode: (out, in, *spatial) -> (out, in * spatial_prod)
        out_ch = s[0]
        in_ch_with_spatial = 1
        for d in s[1:]:
            in_ch_with_spatial *= d
        check_dims = (out_ch, in_ch_with_spatial)
    else:
        # For 2D tensors, check as-is
        check_dims = s

    # Both dims should be >= minimum size
    min_size = min(check_dims)
    if min_size < min_dim_size:
        if return_reason:
            return False, f"min_dim_too_small:{min_size}"
        return False

    # Aspect ratio shouldn't be too extreme
    max_size = max(check_dims)
    aspect_ratio = max_size / min_size
    if aspect_ratio > max_aspect_ratio:
        if return_reason:
            return False, f"extreme_aspect_ratio:{aspect_ratio:.1f}"
        return False

    return (True, "ok") if return_reason else True


def reshape_for_muon(
        tensor: torch.Tensor,
        mode: str = "flatten",
) -> Tuple[torch.Tensor, torch.Size]:
    """Reshape high-dimensional tensor for Muon processing.

    Args:
        tensor: Input tensor of shape (out, in, *spatial)
        mode: How to handle spatial dimensions
            - "flatten": Flatten spatial into output dimension (out, in*H*W)
            - "batched": Batch over spatial positions (spatial_prod, out, in) for per-position orthogonalization

    Returns:
        Reshaped tensor and original shape for restoration
    """
    original_shape = tensor.shape
    if tensor.ndim == 2:
        return tensor, original_shape
    if tensor.ndim < 2:
        raise ValueError(f"Tensor must have at least 2 dimensions, got {tensor.ndim}")

    out_ch, in_ch = tensor.shape[:2]
    if mode == "flatten":
        # Flatten: (out, in, *spatial) -> (out, in * spatial_prod)
        return tensor.reshape(out_ch, -1), original_shape
    elif mode == "batched":
        # Batched: (out, in, *spatial) -> (spatial_prod, out, in)
        # Move spatial dimension to front so zeropower_via_newtonschulz batches over it
        reshaped = tensor.reshape(out_ch, in_ch, -1)  # (out, in, spatial_prod)
        reshaped = reshaped.permute(2, 0, 1)  # (spatial_prod, out, in)
        return reshaped, original_shape
    else:
        raise ValueError(f"Unknown mode: {mode}")


def alpha_t(alpha_0, t, T):
    """
    计算 alpha_t = alpha_0 * exp(-t / (T * 2.5))

    Args:
        alpha_0 (float or torch.Tensor): 初始 alpha 值
        t (int or torch.Tensor): 当前步数（支持 batch）
        T (float or torch.Tensor): 总步数（需 > 0）

    Returns:
        torch.Tensor: alpha_t 的值，与输入 dtype/device 一致
    """
    alpha_0 = torch.as_tensor(alpha_0)
    t = torch.as_tensor(t, dtype=torch.float32)  # 避免 int 除法问题
    T = torch.as_tensor(T, dtype=torch.float32)

    return alpha_0 * torch.exp(-t / (T * 2.5))


def linear_anneal_alpha(
    alpha_0,
    alpha_min,
    t,
    T,
    dtype: torch.dtype = None,
    device: torch.device = None
) -> torch.Tensor:
    """
    Compute: α_t = max(α_min, α_0 - (α_0 - α_min) * t / T)

    Args:
        alpha_0: initial value (scalar or tensor)
        alpha_min: minimum value (scalar or tensor)
        t: current step (int or tensor, ≥0)
        T: total steps for annealing (int or tensor, >0)
        dtype/device: optional, to control output type/device

    Returns:
        α_t: annealed value, same shape as broadcasted inputs
    """
    # Convert to tensors
    alpha_0 = torch.as_tensor(alpha_0, dtype=dtype, device=device)
    alpha_min = torch.as_tensor(alpha_min, dtype=dtype, device=device)
    t = torch.as_tensor(t, dtype=torch.float32, device=device or alpha_0.device)
    T = torch.as_tensor(T, dtype=torch.float32, device=device or alpha_0.device)

    # Compute linear decay: α_0 - (α_0 - α_min) * (t / T)
    decayed = alpha_0 - (alpha_0 - alpha_min) * (t / T)

    # Clamp at α_min (equivalent to max(α_min, decayed))
    alpha_t = torch.maximum(decayed, alpha_min)
    return alpha_t


def cosine_anneal_alpha(
    alpha_0,
    alpha_min,
    t,
    T,
    k_decay=3.0,
    dtype: torch.dtype = None,
    device: torch.device = None
) -> torch.Tensor:
    """
    Cosine-anneal alpha from alpha_0 to alpha_min over T steps:
        α_t = α_min + 0.5 * (α_0 - α_min) * (1 + cos(π * t / T))

    Args:
        alpha_0: initial value (scalar or tensor)
        alpha_min: minimum value (scalar or tensor)
        t: current step (int or tensor, ≥0)
        T: total steps for annealing (int or tensor, >0)
        dtype/device: optional, to control output type/device

    Returns:
        α_t: annealed value, same shape as broadcasted inputs
    """
    # Ensure tensors with consistent dtype/device
    alpha_0 = torch.as_tensor(alpha_0, dtype=dtype, device=device)
    alpha_min = torch.as_tensor(alpha_min, dtype=dtype, device=device)
    t = torch.as_tensor(t, dtype=torch.float32, device=device or alpha_0.device)
    T = torch.as_tensor(T, dtype=torch.float32, device=device or alpha_0.device)

    # Clamp t to [0, T] to avoid extrapolation (optional but safe)
    t = torch.clamp(t, min=0.0, max=T)

    # Cosine annealing: use (1 + cos(pi * t / T)) / 2 ∈ [0, 1]
    cos_factor = 0.5 * (1.0 + torch.cos(math.pi * t**k_decay / T**k_decay))
    # Scale and shift: start at alpha_0 (when cos_factor=1), end at alpha_min (cos_factor=0)
    alpha_t = alpha_min + (alpha_0 - alpha_min) * cos_factor

    return alpha_t


def adamuonadam(
        params: List[torch.Tensor],
        grads: List[torch.Tensor],
        momentum_bufs: List[torch.Tensor],
        muon_exp_avg_sqs: List[torch.Tensor],
        adamw_exp_avg_sqs: List[torch.Tensor],
        state_steps: List[torch.Tensor],
        *,
        lr: float,
        lr_a: float,
        weight_decay: float,
        momentum: float,
        beta2: float,
        nesterov: bool,
        k_decay: float,
        alpha_min: float,
        second_momentum_for_muon: bool,
        algorithm_version: str,
        ns_steps: int,
        ns_coefficients: NSCoeff,
        eps: float,
        safety_factor: float,
        adjust_lr_fn: Optional[str],
        conv_mode: str,
        normalize_spatial: bool,
        total_steps: int,
        alpha_schedule: str,
        FLAG_ortho_param: bool,
        FLAG_reverse_branch: bool,
        constant_coefficient: Optional[float] = None,
        _param_names=None,
        # _prev_updates_without_wd=None,
        # _prev_updates_with_wd=None,
        _prev_G=None,
        _update_norm_accum=None,
) -> None:
    """Functional API that performs AdaMuonAdam algorithm computation."""
    _single_tensor_adamuonadam(
        params,
        grads,
        momentum_bufs,
        muon_exp_avg_sqs,
        adamw_exp_avg_sqs,
        state_steps,
        lr=lr,
        lr_a=lr_a, 
        weight_decay=weight_decay,
        momentum=momentum,
        beta2=beta2,
        nesterov=nesterov,
        k_decay=k_decay,
        alpha_min=alpha_min,
        second_momentum_for_muon=second_momentum_for_muon,
        algorithm_version=algorithm_version,
        ns_steps=ns_steps,
        ns_coefficients=ns_coefficients,
        eps=eps,
        safety_factor=safety_factor,
        adjust_lr_fn=adjust_lr_fn,
        conv_mode=conv_mode,
        normalize_spatial=normalize_spatial,
        total_steps=total_steps,
        alpha_schedule=alpha_schedule,
        FLAG_ortho_param=FLAG_ortho_param,
        FLAG_reverse_branch=FLAG_reverse_branch,
        constant_coefficient=constant_coefficient,
        _param_names=_param_names,
        # _prev_updates_without_wd=_prev_updates_without_wd,
        # _prev_updates_with_wd=_prev_updates_with_wd,
        _prev_G=_prev_G,
        _update_norm_accum=_update_norm_accum,
    )


def _single_tensor_adamuonadam(
        params: List[torch.Tensor],
        grads: List[torch.Tensor],
        momentum_bufs: List[torch.Tensor],
        muon_exp_avg_sqs: List[torch.Tensor],
        adamw_exp_avg_sqs: List[torch.Tensor],
        state_steps: List[torch.Tensor],
        *,
        lr: float,
        lr_a: float, 
        weight_decay: float,
        momentum: float,
        beta2: float,
        nesterov: bool,
        k_decay: float,
        alpha_min: float,
        second_momentum_for_muon: bool,
        algorithm_version: str,
        ns_steps: int,
        ns_coefficients: NSCoeff,
        eps: float,
        safety_factor: float,
        adjust_lr_fn: Optional[str],
        conv_mode: str,
        normalize_spatial: bool,
        total_steps: int,
        alpha_schedule: str,
        FLAG_ortho_param: bool,
        FLAG_reverse_branch: bool,
        constant_coefficient: Optional[float] = None,
        _param_names=None,
        # _prev_updates_without_wd=None,
        # _prev_updates_with_wd=None,
        _prev_G=None,
        _update_norm_accum=None,
) -> None:
    """Single tensor AdaMuonAdam update."""
    ns_coefficients = resolve_ns_coefficients(ns_coefficients, _COEFFICIENTS)

    for i, param in enumerate(params):

        # 1. 计算/获取梯度
        grad = grads[i]
        momentum_buf = momentum_bufs[i] # 一阶动量

        # print("1. grad:{} {}".format(grad[0][0], grad[0][1]))

        if LOG_COSINE_L2NORM:
            original_grad = grad.clone().detach() 

        if second_momentum_for_muon:
            v_muon = muon_exp_avg_sqs[i] # Muon分支的二阶动量
            # print("get v_muon:{}".format(v_muon.size()))

        exp_avg_sq = adamw_exp_avg_sqs[i] # 二阶动量
        step_t = state_steps[i]

        # 2. 步数更新
        # Update step.
        step_t += 1


        # Apply weight decay
        param.mul_(1 - (lr+lr_a)/2 * weight_decay)


        # 3. 计算加权因子（新增）
        # 可能会有不同的计算加权因子的方式
        # 线性退火
        if alpha_schedule == "linear":
            # alphat = linear_anneal_alpha(alpha_0=1.0, alpha_min=0.1, t=step_t, T=total_steps)  
            alphat = linear_anneal_alpha(alpha_0=1.0, alpha_min=alpha_min, t=step_t, T=total_steps)  

        # 指数衰减
        elif alpha_schedule == "exp":
            alphat = alpha_t(alpha_0=1, t=step_t, T=total_steps) 

        # consine衰减
        elif alpha_schedule == "cosine":
            # alphat = cosine_anneal_alpha(alpha_0=1.0, alpha_min=0.1, t=step_t, T=total_steps, k_decay=3.0) 
            # alphat = cosine_anneal_alpha(alpha_0=1.0, alpha_min=0.1, t=step_t, T=total_steps, k_decay=k_decay) 

            # # for test
            # step_t = step_t * 100000

            
            alphat = cosine_anneal_alpha(alpha_0=1.0, alpha_min=alpha_min, t=step_t, T=total_steps, k_decay=k_decay) 
            
            ####### 临时设置alpha为1.0
            ### alphat = 1.0

            # if step_t % 1000 == 1: 
            #     print("use consine alphat:{}".format(alphat))


            # # for test
            # print("step_t:{}  alphat:{}".format(step_t, alphat))

        # 常数加权：两个分支使用超参数给定的常数系数
        elif alpha_schedule == "constant":
            if constant_coefficient is None:
                raise ValueError(
                    'alpha_schedule="constant" requires constant_coefficient to be set via --opt-kwargs')
            alphat = constant_coefficient

        else:
            assert False, f'Invalid alpha_schedule "{alpha_schedule}"'



        # 4. 共享一阶动量更新
        # Update momentum buffer
        # momentum_buf = momentum * momentum_buf + (1. - momentum) * grad   

        if algorithm_version == "v3":
            momentum_buf.mul_(momentum).add_(grad)
            # print("v3 momentum_buf")
        else:
            momentum_buf.lerp_(grad, 1. - momentum) 
            # print("v2 momentum_buf")

        # 5. Muon 分支处理
        # 5.a. Nesterov 修正（增强动量引导）
        # nesterov, (1 - momentum) * grad + momentum * momentum_buf

        # print("4. grad:{} {}".format(grad[0][0], grad[0][1]))
        
        # 为了避免原地替换grad数值，从lerp_改为lerp
        # update = grad.lerp_(momentum_buf, momentum) if nesterov else momentum_buf.clone()

        if algorithm_version == "v3":
            update = grad.add(momentum_buf, alpha=momentum) if nesterov else momentum_buf.clone()
            # print("v3 nesterov")
        else:
            update = grad.lerp(momentum_buf, momentum) if nesterov else momentum_buf.clone()
            # print("v2 nesterov")
        
        # print("5. grad:{} {}".format(grad[0][0], grad[0][1]))

        # Reshape for processing (handle 3D+ tensors like conv weights)
        if update.ndim >= 3:
            update_reshaped, original_shape_muon = reshape_for_muon(update, mode=conv_mode)
        else:
            update_reshaped = update
            original_shape_muon = update.shape


        # 5.b.Newton-Schulz正交化
        # Apply Newton-Schulz orthogonalization
        update_ortho = zeropower_via_newtonschulz(
            update_reshaped,
            ns_steps,
            ns_coefficients,
            eps=eps,
            safety_factor=safety_factor,
            #dtype=torch.bfloat16,  # wire to arg?
        )

        if second_momentum_for_muon:
            # 5.c.Update second momentum buffer 二阶矩累积（元素级平方)
            v_muon.mul_(momentum).addcmul_(1 - momentum, update_ortho.flatten(), update_ortho.flatten())
            # print("Update v_muon:{}".format(v_muon.size()))


            if algorithm_version == "v4":
                # print("v4 bias correst for muon branch")
                update_ortho = update_ortho / (1 - momentum ** step_t)
                v_muon = v_muon / (1 - momentum ** step_t)


            # 5.d.Apply second momentum update
            update_ortho = update_ortho.div(v_muon.view_as(update_ortho).sqrt().add(eps))
            # print("Update update_ortho:{}".format(update_ortho.size()))



        # 6. Adam 分支处理（新增）
        # momentum_buf 共享muon的
        # v = beta2 * v + (1 - beta2) * (grad ** 2)

        # 6.a. 二阶矩累积（元素级平方
        # print("6. grad:{} {}".format(grad[0][0], grad[0][1]))
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

        # step = step_t.item()
        # 6.b. 偏差修正（消除初始偏差）
        m_hat = momentum_buf / (1 - momentum ** step_t)
        v_hat = exp_avg_sq / (1 - beta2 ** step_t)

        # 6.c. Adam 自适应更新方向（元素级除法）
        A_t = m_hat / (torch.sqrt(v_hat) + eps)


        # Reshape for processing (handle 3D+ tensors like conv weights)
        if A_t.ndim >= 3:
            A_t, original_shape_adam = reshape_for_muon(A_t, mode=conv_mode)
        else:
            A_t = A_t
            original_shape_adam = A_t.shape


        # 7. 混合更新与权重衰减（核心步骤）（新增）
        # Adjust muon learning rate based on parameter shape

        if second_momentum_for_muon:
            assert adjust_lr_fn == "match_rms_adamw_second_momentum", f'unsupport adjust_lr_fn: "{adjust_lr_fn}" for second_momentum_for_muon'
            scale = get_lr_scale(update_ortho.shape, update_ortho, adjust_lr_fn, eps=eps)
        else:
            scale = get_lr_scale(update_ortho.shape, adjust_lr_fn)

        # print("update_ortho:{}".format(update_ortho.size()))
        # print("A_t:{}".format(A_t.size()))

        # Apply spatial normalization and permute back if in batched mode
        if conv_mode == "batched" and update_ortho.ndim >= 3:
            if normalize_spatial:
                scale *= update_ortho.shape[0] ** -0.5
            # Permute back: (spatial_prod, out, in) -> (out, in, spatial_prod)
            update_ortho = update_ortho.permute(1, 2, 0)
            A_t = A_t.permute(1, 2, 0)

        # print("update_ortho:{}".format(update_ortho.size()))
        # print("A_t:{}".format(A_t.size()))

        # if step_t % 1000 == 0:
        #     print("alphat:{}".format(alphat))

        # update_ortho = lr*alphat*update_ortho*scale + lr_a*(1-alphat)*A_t

        if FLAG_reverse_branch:
            muon_coef = lr * (1.0 - alphat)
            adam_coef = lr_a * alphat
        else:
            muon_coef = lr * alphat
            adam_coef = lr_a * (1.0 - alphat)
        muon_term = update_ortho * (muon_coef * scale)
        adam_term = A_t * adam_coef
        update_ortho = muon_term + adam_term

        # Accumulate global squared norms of each branch and the combined update
        if _update_norm_accum is not None:
            _update_norm_accum['muon'] = _update_norm_accum.get('muon', 0.0) + muon_term.pow(2).sum()
            _update_norm_accum['adam'] = _update_norm_accum.get('adam', 0.0) + adam_term.pow(2).sum()
            _update_norm_accum['combined'] = _update_norm_accum.get('combined', 0.0) + update_ortho.pow(2).sum()
            if 'alphat' not in _update_norm_accum:
                _update_norm_accum['alphat'] = float(alphat)

        # Reshape back to original shape
        update_ortho = update_ortho.reshape(original_shape_muon)


        if LOG_COSINE_L2NORM:
            _step_count = int(step_t)
            param_name = _param_names.get(id(param), "<unknown>")

            should_record_update = (_step_count % 1000 == 1
                and _param_name_matches(param_name)
            )

            if should_record_update:
                # # Store current updates for next step's comparison
                # # 计算更新方向M（不含学习率，不含weight decay）并展开
                # M = update_ortho
                # M_flat = M.reshape(-1).to(torch.float32)

                # updata_without_wd = M_flat
                # _prev_updates_without_wd[id(param)] = updata_without_wd.clone()

                # updata_with_wd = M_flat + param.reshape(-1).to(torch.float32)*(lr+lr_a)/2*weight_decay
                # _prev_updates_with_wd[id(param)] = updata_with_wd.clone()

                _prev_G[id(param)] = original_grad.clone()


            should_monitor = (_step_count % 1000 == 2
                and _param_name_matches(param_name)
            )

            if should_monitor:
                print("should_monitor:{}".format(param_name))
                # Compute cosine similarity: cos(grad, scaled_update)
                # Note: use original grad (before momentum) vs final scaled update

                # # 展开梯度G
                # grad_flat = original_grad.reshape(-1).to(torch.float32)

                # # 计算更新方向M（不含学习率，不含weight decay）并展开
                # M = update_ortho
                # M_flat = M.reshape(-1).to(torch.float32)

                # # 梯度G与更新方向M（不含学习率，不含weight decay）的余弦相似度；
                # G_M_cos_sim_without_wd = torch.cosine_similarity(grad_flat.unsqueeze(0), M_flat.unsqueeze(0)).item()

                # # 计算更新方向M（不含学习率，包含weight decay）并展开
                # M_wd = update_ortho + param*weight_decay*(lr+lr_a)/2
                # M_wd_flat = M_wd.reshape(-1).to(torch.float32)

                # # 梯度G与更新方向M（不含学习率，包含weight decay）的余弦相似度；
                # G_M_cos_sim_with_wd = torch.cosine_similarity(grad_flat.unsqueeze(0), M_wd_flat.unsqueeze(0)).item()

                # # 参数总更新量的l2norm（不含weight_decay，并且乘了学习率
                # updata_without_wd = M_flat
                # update_norm_without_wd = torch.norm(updata_without_wd, p=2).item() / M_flat.numel()

                # # 参数总更新量的l2norm（包含weight_decay，并且乘了学习率）
                # updata_with_wd = M_flat + param.reshape(-1).to(torch.float32)*(lr+lr_a)/2*weight_decay
                # update_norm_with_wd = torch.norm(updata_with_wd, p=2).item() / M_flat.numel()

                # # 当前参数总更新量与上一迭代参数总更新量的余弦相似度（不含weight_decay，并且乘了学习率）
                # previous_updata_without_wd = _prev_updates_without_wd.get(id(param), None)
                # different_step_update_cos_sim_without_wd = torch.cosine_similarity(updata_without_wd.unsqueeze(0), previous_updata_without_wd.unsqueeze(0)).item()

                # # 当前参数总更新量与上一迭代参数总更新量的余弦相似度（包含weight_decay，并且乘了学习率）
                # previous_updata_with_wd = _prev_updates_with_wd.get(id(param), None)
                # different_step_update_cos_sim_with_wd = torch.cosine_similarity(updata_with_wd.unsqueeze(0), previous_updata_with_wd.unsqueeze(0)).item()

                previous_grad = _prev_G.get(id(param), None)
                different_step_G_cos_sim = torch.cosine_similarity(original_grad.reshape(-1).to(torch.float32).unsqueeze(0), previous_grad.reshape(-1).to(torch.float32).unsqueeze(0)).item()
                
                # print("param_name:{} previous_grad.min:{}  max:{}  mean:{}".format(param_name, previous_grad.min(), previous_grad.max(), previous_grad.mean()))


                adamuonadam_metric = {
                    "param_name": param_name,
                    # "G_M_cos_sim_without_wd": G_M_cos_sim_without_wd,
                    # "G_M_cos_sim_with_wd": G_M_cos_sim_with_wd,
                    # "update_norm_without_wd": update_norm_without_wd,
                    # "update_norm_with_wd": update_norm_with_wd,
                    # "different_step_update_cos_sim_without_wd": different_step_update_cos_sim_without_wd,
                    # "different_step_update_cos_sim_with_wd": different_step_update_cos_sim_with_wd,
                    "different_step_G_cos_sim": different_step_G_cos_sim,
                    "shape": list(param.shape),
                }

                # 1. 梯度G与更新方向M（含/不含weight decay）的余弦相似度；
                # 2. 参数总更新量的l2norm（含/不含weight_decay，并且乘了学习率）
                # 3. 当前参数总更新量与上一迭代参数总更新量的余弦相似度（含/不含weight_decay，并且乘了学习率）
            
                print("adamuonadam_metric:{}".format(adamuonadam_metric))

                # Log monitoring results
                _log_monitor_metrics(_step_count, adamuonadam_metric)  

        # if LOG_COSINE_L2NORM:
        #     _step_count = int(step_t)
        #     param_name = _param_names.get(id(param), "<unknown>")
        #     should_monitor = (_step_count % 1000 == 1
        #         and _param_name_matches(param_name)
        #     )
        #     if should_monitor:
        #         print("should_monitor:{}".format(param_name))
        #         # Compute cosine similarity: cos(grad, scaled_update)
        #         # Note: use original grad (before momentum) vs final scaled update
        #         final_update = update_ortho * scale
        #         grad_flat = grad.reshape(-1).to(torch.float32)
        #         upd_flat = final_update.reshape(-1).to(torch.float32)

        #         # Safe cosine: clamp after dot
        #         cos_sim = torch.cosine_similarity(grad_flat.unsqueeze(0), upd_flat.unsqueeze(0)).item()

        #         # Update norm (mean L2 norm per parameter)
        #         update_norm = torch.norm(upd_flat, p=2).item() / upd_flat.numel()

        #         adamuonadam_metric = {
        #             "param_name": param_name,
        #             "cos_sim": cos_sim,
        #             "update_norm": update_norm,
        #             "shape": list(param.shape),
        #             "ns_steps": ns_steps,
        #         }
            
        #         print("adamuonadam_metric:{}".format(adamuonadam_metric))

        #         # Log monitoring results
        #         _log_monitor_metrics(_step_count, adamuonadam_metric)

        # Apply update
        param.add_(update_ortho, alpha=-1)


        # 7.周期性正交校正(维持紧致性，每K轮执行)(暂时不启用)(新增)
        if FLAG_ortho_param:
            K = 100 # K具体设置多少待定 Todo
            if t % K == 0:
                p_flat = p.data.reshape(p.shape[0], -1)


                # Reshape for processing (handle 3D+ tensors like conv weights)
                if update.ndim >= 3:
                    p_flat, original_shape = reshape_for_muon(param.data, mode=conv_mode)
                else:
                    p_flat = param.data
                    original_shape = param.data.shape

                # 迭代1次，避免 Adam 导致的冗余反弹  
                # 注意，这里复用了muon的正交化函数，是舍弃掉了特征向量的版本，与豆包给出的函数实现有区别
                p_flat = zeropower_via_newtonschulz(
                p_flat,
                ns_steps,
                ns_coefficients,
                eps=eps,
                safety_factor=safety_factor,
                #dtype=torch.bfloat16,  # wire to arg?
                ) 

                # 恢复参数形状
                param.data = p_flat.reshape(original_shape)



class AdaMuonAdam(torch.optim.Optimizer):
    """AdaMuonAdam - combine MomentUm Orthogonalized by Newton-schulz with AdamW

    Combines Muon for 2D+ parameters (weight matrices) with AdamW for 1D parameters (biases, norms) and
    parameter groups with 'simple=True' set.
    """

    def __init__(
            self,
            params: ParamsT,
            lr: float = 0.02,
            weight_decay: float = 0,
            momentum: float = 0.95,
            nesterov: bool = False,
            k_decay: float = 3.0,
            alpha_min: float = 0.1, 
            second_momentum_for_muon: bool = False,
            algorithm_version: str="v2",
            ns_steps: int = DEFAULT_NS_STEPS,
            ns_coefficients: NSCoeff = "quintic",
            eps: float = MUON_EPS,
            safety_factor: float = 1.0,
            adjust_lr_fn: Optional[str] = "match_rms_adamw",
            conv_mode: str = "flatten",
            normalize_spatial: bool = True,
            adamw_lr_ratio: Optional[float] = 1.0,
            betas: Tuple[float, float] = (0.9, 0.95),
            verbose: bool = False,
            total_steps: int = None,
            alpha_schedule: str = "linear",
            FLAG_ortho_param: bool = False,
            FLAG_reverse_branch: bool = False,
            constant_coefficient: Optional[float] = None,
    ):
        """ Create Muon optimizer.
        Args:
            params: Iterable of parameters or dicts defining parameter groups
            lr: Learning rate (default: 0.02 for Muon parameters)
            weight_decay: Weight decay coefficient
            momentum: Momentum factor for Muon
            nesterov: Whether to use Nesterov momentum
            ns_steps: Number of Newton-Schulz iterations
            ns_coefficients: Coefficients for NS iteration
            eps: Numerical stability epsilon
            safety_factor: Multiplicative safety factor for NS norm
            adjust_lr_fn: LR adjustment function - "original" or "match_rms_adamw"
            conv_mode: How to handle convolutions - "flatten" or "batched"
            normalize_spatial: Whether to normalize by sqrt(spatial_size) in batched mode
            adamw_lr: Learning rate for AdamW (1D params), defaults to lr if not specified
            betas: AdamW beta coefficients
            verbose: Log parameter routing decisions (Muon vs AdamW)

        Example:
            ```python
            # Simple usage - automatically uses Muon for 2D+ params, AdamW for 1D
            optimizer = Muon(model.parameters(), lr=0.02)

            # Manual control over parameter groups
            optimizer = Muon([
                {'params': weight_matrices, 'lr': 0.02},
                {'params': biases, 'simple': True, 'lr': 3e-4}, # use AdamW if simple=True
            ])
            ```
        """
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if conv_mode not in ["flatten", "batched"]:
            raise ValueError(f"Invalid conv_mode: {conv_mode}")

        if LOG_COSINE_L2NORM:
            # self._prev_updates_without_wd = {}  # id(param) -> Tensor (flattened, shape (D,))
            # self._prev_updates_with_wd = {}
            self._prev_G = {}

        self._update_norm_log_file = None
        self._update_norm_log_interval = 50

        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            k_decay=k_decay,
            alpha_min=alpha_min,
            second_momentum_for_muon=second_momentum_for_muon,
            algorithm_version=algorithm_version,
            ns_steps=ns_steps,
            ns_coefficients=ns_coefficients,
            eps=eps,
            safety_factor=safety_factor,
            adjust_lr_fn=adjust_lr_fn,
            conv_mode=conv_mode,
            normalize_spatial=normalize_spatial,
            adamw_lr_ratio= adamw_lr_ratio,
            betas=betas,
            verbose=verbose,
            total_steps=total_steps,
            alpha_schedule=alpha_schedule,
            FLAG_ortho_param=FLAG_ortho_param,
            FLAG_reverse_branch=FLAG_reverse_branch,
            constant_coefficient=constant_coefficient,
        )
        super().__init__(params, defaults)

    def set_update_norm_log(self, path: str, interval: int = 50):
        """Enable logging of global muon/adam/combined branch update norms to a CSV file."""
        self._update_norm_log_file = path
        self._update_norm_log_interval = interval

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        
        if LOG_COSINE_L2NORM:
            # ⚠️ Build {id(param): name} map on first step (or if missing)
            if not hasattr(self, '_param_names'):
                param_names = {}
                for name, param in self._model_named_parameters():  # must inject model
                    param_names[id(param)] = name
                self._param_names = param_names


        verbose = self.defaults.get("verbose", False)

        # Tracking for logging (populated on first encounter of each param)
        muon_count = 0
        adamw_count = 0
        routing_reasons = {} if verbose else None

        # Global branch/combined update-norm accumulation (across all Muon params this step)
        update_norm_accum = {} if self._update_norm_log_file is not None else None
        update_norm_step = None

        for group in self.param_groups:
            # Separate params into Muon and AdamW groups
            muon_params = []
            muon_grads = []
            muon_momentum_bufs = []

            if group["second_momentum_for_muon"]:
                muon_muon_exp_avg_sqs = []

            muon_adamw_exp_avg_sqs = []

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
                    raise RuntimeError("Muon does not support sparse gradients")

                state = self.state[p]

                # Determine routing on first encounter (cache in state)
                if "use_muon" not in state:
                    # Check explicit simple flag first
                    reason = None
                    if group.get("simple", False):
                        state["use_muon"] = False
                        if verbose:
                            reason = "simple_flag"
                    else:
                        # Check shape suitability
                        if verbose:
                            suitable, reason = _is_suitable_for_muon(p, return_reason=True)
                        else:
                            suitable = _is_suitable_for_muon(p, return_reason=False)
                        state["use_muon"] = suitable

                    # Track routing decision for logging
                    if routing_reasons is not None and reason is not None:
                        shape_str = "x".join(str(s) for s in p.shape)
                        if shape_str not in routing_reasons:
                            routing_reasons[shape_str] = []
                        routing_reasons[shape_str].append(reason)

                # Use cached routing decision
                use_muon = state["use_muon"]
                if use_muon:
                    # Collect Muon params
                    muon_params.append(p)
                    muon_grads.append(p.grad)
                    muon_count += 1

                    # State initialization for Muon
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    muon_momentum_bufs.append(state["momentum_buffer"])

                    # State initialization for adamuonadam
                    if "step" not in state:
                        state["step"] = torch.tensor(0.)
                        state["adamw_exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)

                    muon_adamw_exp_avg_sqs.append(state["adamw_exp_avg_sq"])
                    muon_state_steps.append(state["step"])

                    if group["second_momentum_for_muon"]:
                        if "muon_exp_avg_sq" not in state:
                            state["muon_exp_avg_sq"] = torch.zeros_like(p.flatten(), memory_format=torch.preserve_format)
                        muon_muon_exp_avg_sqs.append(state["muon_exp_avg_sq"])


                else:
                    # Collect AdamW/NAdamW params
                    adamw_params.append(p)
                    adamw_grads.append(p.grad)
                    adamw_count += 1

                    # State initialization for AdamW
                    if "step" not in state:
                        state["step"] = torch.tensor(0.)
                        state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)

                    adamw_exp_avgs.append(state["exp_avg"])
                    adamw_exp_avg_sqs.append(state["exp_avg_sq"])
                    adamw_state_steps.append(state["step"])

            # Apply Muon updates
            if muon_params:
                
                if muon_state_steps[0] % 5000 == 0:
                    print("muon_params lr:{} lr_a:{} total_steps:{}".format(group["lr"], group["adamw_lr_ratio"] * group["lr"], group["total_steps"]))

                beta1, beta2 = group["betas"]
                adamuonadam(
                    muon_params,
                    muon_grads,
                    muon_momentum_bufs,
                    muon_muon_exp_avg_sqs if group["second_momentum_for_muon"] else None, 
                    muon_adamw_exp_avg_sqs,
                    muon_state_steps,
                    lr=group["lr"],
                    lr_a=group["adamw_lr_ratio"] * group["lr"],
                    weight_decay=group["weight_decay"],
                    momentum=group["momentum"],
                    beta2=beta2,
                    # nesterov=group["nesterov"],
                    nesterov=True,
                    k_decay=group["k_decay"],
                    alpha_min=group["alpha_min"],
                    second_momentum_for_muon=group["second_momentum_for_muon"],
                    algorithm_version=group["algorithm_version"],
                    ns_steps=group["ns_steps"],
                    ns_coefficients=group["ns_coefficients"],
                    eps=group["eps"],
                    safety_factor=group["safety_factor"],
                    adjust_lr_fn=group["adjust_lr_fn"],
                    conv_mode=group["conv_mode"],
                    normalize_spatial=group["normalize_spatial"],
                    total_steps=group["total_steps"],
                    alpha_schedule=group["alpha_schedule"],
                    FLAG_ortho_param = group["FLAG_ortho_param"],
                    FLAG_reverse_branch=group["FLAG_reverse_branch"],
                    constant_coefficient=group["constant_coefficient"],
                    _param_names=self._param_names if LOG_COSINE_L2NORM else None,
                    # _prev_updates_without_wd=self._prev_updates_without_wd if LOG_COSINE_L2NORM else None,
                    # _prev_updates_with_wd=self._prev_updates_with_wd if LOG_COSINE_L2NORM else None,
                    _prev_G = self._prev_G if LOG_COSINE_L2NORM else None,
                    _update_norm_accum=update_norm_accum,
                )
                if update_norm_accum is not None:
                    update_norm_step = int(muon_state_steps[0].item())

            # Apply AdamW updates
            if adamw_params:

                if adamw_state_steps[0] % 5000 == 0:
                    print("adamw_params lr:{}".format(group["adamw_lr_ratio"] * group["lr"]))

                beta1, beta2 = group["betas"]
                if group["nesterov"]:
                    # use nadamw for fallback optimizer if nesterov is enabled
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
                        eps=group["eps"],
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
                        [],  # max_exp_avg_sqs (not using amsgrad)
                        adamw_state_steps,
                        foreach=None,
                        amsgrad=False,
                        beta1=beta1,
                        beta2=beta2,
                        lr=group["adamw_lr_ratio"] * group["lr"],
                        weight_decay=group["weight_decay"],
                        eps=group["eps"],
                        caution=False,
                        maximize=False,
                        capturable=False,
                        max_lr=None,
                )

        # Write global branch/combined update norms every N steps
        if (update_norm_accum and update_norm_step is not None
                and self._update_norm_log_interval > 0
                and update_norm_step % self._update_norm_log_interval == 0):
            muon_norm = math.sqrt(float(update_norm_accum.get('muon', 0.0)))
            adam_norm = math.sqrt(float(update_norm_accum.get('adam', 0.0)))
            combined_norm = math.sqrt(float(update_norm_accum.get('combined', 0.0)))
            _write_update_norm_row(
                self._update_norm_log_file,
                update_norm_step,
                muon_norm,
                adam_norm,
                combined_norm,
                update_norm_accum.get('alphat'),
            )

        # Log routing summary when we have new routing decisions
        if routing_reasons and len(routing_reasons) > 0:
            # Concise summary
            _logger.info(f"Muon parameter routing: {muon_count} Muon, {adamw_count} AdamW")

            # Group by reason for detailed breakdown
            reason_groups = {}
            for shape_str, reasons in sorted(routing_reasons.items()):
                for reason in reasons:
                    if reason not in reason_groups:
                        reason_groups[reason] = []
                    reason_groups[reason].append(shape_str)

            # Log summary counts per reason
            reason_summary = []
            for reason, shapes in sorted(reason_groups.items()):
                reason_summary.append(f"{reason}={len(shapes)}")
            _logger.info(f"  Breakdown: {', '.join(reason_summary)}")

            # Detailed breakdown at INFO level
            if _logger.isEnabledFor(logging.INFO):
                for reason, shapes in sorted(reason_groups.items()):
                    optimizer_name = "Muon" if reason == "ok" else "AdamW"
                    _logger.info(f"    {reason} -> {optimizer_name}:")
                    for shape in shapes[:10]:
                        _logger.info(f"      {shape}")
                    if len(shapes) > 10:
                        _logger.info(f"      ... and {len(shapes) - 10} more")

        return loss

    def bind_model(self, model: torch.nn.Module):
        """Bind model to extract parameter names for monitoring."""
        self._model_named_parameters = lambda: model.named_parameters()

def resolve_ns_coefficients(
        value: Union[str, Sequence[float], Sequence[Sequence[float]]],
        presets: Mapping[str, Sequence[Sequence[float]]]
) -> List[Tuple[float, float, float]]:
    # tiny helpers (kept inline for succinctness)
    is_seq = lambda x: isinstance(x, Sequence) and not isinstance(x, (str, bytes))
    is_real = lambda x: isinstance(x, numbers.Real) and not isinstance(x, bool)

    def as_coeff(x: Sequence[float]) -> Tuple[float, float, float]:
        if not is_seq(x) or len(x) != 3 or not all(is_real(v) for v in x):
            raise ValueError(f"Coefficient must be length-3 of real numbers, got: {x!r}")
        a, b, c = x  # type: ignore[misc]
        return float(a), float(b), float(c)

    if isinstance(value, str):
        if value not in presets:
            valid = ", ".join(sorted(presets.keys()))
            raise ValueError(f"Unknown coefficients preset '{value}'. Valid options: {valid}")
        seq = presets[value]
        if not is_seq(seq) or len(seq) == 0:
            raise ValueError(f"Preset '{value}' is empty or invalid")
        return [as_coeff(item) for item in seq]  # validate & cast

    if not is_seq(value):
        raise TypeError(
            "Coefficients must be a preset name (str), a 3-sequence (a,b,c), "
            "or a sequence of 3-sequences."
        )

    # Decide single triple vs list-of-triples by structure
    if len(value) == 3 and all(is_real(v) for v in value):  # type: ignore[index]
        return [as_coeff(value)]  # single triple -> wrap

    # Otherwise treat as list/tuple of triples
    out = []
    for i, item in enumerate(value):  # type: ignore[assignment]
        if not is_seq(item):
            raise TypeError(f"Item {i} is not a sequence: {item!r}")
        out.append(as_coeff(item))
    if not out:
        raise ValueError("Coefficient list cannot be empty")
    return out




if __name__ == '__main__':
    import numpy as np
    import matplotlib.pyplot as plt

    # Time steps
    t = np.linspace(0, 1000, 500)

    # Plot
    plt.figure(figsize=(8, 5))
    plt.plot(t, alpha_t(1.0, t, 300), ':',  label='T = 300', linewidth=2)
    plt.plot(t, alpha_t(1.0, t, 500), '-',  label='T = 500', linewidth=2)
    plt.plot(t, alpha_t(1.0, t, 1000), '--', label='T = 1000', linewidth=2)
    plt.plot(t, alpha_t(0.5, t, 500), '-.', label='α₀ = 0.5, T = 500', linewidth=2)

    plt.xlabel('t (step)', fontsize=12)
    plt.ylabel('αₜ', fontsize=12)  # 使用 Unicode 下标更安全
    plt.title('Exponential decay of αₜ = α₀ · exp(−t / (2.5T))', fontsize=13)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.show()

    plt.savefig("alpha_decay.png", dpi=300, bbox_inches='tight')