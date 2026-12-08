""" AdamW Optimizer
Impl copied from PyTorch master

References for added functionality:
    Cautious Optimizers: https://arxiv.org/abs/2411.16085
    Why Gradients Rapidly Increase Near the End of Training: https://arxiv.org/abs/2506.02285

NOTE: This impl has been deprecated in favour of torch.optim.AdamW and remains as a reference
"""
import math
from typing import List, Optional, Tuple

import torch
from torch import Tensor
from torch.optim.optimizer import Optimizer

from ._types import ParamsT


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
# monitor_log_file = "logs/adamw_debug.jsonl"
# monitor_log_file = "logs/adamw_300epoch_6metric_debug.jsonl"
# monitor_log_file = "logs/adamw_4000epoch_6metric_debug.jsonl"
monitor_log_file = "logs/adamw_4000epoch_1metric_debug.jsonl"




if LOG_COSINE_L2NORM:
    import fnmatch
    import json
    import os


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


class AdamWLegacy(Optimizer):
    r"""Implements AdamW algorithm.

    NOTE: This impl has been deprecated in favour of torch.optim.AdamW and remains as a reference

    References:
        - Adam: A Method for Stochastic Optimization: https://arxiv.org/abs/1412.6980
        - Decoupled Weight Decay Regularization: https://arxiv.org/abs/1711.05101
        - On the Convergence of Adam and Beyond: https://openreview.net/forum?id=ryQu7f-RZ

    Args:
        params: iterable of parameters to optimize or dicts defining parameter groups
        lr: learning rate
        betas: coefficients used for computing running averages of gradient and its square
        eps: term added to the denominator to improve numerical stability
        weight_decay: weight decay coefficient
        amsgrad: whether to use the AMSGrad variant of this algorithm
            from the paper `On the Convergence of Adam and Beyond`
        caution: apply caution when using AdamW
        corrected_weight_decay: apply corrected weight decay (lr**2 / max_lr)
        maximize: maximize the params based on the objective, instead of minimizing
        foreach: whether foreach implementation of optimizer is used.
            If unspecified by the user (so foreach is None), we will try to use
            foreach over for-loop implementation on CUDA, since it is faster in general.
        capturable: whether this instance is safe to capture in a CUDA graph.
            Passing True can impair ungraphed performance, so if you don't intend to
            graph capture this instance, leave it False
    """

    def __init__(
            self,
            params: ParamsT,
            lr: float = 1e-3,
            betas: Tuple[float, float] = (0.9, 0.999),
            eps: float = 1e-8,
            weight_decay: float = 1e-2,
            amsgrad: bool = False,
            caution: bool = False,
            corrected_weight_decay: bool = False,
            maximize: bool = False,
            foreach: Optional[bool] = None,
            capturable: bool = False,
    ):
        if not 0.0 <= lr:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if not 0.0 <= eps:
            raise ValueError("Invalid epsilon value: {}".format(eps))
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError("Invalid beta parameter at index 0: {}".format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError("Invalid beta parameter at index 1: {}".format(betas[1]))
        
        if LOG_COSINE_L2NORM:
            self._step_count = 0  # track global step
            # self._prev_updates_without_wd = {}  # id(param) -> Tensor (flattened, shape (D,))
            # self._prev_updates_with_wd = {}
            self._prev_G = {}

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
            caution=caution,
            corrected_weight_decay=corrected_weight_decay,
            foreach=foreach,
            maximize=maximize,
            capturable=capturable,
        )
        super(AdamWLegacy, self).__init__(params, defaults)

    def __setstate__(self, state):
        super(AdamWLegacy, self).__setstate__(state)
        state_values = list(self.state.values())
        step_is_tensor = (len(state_values) != 0) and torch.is_tensor(state_values[0]['step'])
        if not step_is_tensor:
            for s in state_values:
                s['step'] = torch.tensor(float(s['step']))
        for group in self.param_groups:
            group.setdefault('amsgrad', False)
            group.setdefault('caution', False)
            group.setdefault('corrected_weight_decay', False)
            group.setdefault('foreach', None)
            group.setdefault('maximize', False)
            group.setdefault('capturable', False)

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step.

        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        self._cuda_graph_capture_health_check()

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
            
            self._step_count += 1

        for group in self.param_groups:
            params_with_grad = []
            grads = []
            exp_avgs = []
            exp_avg_sqs = []
            max_exp_avg_sqs = []
            state_steps = []
            beta1, beta2 = group['betas']
            amsgrad = group['amsgrad']

            for p in group['params']:
                if p.grad is None:
                    continue
                params_with_grad.append(p)
                if p.grad.is_sparse:
                    raise RuntimeError('AdamW does not support sparse gradients')
                grads.append(p.grad)

                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    state['step'] = torch.tensor(0.)
                    # Exponential moving average of gradient values
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    # Exponential moving average of squared gradient values
                    state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    if amsgrad:
                        # Maintains max of all exp. moving avg. of sq. grad. values
                        state['max_exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)

                exp_avgs.append(state['exp_avg'])
                exp_avg_sqs.append(state['exp_avg_sq'])
                if amsgrad:
                    max_exp_avg_sqs.append(state.get('max_exp_avg_sq', None))
                state_steps.append(state['step'])

            adamw(
                params_with_grad,
                grads,
                exp_avgs,
                exp_avg_sqs,
                max_exp_avg_sqs,
                state_steps,
                foreach=group['foreach'],
                amsgrad=amsgrad,
                beta1=beta1,
                beta2=beta2,
                lr=group['lr'],
                weight_decay=group['weight_decay'],
                eps=group['eps'],
                caution=group['caution'],
                maximize=group['maximize'],
                capturable=group['capturable'],
                max_lr=self.defaults['lr'] if group['corrected_weight_decay'] else None,
                _param_names=self._param_names if LOG_COSINE_L2NORM else None,
                _step_count=self._step_count if LOG_COSINE_L2NORM else None,
                # _prev_updates_without_wd=self._prev_updates_without_wd if LOG_COSINE_L2NORM else None,
                # _prev_updates_with_wd=self._prev_updates_with_wd if LOG_COSINE_L2NORM else None,
                _prev_G = self._prev_G if LOG_COSINE_L2NORM else None,
            )

        return loss

    def bind_model(self, model: torch.nn.Module):
        """Bind model to extract parameter names for monitoring."""
        self._model_named_parameters = lambda: model.named_parameters()


def adamw(
        params: List[Tensor],
        grads: List[Tensor],
        exp_avgs: List[Tensor],
        exp_avg_sqs: List[Tensor],
        max_exp_avg_sqs: List[Tensor],
        state_steps: List[Tensor],
        foreach: Optional[bool] = None,
        capturable: bool = False,
        *,
        amsgrad: bool,
        beta1: float,
        beta2: float,
        lr: float,
        weight_decay: float,
        eps: float,
        caution: bool,
        maximize: bool,
        max_lr: Optional[float],
        _param_names=None,
        _step_count=None,
        # _prev_updates_without_wd=None,
        # _prev_updates_with_wd=None,
        _prev_G=None,
) -> None:
    r"""Functional API that performs AdamW algorithm computation.
      See AdamWLegacy class for details.
    """

    if not all(isinstance(t, torch.Tensor) for t in state_steps):
        raise RuntimeError(
            'API has changed, `state_steps` argument must contain a list of' +
            ' singleton tensors')

    if foreach is None:
        try:
            # cannot do foreach if this overload doesn't exist when caution enabled
            foreach = not caution or 'Scalar' in torch.ops.aten._foreach_maximum_.overloads()
        except:
            foreach = False

    if LOG_COSINE_L2NORM:
        func = _single_tensor_adamw

        func(
        params,
        grads,
        exp_avgs,
        exp_avg_sqs,
        max_exp_avg_sqs,
        state_steps,
        amsgrad=amsgrad,
        beta1=beta1,
        beta2=beta2,
        lr=lr,
        weight_decay=weight_decay,
        eps=eps,
        caution=caution,
        maximize=maximize,
        capturable=capturable,
        max_lr=max_lr,
        _param_names=_param_names,
        _step_count=_step_count,
        # _prev_updates_without_wd=_prev_updates_without_wd,
        # _prev_updates_with_wd=_prev_updates_without_wd,
        _prev_G = _prev_G,
    )

    else:
        if foreach and not torch.jit.is_scripting():
            func = _multi_tensor_adamw
        else:
            func = _single_tensor_adamw

        func(
            params,
            grads,
            exp_avgs,
            exp_avg_sqs,
            max_exp_avg_sqs,
            state_steps,
            amsgrad=amsgrad,
            beta1=beta1,
            beta2=beta2,
            lr=lr,
            weight_decay=weight_decay,
            eps=eps,
            caution=caution,
            maximize=maximize,
            capturable=capturable,
            max_lr=max_lr,
        )


def _single_tensor_adamw(
        params: List[Tensor],
        grads: List[Tensor],
        exp_avgs: List[Tensor],
        exp_avg_sqs: List[Tensor],
        max_exp_avg_sqs: List[Tensor],
        state_steps: List[Tensor],
        *,
        amsgrad: bool,
        beta1: float,
        beta2: float,
        lr: float,
        weight_decay: float,
        eps: float,
        caution: bool,
        maximize: bool,
        capturable: bool,
        max_lr: Optional[float],
        _param_names,
        _step_count,
        # _prev_updates_without_wd,
        # _prev_updates_with_wd,
        _prev_G,
):

    for i, param in enumerate(params):
        grad = grads[i] if not maximize else -grads[i]

        if LOG_COSINE_L2NORM:
            original_grad = grad.clone().detach() 


        exp_avg = exp_avgs[i]
        exp_avg_sq = exp_avg_sqs[i]
        step_t = state_steps[i]

        # Update step.
        step_t += 1

        # Perform stepweight decay.
        wd_scale = lr if max_lr is None else lr ** 2 / max_lr
        param.mul_(1. - wd_scale * weight_decay)

        # Decay the first and second moment running average coefficient.
        exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

        if amsgrad:
            max_exp_avg_sq = max_exp_avg_sqs[i]
            # Maintains the maximum of all 2nd moment running avg. till now
            torch.max(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
            denom_base = max_exp_avg_sq
        else:
            denom_base = exp_avg_sq

        if capturable:
            step = step_t

            # 1 - beta1 ** step can't be captured in a CUDA graph, even if step is a CUDA tensor
            # (incurs "RuntimeError: CUDA error: operation not permitted when stream is capturing")
            bias_correction1 = 1 - torch.pow(beta1, step)
            bias_correction2 = 1 - torch.pow(beta2, step)

            step_size = lr / bias_correction1
            step_size_neg = step_size.neg()

            bias_correction2_sqrt = bias_correction2.sqrt()

            denom = (denom_base.sqrt() / (bias_correction2_sqrt * step_size_neg)).add_(eps / step_size_neg)

            if caution:
                # Apply caution as per 'Cautious Optimizers' - https://arxiv.org/abs/2411.16085
                # FIXME not 100% sure if this remains capturable?
                mask = (exp_avg * grad > 0).to(grad.dtype)
                mask.div_(mask.mean().clamp_(min=1e-3))
                exp_avg = exp_avg * mask

            param.addcdiv_(exp_avg, denom)
        else:
            step = step_t.item()
            bias_correction1 = 1 - beta1 ** step
            bias_correction2 = 1 - beta2 ** step
            step_size = lr / bias_correction1
            bias_correction2_sqrt = math.sqrt(bias_correction2)

            denom = (denom_base.sqrt() / bias_correction2_sqrt).add_(eps)

            if caution:
                # Apply caution as per 'Cautious Optimizers' - https://arxiv.org/abs/2411.16085
                mask = (exp_avg * grad > 0).to(grad.dtype)
                mask.div_(mask.mean().clamp_(min=1e-3))
                exp_avg = exp_avg * mask
            

            if LOG_COSINE_L2NORM:
                param_name = _param_names.get(id(param), "<unknown>")

                should_record_update = (_step_count % 1000 == 1
                    and _param_name_matches(param_name)
                )

                if should_record_update:
                    # # Store current updates for next step's comparison
                    # # 计算更新方向M（不含学习率，不含weight decay）并展开
                    # M = exp_avg / bias_correction1 / denom
                    # M_flat = M.reshape(-1).to(torch.float32)

                    # updata_without_wd = M_flat*lr
                    # _prev_updates_without_wd[id(param)] = updata_without_wd.clone()

                    # updata_with_wd = M_flat*lr + param.reshape(-1).to(torch.float32)*wd_scale*weight_decay
                    # _prev_updates_with_wd[id(param)] = updata_with_wd.clone()
                    _prev_G[id(param)] = original_grad.clone()

                    # print("param_name:{} _prev_G.min:{}  max:{}  mean:{}".format(param_name, _prev_G[id(param)].min(), _prev_G[id(param)].max(), _prev_G[id(param)].mean()))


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
                    # M = exp_avg / bias_correction1 / denom
                    # M_flat = M.reshape(-1).to(torch.float32)

                    # # 梯度G与更新方向M（不含学习率，不含weight decay）的余弦相似度；
                    # G_M_cos_sim_without_wd = torch.cosine_similarity(grad_flat.unsqueeze(0), M_flat.unsqueeze(0)).item()

                    # # 计算更新方向M（不含学习率，包含weight decay）并展开
                    # M_wd = exp_avg / bias_correction1 / denom + param*(wd_scale * weight_decay) / lr
                    # M_wd_flat = M_wd.reshape(-1).to(torch.float32)

                    # # 梯度G与更新方向M（不含学习率，包含weight decay）的余弦相似度；
                    # G_M_cos_sim_with_wd = torch.cosine_similarity(grad_flat.unsqueeze(0), M_wd_flat.unsqueeze(0)).item()

                    # # 参数总更新量的l2norm（不含weight_decay，并且乘了学习率
                    # updata_without_wd = M_flat*lr
                    # update_norm_without_wd = torch.norm(updata_without_wd, p=2).item() / M_flat.numel()

                    # # 参数总更新量的l2norm（包含weight_decay，并且乘了学习率）
                    # updata_with_wd = M_flat*lr + param.reshape(-1).to(torch.float32)*wd_scale*weight_decay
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


                    adamw_metric = {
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
                
                    print("adamw_metric:{}".format(adamw_metric))

                    # Log monitoring results
                    _log_monitor_metrics(_step_count, adamw_metric)

            # 等价于 param = param - step_size * (exp_avg / denom) 
            # 即  param = param - lr / bias_correction1 * (exp_avg / denom) = param - lr * (exp_avg / bias_correction1 / denom) 
            param.addcdiv_(exp_avg, denom, value=-step_size)


def _multi_tensor_adamw(
        params: List[Tensor],
        grads: List[Tensor],
        exp_avgs: List[Tensor],
        exp_avg_sqs: List[Tensor],
        max_exp_avg_sqs: List[Tensor],
        state_steps: List[Tensor],
        *,
        amsgrad: bool,
        beta1: float,
        beta2: float,
        lr: float,
        weight_decay: float,
        eps: float,
        caution: bool,
        maximize: bool,
        capturable: bool,
        max_lr: Optional[float],
):
    if len(params) == 0:
        return

    if capturable:
        assert all(
            p.is_cuda and step.is_cuda for p, step in zip(params, state_steps)
        ), "If capturable=True, params and state_steps must be CUDA tensors."

    if maximize:
        grads = torch._foreach_neg(tuple(grads))  # type: ignore[assignment]

    grads = [torch.view_as_real(x) if torch.is_complex(x) else x for x in grads]
    exp_avgs = [torch.view_as_real(x) if torch.is_complex(x) else x for x in exp_avgs]
    exp_avg_sqs = [torch.view_as_real(x) if torch.is_complex(x) else x for x in exp_avg_sqs]
    params = [torch.view_as_real(x) if torch.is_complex(x) else x for x in params]

    # update steps
    torch._foreach_add_(state_steps, 1)

    # Perform stepweight decay
    wd_scale = lr if max_lr is None else lr ** 2 / max_lr
    torch._foreach_mul_(params, 1 -  wd_scale * weight_decay)

    # Decay the first and second moment running average coefficient
    #torch._foreach_lerp_(exp_avgs, grads, 1 - beta1)
    torch._foreach_mul_(exp_avgs, beta1)
    torch._foreach_add_(exp_avgs, grads, alpha=1 - beta1)

    torch._foreach_mul_(exp_avg_sqs, beta2)
    torch._foreach_addcmul_(exp_avg_sqs, grads, grads, 1 - beta2)

    if capturable:
        # TODO: use foreach_pow if/when foreach_pow is added
        bias_correction1 = [torch.pow(beta1, step) for step in state_steps]
        bias_correction2 = [torch.pow(beta2, step) for step in state_steps]
        # foreach_sub doesn't allow a scalar as the first arg
        torch._foreach_sub_(bias_correction1, 1)
        torch._foreach_sub_(bias_correction2, 1)
        torch._foreach_neg_(bias_correction1)
        torch._foreach_neg_(bias_correction2)

        # foreach_div doesn't allow a scalar as the first arg
        step_size = torch._foreach_div(bias_correction1, lr)
        torch._foreach_reciprocal_(step_size)
        torch._foreach_neg_(step_size)

        bias_correction2_sqrt = torch._foreach_sqrt(bias_correction2)

        if amsgrad:
            # Maintains the maximum of all 2nd moment running avg. till now
            max_exp_avg_sqs = [torch.view_as_real(x) if torch.is_complex(x) else x for x in max_exp_avg_sqs]
            torch._foreach_maximum_(max_exp_avg_sqs, exp_avg_sqs)
            denom_base = torch._foreach_sqrt(max_exp_avg_sqs)
        else:
            denom_base = torch._foreach_sqrt(exp_avg_sqs)

        torch._foreach_div_(
            denom_base,
            torch._foreach_mul(bias_correction2_sqrt, step_size)
        )
        eps_over_step_size = torch._foreach_div(step_size, eps)
        torch._foreach_reciprocal_(eps_over_step_size)
        denom = torch._foreach_add(denom_base, eps_over_step_size)

        if caution:
            # Apply caution as per 'Cautious Optimizers' - https://arxiv.org/abs/2411.16085
            masks = torch._foreach_mul(exp_avgs, grads)
            masks = [(m > 0).to(g.dtype) for m, g in zip(masks, grads)]  # capturable?
            mask_scale = [m.mean() for m in masks]
            torch._foreach_maximum_(mask_scale, 1e-3)
            #torch._foreach_clamp_min_(mask_scale, 1e-3)
            torch._foreach_div_(masks, mask_scale)
            exp_avgs = torch._foreach_mul(exp_avgs, masks)

        torch._foreach_addcdiv_(params, exp_avgs, denom)
    else:
        bias_correction1 = [1 - beta1 ** step.item() for step in state_steps]
        bias_correction2 = [1 - beta2 ** step.item() for step in state_steps]

        step_size = [(lr / bc) * -1 for bc in bias_correction1]

        bias_correction2_sqrt = [math.sqrt(bc) for bc in bias_correction2]

        if amsgrad:
            # Maintains the maximum of all 2nd moment running avg. till now
            max_exp_avg_sqs = [torch.view_as_real(x) if torch.is_complex(x) else x for x in max_exp_avg_sqs]
            torch._foreach_maximum_(max_exp_avg_sqs, exp_avg_sqs)
            denom = torch._foreach_sqrt(max_exp_avg_sqs)
        else:
            denom = torch._foreach_sqrt(exp_avg_sqs)

        torch._foreach_div_(denom, bias_correction2_sqrt)
        torch._foreach_add_(denom, eps)

        if caution:
            # Apply caution as per 'Cautious Optimizers' - https://arxiv.org/abs/2411.16085
            masks = torch._foreach_mul(exp_avgs, grads)
            masks = [(m > 0).to(g.dtype) for m, g in zip(masks, grads)]
            mask_scale = [m.mean() for m in masks]
            torch._foreach_maximum_(mask_scale, 1e-3)
            #torch._foreach_clamp_min_(mask_scale, 1e-3)
            torch._foreach_div_(masks, mask_scale)
            exp_avgs = torch._foreach_mul(exp_avgs, masks)

        torch._foreach_addcdiv_(params, exp_avgs, denom, step_size)
