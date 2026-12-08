""" Warmup + Cosine + Multistep 混合学习率调度器

实现逻辑：
1. Warmup 线性热身阶段
2. Cosine 余弦平滑下降阶段
3. Multistep 多阶段固定学习率阶段

适配需求：总epoch、warmup步数、cosine下降步数、cosine终点LR、multistep节点+对应LR
"""
import logging
import math
from typing import List

import torch
from .scheduler import Scheduler

_logger = logging.getLogger(__name__)


# ====================== 修正版： Warmup+原版Cosine+Multistep 调度器 ======================
class CosineMultistepLRScheduler(Scheduler):
    """
    完全对齐原版CosineLRScheduler + 新增Multistep阶梯下降
    1. Warmup（和原版一致）
    2. Cosine Annealing（和你提供的代码100%相同）
    3. 余弦结束后 → Multistep固定学习率阶梯
    """
    def __init__(
            self,
            optimizer: torch.optim.Optimizer,
            t_initial: int,              # 余弦下降总epoch数（原版参数）
            t_total: int,                # 总训练epoch数
            lr_min: float = 0.,          # 余弦终点LR（原版参数）
            cycle_mul: float = 1.,       # 原版周期参数（固定1即可）
            cycle_decay: float = 1.,      # 原版衰减参数（固定1即可）
            cycle_limit: int = 1,         # 原版周期限制（固定1即可）
            warmup_t=0,
            warmup_lr_init=0,
            warmup_prefix=False,
            t_in_epochs=True,
            k_decay=1.0,                 # 原版k-decay参数
            # 新增 Multistep 参数
            milestones: List[int] = None,
            multistep_lrs: List[float] = None,
            noise_range_t=None,
            noise_type='normal',
            noise_pct=0.67,
            noise_std=1.0,
            noise_seed=42,
            initialize=True,
    ) -> None:
        super().__init__(
            optimizer,
            param_group_field="lr",
            t_in_epochs=t_in_epochs,
            noise_range_t=noise_range_t,
            noise_type=noise_type,
            noise_pct=noise_pct,
            noise_std=noise_std,
            noise_seed=noise_seed,
            initialize=initialize,
        )

        # 原版Cosine参数初始化（完全不变）
        assert t_initial > 0
        assert lr_min >= 0
        self.t_initial = t_initial
        self.lr_min = lr_min
        self.cycle_mul = cycle_mul
        self.cycle_decay = cycle_decay
        self.cycle_limit = cycle_limit
        self.warmup_t = warmup_t
        self.warmup_lr_init = warmup_lr_init
        self.warmup_prefix = warmup_prefix
        self.k_decay = k_decay
        self.t_total = t_total

        # Multistep 初始化
        self.milestones = milestones or []
        self.multistep_lrs = multistep_lrs or []
        if self.milestones:
            assert len(self.multistep_lrs) == len(self.milestones) + 1
            assert all(milestones[i] < milestones[i+1] for i in range(len(milestones)-1))
            # 强制余弦阶段在第一个multistep节点前完成
            assert warmup_t + t_initial <= self.milestones[0]

        # Warmup 步长（和原版完全一致）
        if self.warmup_t:
            self.warmup_steps = [(v - warmup_lr_init) / self.warmup_t for v in self.base_values]
            super().update_groups(self.warmup_lr_init)
        else:
            self.warmup_steps = [1 for _ in self.base_values]

    def _get_lr(self, t: int) -> List[float]:
        # ============== 阶段1：Warmup（原版代码，无修改） ==============
        if t < self.warmup_t:
            lrs = [self.warmup_lr_init + t * s for s in self.warmup_steps]
        
        # ============== 阶段2：原版Cosine下降（100%复刻你的代码） ==============
        elif t < self.warmup_t + self.t_initial:
            # 以下代码 逐行复制 你提供的CosineLRScheduler实现
            if self.warmup_prefix:
                t = t - self.warmup_t

            if self.cycle_mul != 1:
                i = math.floor(math.log(1 - t / self.t_initial * (1 - self.cycle_mul), self.cycle_mul))
                t_i = self.cycle_mul ** i * self.t_initial
                t_curr = t - (1 - self.cycle_mul ** i) / (1 - self.cycle_mul) * self.t_initial
            else:
                i = t // self.t_initial
                t_i = self.t_initial
                t_curr = t - (self.t_initial * i)

            gamma = self.cycle_decay ** i
            lr_max_values = [v * gamma for v in self.base_values]
            k = self.k_decay

            if i < self.cycle_limit:
                lrs = [
                    self.lr_min + 0.5 * (lr_max - self.lr_min) * (1 + math.cos(math.pi * t_curr ** k / t_i ** k))
                    for lr_max in lr_max_values
                ]
            else:
                lrs = [self.lr_min for _ in self.base_values]

        # ============== 阶段3：Multistep 阶梯下降（新增） ==============
        else:
            lr = self._get_multistep_lr(t)
            lrs = [lr for _ in self.base_values]

        return lrs

    def _get_multistep_lr(self, t: int) -> float:
        """Multistep固定学习率"""
        for idx, m in enumerate(self.milestones):
            if t < m:
                return self.multistep_lrs[idx]
        return self.multistep_lrs[-1]