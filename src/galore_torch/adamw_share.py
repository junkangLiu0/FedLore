# copy dependencies from transformers/optimization.py
import math
import warnings
from typing import Callable, Iterable, Tuple

import torch
from torch import nn
from torch.optim import Optimizer

from transformers.utils.versions import require_version

from .galore_projector import GaLoreProjector
try:
    # Tensorly is only needed for tensor-shaped (>2-D) GaLore parameters.
    # FedLore2 projects ordinary matrix weights, so keep this optional and do
    # not disable the whole AdamW shared-projector optimizer when tensorly is
    # absent.
    from .galore_projector_tensor import GaLoreProjectorTensor
except ModuleNotFoundError:
    GaLoreProjectorTensor = None


class SharedGaLoreProjector:
    """
    使用服务器预先计算好的共享投影矩阵。
    支持两种模式：
        - right:  G -> G @ B,        其中 B in R^{in_dim x r}
        - left:   G -> B^T @ G,      其中 B in R^{out_dim x r}
    再通过 project_back 映射回原空间。
    """

    def __init__(self, proj_info, scale=1.0):
        self.mode = proj_info["mode"]            # "left" or "right"
        self.basis = proj_info["basis"].detach().clone()
        self.scale = scale

    def _basis_on(self, device, dtype):
        return self.basis.to(device=device, dtype=dtype)

    def project(self, grad, step=None):
        basis = self._basis_on(grad.device, grad.dtype)
        if self.mode == "right":
            # grad: [m, n], basis: [n, r] => [m, r]
            return grad @ basis
        elif self.mode == "left":
            # basis: [m, r], grad: [m, n] => [r, n]
            return basis.transpose(0, 1) @ grad
        else:
            raise ValueError(f"Unknown shared projector mode: {self.mode}")

    def project_back(self, low_rank_grad):
        basis = self._basis_on(low_rank_grad.device, low_rank_grad.dtype)
        if self.mode == "right":
            # [m, r] @ [r, n] => [m, n]
            return (low_rank_grad @ basis.transpose(0, 1)) * self.scale
        elif self.mode == "left":
            # [m, r] @ [r, n] => [m, n]
            return (basis @ low_rank_grad) * self.scale
        else:
            raise ValueError(f"Unknown shared projector mode: {self.mode}")


class AdamW(Optimizer):
    """
    Implements Adam algorithm with weight decay fix as introduced in
    Decoupled Weight Decay Regularization.

    额外支持：
        - 普通 GaLore（原始逻辑）
        - 服务器共享投影矩阵模式（shared_proj）
    """

    def __init__(
            self,
            params: Iterable[nn.parameter.Parameter],
            lr: float = 1e-3,
            betas: Tuple[float, float] = (0.9, 0.999),
            eps: float = 1e-6,
            weight_decay: float = 0.0,
            correct_bias: bool = True,
            no_deprecation_warning: bool = False,
    ):
        if not no_deprecation_warning:
            warnings.warn(
                "This implementation of AdamW is deprecated and will be removed in a future version. "
                "Use the PyTorch implementation torch.optim.AdamW instead, or set "
                "`no_deprecation_warning=True` to disable this warning",
                FutureWarning,
            )

        require_version("torch>=1.5.0")  # add_ with alpha

        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr} - should be >= 0.0")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter: {betas[0]} - should be in [0.0, 1.0)")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter: {betas[1]} - should be in [0.0, 1.0)")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps} - should be >= 0.0")

        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "correct_bias": correct_bias
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Callable = None):
        """
        Performs a single optimization step.
        """
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            params = group["params"]
            param_names = group.get("param_names", [None] * len(params))
            shared_proj = group.get("shared_proj", None)

            for p, p_name in zip(params, param_names):
                if p.grad is None:
                    continue

                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("Adam does not support sparse gradients, please consider SparseAdam instead")

                state = self.state[p]

                if "step" not in state:
                    state["step"] = 0

                if "dim" not in group:
                    group["dim"] = 2

                # -------------------------------
                # Shared projector mode
                # -------------------------------
                if "rank" in group and shared_proj is not None and p_name in shared_proj:
                    if "projector" not in state:
                        state["projector"] = SharedGaLoreProjector(
                            shared_proj[p_name],
                            scale=group.get("scale", 1.0)
                        )
                    grad = state["projector"].project(grad, state["step"])

                # -------------------------------
                # Original GaLore mode
                # -------------------------------
                elif "rank" in group:
                    if "projector" not in state:
                        if group["dim"] <= 2:
                            state["projector"] = GaLoreProjector(
                                group["rank"],
                                update_proj_gap=group["update_proj_gap"],
                                scale=group["scale"],
                                proj_type=group["proj_type"]
                            )
                        else:
                            if GaLoreProjectorTensor is None:
                                raise ImportError(
                                    "Tensorly is required for tensor-shaped GaLore parameters"
                                )
                            state["projector"] = GaLoreProjectorTensor(
                                group["rank"],
                                update_proj_gap=group["update_proj_gap"],
                                scale=group["scale"],
                                proj_type=group["proj_type"]
                            )
                    grad = state["projector"].project(grad, state["step"])

                # State initialization
                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(grad)
                    state["exp_avg_sq"] = torch.zeros_like(grad)

                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                beta1, beta2 = group["betas"]

                state["step"] += 1

                # Adam moments
                exp_avg.mul_(beta1).add_(grad, alpha=(1.0 - beta1))
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                denom = exp_avg_sq.sqrt().add_(group["eps"])

                step_size = group["lr"]
                if group["correct_bias"]:
                    bias_correction1 = 1.0 - beta1 ** state["step"]
                    bias_correction2 = 1.0 - beta2 ** state["step"]
                    step_size = step_size * math.sqrt(bias_correction2) / bias_correction1

                norm_grad = exp_avg / denom

                # projection back
                if "rank" in group:
                    norm_grad = state["projector"].project_back(norm_grad)

                # update
                p.add_(norm_grad, alpha=-step_size)

                # AdamW decoupled weight decay
                if group["weight_decay"] > 0.0:
                    p.add_(p, alpha=(-group["lr"] * group["weight_decay"]))

        return loss
