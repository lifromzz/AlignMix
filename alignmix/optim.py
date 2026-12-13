"""Ranger update for FP32 MIL training, following the project's 20.4.11 settings.

See https://github.com/lessw2020/Ranger-Deep-Learning-Optimizer
"""
import torch


class Ranger(torch.optim.RAdam):
    """Centralize matrix gradients, apply RAdam, then Lookahead every six steps."""
    def __init__(self, parameters, lr=1e-4, weight_decay=1e-5):
        super().__init__(parameters, lr=lr, betas=(0.95, 0.999), eps=1e-5,
                         weight_decay=weight_decay, decoupled_weight_decay=True)

    @torch.no_grad()
    def step(self):
        active = []
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.grad.ndim > 1:
                    axes = tuple(range(1, param.grad.ndim))
                    param.grad.sub_(param.grad.mean(axes, keepdim=True))
                # RAdam initializes an empty state lazily inside step().
                initial = param.clone() if not self.state[param] else None
                active.append((param, initial))
        super().step()
        for param, initial in active:
            state = self.state[param]
            if initial is not None:
                state["slow"] = initial
            if int(state["step"]) % 6 == 0:
                param.copy_(state["slow"].lerp_(param, 0.5))
