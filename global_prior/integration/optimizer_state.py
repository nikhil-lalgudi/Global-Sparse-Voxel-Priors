"""Safe Adam-state handling after direct sparse-grid parameter corrections."""

from __future__ import annotations

from typing import Any

import torch


def _expand_changed_mask(changed: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mask = changed.to(device=target.device, dtype=torch.bool)
    if mask.ndim == 0:
        mask = mask.expand(target.shape[0])
    if mask.shape[0] != target.shape[0]:
        raise ValueError(
            f"Changed mask has {mask.shape[0]} entries for tensor with {target.shape[0]} rows"
        )
    while mask.ndim < target.ndim:
        mask = mask.unsqueeze(-1)
    return mask.expand_as(target)


@torch.no_grad()
def damp_adam_state(
    optimizer: torch.optim.Optimizer | None,
    parameter: torch.nn.Parameter,
    changed: torch.Tensor,
    momentum_keep: float = 0.0,
) -> int:
    """Scale Adam moments at corrected entries, preserving the global step.

    Returns the number of rows whose state was modified.  Optimizers without
    Adam-like moment tensors are accepted and left untouched.
    """

    if optimizer is None:
        return 0
    if not 0.0 <= momentum_keep <= 1.0:
        raise ValueError("momentum_keep must lie in [0, 1]")
    state: dict[str, Any] | None = optimizer.state.get(parameter)
    if not state:
        return 0
    changed = changed.to(device=parameter.device, dtype=torch.bool).reshape(-1)
    if changed.numel() != parameter.shape[0]:
        raise ValueError("changed must contain one entry per grid point")
    for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        value = state.get(name)
        if torch.is_tensor(value) and value.shape == parameter.shape:
            mask = _expand_changed_mask(changed, value)
            value.masked_scatter_(mask, value[mask] * momentum_keep)
    return int(changed.sum().item())


@torch.no_grad()
def transfer_adam_state_by_key(
    optimizer: torch.optim.Optimizer,
    old_parameter: torch.nn.Parameter,
    new_parameter: torch.nn.Parameter,
    old_keys: torch.Tensor,
    new_keys: torch.Tensor,
) -> int:
    """Transfer row-wise optimizer moments across an adaptive layout change.

    This helper is intended for adapters that replace the grid parameter during
    subdivision or pruning.  Rows with no exact key match start with zero state.
    """

    old_state = optimizer.state.pop(old_parameter, {})
    for group in optimizer.param_groups:
        group["params"] = [new_parameter if p is old_parameter else p for p in group["params"]]
    new_state: dict[str, Any] = {}

    def key(row: torch.Tensor) -> tuple[int, ...]:
        return tuple(int(x) for x in row.detach().cpu().reshape(-1).tolist())

    old_rows = {key(row): index for index, row in enumerate(old_keys)}
    matched_new: list[int] = []
    matched_old: list[int] = []
    for new_index, row in enumerate(new_keys):
        old_index = old_rows.get(key(row))
        if old_index is not None:
            matched_new.append(new_index)
            matched_old.append(old_index)

    for name, value in old_state.items():
        if torch.is_tensor(value) and value.shape == old_parameter.shape:
            target = torch.zeros_like(new_parameter, dtype=value.dtype, device=value.device)
            if matched_new:
                target[torch.tensor(matched_new, device=target.device)] = value[
                    torch.tensor(matched_old, device=value.device)
                ]
            new_state[name] = target
        elif torch.is_tensor(value):
            new_state[name] = value.clone()
        else:
            new_state[name] = value
    optimizer.state[new_parameter] = new_state
    return len(matched_new)
