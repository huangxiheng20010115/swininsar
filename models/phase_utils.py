import math
import torch
import torch.nn.functional as F


def phase_to_cossin(phi: torch.Tensor) -> torch.Tensor:
    """Convert phase map ``phi`` to two-channel representation [cos(phi), sin(phi)].

    Args:
        phi: (..., H, W) tensor of phase values in radians.
    Returns:
        Tensor of shape (..., 2, H, W).
    """
    cos = torch.cos(phi)
    sin = torch.sin(phi)
    return torch.stack([cos, sin], dim=-3)


def cossin_to_phase(xy: torch.Tensor) -> torch.Tensor:
    """Convert two-channel [cos, sin] representation back to phase angle."""
    return torch.atan2(xy[..., 1, :, :], xy[..., 0, :, :])


def rotate_phase(xy: torch.Tensor, delta: float) -> torch.Tensor:
    """Rotate complex representation by ``delta`` phase shift."""
    c = math.cos(delta)
    s = math.sin(delta)
    x0 = xy[0] * c - xy[1] * s
    x1 = xy[0] * s + xy[1] * c
    return torch.stack([x0, x1], dim=0)


def angular_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8,
                 reduction: str = "mean") -> torch.Tensor:
    """Charbonnier loss on the angle between ``pred`` and ``target`` vectors."""
    pred_n = F.normalize(pred, dim=1, eps=eps)
    target_n = F.normalize(target, dim=1, eps=eps)
    cos_sim = (pred_n * target_n).sum(dim=1).clamp(-1 + 1e-7, 1 - 1e-7)
    theta = torch.acos(cos_sim)
    loss = torch.sqrt(theta * theta + 1e-6)
    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    return loss


def complex_loss(pred: torch.Tensor, target: torch.Tensor, lam: float = 0.05) -> torch.Tensor:
    """L1 loss in complex plane with unit-magnitude regularization."""
    data = F.l1_loss(pred, target)
    unit = (pred.pow(2).sum(dim=1).sqrt() - 1.0).abs().mean()
    return data + lam * unit


def angle_from_xy(xy: torch.Tensor) -> torch.Tensor:
    """Return angle from two-channel representation."""
    return torch.atan2(xy[:, 1], xy[:, 0])


def mean_angular_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pa = angle_from_xy(pred)
    ta = angle_from_xy(target)
    diff = torch.atan2(torch.sin(pa - ta), torch.cos(pa - ta))
    return diff.abs().mean()


def mse_angular_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pa = angle_from_xy(pred)
    ta = angle_from_xy(target)
    diff = torch.atan2(torch.sin(pa - ta), torch.cos(pa - ta))
    return (diff * diff).mean()
