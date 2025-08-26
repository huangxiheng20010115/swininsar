import math
import torch
from models.phase_utils import phase_to_cossin, cossin_to_phase, angular_loss


def test_roundtrip():
    phi = (torch.rand(1, 64, 64) * 2 * math.pi) - math.pi
    xy = phase_to_cossin(phi[0])
    phi_rec = cossin_to_phase(xy)
    assert torch.max(torch.abs(phi[0] - phi_rec)) < 1e-5


def test_angular_loss_zero():
    phi = (torch.rand(1, 32, 32) * 2 * math.pi) - math.pi
    xy = phase_to_cossin(phi[0]).unsqueeze(0)
    loss = angular_loss(xy, xy)
    assert loss.item() < 1e-6
