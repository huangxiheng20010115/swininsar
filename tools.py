import math
import torch
import torch.nn.functional as F


def _to_tensor(x: torch.Tensor) -> torch.Tensor:
    """Ensure the input is a PyTorch tensor."""
    if isinstance(x, torch.Tensor):
        return x
    return torch.as_tensor(x)


def _prepare_image(x: torch.Tensor) -> torch.Tensor:
    """Ensure tensor has shape (B,1,H,W)."""
    x = _to_tensor(x)
    if x.dim() == 2:
        x = x.unsqueeze(0).unsqueeze(0)
    elif x.dim() == 3:
        x = x.unsqueeze(1)
    elif x.dim() == 4:
        pass
    else:
        raise ValueError("Unsupported tensor shape")
    return x


def calculate_phase_derivative_variance(images: torch.Tensor, k: int) -> torch.Tensor:
    """Compute phase derivative variance for each image in the batch."""
    x = _prepare_image(images).to(device=images.device if isinstance(images, torch.Tensor) else None)
    kernel_x = torch.tensor([[-1, 1]], dtype=x.dtype, device=x.device).view(1, 1, 1, 2)
    kernel_y = torch.tensor([[-1], [1]], dtype=x.dtype, device=x.device).view(1, 1, 2, 1)
    delta_x = F.conv2d(x, kernel_x, padding=(0, 1))
    delta_y = F.conv2d(x, kernel_y, padding=(1, 0))
    delta_x = torch.atan2(torch.sin(delta_x), torch.cos(delta_x))
    delta_y = torch.atan2(torch.sin(delta_y), torch.cos(delta_y))
    mean_dx = delta_x.mean(dim=(-2, -1), keepdim=True)
    mean_dy = delta_y.mean(dim=(-2, -1), keepdim=True)
    variance = (delta_x - mean_dx) ** 2 + (delta_y - mean_dy) ** 2
    return torch.sqrt(variance.mean(dim=(-2, -1))).squeeze(1)


def calculate_pseudocoherence(interference_phases: torch.Tensor, k: int) -> torch.Tensor:
    """Compute pseudocoherence for each image in the batch."""
    x = _prepare_image(interference_phases).to(device=interference_phases.device if isinstance(interference_phases, torch.Tensor) else None)
    kernel = torch.ones((1, 1, k, k), dtype=x.dtype, device=x.device)
    sin_sum = F.conv2d(torch.sin(x), kernel, padding=k // 2)
    cos_sum = F.conv2d(torch.cos(x), kernel, padding=k // 2)
    pseudo = torch.sqrt(sin_sum ** 2 + cos_sum ** 2) / (k ** 2)
    return pseudo.view(pseudo.size(0), -1).mean(dim=1)


def compute_residue_points(phase_matrices: torch.Tensor) -> torch.Tensor:
    """Count residue points for each image in the batch."""
    phase = _prepare_image(phase_matrices).to(device=phase_matrices.device if isinstance(phase_matrices, torch.Tensor) else None)
    phase = phase.squeeze(1)
    def wrap(a):
        return torch.atan2(torch.sin(a), torch.cos(a))
    d1 = wrap(phase[:, :-1, 1:] - phase[:, :-1, :-1])
    d2 = wrap(phase[:, 1:, 1:] - phase[:, :-1, 1:])
    d3 = wrap(phase[:, 1:, :-1] - phase[:, 1:, 1:])
    d4 = wrap(phase[:, :-1, :-1] - phase[:, 1:, :-1])
    c = d1 + d2 + d3 + d4
    c = torch.where(c.abs() < 1e-6, torch.zeros_like(c), c)
    return (c != 0).sum(dim=(-2, -1))


def normalize_to_01(image, min_val=-math.pi, max_val=math.pi):
    """Normalize data from [min_val, max_val] to [0,1]."""
    tensor = _to_tensor(image)
    return (tensor - min_val) / (max_val - min_val)


def stretch_and_denormalize(image, min_val=-math.pi, max_val=math.pi):
    """Denormalize data from [0,1] back to [min_val, max_val]."""
    tensor = _to_tensor(image)
    return tensor * (max_val - min_val) + min_val

