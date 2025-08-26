import os
import numpy as np
import torch
import torchvision.utils as vutils


def save_image_comparison(clean_phase, noisy_phase, outputs, idx, model, result_dir):
    """Save tensor comparisons for debugging."""
    save_dir = os.path.join(result_dir, model)
    os.makedirs(save_dir, exist_ok=True)
    vutils.save_image(outputs, f"{save_dir}/denoise_{idx}.png", normalize=True)
    comparison = torch.cat((clean_phase, noisy_phase, outputs), dim=3)
    vutils.save_image(comparison, f"{save_dir}/comparison_{idx}.png", normalize=True)


def save_phase_results(xy, out_dir, prefix):
    """Save phase (as .npy) and two-channel tensor for visualization."""
    os.makedirs(out_dir, exist_ok=True)
    phi = torch.atan2(xy[1], xy[0]).cpu().numpy().astype(np.float32)
    np.save(os.path.join(out_dir, f"{prefix}_phi.npy"), phi)
    np.save(os.path.join(out_dir, f"{prefix}_xy.npy"), xy.cpu().numpy().astype(np.float32))
