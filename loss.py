import torch
import torch.nn as nn
from tools import calculate_phase_derivative_variance, calculate_pseudocoherence


class CustomLoss(nn.Module):
    def __init__(self, k_val=3, alpha=1.0, beta=0.5, gamma=0.5):
        """Custom loss combining MSE with phase metrics."""
        super().__init__()
        self.mse_loss = nn.MSELoss()
        self.k_val = k_val
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def forward(self, outputs, targets):
        mse_loss = self.mse_loss(outputs, targets)
        with torch.no_grad():
            detached = outputs.detach()
            pd_loss = calculate_phase_derivative_variance(detached, self.k_val).mean()
            pseudo_loss = calculate_pseudocoherence(detached, self.k_val).mean()
        total_loss = self.alpha * mse_loss + self.beta * pd_loss - self.gamma * pseudo_loss
        return total_loss

