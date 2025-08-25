import numpy as np
import torch
import torch.nn as nn
from tools import calculate_phase_derivative_variance, calculate_pseudocoherence, compute_residue_points

class CustomLoss(nn.Module):
    def __init__(self, k_val=3, alpha=1.0, beta=0.5, gamma=0.5):
        """
        自定义损失函数，结合 MSE 和额外指标
        :param k_val: 窗口大小，用于计算相位导数变化和伪相干度
        :param alpha: MSE 损失的权重
        :param beta: 相位导数变化损失的权重
        :param gamma: 驻留点统计损失的权重
        """
        super(CustomLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
        self.k_val = k_val
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def forward(self, outputs, targets):
        # 计算 MSE 损失
        mse_loss = self.mse_loss(outputs, targets)

        # 将 Tensor 转为 numpy
        outputs_np = outputs.detach().cpu().numpy()

        # 累积指标值
        pd_variance_sum = 0.0
        pseudo_sum = 0.0

        batch_size = outputs_np.shape[0]

        for i in range(batch_size):
            # 对每个样本计算指标
            pd_variance_sum += np.mean(calculate_phase_derivative_variance(outputs_np[i], self.k_val))
            pseudo_sum += np.mean(calculate_pseudocoherence(outputs_np[i], self.k_val))

        # 计算批次平均值
        pd_loss = pd_variance_sum / batch_size
        pseudo_loss = pseudo_sum / batch_size

        # 转为 Tensor
        pd_loss = torch.tensor(pd_loss, dtype=torch.float32, device=outputs.device)
        pseudo_loss = torch.tensor(pseudo_loss, dtype=torch.float32, device=outputs.device)

        # 组合损失
        total_loss = self.alpha * mse_loss + self.beta * pd_loss - self.gamma * pseudo_loss

        return total_loss