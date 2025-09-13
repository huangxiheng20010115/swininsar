import torch
import torchvision.utils as vutils
import os
# 定义用于保存图像的辅助函数


def save_image_comparison(
    clean_phase,
    noisy_phase,
    outputs,
    idx,
    model,
    result_dir,
    append_model: bool = True,
    name_prefix: str = "",
):
    # 确保保存目录存在
    save_dir = os.path.join(result_dir, model) if append_model else result_dir
    os.makedirs(save_dir, exist_ok=True)

    # 保存去噪声图像
    vutils.save_image(outputs, f"{save_dir}/{name_prefix}denise_{idx}.png", normalize=True)

    # 生成并保存对比图
    comparison = torch.cat((clean_phase, noisy_phase, outputs), dim=3)  # 按列拼接
    vutils.save_image(comparison, f"{save_dir}/{name_prefix}comparison_{idx}.png", normalize=True)
def save_noise_image_comparison( noisy_phase, outputs, idx):
    comparison = torch.cat(( noisy_phase, outputs), dim=3)  # 将图像拼接
    vutils.save_image(comparison, f"test_results/comparisonnoise_{idx}.png", normalize=True)
