import os
import numpy as np
import torch
import re
import argparse
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from scipy.ndimage import uniform_filter
from torch.utils.data import DataLoader, SubsetRandomSampler
import scipy.fftpack as fft
from tools import calculate_phase_derivative_variance, calculate_pseudocoherence, compute_residue_points
from models.utils import save_image_comparison, save_noise_image_comparison
from dataset.dataset import InsarDataset, transform
from filter import circular_mean_filter,circular_median_filter,goldstein_filter,boxcar_filter
import pynvml
from torch.optim.lr_scheduler import OneCycleLR
from torch.amp import autocast, GradScaler
import time
# 训练设置
np.random.seed(123)
parser = argparse.ArgumentParser(description='InSAR Denoising')
parser.add_argument('--mode', type=str, choices=['train', 'test', 'testnoise', 'both'], default='test', help='Mode of operation')
parser.add_argument('--traindata_dir', type=str, default="/home/huangxiheng/vscode/denoising_project/mnt/hxh/insar/datan/train/diff", help='train')
parser.add_argument('--valdata_dir', type=str, default="/home/huangxiheng/vscode/denoising_project/mnt/hxh/insar/datan/val/diff", help='val')
parser.add_argument('--testdata_dir', type=str, default="/home/huangxiheng/vscode/denoising_project/mnt/hxh/insar/datan/test/diff", help='test')
parser.add_argument('--fixed_noise_dir', type=str, default='fixed_noises_uni', help='fixed_noise_dir')
parser.add_argument('--threads', type=int, default=64, help='Number of DataLoader workers')
parser.add_argument('--batchSize', type=int, default=6, help='Batch size for training')
parser.add_argument('--testBatchSize', type=int, default=1, help='Batch size for testing')
parser.add_argument('--valBatchSize', type=int, default=1, help='Batch size for validation')
parser.add_argument('--nEpochs', type=int, default=100, help='Number of epochs to train')
parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
parser.add_argument('--seed', type=int, default=123, help='Random seed')
opt = parser.parse_args()
torch.manual_seed(opt.seed)
print(opt)




def numpy_to_tensor(phase):
    """ 将 NumPy 数组转换为 PyTorch Tensor 并归一化 """
    phase = torch.tensor(phase, dtype=torch.float32)  # 转换为 Tensor
    return phase.unsqueeze(0).unsqueeze(0)  # 添加通道维度 (1, H, W)
# 测试集：固定噪声
test_dataset = InsarDataset(
    root_dir=opt.testdata_dir, 
    mode='test', 
    noise_sigma_mean=0, noise_sigma_std=1, 
    transform=transform, 
    fixed_noise_dir=opt.fixed_noise_dir,
)


# **测试数据加载**
test_loader = DataLoader(
    test_dataset, 
    batch_size=opt.testBatchSize, 
    shuffle=False,  # 测试集不需要打乱
    num_workers=opt.threads, 
    pin_memory=True
)

# **测试主程序**
def test_traditional_filters(method='boxcar'):
    print(f"Running {method} filter...")

    total_psnr, total_ssim =  0, 0
    # 新增推理时间统计起始点
    start_time = time.time()
    # 新增三个指标的累积变量
    total_pd_variance = 0.0
    total_pseudocoherence = 0.0
    total_residue_count = 0.0

    os.makedirs("test_results", exist_ok=True)

    with torch.no_grad():
        total_rmse = 0.0  # 用于累积RMSE
        test_loader_tqdm = tqdm(test_loader, desc="Testing", unit="batch")
        
        for i, (clean_phase, noisy_phase) in enumerate(test_loader_tqdm):

            # 转换到numpy用于指标计算
            clean_np = clean_phase.squeeze().cpu().numpy()
            noisy_phase = noisy_phase.squeeze().cpu().numpy()

            # 根据方法选择不同的滤波器
            if method == 'circular_mean_filter':
                output_np = circular_mean_filter(noisy_phase, window_size=5)
            elif method == 'circular_median_filter':
                output_np = circular_median_filter(noisy_phase, window_size=5)
            elif method == 'goldstein_filter':
                output_np = goldstein_filter(noisy_phase, rho=0.9)
            elif method == 'boxcar_filter':
                output_np = boxcar_filter(noisy_phase)
            else:
                raise ValueError(f"Unknown filtering method: {method}")



            # 计算PSNR和SSIM
            data_range = 2*np.pi
            psnr_val = psnr(clean_np, output_np, data_range=data_range)
            ssim_val = ssim(clean_np, output_np, data_range=data_range)
            total_psnr += psnr_val
            total_ssim += ssim_val

            # 计算RMSE
            rmse_val = np.sqrt(np.mean((clean_np - output_np)**2))
            total_rmse += rmse_val

            # 计算额外的相位指标（示例使用 output_np）
            k_val = 3  # 根据需求选择合适的窗口大小
            pd_variance_val = calculate_phase_derivative_variance(output_np, k_val)
            total_pd_variance += pd_variance_val

            pseudocoherence_val = calculate_pseudocoherence(output_np, k_val)
            total_pseudocoherence += pseudocoherence_val

            residue_count = compute_residue_points(output_np)
            total_residue_count += residue_count

            # 更新进度条信息
            test_loader_tqdm.set_postfix(PSNR=psnr_val, SSIM=ssim_val, RMSE=rmse_val)
            # **转换 NumPy 为 Tensor**
            noisy_phase = numpy_to_tensor(noisy_phase)
            output_np = numpy_to_tensor(output_np)
            # 保存前10个图像的去噪效果图
            if i < 10 or i >= len(test_loader) - 40:
                save_image_comparison(clean_phase, noisy_phase, output_np, i, method)


    avg_psnr = total_psnr / len(test_loader)
    avg_ssim = total_ssim / len(test_loader)
    avg_rmse = total_rmse / len(test_loader)

    avg_pd_variance = np.mean(total_pd_variance) / len(test_loader)
    avg_pseudocoherence = np.mean(total_pseudocoherence) / len(test_loader)
    avg_residue_count = np.mean(total_residue_count) / len(test_loader)

        # 计算推理耗时
    total_time = time.time() - start_time
    avg_time_per_image = total_time / len(test_loader)
 


    print("\n================ 模型信息汇总（可复制到 Excel） ================")
    print(f"模型名称\t参数量(M)\tPSNR\tSSIM\tRMSE\tPhaseDerivVar\tPseudocoherence\tResidueCount\tAvgInferTime(s)\tUsedMemory(MB)")
    print(f"{method}\t{'nan'}\t{avg_psnr:.2f}\t{avg_ssim:.4f}\t{avg_rmse:.4f}\t{avg_pd_variance:.4f}\t{avg_pseudocoherence:.4f}\t{avg_residue_count:.4f}\t{avg_time_per_image:.4f}\t{'nan'}")
    print("===============================================================\n")

# **运行 Boxcar 和 Goldstein 过滤器**
if __name__ == "__main__":
    #test_traditional_filters(method='boxcar_filter')  # 运行 Boxcar 滤波
    #test_traditional_filters(method='circular_mean_filter')  # 运行 Goldstein 滤波
    #test_traditional_filters(method='circular_median_filter') 
    test_traditional_filters(method='goldstein_filter')#