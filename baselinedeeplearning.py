import warnings
import argparse
import torch
from torch.utils.data import DataLoader
import os
import numpy as np
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from dataset.dataset import InsarDataset, transform
from models.utils import save_image_comparison
from tools import calculate_phase_derivative_variance, calculate_pseudocoherence, compute_residue_points,normalize_to_01,stretch_and_denormalize
from models.Unet import UNet
from models.Net import UNetWithResNet
from models.ResLeakyUNet import ResLeakyUNet
from models.network_swinirnew import SwinIR
from models.network_swinirnew2 import SwinIRrc
from models.network_swinirnew2convchange import SwinIRrcc
from models.network_swinirnew2convchange3_4 import SwinIRrccc
from models.network_swinirnew2convchange3_7 import SwinIR3_7
from models.network_swinirnew2convchange3_8 import SwinIR3_8
from models.network_swinirrefind import SwinIRRF
from models.Pdnet import Pdnet
from models.network_dncnn import DnCNN
from models.network_unet import UNetRes
from models.network_scunet import SCUNet
# **忽略 PyTorch 警告**
warnings.filterwarnings("ignore", category=UserWarning)
np.random.seed(123)
# **命令行参数**
parser = argparse.ArgumentParser(description='Test InSAR Denoising Model')
parser.add_argument('--testdata_dir', type=str, default="/home/huangxiheng/vscode/denoising_project/mnt/insar/data/clean/test",help='Test dataset directory')
parser.add_argument('--testBatchSize', type=int, default=1, help='Batch size for testing')
parser.add_argument('--threads', type=int, default=64, help='Number of DataLoader workers')
parser.add_argument('--model_path', type=str, default="/home/huangxiheng/vscode/gitcode/SCUNet-main/model_zoo/scunet_gray_50.pth", help='Path to trained model file')
parser.add_argument('--model', type=str, choices=['unet', 'unet_with_resnet', 'unet_with_resnet_leakey', 'swinir'], default="scunet", help='Model name')
parser.add_argument('--seed', type=int, default=123, help='Random seed')
opt = parser.parse_args()
torch.manual_seed(opt.seed)
print(opt)
# **加载测试数据**
test_dataset = InsarDataset(
    root_dir=opt.testdata_dir, 
    mode='test', 
    transform=transform, 
    fixed_noise_dir="fixed_noises"
)
test_loader = DataLoader(
    test_dataset, 
    batch_size=opt.testBatchSize, 
    shuffle=False, 
    num_workers=opt.threads, 
    pin_memory=True
)

# **实例化模型**
in_channels, out_channels = 1, 1
param_key_g = 0

if opt.model == 'unet':
    model = UNet(in_channels=in_channels, out_channels=out_channels)
elif opt.model == 'DnCNN':
    model = DnCNN(in_nc=in_channels, out_nc=out_channels, nc=64, nb=20, act_mode='R')
elif opt.model == 'DnCNN50':
    model = DnCNN(in_nc=in_channels, out_nc=out_channels, nc=64, nb=17, act_mode='R')
elif opt.model == 'Drunet':
    model = UNetRes(in_nc=in_channels + 1 , out_nc=out_channels, nc=[64, 128, 256, 512], nb=4, act_mode='R', downsample_mode="strideconv", upsample_mode="convtranspose")
elif opt.model == 'unet_with_resnet':
    model = UNetWithResNet(in_channels=in_channels, out_channels=out_channels)
elif opt.model == 'unet_with_resnet_leakey':
    model = ResLeakyUNet(in_channels=in_channels, out_channels=out_channels)
elif opt.model == 'swinir':
    model = SwinIR(upscale=1, in_chans=1, img_size=128, window_size=8,
                    img_range=1., depths=[6, 6, 6, 6, 6, 6], embed_dim=180, num_heads=[6, 6, 6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'scunet':
    model = SCUNet(in_nc= 1, config=[4, 4, 4, 4, 4, 4, 4], dim=64)

# **加载模型权重**
if os.path.isfile(opt.model_path):
    checkpoint = torch.load(opt.model_path, map_location="cuda" if torch.cuda.is_available() else "cpu")
    model.load_state_dict(checkpoint)
    print(f'✅ Loaded model from {opt.model_path}')
else:
    raise FileNotFoundError(f'❌ Model checkpoint not found: {opt.model_path}')

# **设置设备**
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# **开始测试**
test_loss, total_psnr, total_ssim, total_rmse = 0, 0, 0, 0
total_pd_variance, total_pseudocoherence, total_residue_count = 0, 0, 0

os.makedirs("test_results", exist_ok=True)

with torch.no_grad():
    test_loader_tqdm = tqdm(test_loader, desc="Testing", unit="batch")

    for i, (clean_phase, noisy_phase) in enumerate(test_loader_tqdm):
        clean_phase, noisy_phase = clean_phase.to(device), noisy_phase.to(device)
        noisy_show = noisy_phase 

        if opt.model in ['Drunet', 'DnCNN50','scunet']:
            # 归一化 noisy_phase
            noisy_phase = normalize_to_01(noisy_phase)
        # 如果是 Drunet 需要额外拼接噪声通道
        if opt.model == 'Drunet':

            noise_level = 50 / 255.0  # 归一化噪声水平
            noise_tensor = torch.FloatTensor([noise_level]).repeat(1, 1, noisy_phase.shape[2], noisy_phase.shape[3]).to(noisy_phase.device)
            noisy_phase = torch.cat((noisy_phase, noise_tensor), dim=1)  # 在通道维度拼接

            # **输入模型**
            outputs = model(noisy_phase)


        else:
            outputs = model(noisy_phase)
        if opt.model in ['Drunet', 'DnCNN50','scunet']:
            # **反归一化**
            outputs = stretch_and_denormalize(outputs)
        # 转换为 numpy
        clean_np = clean_phase.squeeze().cpu().numpy()
        output_np = outputs.squeeze().cpu().numpy()

        # 计算指标
        psnr_val = psnr(clean_np, output_np, data_range=2*np.pi)
        ssim_val = ssim(clean_np, output_np, data_range=2*np.pi)
        rmse_val = np.sqrt(np.mean((clean_np - output_np)**2))

        total_psnr += psnr_val
        total_ssim += ssim_val
        total_rmse += rmse_val

        # 计算相位质量指标
        k_val = 3  # 根据需求选择合适的窗口大小
        pd_variance_val = calculate_phase_derivative_variance(output_np, k_val)
        pseudocoherence_val = calculate_pseudocoherence(output_np, k_val)
        residue_count = compute_residue_points(output_np)

        total_pd_variance += pd_variance_val
        total_pseudocoherence += pseudocoherence_val
        total_residue_count += residue_count

        # 进度条信息
        test_loader_tqdm.set_postfix(PSNR=psnr_val, SSIM=ssim_val, RMSE=rmse_val)

        # 保存去噪效果图 (前10张和后10张)
        if i < 10 or i >= len(test_loader) - 40:

            save_image_comparison(clean_phase, noisy_show, outputs, i, opt.model)

# **计算平均测试指标**
num_samples = len(test_loader)
avg_psnr = total_psnr / num_samples
avg_ssim = total_ssim / num_samples
avg_rmse = total_rmse / num_samples
avg_pd_variance = np.mean(total_pd_variance) / len(test_loader)
avg_pseudocoherence = np.mean(total_pseudocoherence) / len(test_loader)
avg_residue_count = np.mean(total_residue_count) / len(test_loader)

# **打印测试结果**
print(f"\n✅ Test Results for {opt.model}:")
print(f"📌 PSNR: {avg_psnr:.2f}, SSIM: {avg_ssim:.4f}, RMSE: {avg_rmse:.4f}")
print(f"📌 Phase Derivative Variance: {avg_pd_variance:.4f}")
print(f"📌 Pseudocoherence: {avg_pseudocoherence:.4f}")
print(f"📌 Residue Count: {avg_residue_count:.4f}")

print(f"\n✅ Test images saved in: test_results/")