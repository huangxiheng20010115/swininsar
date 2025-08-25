from __future__ import print_function
import warnings
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, SubsetRandomSampler
from torch.utils.tensorboard import SummaryWriter
from dataset.dataset import InsarDataset, transform
from models.network_dncnn import DnCNN
from models.network_unet import UNetRes
from models.Unet import UNet
from models.Net import UNetWithResNet
from models.ResLeakyUNet import ResLeakyUNet
#from models.network_swinir import SwinIR
from models.network_swinirnew import SwinIR
from models.network_swinirnew2 import SwinIRrc
from models.network_swinirnew2convchange import SwinIRrcc
from models.network_swinirnew2convchange3_4 import SwinIRrccc
from models.network_swinirnew2convchange3_7 import SwinIR3_7
from models.network_swinirnew2convchange3_8 import SwinIR3_8
from models.network_swinirnew2convchange3_13 import SwinIR3_13
from models.network_swinirnew2convchange3_26 import SwinIR3_26
from models.network_swinirnew2convchange3_28 import SwinIR3_28
from models.network_swinirrefind_melt_FE import SwinIR_melt_FE
from models.network_swinirrefind import SwinIRRF
from models.Pdnet import Pdnet
from models.network_scunet import SCUNet
import os
import math
import numpy as np
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from models.utils import save_image_comparison, save_noise_image_comparison
from tools import calculate_phase_derivative_variance, calculate_pseudocoherence, compute_residue_points
from torch.optim import AdamW
import pynvml
from torch.optim.lr_scheduler import OneCycleLR
from torch.amp import autocast, GradScaler
import time
# Suppress warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Environment setup
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
torch.cuda.empty_cache()
np.random.seed(123)
# 训练设置
parser = argparse.ArgumentParser(description='InSAR Denoising')
parser.add_argument('--mode', type=str, choices=['train', 'test', 'testnoise', 'both'], default='test', help='Mode of operation')
parser.add_argument('--traindata_dir', type=str, default="/home/huangxiheng/vscode/denoising_project/mnt/hxh/insar/data/clean/train", help='train')
parser.add_argument('--valdata_dir', type=str, default="/home/huangxiheng/vscode/denoising_project/mnt/hxh/insar/data/clean/val", help='val')
parser.add_argument('--testdata_dir', type=str, default="/home/huangxiheng/vscode/denoising_project/mnt/hxh/insar/data/clean/test", help='test')
parser.add_argument('--threads', type=int, default=64, help='Number of DataLoader workers')
parser.add_argument('--batchSize', type=int, default=12, help='Batch size for training')
parser.add_argument('--testBatchSize', type=int, default=1, help='Batch size for testing')
parser.add_argument('--valBatchSize', type=int, default=1, help='Batch size for validation')
parser.add_argument('--nEpochs', type=int, default=20, help='Number of epochs to train')
parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
parser.add_argument('--seed', type=int, default=123, help='Random seed')
parser.add_argument('--save_interval', type=int, default=1, help='Save interval for model checkpoints')
parser.add_argument('--model_dir', type=str, default='savemodelrealloss', help='Directory to save models')
parser.add_argument('--early_stop_patience', type=int, default=10, help='Early stopping patience')
parser.add_argument('--fixed_noise_dir', type=str, default='fixed_noises_o', help='fixed_noise_dir')
parser.add_argument('--model', type=str, choices=['unet', 'unet_with_resnet', 'unet_with_resnet_leakey','swinir'], default='swinirrc_ed48_real_L1_resp_loss', help='choose model: unet or unet_with_resnet')
opt = parser.parse_args()
torch.manual_seed(opt.seed)
print(opt)



# 训练集：随机噪声
if opt.mode in ['train', 'both']:
    train_dataset = InsarDataset(
        root_dir=opt.traindata_dir, 
        mode='train', 
        noise_sigma_mean=0, noise_sigma_std=1, 
        transform=transform
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=opt.batchSize,
        shuffle=True,  # 训练数据随机打乱
        num_workers=opt.threads,
        pin_memory=True,
        prefetch_factor=6,
        persistent_workers=True
    )
else:
    train_loader = None  # 训练模式未启用

# 验证集：固定噪声
if opt.mode in ['train', 'both']:
    val_dataset = InsarDataset(
        root_dir=opt.valdata_dir, 
        mode='val', 
        noise_sigma_mean=0, noise_sigma_std=1, 
        transform=transform, 
        fixed_noise_dir=opt.fixed_noise_dir
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=opt.valBatchSize, 
        shuffle=False,  # 验证集不需要打乱
        num_workers=opt.threads, 
        pin_memory=True
    )
else:
    val_loader = None  # 验证模式未启用

# 测试集：固定噪声
if opt.mode in ['test', 'testnoise', 'both']:
    test_dataset = InsarDataset(
        root_dir=opt.testdata_dir, 
        mode='test', 
        noise_sigma_mean=0, noise_sigma_std=1, 
        transform=transform, 
        fixed_noise_dir=opt.fixed_noise_dir
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=opt.testBatchSize, 
        shuffle=False,  # 测试集不需要打乱
        num_workers=opt.threads, 
        pin_memory=True
    )
else:
    test_loader = None  # 测试模式未启用
# 实例化模型
in_channels = 1
out_channels = 1
param_key_g = 0
# 根据选择的模型来实例化
if opt.model == 'unet':
    model = UNet(in_channels=in_channels, out_channels=out_channels)
elif opt.model == 'DnCNN':
    model = DnCNN(in_nc=in_channels, out_nc=out_channels, nc=64, nb=17, act_mode='R')
elif opt.model == 'DnCNN_d10':
    model = DnCNN(in_nc=in_channels, out_nc=out_channels, nc=64, nb=17, act_mode='R')
elif opt.model == 'DnCNN_d50':
    model = DnCNN(in_nc=in_channels, out_nc=out_channels, nc=64, nb=17, act_mode='R')
elif opt.model == 'DnCNN_d100':
    model = DnCNN(in_nc=in_channels, out_nc=out_channels, nc=64, nb=17, act_mode='R')
elif opt.model == 'Drunet':
    model = UNetRes(in_nc=in_channels, out_nc=out_channels, nc=[64, 128, 256, 512], nb=4, act_mode='R', downsample_mode="strideconv", upsample_mode="convtranspose")
elif opt.model == 'Drunet_d10':
    model = UNetRes(in_nc=in_channels, out_nc=out_channels, nc=[64, 128, 256, 512], nb=4, act_mode='R', downsample_mode="strideconv", upsample_mode="convtranspose")
elif opt.model == 'Drunet_d50':
    model = UNetRes(in_nc=in_channels, out_nc=out_channels, nc=[64, 128, 256, 512], nb=4, act_mode='R', downsample_mode="strideconv", upsample_mode="convtranspose")
elif opt.model == 'Drunet_d100':
    model = UNetRes(in_nc=in_channels, out_nc=out_channels, nc=[64, 128, 256, 512], nb=4, act_mode='R', downsample_mode="strideconv", upsample_mode="convtranspose")
elif opt.model == 'unet_with_resnet':
    model = UNetWithResNet(in_channels=in_channels, out_channels=out_channels)
elif opt.model == 'unet_with_resnet_leakey':
    model = ResLeakyUNet(in_channels=in_channels, out_channels=out_channels)
elif opt.model == 'unet_with_resnet_leakey_real':
    model = ResLeakyUNet(in_channels=in_channels, out_channels=out_channels)
elif opt.model == 'unet_with_resnet_leakey_real_phaseL1loss':
    model = ResLeakyUNet(in_channels=in_channels, out_channels=out_channels)
elif opt.model == 'Pdnet_real_L1_resp_loss':
    model = Pdnet()
elif opt.model == 'swinir':
    model = SwinIR(upscale=1, in_chans=1, img_size=128, window_size=8,
                    img_range=1., depths=[6, 6, 6, 6, 6, 6], embed_dim=180, num_heads=[6, 6, 6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
    param_key_g = 'params'
elif opt.model == 'swinir_real_loss':
    model = SwinIR(upscale=1, in_chans=1, img_size=128, window_size=8,
                    img_range=1., depths=[6, 6, 6, 6, 6, 6], embed_dim=180, num_heads=[6, 6, 6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
    param_key_g = 'params'
elif opt.model == 'swinir_real_phaseL1_resp_loss':
    model = SwinIR(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=1., depths=[6, 6, 6, 6], embed_dim=96, num_heads=[3, 6, 12, 24],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinir_real_L1_resp_loss':
    model = SwinIR(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=1., depths=[6, 6, 6, 6], embed_dim=96, num_heads=[3, 6, 12, 24],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirnew_real_L1_resp_loss':
    model = SwinIR(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=1., depths=[6, 6, 6, 6], embed_dim=96, num_heads=[3, 6, 12, 24],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirnew2_real_L1_resp_loss':
    model = SwinIR(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=1., depths=[6, 6, 6, 6], embed_dim=96, num_heads=[3, 6, 12, 24],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinircol_real_L1_resp_loss':
    model = SwinIR(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=1., depths=[6, 6, 6, 6], embed_dim=96, num_heads=[3, 6, 12, 24],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirrc_real_L1_resp_loss':
    model = SwinIRrc(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=math.pi, depths=[6, 6, 6, 6], embed_dim=96, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirrc_ed48_real_L1_resp_loss':
    model = SwinIRrc(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=1, depths=[6, 6, 6, 6], embed_dim=48, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirrc_de3333_real_L1_resp_loss':
    model = SwinIRrc(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=96, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirrefind_melt_colembedding_loss':
    model = SwinIR(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=48, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirrefind_real_L1_resp_loss':
    model = SwinIRrcc(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=1, depths=[3, 3, 3, 3], embed_dim=48, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirrefind_L1_loss':
    model = SwinIRrcc(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=48, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirrefind_angle_loss':
    model = SwinIRrcc(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=1, depths=[3, 3, 3, 3], embed_dim=48, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirrefind_cos_loss':
    model = SwinIRrcc(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=48, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirrefind_remainder_loss':
    model = SwinIRrcc(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=48, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirrefind_complex_loss':
    model = SwinIRrcc(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=1., depths=[3, 3, 3, 3], embed_dim=48, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirrefind_melt_res_loss':
    model = SwinIRrcc(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=48, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirrefind_melt_pd_loss':
    model = SwinIRrcc(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=48, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirrefind_melt_pseudo_loss':
    model = SwinIRrcc(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=48, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True) 
elif opt.model == 'swinirRF_real_L1_resp_loss':#拼接改为linear
    model = SwinIRRF(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=48, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirrefindFE_real_L1_resp_loss':
    model = SwinIRrccc(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=96, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirrefind3_7_real_L1_resp_loss':
    model = SwinIR3_7(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=96, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirrefind3_8_real_L1_resp_loss':
    model = SwinIR3_8(upscale=1, in_chans=1,patch_size=16, img_size=256, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=96, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirrefind3_13_real_L1_resp_loss':
    model = SwinIR3_13(upscale=1, in_chans=1,patch_size=4, img_size=256, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=96, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirrefind3_13_patch2_real_L1_resp_loss':
    model = SwinIR3_13(upscale=1, in_chans=1,patch_size=2, img_size=256, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=96, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)     
elif opt.model == 'swinirrefind3_26_real_L1_resp_loss':
    model = SwinIR3_26(upscale=1, in_chans=1,patch_size=4, img_size=256, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=96, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)  
elif opt.model == 'swinirrefind3_28_real_L1_resp_loss':
    model = SwinIR3_28(upscale=1, in_chans=1,patch_size=3, img_size=256, window_size=4,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=96, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)   
elif opt.model == 'SwinIR_melt_FE':
    model = SwinIR_melt_FE(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=48, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True) 
elif opt.model == 'scunet':
    model = SCUNet(in_nc= 1, config=[4, 4, 4, 4, 4, 4, 4], dim=64)
elif opt.model == 'scunet_light':
    model = SCUNet(in_nc= 1, config=[2, 2, 2, 2, 2, 2, 2], dim=64)
# 自动选择空闲 GPU
def get_free_gpu():
    pynvml.nvmlInit()
    device_count = pynvml.nvmlDeviceGetCount()
    min_usage = float('inf')
    selected_device = 0

    for i in range(device_count):
        handle = pynvml.nvmlDeviceGetHandleByIndex(i)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        if info.used < min_usage:
            min_usage = info.used
            selected_device = i

    pynvml.nvmlShutdown()
    return selected_device

# 自动选择 GPU 并迁移模型
selected_device = get_free_gpu()
device = torch.device(f"cuda:{selected_device}" if torch.cuda.is_available() else "cpu")
model.to(device)
print(f"Using device: {device}")


class CustomLoss(nn.Module):
    def __init__(self, k_val=3, alpha=1.0, beta=1.0, gamma=1.0, delta=1.0):
        """
        自定义损失函数，结合 MSE 损失、驻留点损失、相位导数方差损失和伪相干性损失。
        Args:
            k_val (int): 相位导数计算窗口大小。
            alpha (float): MSE 损失的权重。
            beta (float): 相位导数方差损失的权重。
            gamma (float): 伪相干性损失的权重。
            delta (float): 驻留点损失的权重。
        """
        super(CustomLoss, self).__init__()
        self.mse_loss = nn.L1Loss()  # 使用 L1 Loss
        self.k_val = k_val
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta

    def forward(self, outputs, targets):
        # MSE 损失

        phase_diff = torch.angle(torch.exp(1j * (outputs - targets)))
        mse_loss = torch.mean(phase_diff ** 2)

        # mse_loss = 1 - torch.mean(torch.cos(outputs - targets))

        # wrapped_diff = torch.remainder(outputs - targets + np.pi, 2 * np.pi) - np.pi
        # mse_loss = torch.mean(wrapped_diff ** 2)

        # complex_diff = torch.exp(1j * outputs) - torch.exp(1j * targets)
        # mse_loss = torch.mean(torch.abs(complex_diff) ** 2)

        # mse_loss = self.mse_loss(outputs, targets)



        # 转换到 NumPy 格式以便于计算驻留点和相位特性
        outputs_np = outputs.detach().cpu().numpy()

        # 初始化各损失项
        pd_variance_sum = 0.0
        pseudo_sum = 0.0
        residue_sum = 0.0
        batch_size = outputs_np.shape[0]

        for i in range(batch_size):
            _, height, width = outputs_np[i].shape  # 获取图像的高度和宽度
            num_pixels = height * width          # 图像像素总数
            # 计算驻留点损失
            residue_sum += compute_residue_points(outputs_np[i]) / num_pixels

            # 计算相位导数方差损失
            pd_variance_sum += np.mean(calculate_phase_derivative_variance(outputs_np[i], self.k_val))

            # 计算伪相干性损失
            pseudo_sum += np.mean(calculate_pseudocoherence(outputs_np[i], self.k_val))

        # 转为 PyTorch 张量
        res_loss = torch.tensor(residue_sum / batch_size, dtype=torch.float32, device=outputs.device)
        pd_loss = torch.tensor(pd_variance_sum / batch_size, dtype=torch.float32, device=outputs.device)
        pseudo_loss = torch.tensor(pseudo_sum / batch_size, dtype=torch.float32, device=outputs.device)

        # 组合总损失
        total_loss = (
            self.alpha * mse_loss +
            self.beta * pd_loss +
            self.gamma * (1 - pseudo_loss) +  # 伪相干性越高，损失越低
            self.delta * res_loss             # 驻留点损失
        )

        # 输出各损失项以便于调试和监控
        return total_loss, mse_loss, res_loss, pd_loss, pseudo_loss

#--------------------------------------------------------------------------------------------------------------
# 定义损失函数和优化器
if train_loader is not None:
    steps_per_epoch = len(train_loader)
else:
    steps_per_epoch = 1
criterion = CustomLoss(k_val=3, alpha=1.0, beta=1.0, gamma=1.0, delta=1.0)
optimizer = AdamW(model.parameters(), lr=opt.lr, weight_decay=1e-4)  # 使用 AdamW 优化器  
scheduler = OneCycleLR(optimizer, max_lr=opt.lr, steps_per_epoch=steps_per_epoch, anneal_strategy='cos',epochs=opt.nEpochs)


# 检查是否有保存的模型
best_model_name = f'best_model_{opt.model}.pth'
best_model_path = os.path.join(opt.model_dir, best_model_name)

if os.path.isfile(best_model_path):
    # 加载模型
    pretrained_model = torch.load(best_model_path, map_location=device)
    # 检查是否存在 `params` 键，并根据情况加载权重
    if param_key_g in pretrained_model.keys():
        model.load_state_dict(pretrained_model[param_key_g], strict=True)
    else:
        model.load_state_dict(pretrained_model, strict=True)
    print(f'Loaded model from {best_model_path}')
else:
    print('No saved model found, starting training from scratch.')

# 设置检查点路径
checkpoint_path = os.path.join(opt.model_dir, f'checkpoint_{opt.model}.pth')

# 检查是否有保存的模型
start_epoch = 0
best_val_loss = float('inf')

if os.path.isfile(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    best_val_loss = checkpoint['best_val_loss']
    print(f'Checkpoint loaded from {checkpoint_path}, starting from epoch {start_epoch}')
else:
    print('No saved checkpoint found, starting training from scratch.')

# 设置 TensorBoard
writer = SummaryWriter(f"runs/{opt.model}")

# 创建模型保存目录
os.makedirs(opt.model_dir, exist_ok=True)
best_val_loss = float('inf')

no_improvement_count = 0  # 记录连续多少次没有提升



# 初始化 GradScaler
scaler = GradScaler()

if opt.mode in ['train', 'both']:
    for epoch in range(start_epoch, opt.nEpochs):
        model.train()
        epoch_loss, epoch_mse_loss, epoch_pd_loss, epoch_pseudo_loss, epoch_res_loss = 0, 0, 0, 0, 0

        for batch_idx, (clean_phase, noisy_phase) in enumerate(tqdm(train_loader, desc=f"Epoch [{epoch+1}/{opt.nEpochs}]")):
            clean_phase, noisy_phase = clean_phase.to(device), noisy_phase.to(device)
            optimizer.zero_grad()

            # 使用 autocast 进行混合精度训练
            with autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(noisy_phase)
                loss, mse_loss, res_loss, pd_loss, pseudo_loss = criterion(outputs, clean_phase)

            # 使用 GradScaler 进行反向传播和权重更新
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # 累加损失值
            epoch_loss += loss.item()
            epoch_mse_loss += mse_loss.item()
            epoch_res_loss += res_loss.item()
            epoch_pd_loss += pd_loss.item()
            epoch_pseudo_loss += pseudo_loss.item()

        # 计算平均损失
        avg_loss = epoch_loss / len(train_loader)
        avg_mse_loss = epoch_mse_loss / len(train_loader)
        avg_res_loss = epoch_res_loss / len(train_loader)
        avg_pd_loss = epoch_pd_loss / len(train_loader)
        avg_pseudo_loss = epoch_pseudo_loss / len(train_loader)

        # 记录到 TensorBoard
        writer.add_scalar('Loss/total_loss', avg_loss, epoch)
        writer.add_scalar('Loss/loss', avg_mse_loss, epoch)
        writer.add_scalar('Loss/res_loss', avg_res_loss, epoch)
        writer.add_scalar('Loss/pd_loss', avg_pd_loss, epoch)
        writer.add_scalar('Loss/pseudo_loss', avg_pseudo_loss, epoch)
        # 记录学习率
        current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar('optimizer', current_lr, epoch)
        # 打印日志
        print(f"Epoch [{epoch+1}/{opt.nEpochs}], total Loss: {avg_loss:.4f},  Loss: {avg_mse_loss:.4f}, res Loss: {avg_res_loss:.4f}, "
              f"PD Loss: {avg_pd_loss:.4f}, Pseudo Loss: {avg_pseudo_loss:.4f}")

        # 验证和保存模型
        if (epoch + 1) % opt.save_interval == 0:
            model.eval()
            val_loss, val_mse_loss, val_res_loss, val_pd_loss, val_pseudo_loss = 0, 0, 0, 0, 0
            with torch.no_grad():
                for clean_phase, noisy_phase in tqdm(val_loader, desc="Validating"):
                    clean_phase, noisy_phase = clean_phase.to(device), noisy_phase.to(device)
                    outputs = model(noisy_phase)
                    loss, mse_loss, res_loss, pd_loss, pseudo_loss = criterion(outputs, clean_phase)

                    val_loss += loss.item()
                    val_mse_loss += mse_loss.item()
                    val_res_loss += res_loss.item()
                    val_pd_loss += pd_loss.item()
                    val_pseudo_loss += pseudo_loss.item()

            # 计算验证阶段平均损失
            avg_val_loss = val_loss / len(val_loader)
            avg_val_mse_loss = val_mse_loss / len(val_loader)
            avg_val_res_loss = val_res_loss / len(train_loader)
            avg_val_pd_loss = val_pd_loss / len(val_loader)
            avg_val_pseudo_loss = val_pseudo_loss / len(val_loader)

            # 记录到 TensorBoard
            writer.add_scalar('Validation/total_loss', avg_val_loss, epoch)
            writer.add_scalar('Validation/loss', avg_val_mse_loss, epoch)
            writer.add_scalar('Validation/res_loss', avg_val_res_loss, epoch)
            writer.add_scalar('Validation/pd_loss', avg_val_pd_loss, epoch)
            writer.add_scalar('Validation/pseudo_loss', avg_val_pseudo_loss, epoch)

            # 打印验证日志
            print(f"Validation Loss: {avg_val_loss:.4f}, MSE Loss: {avg_val_mse_loss:.4f},res Loss: {avg_val_res_loss:.4f}, "
                  f"PD Loss: {avg_val_pd_loss:.4f}, Pseudo Loss: {avg_val_pseudo_loss:.4f}")

            # 检查是否有提升并保存
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_model_path = os.path.join(opt.model_dir, f'best_model_{opt.model}.pth')
                torch.save(model.state_dict(), best_model_path)
                print(f'Model saved to {best_model_path}')
                no_improvement_count = 0
            else:
                no_improvement_count += 1
                print(f'No improvement for {no_improvement_count} consecutive evaluations.')

            # 保存检查点
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_loss': best_val_loss
            }
            checkpoint_path = os.path.join(opt.model_dir, f'checkpoint_{opt.model}.pth')
            torch.save(checkpoint, checkpoint_path)
            print(f'Checkpoint saved to {checkpoint_path}')

            scheduler.step(avg_val_loss)

            # 提前停止条件
            if no_improvement_count >= opt.early_stop_patience:
                print("No improvement on validation loss for multiple epochs, stopping early!")
                break

from tqdm import tqdm

# 测试模式
if opt.mode in ['test', 'both']:
    model.eval()
    test_loss, total_psnr, total_ssim = 0, 0, 0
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
            clean_phase, noisy_phase = clean_phase.to(device), noisy_phase.to(device)
            outputs = model(noisy_phase)
            loss, _, _, _, _ = criterion(outputs, clean_phase)
            test_loss += loss.item()
 
            # 转换到numpy用于指标计算
            clean_np = clean_phase.squeeze().cpu().numpy()
            output_np = outputs.squeeze().cpu().numpy()
 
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
 
            # 保存前10个图像的去噪效果图
            if i < 10 or i >= len(test_loader) - 40:
                save_image_comparison(clean_phase, noisy_phase, outputs, i, opt.model)

    avg_test_loss = test_loss / len(test_loader)
    avg_psnr = total_psnr / len(test_loader)
    avg_ssim = total_ssim / len(test_loader)
    avg_rmse = total_rmse / len(test_loader)
 
    avg_pd_variance = np.mean(total_pd_variance) / len(test_loader)
    avg_pseudocoherence = np.mean(total_pseudocoherence) / len(test_loader)
    avg_residue_count = np.mean(total_residue_count) / len(test_loader)
 
    # 计算推理耗时
    total_time = time.time() - start_time
    avg_time_per_image = total_time / len(test_loader)
 
    # 获取当前 GPU 显存使用量（单位 MB）
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(selected_device)
    meminfo = pynvml.nvmlDeviceGetMemoryInfo(handle)
    memory_used_mb = meminfo.used / 1024 / 1024
    pynvml.nvmlShutdown()
 
    # 计算模型参数量（单位 M）
    num_params = sum(p.numel() for p in model.parameters()) / 1e6
 
    print("\n================ 模型信息汇总（可复制到 Excel） ================")
    print(f"模型名称\t参数量(M)\tPSNR\tSSIM\tRMSE\tPhaseDerivVar\tPseudocoherence\tResidueCount\tAvgInferTime(s)\tUsedMemory(MB)")
    print(f"{opt.model}\t{num_params:.2f}\t{avg_psnr:.2f}\t{avg_ssim:.4f}\t{avg_rmse:.4f}\t{avg_pd_variance:.4f}\t{avg_pseudocoherence:.4f}\t{avg_residue_count:.4f}\t{avg_time_per_image:.4f}\t{memory_used_mb:.2f}")
    print("===============================================================\n")

# 关闭 TensorBoard
writer.close()

