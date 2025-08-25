from __future__ import print_function
import warnings
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, SubsetRandomSampler
from torch.utils.tensorboard import SummaryWriter
from dataset.dataset import InsarDataset, train_transform,test_transform
from models.network_dncnn import DnCNN
from models.network_unet import UNetRes
from models.Unet import UNet
from models.Net import UNetWithResNet
from models.ResLeakyUNet import ResLeakyUNet
from models.network_swinir import SwinIRo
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
import pandas as pd
# Suppress warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Environment setup
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
torch.cuda.empty_cache()
np.random.seed(123)
# 训练设置
parser = argparse.ArgumentParser(description='InSAR Denoising')
parser.add_argument('--mode', type=str, choices=['train', 'test', 'testnoise', 'both'], default='both', help='Mode of operation')
parser.add_argument('--traindata_dir', type=str, default="/home/huangxiheng/vscode/denoising_project/mnt/hxh/insar/datan/train/diff", help='train')
parser.add_argument('--valdata_dir', type=str, default="/home/huangxiheng/vscode/denoising_project/mnt/hxh/insar/datan/val/diff", help='val')
parser.add_argument('--testdata_dir', type=str, default="/home/huangxiheng/vscode/denoising_project/mnt/hxh/insar/datan/test/diff", help='test')
parser.add_argument('--threads', type=int, default=64, help='Number of DataLoader workers')
parser.add_argument('--batchSize', type=int, default=12, help='Batch size for training')
parser.add_argument('--testBatchSize', type=int, default=1, help='Batch size for testing')
parser.add_argument('--valBatchSize', type=int, default=1, help='Batch size for validation')
parser.add_argument('--nEpochs', type=int, default=30, help='Number of epochs to train')
parser.add_argument('--seed', type=int, default=123, help='Random seed')
parser.add_argument('--save_interval', type=int, default=1, help='Save interval for model checkpoints')
parser.add_argument('--model_dir', type=str, default='savemodellast', help='Directory to save models')
parser.add_argument('--early_stop_patience', type=int, default=10, help='Early stopping patience')
parser.add_argument('--fixed_noise_dir', type=str, default='fixed_noises_uni', help='fixed_noise_dir')
parser.add_argument('--model', type=str, choices=['unet', 'unet_with_resnet', 'unet_with_resnet_leakey','swinir'], default='swininsar_mse', help='choose model: unet or unet_with_resnet')
parser.add_argument('--result_dir', type=str, default='test_results_mse_loss_trainchange', help='choose model: unet or unet_with_resnet')
opt = parser.parse_args()
torch.manual_seed(opt.seed)
print(opt)



# 训练集：随机噪声
if opt.mode in ['train', 'both']:
    train_dataset = InsarDataset(
        root_dir=opt.traindata_dir, 
        mode='train', 
        noise_sigma_mean=0, noise_sigma_std=1, 
        transform=train_transform,
        fixed_noise_dir=opt.fixed_noise_dir,
        noise_mode='uniform'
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
        transform=test_transform, 
        fixed_noise_dir=opt.fixed_noise_dir,
        noise_mode='uniform'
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
        transform=test_transform, 
        fixed_noise_dir=opt.fixed_noise_dir,
        noise_mode='uniform'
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
elif opt.model == 'swiniro':
    model = SwinIRo(
        upscale=1, in_chans=1, img_size=256, window_size=8,
        img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=96,
        num_heads=[6, 6, 6, 6], mlp_ratio=2,
        drop_rate=0.2, attn_drop_rate=0.1, drop_path_rate=0.2,
        upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinir':
    model = SwinIR(upscale=1, in_chans=1, img_size=256, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=96, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinir_drop':
    model = SwinIR(
        upscale=1, in_chans=1, img_size=256, window_size=8,
        img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=96,
        num_heads=[6, 6, 6, 6], mlp_ratio=2,
        drop_rate=0.2, attn_drop_rate=0.1, drop_path_rate=0.2,
        upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swininsar_mse':
    model = SwinIR3_28(upscale=1, in_chans=1,patch_size=1, img_size=256, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=96, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2,drop_rate=0.2, attn_drop_rate=0.1, drop_path_rate=0.2,
                    upsampler='', resi_connection='1conv', use_checkpoint=True)  
elif opt.model == 'swininsar_drop':
    model = SwinIR3_28(upscale=1, in_chans=1,patch_size=1, img_size=256, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=96, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2,drop_rate=0.2, attn_drop_rate=0.1, drop_path_rate=0.2,
                    upsampler='', resi_connection='1conv', use_checkpoint=True)  
elif opt.model == 'swininsar_drop_trainchange':
    model = SwinIR3_28(upscale=1, in_chans=1,patch_size=1, img_size=256, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=96, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2,drop_rate=0.2, attn_drop_rate=0.1, drop_path_rate=0.2,
                    upsampler='', resi_connection='1conv', use_checkpoint=True)  
elif opt.model == 'swininsar_drop_trans':
    model = SwinIR3_28(upscale=1, in_chans=1,patch_size=1, img_size=256, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=96, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2,drop_rate=0.2, attn_drop_rate=0.1, drop_path_rate=0.2,
                    upsampler='', resi_connection='1conv', use_checkpoint=True)  
elif opt.model == 'swinir_real_loss':
    model = SwinIR(upscale=1, in_chans=1, img_size=128, window_size=8,
                    img_range=1., depths=[6, 6, 6, 6, 6, 6], embed_dim=180, num_heads=[6, 6, 6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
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
                    img_range=1, depths=[6, 6, 6, 6], embed_dim=96, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirrc_ed48_real_L1_resp_loss':
    model = SwinIRrc(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=1, depths=[6, 6, 6, 6], embed_dim=48, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirrc_de3333_real_L1_resp_loss':
    model = SwinIRrc(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=1, depths=[3, 3, 3, 3], embed_dim=96, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
elif opt.model == 'swinirrc_de3333_datan_complex':
    model = SwinIRrc(upscale=1, in_chans=1, img_size=64, window_size=8,
                    img_range=1, depths=[3, 3, 3, 3], embed_dim=96, num_heads=[6, 6, 6, 6],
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
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=48, num_heads=[6, 6, 6, 6],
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
elif opt.model == 'swinirrefind3_26_datan_complexloss':
    model = SwinIR3_26(upscale=1, in_chans=1,patch_size=4, img_size=256, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=96, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)     
elif opt.model == 'swinirrefind3_28_real_L1_resp_loss':
    model = SwinIR3_28(upscale=1, in_chans=1,patch_size=3, img_size=256, window_size=4,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=96, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)  
elif opt.model == 'swinirrefind3_28_datan_complexloss':
    model = SwinIR3_28(upscale=1, in_chans=1,patch_size=3, img_size=256, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=96, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)   
elif opt.model == 'swinirrefind3_28_datauni_complexloss':
    model = SwinIR3_28(upscale=1, in_chans=1,patch_size=3, img_size=256, window_size=8,
                    img_range=math.pi, depths=[3, 3, 3, 3], embed_dim=96, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True) 
elif opt.model == 'swinirrefind3_28_patch1_datauni_complexloss':
    model = SwinIR3_28(upscale=1, in_chans=1,patch_size=1, img_size=256, window_size=8,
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
    def __init__(self, k_val=3, alpha=1.0, beta=1.0, gamma=1.0, delta=1.0,
                 use_pd_loss=True, use_pseudo_loss=True, use_res_loss=True):
        """
        自定义损失函数，结合 MSE 损失、驻留点损失、相位导数方差损失和伪相干性损失。
        Args:
            k_val (int): 相位导数计算窗口大小。
            alpha (float): MSE 损失的权重。
            beta (float): 相位导数方差损失的权重。
            gamma (float): 伪相干性损失的权重。
            delta (float): 驻留点损失的权重。
            use_pd_loss (bool): 是否使用相位导数损失
            use_pseudo_loss (bool): 是否使用伪相干性损失
            use_res_loss (bool): 是否使用驻留点损失
        """
        super(CustomLoss, self).__init__()
        self.mse_loss = nn.L1Loss()  # 使用 L1 Loss
        self.k_val = k_val
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.use_pd_loss = use_pd_loss
        self.use_pseudo_loss = use_pseudo_loss
        self.use_res_loss = use_res_loss

    def forward(self, outputs, targets):
        device = outputs.device
        # MSE 损失
        complex_diff = torch.exp(1j * outputs) - torch.exp(1j * targets)
        mse_loss = torch.mean(torch.abs(complex_diff) ** 2)
        mse_loss = torch.nan_to_num(mse_loss, nan=0.0, posinf=1e3, neginf=-1e3)

        def wrap_phase(x):
            return torch.remainder(x + math.pi, 2 * math.pi) - math.pi

        # ---------- 驻留点损失 ----------
        if self.use_res_loss:
            delta_1 = wrap_phase(outputs[:, :, :-1, 1:] - outputs[:, :, :-1, :-1])  # 左上 → 右上
            delta_2 = wrap_phase(outputs[:, :, 1:, 1:] - outputs[:, :, :-1, 1:])    # 右上 → 右下
            delta_3 = wrap_phase(outputs[:, :, 1:, :-1] - outputs[:, :, 1:, 1:])    # 右下 → 左下
            delta_4 = wrap_phase(outputs[:, :, :-1, :-1] - outputs[:, :, 1:, :-1])  # 左下 → 左上
            curl = delta_1 + delta_2 + delta_3 + delta_4
            curl[torch.abs(curl) < 1e-6] = 0.0
            residue_mask = curl != 0.0
            res_loss = residue_mask.float().mean()
        else:
            res_loss = torch.tensor(0.0, device=device)

        # ---------- 相位导数方差 ----------
        if self.use_pd_loss:
            dx = wrap_phase(outputs[:, :, :, 1:] - outputs[:, :, :, :-1])
            dy = wrap_phase(outputs[:, :, 1:, :] - outputs[:, :, :-1, :])
            var_dx = (dx - dx.mean()) ** 2
            var_dy = (dy - dy.mean()) ** 2
            pd_loss = torch.sqrt((var_dx.mean() + var_dy.mean()))
        else:
            pd_loss = torch.tensor(0.0, device=device)

        # ---------- 伪相干性 ----------
        if self.use_pseudo_loss:
            k = self.k_val
            padding = k // 2
            kernel = torch.ones((1, 1, k, k), device=device)
            sin_val = torch.sin(outputs)
            cos_val = torch.cos(outputs)
            sin_sum = torch.nn.functional.conv2d(sin_val, kernel, padding=padding)
            cos_sum = torch.nn.functional.conv2d(cos_val, kernel, padding=padding)
            pseudo_map = torch.sqrt(sin_sum ** 2 + cos_sum ** 2) / (k * k)
            pseudo_loss = torch.mean(pseudo_map)
        else:
            pseudo_loss = torch.tensor(0.0, device=device)

        # ---------- 组合总损失 ----------
        total_loss = (
            self.alpha * mse_loss +
            self.beta * pd_loss * float(self.use_pd_loss) +
            self.gamma * (1 - pseudo_loss) * float(self.use_pseudo_loss) +
            self.delta * res_loss * float(self.use_res_loss)
        )
        if torch.isnan(total_loss):
            print("Warning: NaN detected in total loss.")
            total_loss = torch.tensor(0.0, requires_grad=True, device=device)

        return total_loss, mse_loss, res_loss, pd_loss, pseudo_loss

#--------------------------------------------------------------------------------------------------------------

# class CustomLoss(nn.Module):
#     def __init__(self, alpha=1.0, delta=1.0):
#         """
#         精简损失函数，仅包含主复域差异损失和驻留点损失。
#         Args:
#             alpha (float): 复域损失权重
#             delta (float): 驻留点损失权重
#         """
#         super(CustomLoss, self).__init__()
#         self.alpha = alpha
#         self.delta = delta

#     def forward(self, outputs, targets):
#         # 复域损失（主损失）
#         complex_diff = torch.exp(1j * outputs) - torch.exp(1j * targets)
#         mse_loss = torch.mean(torch.abs(complex_diff) ** 2)
#         mse_loss = torch.nan_to_num(mse_loss, nan=0.0, posinf=1e3, neginf=-1e3)

#         # 驻留点损失（等价 numpy 实现）
#         def wrap_phase(x):
#             return torch.remainder(x + math.pi, 2 * math.pi) - math.pi

#         delta_1 = wrap_phase(outputs[:, :, :-1, 1:] - outputs[:, :, :-1, :-1])  # 左上 → 右上
#         delta_2 = wrap_phase(outputs[:, :, 1:, 1:] - outputs[:, :, :-1, 1:])    # 右上 → 右下
#         delta_3 = wrap_phase(outputs[:, :, 1:, :-1] - outputs[:, :, 1:, 1:])    # 右下 → 左下
#         delta_4 = wrap_phase(outputs[:, :, :-1, :-1] - outputs[:, :, 1:, :-1])  # 左下 → 左上

#         curl = delta_1 + delta_2 + delta_3 + delta_4
#         curl[torch.abs(curl) < 1e-6] = 0.0
#         residue_mask = curl != 0.0
#         res_loss = residue_mask.float().mean()

#         # 总损失
#         total_loss = self.alpha * mse_loss + self.delta * res_loss
#         return total_loss, mse_loss, res_loss, torch.tensor(0.0), torch.tensor(0.0)
#--------------------------------------------------------------------------------------------------------------
# 定义损失函数和优化器
if train_loader is not None:
    steps_per_epoch = len(train_loader)
else:
    steps_per_epoch = 1
criterion = CustomLoss(alpha=1.0, beta=0.0, gamma=0.0, delta=0.0,
                       use_pd_loss=False, use_pseudo_loss=False, use_res_loss=False)
optimizer = AdamW(model.parameters(), lr=4e-5, weight_decay=1e-4, betas=(0.9, 0.98))

scheduler = OneCycleLR(
    optimizer,
    max_lr=1e-3,                # 更高峰值学习率，加快收敛速度
    steps_per_epoch=steps_per_epoch,
    epochs=opt.nEpochs,
    pct_start=0.1,             # warmup更短，更快进入高效阶段
    anneal_strategy='cos',
    div_factor=25               # 初始lr = max_lr / div_factor = 4e-5
)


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

    result_dir = opt.result_dir
    os.makedirs(result_dir, exist_ok=True)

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
            if i < 50 or i >= len(test_loader):
                save_image_comparison(clean_phase, noisy_phase, outputs, i, opt.model, result_dir=result_dir)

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

    # === 保存结果到 CSV 文件 ===

    # 日志 CSV 路径
    csv_log_path = os.path.join("logs", f"test_metrics_{opt.model}.csv")
    os.makedirs("logs", exist_ok=True)
    # 创建并保存 DataFrame
    df = pd.DataFrame([{
        "Model": opt.model,
        "Params(M)": round(num_params, 2),
        "PSNR": round(avg_psnr, 2),
        "SSIM": round(avg_ssim, 4),
        "RMSE": round(avg_rmse, 4),
        "PhaseDerivVar": round(avg_pd_variance, 4),
        "Pseudocoherence": round(avg_pseudocoherence, 4),
        "ResidueCount": round(avg_residue_count, 4),
        "AvgInferTime(s)": round(avg_time_per_image, 4),
        "UsedMemory(MB)": round(memory_used_mb, 2)
    }])
    df.to_csv(csv_log_path, index=False)
    print(f"✅ 结果已保存至 {csv_log_path}")

# 关闭 TensorBoard
writer.close()