from __future__ import print_function
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import argparse
from math import log10
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
torch.cuda.empty_cache()
# =============================== #
# 这里改为引入 InsarDatasetFromDisk
from dataset.datasetreal import InsarDatasetFromDisk
# 若您使用 torchvision.transforms，就像之前那样
from torchvision import transforms
from models.Unet import UNet
from models.Net import UNetWithResNet
from models.ResLeakyUNet import ResLeakyUNet
from models.network_swinir import SwinIR
import os
import numpy as np
from tqdm import tqdm
import torchvision.utils as vutils
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from models.utils import save_image_comparison, save_noise_image_comparison
from torch.optim import AdamW
import pynvml
from tools import (calculate_phase_derivative_variance, calculate_pseudocoherence,
                   compute_residue_points, normalize_to_01, stretch_and_denormalize)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
from torch.optim.lr_scheduler import OneCycleLR

# ========== 1. 训练设置 ========== #
parser = argparse.ArgumentParser(description='denoise')
parser.add_argument('--mode', type=str, choices=['train', 'test', 'testnoise', 'both'],
                    default='test', help='选择运行模式：train、test或both')
parser.add_argument('--traindata_dir', type=str, default="/home/huangxiheng/vscode/denoising_project/mnt/insar/datareal/train", help='train')
parser.add_argument('--valdata_dir', type=str, default="/home/huangxiheng/vscode/denoising_project/mnt/insar/datareal/val", help='val')
parser.add_argument('--testdata_dir', type=str, default="/home/huangxiheng/vscode/denoising_project/mnt/insar/datareal/test", help='test')
parser.add_argument('--testdatanoise_dir', type=str, default="data/interference", help='testnoise')

parser.add_argument('--threads', type=int, default=36, help='workers')
parser.add_argument('--batchSize', type=int, default=96, help='training batch size')
parser.add_argument('--testBatchSize', type=int, default=1, help='testing batch size')
parser.add_argument('--valBatchSize', type=int, default=1, help='validation batch size')
parser.add_argument('--nEpochs', type=int, default=100, help='number of epochs')
parser.add_argument('--lr', type=float, default=0.01, help='Learning Rate')
parser.add_argument('--seed', type=int, default=123, help='random seed')
parser.add_argument('--save_interval', type=int, default=1, help='interval of epochs to save')
parser.add_argument('--model_dir', type=str, default='savemodel', help='directory to save models')
parser.add_argument('--early_stop_patience', type=int, default=50, help='early stop patience')
parser.add_argument('--model', type=str, choices=['unet','unet_with_resnet','unet_with_resnet_leakey','swinir'],
                    default='unet_with_resnet_leakey_real', help='choose model')
opt = parser.parse_args()
print(opt)

torch.manual_seed(opt.seed)


# ========== 2. 定义 transforms（若需要） ========== #
transform = transforms.Compose([
    transforms.ToTensor()  # 将 [H, W] -> [C, H, W], 同时数据转 float [0,1]
])


# ========== 3. 加载配对数据集 (clean, noisy) ========== #
# 训练集
train_clean_dir = os.path.join(opt.traindata_dir, "diff")
train_noisy_dir = os.path.join(opt.traindata_dir, "o")
train_dataset = InsarDatasetFromDisk(train_clean_dir, train_noisy_dir, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=opt.batchSize,
                          shuffle=True, num_workers=opt.threads)

# 验证集
val_clean_dir = os.path.join(opt.valdata_dir, "diff")
val_noisy_dir = os.path.join(opt.valdata_dir, "o")
val_dataset = InsarDatasetFromDisk(val_clean_dir, val_noisy_dir, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=opt.valBatchSize,
                        shuffle=False, num_workers=opt.threads)

# 测试集
test_clean_dir = os.path.join(opt.testdata_dir, "diff")
test_noisy_dir = os.path.join(opt.testdata_dir, "o")
test_dataset = InsarDatasetFromDisk(test_clean_dir, test_noisy_dir, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=opt.testBatchSize,
                         shuffle=False, num_workers=opt.threads)

# 如果您还有一个 "testnoise" 模式，需要加载另外的干净/噪声对
if opt.mode in ['testnoise']:
    noise_clean_dir = os.path.join(opt.testdatanoise_dir, "diff")
    noise_noisy_dir = os.path.join(opt.testdatanoise_dir, "o")
    test_dataset_noise = InsarDatasetFromDisk(noise_clean_dir, noise_noisy_dir, transform=transform)
    test_loader_noise = DataLoader(test_dataset_noise, batch_size=opt.testBatchSize,
                                   shuffle=False, num_workers=opt.threads)


# ========== 4. 实例化模型 ========== #
in_channels = 1
out_channels = 1
param_key_g = 0
if opt.model == 'unet':
    model = UNet(in_channels=in_channels, out_channels=out_channels)
elif opt.model == 'unet_with_resnet':
    model = UNetWithResNet(in_channels=in_channels, out_channels=out_channels)
elif opt.model == 'unet_with_resnet_leakey':
    model = ResLeakyUNet(in_channels=in_channels, out_channels=out_channels)
elif opt.model == 'swinir':
    model = SwinIR(
        upscale=1, in_chans=1, img_size=128, window_size=8,
        img_range=1., depths=[6, 6, 6, 6, 6, 6], embed_dim=180,
        num_heads=[6, 6, 6, 6, 6, 6], mlp_ratio=2, upsampler='',
        resi_connection='1conv', use_checkpoint=True
    )
    param_key_g = 'params'
elif opt.model == 'unet_with_resnet_leakey_real':
    model = ResLeakyUNet(in_channels=in_channels, out_channels=out_channels)
elif opt.model == 'swinir_real':
    model = SwinIR(
        upscale=1, in_chans=1, img_size=128, window_size=8,
        img_range=1., depths=[6, 6, 6, 6, 6, 6], embed_dim=180,
        num_heads=[6, 6, 6, 6, 6, 6], mlp_ratio=2, upsampler='',
        resi_connection='1conv', use_checkpoint=True
    )
    param_key_g = 'params'

# ========== 5. 自动选择空闲 GPU 并迁移模型 ========== #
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

selected_device = get_free_gpu()
device = torch.device(f"cuda:{selected_device}" if torch.cuda.is_available() else "cpu")
model.to(device)
print(f"Using device: {device}")


# ========== 6. 定义损失函数、优化器、学习率调度 ========== #
criterion = nn.MSELoss()
optimizer = AdamW(model.parameters(), lr=opt.lr, weight_decay=1e-4)

steps_per_epoch = len(train_loader)  # 训练集一个 epoch 的迭代次数
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=0.05,               # 这里要大于您设定的 optimizer 初始 lr
    steps_per_epoch=steps_per_epoch,
    epochs=opt.nEpochs,        # 指定总训练 epoch
    pct_start=0.3,             # 前 30% 的 step 慢慢上升到 max_lr
    anneal_strategy='cos',     # 后期用余弦退火的方式下降学习率
    cycle_momentum=False       # AdamW 一般把 momentum=False
)
# 预训练模型或断点检查
best_model_name = f'best_model_{opt.model}.pth'
best_model_path = os.path.join(opt.model_dir, best_model_name)

if os.path.isfile(best_model_path):
    pretrained_model = torch.load(best_model_path, map_location=device)
    if param_key_g in pretrained_model.keys():
        model.load_state_dict(pretrained_model[param_key_g], strict=True)
    else:
        model.load_state_dict(pretrained_model, strict=True)
    print(f'Loaded model from {best_model_path}')
else:
    print('No saved model found, starting training from scratch.')

checkpoint_path = os.path.join(opt.model_dir, f'checkpoint_{opt.model}.pth')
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


# ========== 7. 设置 TensorBoard 日志记录 ========== #
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter(f"runs/{opt.model}")

os.makedirs(opt.model_dir, exist_ok=True)
no_improvement_count = 0  # 记录连续多少轮没有改进


# ========== 8. 训练模式 ========== #
if opt.mode in ['train', 'both']:
    for epoch in range(start_epoch, opt.nEpochs + start_epoch):
        model.train()
        epoch_loss = 0.0

        for batch_idx, (clean_phase, noisy_phase) in enumerate(tqdm(train_loader, desc=f"Epoch [{epoch+1}/{opt.nEpochs+start_epoch}]")):
            clean_phase = clean_phase.to(device)
            noisy_phase = noisy_phase.to(device)

            optimizer.zero_grad()
            outputs = model(noisy_phase)
            loss = criterion(outputs, clean_phase)
            loss.backward()
            optimizer.step()

            # !!! 关键：每个 iteration 调用一次 step()
            scheduler.step()

            epoch_loss += loss.item()

        avg_train_loss = epoch_loss / len(train_loader)
        writer.add_scalar('Loss/train', avg_train_loss, epoch)
        current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar('optimizer', current_lr, epoch)
        print(f'[Epoch {epoch+1}/{opt.nEpochs+start_epoch}] Train Loss: {avg_train_loss:.4f}, LR: {current_lr:.6f}')

        # 验证和保存
        if (epoch + 1) % opt.save_interval == 0:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for (clean_phase, noisy_phase) in tqdm(val_loader, desc="Validating"):
                    clean_phase = clean_phase.to(device)
                    noisy_phase = noisy_phase.to(device)
                    outputs = model(noisy_phase)
                    loss = criterion(outputs, clean_phase)
                    val_loss += loss.item()

            avg_val_loss = val_loss / len(val_loader)
            writer.add_scalar('Loss/val', avg_val_loss, epoch)
            print(f'Validation Loss: {avg_val_loss:.4f}')

            # 检查是否有提升
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                model_name = opt.model
                best_model_path = os.path.join(opt.model_dir, f'best_model_{model_name}.pth')
                torch.save(model.state_dict(), best_model_path)
                print(f'Model saved to {best_model_path}')
                no_improvement_count = 0
            else:
                no_improvement_count += 1
                print(f'No improvement for {no_improvement_count} consecutive evaluations.')

            # 保存 checkpoint
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_loss': best_val_loss
            }
            torch.save(checkpoint, checkpoint_path)
            print(f'Checkpoint saved to {checkpoint_path}')

            scheduler.step(avg_val_loss)

            if no_improvement_count >= opt.early_stop_patience:
                print("No improvement for too many epochs, stopping early!")
                break


# ========== 9. 测试模式（clean-noisy 对） ========== #
if opt.mode in ['test', 'both']:
    model.eval()
    test_loss, total_psnr, total_ssim, total_rmse = 0.0, 0.0, 0.0, 0.0

    # 新增相位指标
    total_pd_variance = 0.0
    total_pseudocoherence = 0.0
    total_residue_count = 0.0

    os.makedirs("test_results", exist_ok=True)

    with torch.no_grad():
        for i, (clean_phase, noisy_phase) in enumerate(test_loader):
            clean_phase = clean_phase.to(device)
            noisy_phase = noisy_phase.to(device)

            outputs = model(noisy_phase)
            loss = criterion(outputs, clean_phase)
            test_loss += loss.item()

            clean_np = clean_phase.squeeze().cpu().numpy()
            output_np = outputs.squeeze().cpu().numpy()

            # skimage.metrics 计算 PSNR/SSIM
            cur_psnr = psnr(clean_np, output_np, data_range=clean_np.max() - clean_np.min())
            cur_ssim = ssim(clean_np, output_np, data_range=clean_np.max() - clean_np.min())
            total_psnr += cur_psnr
            total_ssim += cur_ssim

            rmse_val = np.sqrt(np.mean((clean_np - output_np)**2))
            total_rmse += rmse_val

            # 额外相位指标
            k_val = 3
            pd_variance_val = calculate_phase_derivative_variance(output_np, k_val)
            pseudocoherence_val = calculate_pseudocoherence(output_np, k_val)
            residue_count_val = compute_residue_points(output_np)

            total_pd_variance += pd_variance_val
            total_pseudocoherence += pseudocoherence_val
            total_residue_count += residue_count_val

            # 保存前5个图像可视化
            if i < 5:
                save_image_comparison(clean_phase, noisy_phase, outputs, i)

    N = len(test_loader)
    avg_test_loss = test_loss / N
    avg_psnr = total_psnr / N
    avg_ssim = total_ssim / N
    avg_rmse = total_rmse / N
    avg_pd_variance = np.mean(total_pd_variance) / N
    avg_pseudocoherence = np.mean(total_pseudocoherence) / N
    avg_residue_count = np.mean(total_residue_count) / N

    print(f"\n[TEST] Loss: {avg_test_loss:.4f}, PSNR: {avg_psnr:.2f}, SSIM: {avg_ssim:.4f}, RMSE: {avg_rmse:.4f}")
    print(f"      Phase Derivative Var: {avg_pd_variance:.4f}, Pseudocoherence: {avg_pseudocoherence:.4f}, Residue: {avg_residue_count:.4f}")


# ========== 10. 仅测试带干扰数据集(例如 interference) ========== #
if opt.mode in ['testnoise']:
    model.eval()
    os.makedirs("test_results", exist_ok=True)

    with torch.no_grad():
        for i, (clean_phase, noisy_phase) in enumerate(test_loader_noise):
            clean_phase = clean_phase.to(device)
            noisy_phase = noisy_phase.to(device)

            outputs = model(noisy_phase)
            # 若仅演示可视化，则不计算指标
            if i < 5:
                save_noise_image_comparison(noisy_phase, outputs, i)

writer.close()