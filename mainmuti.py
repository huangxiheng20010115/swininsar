from __future__ import print_function
import warnings
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, SubsetRandomSampler
from torch.utils.tensorboard import SummaryWriter
from dataset.dataset import InsarDataset_muti, transform
from models.Unet import UNet
from models.Net import UNetWithResNet
from models.ResLeakyUNet import ResLeakyUNet
from models.network_swinir import SwinIR
import os
import numpy as np
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from models.utils import save_image_comparison, save_noise_image_comparison
from tools import calculate_phase_derivative_variance, calculate_pseudocoherence, compute_residue_points
from torch.optim import AdamW
import pynvml
from torch.optim.lr_scheduler import OneCycleLR
# Suppress warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Environment setup
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
torch.cuda.empty_cache()

# 训练设置
parser = argparse.ArgumentParser(description='InSAR Denoising')
parser.add_argument('--mode', type=str, choices=['train', 'test', 'testnoise', 'both'], default='both', help='Mode of operation')
parser.add_argument('--traindata_dir', type=str, default="/home/huangxiheng/vscode/denoising_project/mnt/insar/data/clean/train", help='train')
parser.add_argument('--valdata_dir', type=str, default="/home/huangxiheng/vscode/denoising_project/mnt/insar/data/clean/val", help='val')
parser.add_argument('--testdata_dir', type=str, default="/home/huangxiheng/vscode/denoising_project/mnt/insar/data/clean/test", help='test')
parser.add_argument('--threads', type=int, default=64, help='Number of DataLoader workers')
parser.add_argument('--batchSize', type=int, default=6, help='Batch size for training')
parser.add_argument('--testBatchSize', type=int, default=1, help='Batch size for testing')
parser.add_argument('--valBatchSize', type=int, default=1, help='Batch size for validation')
parser.add_argument('--nEpochs', type=int, default=1000, help='Number of epochs to train')
parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
parser.add_argument('--seed', type=int, default=123, help='Random seed')
parser.add_argument('--save_interval', type=int, default=1, help='Save interval for model checkpoints')
parser.add_argument('--model_dir', type=str, default='savemodelrealloss', help='Directory to save models')
parser.add_argument('--early_stop_patience', type=int, default=50, help='Early stopping patience')
parser.add_argument('--model', type=str, choices=['unet', 'unet_with_resnet', 'unet_with_resnet_leakey','swinir'], default='swinir_real_L1loss', help='choose model: unet or unet_with_resnet')
opt = parser.parse_args()
torch.manual_seed(opt.seed)
print(opt)

# 定义数据集
train_dataset = InsarDataset_muti(
    root_dir=opt.traindata_dir, noise_sigma_mean=0, noise_sigma_std=1, transform=transform
)
val_dataset = InsarDataset_muti(
    root_dir=opt.valdata_dir, noise_sigma_mean=0, noise_sigma_std=1, transform=transform
)
test_dataset = InsarDataset_muti(
    root_dir=opt.testdata_dir, noise_sigma_mean=0, noise_sigma_std=1, transform=transform
)

# 设置采样器
train_loader = DataLoader(
    train_dataset,
    batch_size=opt.batchSize,
    num_workers=opt.threads,
    pin_memory=True,
    prefetch_factor=6,  # 每个 worker 预取的批量
    persistent_workers=True  # 持久的 worker 进程，减少初始化开销
)

# 验证和测试集直接加载
val_loader = DataLoader(
    val_dataset, batch_size=opt.valBatchSize, shuffle=False, num_workers=opt.threads, pin_memory=True
)
test_loader = DataLoader(
    test_dataset, batch_size=opt.testBatchSize, shuffle=False, num_workers=opt.threads, pin_memory=True
)

# 实例化模型
in_channels = 3
out_channels = 1
param_key_g = 0
# 根据选择的模型来实例化
if opt.model == 'unet':
    model = UNet(in_channels=in_channels, out_channels=out_channels)
elif opt.model == 'unet_with_resnet':
    model = UNetWithResNet(in_channels=in_channels, out_channels=out_channels)
elif opt.model == 'unet_with_resnet_leakey':
    model = ResLeakyUNet(in_channels=in_channels, out_channels=out_channels)
elif opt.model == 'unet_with_resnet_leakey_real':
    model = ResLeakyUNet(in_channels=in_channels, out_channels=out_channels)
elif opt.model == 'unet_with_resnet_leakey_real_phaseL1loss':
    model = ResLeakyUNet(in_channels=in_channels, out_channels=out_channels)
elif opt.model == 'swinir':
    model = SwinIR(upscale=1, in_chans=in_channels, out_chans=out_channels, img_size=128, window_size=8,
                    img_range=1., depths=[6, 6, 6, 6, 6, 6], embed_dim=180, num_heads=[6, 6, 6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
    param_key_g = 'params'
elif opt.model == 'swinir_real_L1loss':
    model = SwinIR(upscale=1, in_chans=in_channels, out_chans=out_channels, img_size=64, window_size=8,
                    img_range=1., depths=[6, 6, 6, 6], embed_dim=96, num_heads=[3, 6, 12, 24],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)
    param_key_g = 'params'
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
    def __init__(self, k_val=3, alpha=1.0, beta=0.5, gamma=0.5):
        super(CustomLoss, self).__init__()
        self.mse_loss = nn.L1Loss()
        self.k_val = k_val
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def forward(self, outputs, targets):
        mse_loss = self.mse_loss(outputs, targets)
        outputs_np = outputs.detach().cpu().numpy()
        pd_variance_sum = 0.0
        pseudo_sum = 0.0
        batch_size = outputs_np.shape[0]
        for i in range(batch_size):
            pd_variance_sum += np.mean(calculate_phase_derivative_variance(outputs_np[i], self.k_val))
            pseudo_sum += np.mean(calculate_pseudocoherence(outputs_np[i], self.k_val))
        pd_loss = torch.tensor(pd_variance_sum / batch_size, dtype=torch.float32, device=outputs.device)
        pseudo_loss = torch.tensor(pseudo_sum / batch_size, dtype=torch.float32, device=outputs.device)
        total_loss = self.alpha * mse_loss + self.beta * pd_loss + self.gamma * (1 - pseudo_loss)
        return total_loss, mse_loss, pd_loss, pseudo_loss

# 定义损失函数和优化器
criterion = CustomLoss(k_val=3, alpha=1, beta=1, gamma=1)
optimizer = AdamW(model.parameters(), lr=opt.lr, weight_decay=1e-4)  # 使用 AdamW 优化器
scheduler = OneCycleLR(optimizer, max_lr=opt.lr, steps_per_epoch=len(train_loader), anneal_strategy='cos',epochs=opt.nEpochs)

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

from torch.amp import autocast, GradScaler

# 初始化 GradScaler
scaler = GradScaler()

if opt.mode in ['train', 'both']:
    for epoch in range(start_epoch, opt.nEpochs + start_epoch):
        model.train()
        epoch_loss, epoch_mse_loss, epoch_pd_loss, epoch_pseudo_loss = 0, 0, 0, 0

        for batch_idx, (clean_phase, noisy_phase, trend_info, coherence_info) in enumerate(tqdm(train_loader, desc=f"Epoch [{epoch+1}/{opt.nEpochs}]")):
            clean_phase = clean_phase.to(device)
            noisy_phase = noisy_phase.to(device)
            trend_info = trend_info.to(device)
            coherence_info = coherence_info.to(device)
            inputs = torch.cat([noisy_phase, trend_info, coherence_info], dim=1)  # 拼接输入
            optimizer.zero_grad()

            # 使用 autocast 进行混合精度训练
            with autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(inputs)
                loss, mse_loss, pd_loss, pseudo_loss = criterion(outputs, clean_phase)

            # 使用 GradScaler 进行反向传播和权重更新
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # 累加损失值
            epoch_loss += loss.item()
            epoch_mse_loss += mse_loss.item()
            epoch_pd_loss += pd_loss.item()
            epoch_pseudo_loss += pseudo_loss.item()

        # 计算平均损失
        avg_loss = epoch_loss / len(train_loader)
        avg_mse_loss = epoch_mse_loss / len(train_loader)
        avg_pd_loss = epoch_pd_loss / len(train_loader)
        avg_pseudo_loss = epoch_pseudo_loss / len(train_loader)

        # 记录到 TensorBoard
        writer.add_scalar('Loss/total_loss', avg_loss, epoch)
        writer.add_scalar('Loss/loss', avg_mse_loss, epoch)
        writer.add_scalar('Loss/pd_loss', avg_pd_loss, epoch)
        writer.add_scalar('Loss/pseudo_loss', avg_pseudo_loss, epoch)
        # 记录学习率
        current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar('optimizer', current_lr, epoch)
        # 打印日志
        print(f"Epoch [{epoch+1}/{opt.nEpochs}], Loss: {avg_loss:.4f}, MSE Loss: {avg_mse_loss:.4f}, "
              f"PD Loss: {avg_pd_loss:.4f}, Pseudo Loss: {avg_pseudo_loss:.4f}")

        # 验证和保存模型
        if (epoch + 1) % opt.save_interval == 0:
            model.eval()
            val_loss, val_mse_loss, val_pd_loss, val_pseudo_loss = 0, 0, 0, 0
            with torch.no_grad():
                for clean_phase, noisy_phase, trend_info, coherence_info in tqdm(val_loader, desc="Validating"):
                    clean_phase = clean_phase.to(device)
                    noisy_phase = noisy_phase.to(device)
                    trend_info = trend_info.to(device)
                    coherence_info = coherence_info.to(device)
                    inputs = torch.cat([noisy_phase, trend_info, coherence_info], dim=1)  # 拼接输入
                    outputs = model(inputs)
                    loss, mse_loss, pd_loss, pseudo_loss = criterion(outputs, clean_phase)

                    val_loss += loss.item()
                    val_mse_loss += mse_loss.item()
                    val_pd_loss += pd_loss.item()
                    val_pseudo_loss += pseudo_loss.item()

            # 计算验证阶段平均损失
            avg_val_loss = val_loss / len(val_loader)
            avg_val_mse_loss = val_mse_loss / len(val_loader)
            avg_val_pd_loss = val_pd_loss / len(val_loader)
            avg_val_pseudo_loss = val_pseudo_loss / len(val_loader)

            # 记录到 TensorBoard
            writer.add_scalar('Validation/total_loss', avg_val_loss, epoch)
            writer.add_scalar('Validation/loss', avg_val_mse_loss, epoch)
            writer.add_scalar('Validation/pd_loss', avg_val_pd_loss, epoch)
            writer.add_scalar('Validation/pseudo_loss', avg_val_pseudo_loss, epoch)

            # 打印验证日志
            print(f"Validation Loss: {avg_val_loss:.4f}, MSE Loss: {avg_val_mse_loss:.4f}, "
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

# 以下为测试模式中集成新指标的代码示例
if opt.mode in ['test', 'both']:
    model.eval()
    test_loss, total_psnr, total_ssim = 0, 0, 0
    
    # 新增三个指标的累积变量
    total_pd_variance = 0.0
    total_pseudocoherence = 0.0
    total_residue_count = 0.0

    os.makedirs("test_results", exist_ok=True)

    with torch.no_grad():
        total_rmse = 0.0  # 用于累积RMSE
        for i, (clean_phase, noisy_phase, trend_info, coherence_info) in enumerate(test_loader):
            clean_phase = clean_phase.to(device)
            noisy_phase = noisy_phase.to(device)
            trend_info = trend_info.to(device)
            coherence_info = coherence_info.to(device)
            inputs = torch.cat([noisy_phase, trend_info, coherence_info], dim=1)  # 拼接输入
            #outputs = noisy_phase
            outputs = model(inputs)
            loss,_,_,_ = criterion(outputs, clean_phase)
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
            # 相位导数变化：需要设定k值（窗口大小）
            k_val = 3  # 根据需求选择合适的窗口大小
            pd_variance_val = calculate_phase_derivative_variance(output_np, k_val)
            total_pd_variance += pd_variance_val

            # 伪相干度
            pseudocoherence_val = calculate_pseudocoherence(output_np, k_val)
            total_pseudocoherence += pseudocoherence_val

            # 驻留点统计
            residue_count = compute_residue_points(output_np)
            total_residue_count += residue_count
            # 若需要正负驻留点统计可另设变量累加

            # 保存前5个图像的去噪效果图
            if i < 10:
                save_image_comparison(clean_phase, noisy_phase, outputs, i, opt.model)

    avg_test_loss = test_loss / len(test_loader)
    avg_psnr = total_psnr / len(test_loader)
    avg_ssim = total_ssim / len(test_loader)
    avg_rmse = total_rmse / len(test_loader)

    avg_pd_variance = np.mean(total_pd_variance) / len(test_loader)
    avg_pseudocoherence = np.mean(total_pseudocoherence) / len(test_loader)
    avg_residue_count = np.mean(total_residue_count) / len(test_loader)

    print(f'Test Loss: {avg_test_loss:.4f}, PSNR: {avg_psnr:.2f}, SSIM: {avg_ssim:.4f}, RMSE: {avg_rmse:.4f}')
    print(f'Phase Derivative Variance: {avg_pd_variance:.4f}, Pseudocoherence: {avg_pseudocoherence:.4f}, Residue Count: {avg_residue_count:.4f}')

# 关闭 TensorBoard
writer.close()