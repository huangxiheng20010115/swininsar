from __future__ import annotations

import argparse
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass

import numpy as np
import random
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    OneCycleLR,
    CosineAnnealingLR,
    LinearLR,
    ConstantLR,
    SequentialLR,
    LRScheduler,
)
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from skimage import metrics
import importlib.util
from dataset.dataset import InsarDataset, train_transform, test_transform
from models.network_swinir import SwinIR
from models.network_swininsar import SwinIR as SwinInSAR
from models.network_dncnn import DnCNN
from models.utils import save_image_comparison
import pynvml

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# -----------------------------------------------------------------------------
# Configuration dataclass
# -----------------------------------------------------------------------------
@dataclass
class Options:
    mode: str = "both"  # 运行模式：train / test / both
    traindata_dir: str = "/home/huangxiheng/mnt/hxh/insar/datan/train/diff"  # 训练集目录
    valdata_dir: str = "/home/huangxiheng/mnt/hxh/insar/datan/val/diff"      # 验证集目录
    testdata_dir: str = "/home/huangxiheng/mnt/hxh/insar/datan/test/diff"    # 测试集目录
    threads: int = 16            # DataLoader 线程/进程数
    batchSize: int = 16          # 训练 batch 大小
    testBatchSize: int = 8       # 测试 batch 大小
    valBatchSize: int = 8        # 验证 batch 大小
    nEpochs: int = 10            # 训练总轮数
    lr: float = 3e-4             # 初始学习率
    weight_decay: float = 5e-5   # 权重衰减（L2 正则）
    scheduler: str = "onecycle"  # 学习率调度策略：onecycle / cosine / wsd
    wsd_warmup_frac: float = 0.1  # WSD：热身阶段占比（基于总步数）
    wsd_stable_frac: float = 0.4  # WSD：恒定阶段占比（基于总步数）
    wsd_warmup_start: float = 0.1 # WSD：热身起始学习率相对系数
    wsd_min_lr_ratio: float = 1e-3 # WSD：衰减阶段的最小 LR = lr * 该系数
    cosine_warmup_frac: float = 0.1 # Cosine：热身阶段占比
    cosine_warmup_start: float = 0.1 # Cosine：热身起始 LR 相对系数
    cosine_min_lr_ratio: float = 1e-3 # Cosine：余弦最低LR比例
    prior_mode: str = "none"      # 先验融合策略：none / input / feature
    prior_window: int = 5         # circular mean filter 窗口大小
    w_pix: float = 1.0           # 像素级 Charbonnier（包裹差）损失权重
    w_grad: float = 0.0          # 相位梯度一致性损失权重
    w_pseudo: float = 0.0        # 伪相干度差距项权重（若启用计入总损失）
    w_res: float = 0.0           # 残差（涡旋）图差距项权重（若启用计入总损失）
    # 是否将某些项计入总损失（否则仅统计为指标）
    use_pseudo_loss: bool = False  # True 则将伪相干度 gap 计入总损失
    use_residue_loss: bool = False # True 则将残差图 gap 计入总损失
    # 频谱细节保留（在 exp(i·phase) 域比较谱幅）
    w_spec: float = 0.0           # 频谱带通 L1 损失的权重（0 表示关闭）
    spec_low: float = 0.15        # 频带下界（相对 Nyquist 的比例 0~0.5）
    spec_high: float = 0.5        # 频带上界（相对 Nyquist 的比例 0~0.5）
    pix_loss_type: str = "l1"     # 像素项损失类型：charb/l1/l2/huber
    huber_delta: float = 0.01     # Huber 损失的阈值 delta
    pix_wrap: bool = True         # 像素项是否对差分执行相位缠绕
    k_val: int = 3                # 伪相干度窗口大小（k×k 卷积核）
    eval_interval: int = 1        # 验证间隔：每 N 个 epoch 验证一次
    val_limit: int = 0            # 验证最多评估的图像数（0 表示全部）
    deterministic: bool = False   # 是否开启确定性（可复现，可能更慢）
    seed: int = 123               # 随机种子
    save_interval: int = 1        # 保存间隔（当前主要用于日志/保留接口）
    model_dir: str = "savemodel"  # 权重与结果保存的根目录
    early_stop_patience: int = 100 # 早停耐心值（验证损失无提升的轮数上限）
    fixed_noise_dir: str = "data/fixed_noises_datan_0.5"  # 固定噪声保存/加载目录
    noise_repeats: int = 1        # 每张原图生成的噪声副本数量
    model_type: str = "swinir_small"  # 模型类型：'swinir' / 'swinir_light' / 'swinir_small' / 'swininsar_small' / 'monet' / 'dncnn'
    model_alias: str = "AblatePix_l1_Small"  # 自定义模型别名/目录名（默认使用 'AblatePix_l1_Small'）
    # 训练恢复控制
    resume: bool = False            # 是否从已有权重恢复（默认不开启，完全新实验）
    resume_from: str = ""          # 指定恢复的权重路径（优先级高于 resume）
    noise_mode: str = "uniform"    # 噪声模式：'anisotropic'（各向异性）/ 'uniform'（均匀）
    # 噪声配置
    noise_sigma_std: float = 0.5   # 生成噪声强度的标准差（Rayleigh/高斯混合中的尺度）
    # 推理与增强
    tta: bool = False              # 测试时增强（D4 变换 + 单位圆平均）
    # 验证阶段保存中间结果
    val_save_n: int = 5            # 每个进行验证的 epoch 保存的验证样例数量（0 关闭）
    val_save_dir: str = ""         # 验证样例保存目录（为空则用本次运行的 ckpt 目录）
    gpu: int = 0                # 使用哪个 GPU（0, 1, 2, 3），为空则自动选择


class TeeStream:
    """Duplicate writes to multiple streams (e.g., stdout and log file)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data: str) -> None:
        for stream in self.streams:
            stream.write(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


# SwinIR variants defined in this script (only modify here per user request)
SWINIR_BASE_ARGS = dict(
    upscale=1,
    in_chans=1,
    img_size=64,
    window_size=8,
    img_range=1,
    mlp_ratio=2,
    upsampler="",
    resi_connection="1conv",
    use_checkpoint=True,
)

SWINIR_VARIANTS = {
    "swinir": dict(depths=[6, 6, 6, 6], embed_dim=48, num_heads=[6, 6, 6, 6]),
    "swinir_light": dict(depths=[4, 4, 4, 4], embed_dim=36, num_heads=[6, 6, 6, 6]),
    "swinir_small": dict(depths=[2, 2, 2, 2], embed_dim=24, num_heads=[3, 3, 3, 3]),
    "swinir_tiny": dict(depths=[1, 1, 1, 1], embed_dim=16, num_heads=[2, 2, 2, 2]),
}

SWININSAR_BASE_ARGS = dict(
    upscale=1,
    in_chans=1,
    img_size=64,
    window_size=8,
    img_range=1,
    mlp_ratio=2,
    upsampler="",
    resi_connection="1conv",
    use_checkpoint=True,
)

SWININSAR_VARIANTS = {
    "swininsar": dict(depths=[6, 6, 6, 6], embed_dim=48, num_heads=[6, 6, 6, 6]),
    "swininsar_light": dict(depths=[4, 4, 4, 4], embed_dim=36, num_heads=[6, 6, 6, 6]),
    "swininsar_small": dict(depths=[2, 2, 2, 2], embed_dim=24, num_heads=[3, 3, 3, 3]),
    "swininsar_tiny": dict(depths=[1, 1, 1, 1], embed_dim=16, num_heads=[2, 2, 2, 2]),
}


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def parse_args() -> Options:
    parser = argparse.ArgumentParser(description="InSAR Denoising")
    parser.add_argument("--mode", choices=["train", "test", "both"], default="train")
    parser.add_argument("--traindata_dir", type=str, default=Options.traindata_dir)
    parser.add_argument("--valdata_dir", type=str, default=Options.valdata_dir)
    parser.add_argument("--testdata_dir", type=str, default=Options.testdata_dir)
    parser.add_argument("--threads", type=int, default=Options.threads)
    parser.add_argument("--batchSize", type=int, default=Options.batchSize)
    parser.add_argument("--testBatchSize", type=int, default=Options.testBatchSize)
    parser.add_argument("--valBatchSize", type=int, default=Options.valBatchSize)
    parser.add_argument("--nEpochs", type=int, default=Options.nEpochs)
    parser.add_argument("--lr", type=float, default=Options.lr)
    parser.add_argument("--weight_decay", type=float, default=Options.weight_decay)
    parser.add_argument("--scheduler", choices=["onecycle", "cosine", "wsd"],
                        default=Options.scheduler)
    parser.add_argument("--wsd_warmup_frac", type=float, default=Options.wsd_warmup_frac)
    parser.add_argument("--wsd_stable_frac", type=float, default=Options.wsd_stable_frac)
    parser.add_argument("--wsd_warmup_start", type=float, default=Options.wsd_warmup_start)
    parser.add_argument("--wsd_min_lr_ratio", type=float, default=Options.wsd_min_lr_ratio)
    parser.add_argument("--cosine_warmup_frac", type=float, default=Options.cosine_warmup_frac)
    parser.add_argument("--cosine_warmup_start", type=float, default=Options.cosine_warmup_start)
    parser.add_argument("--cosine_min_lr_ratio", type=float, default=Options.cosine_min_lr_ratio)
    parser.add_argument("--prior_mode", choices=["none", "input", "feature"], default=Options.prior_mode,
                        help="Circular mean prior fusion strategy: none / input / feature")
    parser.add_argument("--prior_window", type=int, default=Options.prior_window,
                        help="Window size for circular mean prior (odd integer recommended)")
    parser.add_argument("--w_pix", type=float, default=Options.w_pix)
    parser.add_argument("--w_grad", type=float, default=Options.w_grad)
    parser.add_argument("--w_pseudo", type=float, default=Options.w_pseudo)
    parser.add_argument("--w_res", type=float, default=Options.w_res)
    parser.add_argument("--use_pseudo_loss", action="store_true", default=Options.use_pseudo_loss,
                        help="Include pseudocoherence gap in total loss (off by default)")
    parser.add_argument("--use_residue_loss", action="store_true", default=Options.use_residue_loss,
                        help="Include residue map gap in total loss (off by default)")
    parser.add_argument("--w_spec", type=float, default=Options.w_spec,
                        help="Weight for spectral band loss to preserve periodic details")
    parser.add_argument("--spec_low", type=float, default=Options.spec_low,
                        help="Lower bound (0-0.5) of radial frequency band")
    parser.add_argument("--spec_high", type=float, default=Options.spec_high,
                        help="Upper bound (0-0.5) of radial frequency band")
    parser.add_argument("--pix_loss_type", choices=["charb", "l1", "l2", "huber"], default=Options.pix_loss_type,
                        help="Pixel loss type: charb (Charbonnier) / l1 / l2 / huber")
    parser.add_argument("--huber_delta", type=float, default=Options.huber_delta,
                        help="Delta for Huber loss when --pix_loss_type=huber")
    parser.add_argument("--pix_wrap", action="store_true", default=Options.pix_wrap,
                        help="Wrap phase difference in pixel loss (on by default)")
    parser.add_argument("--no-pix_wrap", dest="pix_wrap", action="store_false",
                        help="Disable wrapping of phase difference in pixel loss")
    parser.add_argument("--k_val", type=int, default=Options.k_val)
    parser.add_argument("--eval_interval", type=int, default=Options.eval_interval)
    parser.add_argument("--val_limit", type=int, default=Options.val_limit,
                        help="Max number of validation images to evaluate per epoch (0=all)")
    parser.add_argument("--deterministic", action="store_true", default=Options.deterministic,
                        help="Enable deterministic cuDNN (slower but reproducible)")
    parser.add_argument("--seed", type=int, default=Options.seed)
    parser.add_argument("--save_interval", type=int, default=Options.save_interval)
    parser.add_argument("--model_dir", type=str, default=Options.model_dir)
    parser.add_argument("--early_stop_patience", type=int, default=Options.early_stop_patience)
    parser.add_argument("--fixed_noise_dir", type=str, default=Options.fixed_noise_dir)
    parser.add_argument("--noise_repeats", type=int, default=Options.noise_repeats)
    parser.add_argument("--model_type", choices=["swinir", "swinir_light", "swinir_small", "swininsar_small", "monet", "dncnn"], default=Options.model_type)
    parser.add_argument("--model_alias", type=str, default=Options.model_alias,
                        help="Custom name for model folder to avoid overwrite, e.g., SwinIR_9.11")
    parser.add_argument("--resume", action="store_true", default=Options.resume,
                        help="Resume training from best_model.pth under model dir (default: off)")
    parser.add_argument("--resume_from", type=str, default=Options.resume_from,
                        help="Resume from a specific checkpoint path (overrides --resume)")
    parser.add_argument("--noise_mode", choices=["anisotropic", "uniform"], default=Options.noise_mode)
    parser.add_argument("--noise_sigma_std", type=float, default=Options.noise_sigma_std,
                        help="Standard deviation for generated noise sigma")
    parser.add_argument("--tta", action="store_true", default=Options.tta,
                        help="Enable test-time augmentation (unit-circle averaging)")
    parser.add_argument("--val_save_n", type=int, default=Options.val_save_n,
                        help="Number of validation images to save per evaluated epoch (0=disable)")
    parser.add_argument("--val_save_dir", type=str, default=Options.val_save_dir,
                        help="Directory to save validation images (default: run ckpt dir)")
    parser.add_argument("--gpu", type=int, default=None,
                        help="GPU index to use (e.g., 0). If not set, auto-select the GPU with most free memory.")

    args = parser.parse_args()
    return Options(**vars(args))


def get_free_gpu() -> int:
    """Return the index of the GPU with the most free memory."""
    try:
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
        min_usage = float("inf")
        selected_device = 0
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            if info.used < min_usage:
                min_usage = info.used
                selected_device = i
        pynvml.nvmlShutdown()
        return selected_device
    except Exception:
        # Fallback to device 0 if NVML is unavailable
        return 0


def create_dataloaders(opt: Options):
    """Create dataloaders for train/val/test according to mode."""
    train_loader = val_loader = test_loader = None

    if opt.mode in {"train", "both"}:
        train_dataset = InsarDataset(
            root_dir=opt.traindata_dir,
            mode="train",
            noise_sigma_mean=0,
            noise_sigma_std=opt.noise_sigma_std,

            transform=train_transform,
            num_noises=opt.noise_repeats,
            noise_mode=opt.noise_mode,
            return_prior=opt.prior_mode != "none",
            prior_window=opt.prior_window,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=opt.batchSize,
            shuffle=True,
            num_workers=opt.threads,
            pin_memory=True,
            prefetch_factor=2,
        )

        val_dataset = InsarDataset(
            root_dir=opt.valdata_dir,
            mode="val",
            noise_sigma_mean=0,
            noise_sigma_std=opt.noise_sigma_std,
            transform=test_transform,
            fixed_noise_dir=opt.fixed_noise_dir,
            num_noises=opt.noise_repeats,
            noise_mode=opt.noise_mode,
            return_prior=opt.prior_mode != "none",
            prior_window=opt.prior_window,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=opt.valBatchSize,
            shuffle=False,
            num_workers=opt.threads,
            pin_memory=True,
        )

    if opt.mode in {"test", "both"}:
        test_dataset = InsarDataset(
            root_dir=opt.testdata_dir,
            mode="test",
            noise_sigma_mean=0,
            noise_sigma_std=opt.noise_sigma_std,
            transform=test_transform,
            fixed_noise_dir=opt.fixed_noise_dir,
            num_noises=opt.noise_repeats,
            noise_mode=opt.noise_mode,
            return_prior=opt.prior_mode != "none",
            prior_window=opt.prior_window,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=opt.testBatchSize,
            shuffle=False,
            num_workers=opt.threads,
            pin_memory=True,
        )

    return train_loader, val_loader, test_loader


def build_model(device: torch.device, opt: Options) -> nn.Module:
    """Build model by type, with optional prior integration."""
    model_type = opt.model_type
    if model_type in SWINIR_VARIANTS:
        swinir_args = {**SWINIR_BASE_ARGS, **SWINIR_VARIANTS[model_type]}
        in_chans = 1 if opt.prior_mode != "input" else 2
        swinir_args["in_chans"] = in_chans
        swinir_args["prior_mode"] = opt.prior_mode
        model = SwinIR(**swinir_args)
        return model.to(device)
    if model_type in SWININSAR_VARIANTS:
        swin_args = {**SWININSAR_BASE_ARGS, **SWININSAR_VARIANTS[model_type]}
        in_chans = 1 if opt.prior_mode != "input" else 2
        swin_args["in_chans"] = in_chans
        swin_args["prior_mode"] = opt.prior_mode
        model = SwinInSAR(**swin_args)
        return model.to(device)
    elif model_type == "dncnn":
        if opt.prior_mode != "none":
            raise ValueError("DnCNN currently does not support circular prior integration")
        model = DnCNN(in_nc=1, out_nc=1, nc=64, nb=17, act_mode='L')
        return model.to(device)
    elif model_type == "monet":
        if opt.prior_mode != "none":
            raise ValueError("INSAR-MONet currently does not support circular prior integration")
        # 使用项目内的 INSAR-MONet 结构文件
        monet_dir = "/home/huangxiheng/vscode/swininsar/models"
        model_py = os.path.join(monet_dir, "INSAR-MONet.py")
        spec = importlib.util.spec_from_file_location("insar_monet_model", model_py)
        if spec is None or spec.loader is None:
            raise ImportError("Failed to load INSAR-MONet model.py")
        monet_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(monet_module)  # type: ignore
        INSAR_MONet = getattr(monet_module, "Net")
        model = INSAR_MONet()
        # 内置固定权重路径（用户给定的模型参数文件）
        default_monet_weights = "/home/huangxiheng/vscode/swininsar/benchmarkmodel/INSAR-MONet"
        if os.path.exists(default_monet_weights):
            state = torch.load(default_monet_weights, map_location=device)
            model.load_state_dict(state)
        return model.to(device)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def get_model_display_name(model_type: str) -> str:
    """Return a human-readable name for logging/saving."""
    mapping = {
        "swinir": "SwinIR",
        "swinir_light": "SwinIR_Light",
        "swinir_small": "SwinIR_Small",
        "swininsar_small": "SwinInSAR_Small",
        "dncnn": "DnCNN",
        "monet": "INSAR-MONet",
    }
    return mapping.get(model_type, model_type)


def build_scheduler(opt: Options, optimizer: AdamW, steps_per_epoch: int) -> LRScheduler | None:
    """Create the requested learning-rate scheduler."""
    if steps_per_epoch <= 0:
        raise ValueError("steps_per_epoch must be positive to build a scheduler")

    total_steps = max(steps_per_epoch * max(opt.nEpochs, 1), 1)

    if opt.scheduler == "onecycle":
        return OneCycleLR(
            optimizer,
            max_lr=opt.lr,
            steps_per_epoch=steps_per_epoch,
            epochs=opt.nEpochs,
            anneal_strategy="cos",
        )

    if opt.scheduler == "cosine":
        warmup_steps = int(total_steps * opt.cosine_warmup_frac)
        warmup_steps = min(warmup_steps, max(total_steps - 1, 0))
        decay_steps = max(total_steps - warmup_steps, 1)

        cosine = CosineAnnealingLR(
            optimizer,
            T_max=decay_steps,
            eta_min=opt.lr * opt.cosine_min_lr_ratio,
        )

        if warmup_steps > 0:
            warmup = LinearLR(
                optimizer,
                start_factor=min(max(opt.cosine_warmup_start, 1e-6), 1.0),
                end_factor=1.0,
                total_iters=warmup_steps,
            )
            return SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_steps])
        return cosine

    if opt.scheduler == "wsd":
        warmup_steps = int(total_steps * opt.wsd_warmup_frac)
        warmup_steps = min(warmup_steps, max(total_steps - 1, 0))
        remaining = max(total_steps - warmup_steps, 1)

        stable_steps = int(total_steps * opt.wsd_stable_frac)
        stable_steps = min(stable_steps, max(remaining - 1, 0))
        decay_steps = max(total_steps - warmup_steps - stable_steps, 1)

        schedulers = []
        milestones = []
        cumulative = 0

        if warmup_steps > 0:
            schedulers.append(
                LinearLR(
                    optimizer,
                    start_factor=min(max(opt.wsd_warmup_start, 1e-6), 1.0),
                    end_factor=1.0,
                    total_iters=warmup_steps,
                )
            )
            cumulative += warmup_steps
            milestones.append(cumulative)

        if stable_steps > 0:
            schedulers.append(
                ConstantLR(
                    optimizer,
                    factor=1.0,
                    total_iters=stable_steps,
                )
            )
            cumulative += stable_steps
            milestones.append(cumulative)

        decay_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=decay_steps,
            eta_min=opt.lr * opt.wsd_min_lr_ratio,
        )
        schedulers.append(decay_scheduler)

        if len(schedulers) == 1:
            return schedulers[0]

        return SequentialLR(optimizer, schedulers, milestones=milestones)

    return None


# -----------------------------------------------------------------------------
# Loss Function
# -----------------------------------------------------------------------------
class CustomLoss(nn.Module):
    """Wrap-aware, GT-consistency loss to avoid over-smoothing.

    Returns:
        total_loss,
        pixel_charbonnier,
        residue_ratio_abs (on outputs),
        phase_derivative_variance_abs (on outputs),
        pseudocoherence_abs (on outputs)
    """

    def __init__(
        self,
        k_val: int = 3,
        w_pix: float = 1.0,
        w_grad: float = 0.5,
        w_pseudo: float = 0.1,
        w_res: float = 0.1,
        w_spec: float = 0.0,
        spec_low: float = 0.15,
        spec_high: float = 0.5,
        use_pseudo_loss: bool = False,
        use_residue_loss: bool = False,
        pix_loss_type: str = "charb",
        huber_delta: float = 0.01,
        pix_wrap: bool = True,
    ) -> None:
        super().__init__()
        self.k_val = k_val
        self.w_pix = w_pix
        self.w_grad = w_grad
        self.w_pseudo = w_pseudo
        self.w_res = w_res
        self.w_spec = w_spec
        self.spec_low = spec_low
        self.spec_high = spec_high
        self.use_pseudo_loss = use_pseudo_loss
        self.use_residue_loss = use_residue_loss
        self.pix_loss_type = pix_loss_type
        self.huber_delta = huber_delta
        self.pix_wrap = pix_wrap

        # Fixed convolution modules for derivatives and local sums
        self.deriv_x = nn.Conv2d(1, 1, kernel_size=(1, 2), padding=(0, 0), bias=False)
        self.deriv_y = nn.Conv2d(1, 1, kernel_size=(2, 1), padding=(0, 0), bias=False)
        self.pc_conv = nn.Conv2d(1, 1, kernel_size=(k_val, k_val), padding=k_val // 2, bias=False)

        with torch.no_grad():
            self.deriv_x.weight.copy_(torch.tensor([[1, -1]], dtype=torch.float32).view(1, 1, 1, 2))
            self.deriv_y.weight.copy_(torch.tensor([[1], [-1]], dtype=torch.float32).view(1, 1, 2, 1))
            self.pc_conv.weight.fill_(1.0)

        for param in self.deriv_x.parameters():
            param.requires_grad = False
        for param in self.deriv_y.parameters():
            param.requires_grad = False
        for param in self.pc_conv.parameters():
            param.requires_grad = False

    @staticmethod
    def _wrap(x: torch.Tensor) -> torch.Tensor:
        return torch.angle(torch.exp(1j * x))

    @staticmethod
    def _charbonnier(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return torch.sqrt(x * x + eps)

    @staticmethod
    def _huber(x: torch.Tensor, delta: float) -> torch.Tensor:
        abs_x = x.abs()
        quad = 0.5 * (x * x)
        lin = delta * (abs_x - 0.5 * delta)
        return torch.where(abs_x <= delta, quad, lin)

    def forward(self, outputs: torch.Tensor, targets: torch.Tensor):
        # Ensure dtype match for internal fixed convs
        dtype = outputs.dtype
        self.deriv_x.weight.data = self.deriv_x.weight.data.to(dtype=dtype)
        self.deriv_y.weight.data = self.deriv_y.weight.data.to(dtype=dtype)
        self.pc_conv.weight.data = self.pc_conv.weight.data.to(dtype=dtype)

        # 1) Pixel-level loss (可选是否缠绕)
        diff_raw = outputs - targets
        phase_diff = self._wrap(diff_raw) if self.pix_wrap else diff_raw
        if self.pix_loss_type == "charb":
            pixel = self._charbonnier(phase_diff).mean()
        elif self.pix_loss_type == "l1":
            pixel = phase_diff.abs().mean()
        elif self.pix_loss_type == "l2":
            pixel = (phase_diff * phase_diff).mean()
        elif self.pix_loss_type == "huber":
            pixel = self._huber(phase_diff, self.huber_delta).mean()
        else:
            # fallback to Charbonnier
            pixel = self._charbonnier(phase_diff).mean()

        # 2) Gradient consistency (x and y)
        dx_o = self._wrap(self.deriv_x(outputs) - self.deriv_x(targets))
        dy_o = self._wrap(self.deriv_y(outputs) - self.deriv_y(targets))
        grad = (self._charbonnier(dx_o).mean() + self._charbonnier(dy_o).mean())

        # 3) Pseudocoherence consistency (local coherence gap)
        sin_o = torch.sin(outputs)
        cos_o = torch.cos(outputs)
        sin_t = torch.sin(targets)
        cos_t = torch.cos(targets)
        sin_sum_o = self.pc_conv(sin_o)
        cos_sum_o = self.pc_conv(cos_o)
        sin_sum_t = self.pc_conv(sin_t)
        cos_sum_t = self.pc_conv(cos_t)
        pseudo_o = torch.sqrt(sin_sum_o ** 2 + cos_sum_o ** 2) / (self.k_val ** 2)
        pseudo_t = torch.sqrt(sin_sum_t ** 2 + cos_sum_t ** 2) / (self.k_val ** 2)
        pseudo_gap = (pseudo_o - pseudo_t).abs().mean()

        # 4) Residue map consistency (difference of residue maps)
        res_map_o = self._residue_map(outputs)
        res_map_t = self._residue_map(targets)
        res_gap = (res_map_o - res_map_t).abs().mean()

        # 5) Spectral band amplitude preservation (high-frequency details)
        spec_loss = torch.tensor(0.0, device=outputs.device, dtype=outputs.dtype)
        if self.w_spec > 0:
            spec_loss = self._spectral_band_l1(outputs, targets, self.spec_low, self.spec_high)

        total_loss = (
            self.w_pix * pixel
            + self.w_grad * grad
            + (self.w_pseudo * pseudo_gap if self.use_pseudo_loss else 0.0)
            + (self.w_res * res_gap if self.use_residue_loss else 0.0)
            + self.w_spec * spec_loss
        )

        # Absolute metrics for reporting
        pd_abs = self._phase_derivative_variance(outputs)
        pseudo_abs = self._pseudocoherence(outputs)
        res_abs = self._residue_ratio(outputs)

        # Keep return order compatible with existing logging
        return total_loss, pixel, res_abs, pd_abs, pseudo_abs

    # ------------------------------------------------------------------
    # Metric helpers
    # ------------------------------------------------------------------
    def _phase_derivative_variance(self, img: torch.Tensor) -> torch.Tensor:
        """Average phase derivative variance over batch."""
        x = img
        # Convs are registered submodules; ensure they match input dtype
        self.deriv_x.weight.data = self.deriv_x.weight.data.to(dtype=x.dtype)
        self.deriv_y.weight.data = self.deriv_y.weight.data.to(dtype=x.dtype)
        delta_x = self.deriv_x(x)
        delta_y = self.deriv_y(x)
        # Align shapes to common valid region (H-1, W-1)
        min_h = min(delta_x.shape[2], delta_y.shape[2])
        min_w = min(delta_x.shape[3], delta_y.shape[3])
        if delta_x.shape[2] != min_h or delta_x.shape[3] != min_w:
            delta_x = delta_x[:, :, :min_h, :min_w]
        if delta_y.shape[2] != min_h or delta_y.shape[3] != min_w:
            delta_y = delta_y[:, :, :min_h, :min_w]
        delta_x = torch.angle(torch.exp(1j * delta_x))
        delta_y = torch.angle(torch.exp(1j * delta_y))
        mean_dx = delta_x.mean(dim=(2, 3), keepdim=True)
        mean_dy = delta_y.mean(dim=(2, 3), keepdim=True)
        var_x = (delta_x - mean_dx) ** 2
        var_y = (delta_y - mean_dy) ** 2
        pd = torch.sqrt((var_x + var_y).mean(dim=(2, 3)))
        return pd.mean()

    def _pseudocoherence(self, img: torch.Tensor) -> torch.Tensor:
        """Average pseudocoherence over batch."""
        x = img
        # Match dtype
        self.pc_conv.weight.data = self.pc_conv.weight.data.to(dtype=x.dtype)
        sin_sum = self.pc_conv(torch.sin(x))
        cos_sum = self.pc_conv(torch.cos(x))
        pseudo = torch.sqrt(sin_sum**2 + cos_sum**2) / (self.k_val ** 2)
        return pseudo.mean()

    def _residue_ratio(self, img: torch.Tensor) -> torch.Tensor:
        """Average residue count normalized by pixel count."""
        phase = img.squeeze(1)
        delta1 = torch.angle(torch.exp(1j * (phase[:, :-1, 1:] - phase[:, :-1, :-1])))
        delta2 = torch.angle(torch.exp(1j * (phase[:, 1:, 1:] - phase[:, :-1, 1:])))
        delta3 = torch.angle(torch.exp(1j * (phase[:, 1:, :-1] - phase[:, 1:, 1:])))
        delta4 = torch.angle(torch.exp(1j * (phase[:, :-1, :-1] - phase[:, 1:, :-1])))
        c = delta1 + delta2 + delta3 + delta4
        c = torch.where(c.abs() < 1e-6, torch.zeros_like(c), c)
        counts = (c != 0).float().sum(dim=(1, 2))
        num_pixels = phase.shape[1] * phase.shape[2]
        return (counts / num_pixels).mean()

    def _residue_map(self, img: torch.Tensor) -> torch.Tensor:
        """Binary residue map per pixel (valid interior), float in {0,1}."""
        phase = img.squeeze(1)
        delta1 = torch.angle(torch.exp(1j * (phase[:, :-1, 1:] - phase[:, :-1, :-1])))
        delta2 = torch.angle(torch.exp(1j * (phase[:, 1:, 1:] - phase[:, :-1, 1:])))
        delta3 = torch.angle(torch.exp(1j * (phase[:, 1:, :-1] - phase[:, 1:, 1:])))
        delta4 = torch.angle(torch.exp(1j * (phase[:, :-1, :-1] - phase[:, 1:, :-1])))
        c = delta1 + delta2 + delta3 + delta4
        c = torch.where(c.abs() < 1e-6, torch.zeros_like(c), c)
        return (c != 0).float()

    def _spectral_band_l1(
        self,
        out: torch.Tensor,
        tgt: torch.Tensor,
        low: float,
        high: float,
    ) -> torch.Tensor:
        """L1 difference of amplitude spectra within a radial band (phase-periodic).

        Computes spectra over complex fields ``exp(i * phase)`` to avoid
        value-range drift (±2π ambiguity) affecting the loss.

        Args:
            out, tgt: (B,1,H,W) phase tensors
            low, high: fractions in [0, 0.5], relative to Nyquist
        """
        B, C, H, W = out.shape
        # Centered FFT amplitude over complex unit circle representation
        def amp_complex(phase: torch.Tensor) -> torch.Tensor:
            comp = torch.exp(1j * phase.squeeze(1))  # (B,H,W) complex64/complex128
            X = torch.fft.fftshift(torch.fft.fft2(comp, norm="ortho"), dim=(-2, -1))
            return X.abs().real  # amplitude is real-valued

        A_o = amp_complex(out)
        A_t = amp_complex(tgt)

        # Radial mask
        fy = torch.fft.fftfreq(H, d=1.0).to(out.device)
        fx = torch.fft.fftfreq(W, d=1.0).to(out.device)
        FY, FX = torch.meshgrid(fy, fx, indexing="ij")
        R = torch.sqrt(FY**2 + FX**2)
        # Nyquist corresponds to 0.5 in torch.fft.fftfreq units
        mask = (R >= low) & (R <= high)
        mask = mask.to(out.dtype)

        # Broadcast mask to batch
        diff = (A_o - A_t).abs() * mask
        # Normalize by number of masked elements to make scale invariant
        denom = mask.sum().clamp_min(1.0)
        return diff.sum(dim=(1, 2)).mean() / denom



# -----------------------------------------------------------------------------
# Training and Evaluation Routines
# -----------------------------------------------------------------------------
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: CustomLoss,
    optimizer: AdamW,
    scheduler: LRScheduler | None,
    scaler: GradScaler,
    device: torch.device,
    prior_mode: str = "none",
) -> dict:
    model.train()
    total = {"loss": 0.0, "mse": 0.0, "res": 0.0, "pd": 0.0, "pseudo": 0.0}
    for batch in tqdm(loader, desc="Training", leave=False):
        if isinstance(batch, (list, tuple)):
            if len(batch) == 3:
                clean, noisy, prior = batch
            elif len(batch) == 2:
                clean, noisy = batch
                prior = None
            else:
                raise ValueError("Unexpected number of elements in batch")
        else:
            raise ValueError("DataLoader must return tuple/list")

        clean = clean.to(device)
        noisy = noisy.to(device)
        prior_tensor = prior.to(device) if prior is not None else None
        if prior_mode != "none" and prior_tensor is None:
            raise ValueError(f"Prior mode '{prior_mode}' requires prior tensor from dataloader")
        optimizer.zero_grad()
        with autocast(device_type="cuda", dtype=torch.float16):
            if prior_mode == "input":
                model_input = torch.cat([noisy, prior_tensor], dim=1)
                outputs = model(model_input)
            elif prior_mode == "feature":
                outputs = model(noisy, prior=prior_tensor)
            else:
                outputs = model(noisy)
            loss, mse, res, pd, pseudo = criterion(outputs, clean)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()
        total["loss"] += loss.item()
        total["mse"] += mse.item()
        total["res"] += res.item()
        total["pd"] += pd.item()
        total["pseudo"] += pseudo.item()
    num = len(loader)
    return {k: v / num for k, v in total.items()}


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: CustomLoss,
    device: torch.device,
    limit: int | None = None,
    save_n: int = 0,
    save_dir: str | None = None,
    model_name: str | None = None,
    filename_prefix: str | None = None,
    prior_mode: str = "none",
) -> dict:
    model.eval()
    total = {
        "loss": 0.0,
        "mse": 0.0,
        "res": 0.0,
        "pd": 0.0,
        "pseudo": 0.0,
        "psnr": 0.0,
        "ssim": 0.0,
        "rmse": 0.0,
    }
    total_count = 0
    saved_count = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            if isinstance(batch, (list, tuple)):
                if len(batch) == 3:
                    clean, noisy, prior = batch
                elif len(batch) == 2:
                    clean, noisy = batch
                    prior = None
                else:
                    raise ValueError("Unexpected number of elements in batch")
            else:
                raise ValueError("DataLoader must return tuple/list")

            clean = clean.to(device)
            noisy = noisy.to(device)
            prior_tensor = prior.to(device) if prior is not None else None
            if prior_mode != "none" and prior_tensor is None:
                raise ValueError(f"Prior mode '{prior_mode}' requires prior tensor from dataloader")

            if prior_mode == "input":
                model_input = torch.cat([noisy, prior_tensor], dim=1)
                outputs = model(model_input)
            elif prior_mode == "feature":
                outputs = model(noisy, prior=prior_tensor)
            else:
                outputs = model(noisy)
            outputs_wrapped = torch.atan2(torch.sin(outputs), torch.cos(outputs))
            loss, mse, res, pd, pseudo = criterion(outputs, clean)
            bsz = clean.size(0)
            total_count += bsz
            total["loss"] += loss.item() * bsz
            total["mse"] += mse.item() * bsz
            total["res"] += res.item() * bsz
            total["pd"] += pd.item() * bsz
            total["pseudo"] += pseudo.item() * bsz

            # Per-image perceptual metrics for reporting
            for b in range(bsz):
                clean_np = clean[b, 0].detach().cpu().numpy()
                out_np = outputs_wrapped[b, 0].detach().cpu().numpy()
                data_range = 2 * math.pi
                total["psnr"] += metrics.peak_signal_noise_ratio(clean_np, out_np, data_range=data_range)
                total["ssim"] += metrics.structural_similarity(clean_np, out_np, data_range=data_range)
                diff_wrap = np.angle(np.exp(1j * (clean_np - out_np)))
                total["rmse"] += np.sqrt(np.mean(diff_wrap ** 2))

            # Optionally save a few validation samples per epoch
            if save_n and save_dir is not None and saved_count < save_n:
                # Save up to save_n images from this batch
                for b in range(bsz):
                    if saved_count >= save_n:
                        break
                    from models.utils import save_image_comparison  # local import to avoid circulars
                    save_image_comparison(
                        clean[b:b+1], noisy[b:b+1], outputs_wrapped[b:b+1],
                        saved_count,
                        model_name or "Model",
                        save_dir,
                        append_model=False,
                        name_prefix=(filename_prefix or ""),
                    )
                    saved_count += 1
            if limit is not None and total_count >= limit:
                break
    return {k: (v / max(total_count, 1)) for k, v in total.items()}


def test(
    model: nn.Module,
    loader: DataLoader,
    criterion: CustomLoss,
    device: torch.device,
    opt: Options,
    writer: SummaryWriter | None = None,
) -> None:
    model.eval()
    start_time = time.time()
    total_loss = total_psnr = total_ssim = 0.0
    total_rmse = total_pd = total_pseudo = total_res = 0.0
    total_count = 0
    saved_count = 0
    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, desc="Testing", unit="batch")):
            if isinstance(batch, (list, tuple)):
                if len(batch) == 3:
                    clean, noisy, prior = batch
                elif len(batch) == 2:
                    clean, noisy = batch
                    prior = None
                else:
                    raise ValueError("Unexpected number of elements in batch")
            else:
                raise ValueError("DataLoader must return tuple/list")

            clean = clean.to(device)
            noisy = noisy.to(device)
            prior_tensor = prior.to(device) if prior is not None else None
            if opt.prior_mode != "none" and prior_tensor is None:
                raise ValueError(f"Prior mode '{opt.prior_mode}' requires prior tensor from dataloader")

            if opt.tta:
                outputs = tta_infer(model, noisy, prior_tensor, opt.prior_mode)
            else:
                if opt.prior_mode == "input":
                    model_input = torch.cat([noisy, prior_tensor], dim=1)
                    outputs = model(model_input)
                elif opt.prior_mode == "feature":
                    outputs = model(noisy, prior=prior_tensor)
                else:
                    outputs = model(noisy)
            loss, _, res_t, pd_t, pseudo_t = criterion(outputs, clean)

            bsz = clean.size(0)
            total_count += bsz
            total_loss += loss.item() * bsz
            # Absolute metrics from criterion are batch-averaged; weight by batch size
            total_pd += pd_t.item() * bsz
            total_pseudo += pseudo_t.item() * bsz
            total_res += res_t.item() * bsz

            # Per-sample PSNR/SSIM/RMSE (wrap-aware)
            # Wrap outputs to principal value for metrics/visualization
            outputs_wrapped = torch.atan2(torch.sin(outputs), torch.cos(outputs))

            for b in range(bsz):
                clean_np = clean[b, 0].cpu().numpy()
                out_np = outputs_wrapped[b, 0].cpu().numpy()
                data_range = 2 * math.pi
                total_psnr += metrics.peak_signal_noise_ratio(clean_np, out_np, data_range=data_range)
                total_ssim += metrics.structural_similarity(clean_np, out_np, data_range=data_range)
                diff_wrap = np.angle(np.exp(1j * (clean_np - out_np)))
                total_rmse += np.sqrt(np.mean(diff_wrap ** 2))

                if saved_count < 10:
                    model_name_for_save = get_model_display_name(opt.model_type)
                    result_base = getattr(opt, "model_dir_run", opt.model_dir)
                    # 直接将 run 目录传给保存函数，避免再次拼接模型名
                    save_image_comparison(
                        clean[b:b+1], noisy[b:b+1], outputs_wrapped[b:b+1],
                        saved_count, model_name_for_save, result_base,
                        append_model=False,
                    )
                    saved_count += 1

    # Averages per image
    avg_loss = total_loss / max(total_count, 1)
    avg_psnr = total_psnr / max(total_count, 1)
    avg_ssim = total_ssim / max(total_count, 1)
    avg_rmse = total_rmse / max(total_count, 1)
    avg_pd = total_pd / max(total_count, 1)
    avg_pseudo = total_pseudo / max(total_count, 1)
    avg_res = total_res / max(total_count, 1)

    elapsed = time.time() - start_time
    avg_time = elapsed / max(total_count, 1)

    if writer is not None:
        global_step = getattr(opt, "epochs_completed", opt.nEpochs)
        writer.add_scalar("Test/Loss", avg_loss, global_step)
        writer.add_scalar("Test/PSNR", avg_psnr, global_step)
        writer.add_scalar("Test/SSIM", avg_ssim, global_step)
        writer.add_scalar("Test/RMSE", avg_rmse, global_step)
        writer.add_scalar("Test/PD", avg_pd, global_step)
        writer.add_scalar("Test/Pseudo", avg_pseudo, global_step)
        writer.add_scalar("Test/Res", avg_res, global_step)

    print("\n===== Test Metrics =====")
    print(
        f"Loss: {avg_loss:.4f}, PSNR: {avg_psnr:.2f}, SSIM: {avg_ssim:.4f}, RMSE: {avg_rmse:.4f}"
    )
    print(
        f"PhaseDerivVar: {avg_pd:.4f}, Pseudocoherence: {avg_pseudo:.4f}, ResidueCount: {avg_res:.4f}"
    )
    print(f"Average inference time: {avg_time:.4f}s")


def _apply_aug(x: torch.Tensor, k: int) -> torch.Tensor:
    """Apply one of 8 D4 transforms by index k in [0..7]."""
    # k: 0..3 rotations, optionally followed by horizontal flip (k>=4)
    rot = k % 4
    out = torch.rot90(x, rot, dims=(-2, -1))
    if k >= 4:
        out = torch.flip(out, dims=(-1,))
    return out


def _invert_aug(x: torch.Tensor, k: int) -> torch.Tensor:
    """Invert D4 transform by index k."""
    # Inverse of horizontal flip is itself
    if k >= 4:
        x = torch.flip(x, dims=(-1,))
    rot = (- (k % 4)) % 4
    x = torch.rot90(x, rot, dims=(-2, -1))
    return x


@torch.no_grad()
def tta_infer(
    model: nn.Module,
    x: torch.Tensor,
    prior: torch.Tensor | None = None,
    prior_mode: str = "none",
) -> torch.Tensor:
    """8-way TTA with unit-circle averaging for wrapped phase.

    Args:
        x: (B,1,H,W)
    Returns:
        (B,1,H,W) averaged prediction
    """
    preds_sin = []
    preds_cos = []
    for k in range(8):
        xa = _apply_aug(x, k)
        if prior_mode == "input":
            if prior is None:
                raise ValueError("Prior tensor required for input fusion during TTA")
            pa = _apply_aug(prior, k)
            ya = model(torch.cat([xa, pa], dim=1))
        elif prior_mode == "feature":
            if prior is None:
                raise ValueError("Prior tensor required for feature fusion during TTA")
            pa = _apply_aug(prior, k)
            ya = model(xa, prior=pa)
        else:
            ya = model(xa)
        ya = _invert_aug(ya, k)
        preds_sin.append(torch.sin(ya))
        preds_cos.append(torch.cos(ya))

    mean_sin = torch.stack(preds_sin, dim=0).mean(dim=0)
    mean_cos = torch.stack(preds_cos, dim=0).mean(dim=0)
    y = torch.atan2(mean_sin, mean_cos)
    return y


# -----------------------------------------------------------------------------
# Main entry point
# -----------------------------------------------------------------------------
def main() -> None:
    opt = parse_args()
    # Global seeding for reproducibility
    torch.manual_seed(opt.seed)
    np.random.seed(opt.seed)
    random.seed(opt.seed)

    original_stdout = sys.stdout
    original_stderr = sys.stderr
    log_fp = None

    # Allow explicit GPU selection via CLI; otherwise pick the most free GPU
    selected_device = opt.gpu if getattr(opt, "gpu", None) is not None else get_free_gpu()
    device = torch.device(
        f"cuda:{selected_device}" if torch.cuda.is_available() else "cpu"
    )
    model = build_model(device, opt)

    train_loader, val_loader, test_loader = create_dataloaders(opt)

    # Determinism controls (may reduce speed)
    if opt.deterministic:
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except Exception:
            pass

    # For MONet we still use the same evaluation losses; they operate on phase tensors
    criterion = CustomLoss(
        k_val=opt.k_val,
        w_pix=opt.w_pix,
        w_grad=opt.w_grad,
        w_pseudo=opt.w_pseudo,
        w_res=opt.w_res,
        w_spec=opt.w_spec,
        spec_low=opt.spec_low,
        spec_high=opt.spec_high,
        use_pseudo_loss=opt.use_pseudo_loss,
        use_residue_loss=opt.use_residue_loss,
        pix_loss_type=opt.pix_loss_type,
        huber_delta=opt.huber_delta,
        pix_wrap=opt.pix_wrap,
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=opt.lr, weight_decay=opt.weight_decay)
    steps_per_epoch = len(train_loader) if train_loader is not None else 1
    scheduler = build_scheduler(opt, optimizer, steps_per_epoch)
    scaler = GradScaler()
    default_model_name = get_model_display_name(opt.model_type)
    if opt.model_alias:
        run_name = opt.model_alias
    else:
        # Auto-generate a daily alias like SwinIR_9.9, and suffix v2, v3 if exists
        today = time.localtime()
        date_label = f"{today.tm_mon}.{today.tm_mday}"
        base_alias = f"{default_model_name}_{date_label}"
        candidate = base_alias
        base_path = os.path.join(opt.model_dir, candidate)
        v = 2
        while os.path.exists(base_path):
            candidate = f"{base_alias}v{v}"
            base_path = os.path.join(opt.model_dir, candidate)
            v += 1
        run_name = candidate
    # Avoid TensorBoard runs being overwritten: create unique subdir per run
    ts = time.strftime("%Y%m%d-%H%M%S")
    cfg_tag = (
        f"bs{opt.batchSize}_lr{opt.lr:g}_w{opt.w_pix:g}-{opt.w_grad:g}-{opt.w_pseudo:g}-{opt.w_res:g}-{opt.w_spec:g}"
        f"_k{opt.k_val}_nm{opt.noise_mode}_ns{opt.noise_sigma_std:g}_seed{opt.seed}"
        f"_pix{opt.pix_loss_type}"
    )
    if opt.pix_loss_type == "huber":
        cfg_tag += f"_hd{opt.huber_delta:g}"
    cfg_tag += f"_wrap{int(opt.pix_wrap)}"
    cfg_tag += f"_prior{opt.prior_mode}"
    if opt.prior_mode != "none":
        cfg_tag += f"_pw{opt.prior_window}"
    run_dir = os.path.join("runs", run_name, f"{ts}_{cfg_tag}")
    os.makedirs(run_dir, exist_ok=True)
    writer = SummaryWriter(run_dir)
    # 按模型名分目录存放权重，避免不同模型互相覆盖 + 进一步区分每次运行
    ckpt_dir = os.path.join(opt.model_dir, run_name)
    ckpt_run_dir = os.path.join(ckpt_dir, f"{ts}_{cfg_tag}")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(ckpt_run_dir, exist_ok=True)
    log_file = os.path.join(ckpt_run_dir, "terminal.log")
    log_fp = open(log_file, "a", buffering=1)
    sys.stdout = TeeStream(original_stdout, log_fp)
    sys.stderr = TeeStream(original_stderr, log_fp)
    print(f"Using LR scheduler: {opt.scheduler}")
    print(f"Circular prior mode: {opt.prior_mode}")
    print(f"本次模型目录名: {run_name}")
    print(f"TensorBoard logdir: {run_dir}")
    print(f"Checkpoint dir (base): {ckpt_dir}")
    print(f"Checkpoint dir (run):  {ckpt_run_dir}")
    print(f"Terminal output is being logged to: {log_file}")

    best_val = float("inf")
    no_improve = 0
    setattr(opt, "epochs_completed", 0)
    loaded_weights = False
    loaded_from_path: str | None = None

    if opt.mode in {"train", "both"}:
        # 恢复策略：优先使用 --resume_from；否则仅当 --resume 指定时，才从默认 best_model 恢复
        if opt.resume_from:
            rp = opt.resume_from
            if os.path.exists(rp):
                try:
                    state = torch.load(rp, map_location=device)
                    model.load_state_dict(state, strict=False)
                    print(f"Resumed weights from explicit path: {rp}")
                    loaded_weights = True
                    loaded_from_path = rp
                except Exception as e:
                    print(f"Warning: failed to resume from --resume_from: {e}")
            else:
                print(f"Warning: --resume_from not found: {rp}")
        elif opt.resume:
            resume_path = os.path.join(ckpt_dir, "best_model.pth")
            if os.path.exists(resume_path):
                try:
                    state = torch.load(resume_path, map_location=device)
                    model.load_state_dict(state, strict=False)
                    print(f"Resumed weights from: {resume_path}")
                    loaded_weights = True
                    loaded_from_path = resume_path
                except Exception as e:
                    print(f"Warning: failed to resume weights: {e}")
            else:
                print("Resume requested but no best_model.pth found; starting fresh.")
        else:
            print("Start fresh: no resume requested.")
        epochs_completed = 0
        for epoch in range(opt.nEpochs):
            # Per-epoch seed ensures data changes yet stays reproducible
            epoch_seed = opt.seed + epoch
            if hasattr(train_loader.dataset, "refresh_epoch_noise"):
                train_loader.dataset.refresh_epoch_noise(seed=epoch_seed)

            # Recreate train loader with epoch-seeded RNG so shuffling is reproducible per epoch
            g = torch.Generator()
            g.manual_seed(epoch_seed)

            def _seed_worker(worker_id: int):
                worker_seed = epoch_seed + worker_id
                np.random.seed(worker_seed)
                random.seed(worker_seed)

            train_loader = DataLoader(
                train_loader.dataset,
                batch_size=opt.batchSize,
                shuffle=True,
                num_workers=opt.threads,
                pin_memory=True,
                prefetch_factor=2,
                generator=g,
                worker_init_fn=_seed_worker,
            )
            train_metrics = train_one_epoch(
                model, train_loader, criterion, optimizer, scheduler, scaler, device, opt.prior_mode
            )
            epochs_completed = epoch + 1
            # Conditional evaluation to speed up iteration
            do_eval = ((epoch + 1) % opt.eval_interval == 0)
            if do_eval:
                limit = opt.val_limit if opt.val_limit and opt.val_limit > 0 else None
                # Save N wrapped validation images per evaluated epoch (configurable)
                model_name_for_save = get_model_display_name(opt.model_type)
                if opt.val_save_n and opt.val_save_n > 0:
                    # Save directly into the run's checkpoint directory by default (same place as weights/test)
                    base_dir = opt.val_save_dir if opt.val_save_dir else ckpt_run_dir
                    os.makedirs(base_dir, exist_ok=True)
                    val_save_dir = base_dir
                    save_n = opt.val_save_n
                    fname_prefix = f"val_e{epoch+1}_"
                else:
                    val_save_dir = None
                    save_n = 0
                    fname_prefix = None
                val_metrics = evaluate(
                    model,
                    val_loader,
                    criterion,
                    device,
                    limit,
                    save_n=save_n,
                    save_dir=val_save_dir,
                    model_name=model_name_for_save,
                    filename_prefix=fname_prefix,
                    prior_mode=opt.prior_mode,
                )
            else:
                val_metrics = None

            # Scalars: total loss
            writer.add_scalar("Loss/train", train_metrics["loss"], epoch)
            if val_metrics is not None:
                writer.add_scalar("Loss/val", val_metrics["loss"], epoch)
            # Scalars: loss components
            writer.add_scalar("MSE/train", train_metrics["mse"], epoch)
            writer.add_scalar("PD/train", train_metrics["pd"], epoch)
            writer.add_scalar("Pseudo/train", train_metrics["pseudo"], epoch)
            writer.add_scalar("Res/train", train_metrics["res"], epoch)
            if val_metrics is not None:
                writer.add_scalar("MSE/val", val_metrics["mse"], epoch)
                writer.add_scalar("PD/val", val_metrics["pd"], epoch)
                writer.add_scalar("Pseudo/val", val_metrics["pseudo"], epoch)
                writer.add_scalar("Res/val", val_metrics["res"], epoch)
                writer.add_scalar("PSNR/val", val_metrics["psnr"], epoch)
                writer.add_scalar("SSIM/val", val_metrics["ssim"], epoch)
                writer.add_scalar("RMSE/val", val_metrics["rmse"], epoch)
            # Track the learning rate being used at the end of this epoch
            current_lr = optimizer.param_groups[0]["lr"]
            writer.add_scalar("LR/epoch", current_lr, epoch)
            # Console print with detailed breakdown
            if val_metrics is not None:
                print(
                    (
                        f"Epoch {epoch+1}/{opt.nEpochs} \n"
                        f"Train: Loss {train_metrics['loss']:.4f}, MSE {train_metrics['mse']:.4f}, PD {train_metrics['pd']:.4f}, "
                        f"Pseudo {train_metrics['pseudo']:.4f}, Res {train_metrics['res']:.4f} \n"
                        f"Val: Loss {val_metrics['loss']:.4f}, MSE {val_metrics['mse']:.4f}, PD {val_metrics['pd']:.4f}, "
                        f"Pseudo {val_metrics['pseudo']:.4f}, Res {val_metrics['res']:.4f}, "
                        f"PSNR {val_metrics['psnr']:.2f}, SSIM {val_metrics['ssim']:.4f}, RMSE {val_metrics['rmse']:.4f}"
                    )
                )
            else:
                print(
                    (
                        f"Epoch {epoch+1}/{opt.nEpochs} \n"
                        f"Train: Loss {train_metrics['loss']:.4f}, MSE {train_metrics['mse']:.4f}, PD {train_metrics['pd']:.4f}, "
                        f"Pseudo {train_metrics['pseudo']:.4f}, Res {train_metrics['res']:.4f} \n"
                        f"Val: skipped (eval_interval={opt.eval_interval})"
                    )
                )

            if val_metrics is not None:
                if val_metrics["loss"] < best_val:
                    best_val = val_metrics["loss"]
                    # 保存到基目录（用于继续训练）
                    torch.save(model.state_dict(), os.path.join(ckpt_dir, "best_model.pth"))
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= opt.early_stop_patience:
                        print("Early stopping triggered")
                        break

            # 保存当前轮次的权重快照（保存在 run 目录下）
            epoch_ckpt_path = os.path.join(ckpt_run_dir, f"epoch{epoch+1:03d}.pth")
            torch.save(model.state_dict(), epoch_ckpt_path)

        setattr(opt, "epochs_completed", epochs_completed)

    if opt.mode == "both":
        # Re-evaluate using the best checkpoint saved during training
        loaded_weights = False
        loaded_from_path = None

    if opt.mode in {"test", "both"}:
        if opt.mode == "test" and opt.resume_from and not loaded_weights:
            rp = opt.resume_from
            if os.path.exists(rp):
                try:
                    state = torch.load(rp, map_location=device)
                    model.load_state_dict(state, strict=False)
                    print(f"Loaded test weights from explicit path: {rp}")
                    loaded_weights = True
                    loaded_from_path = rp
                except Exception as e:
                    print(f"Warning: failed to load --resume_from during test: {e}")
            else:
                print(f"Warning: --resume_from not found during test: {rp}")

        best_model_path = os.path.join(ckpt_dir, "best_model.pth")
        if not loaded_weights and os.path.exists(best_model_path):
            try:
                model.load_state_dict(torch.load(best_model_path, map_location=device))
                print(f"Loaded weights from best_model.pth: {best_model_path}")
                loaded_weights = True
                loaded_from_path = best_model_path
            except Exception as e:
                print(f"Warning: failed to load best_model.pth: {e}")
        elif not loaded_weights:
            print("Warning: No weights were loaded before testing; proceeding with random initialization.")

        if loaded_from_path is not None:
            print(f"Testing with weights from: {loaded_from_path}")

        # 将本次运行的保存目录传递给测试阶段保存图像
        setattr(opt, "model_dir_run", ckpt_run_dir)
        test(model, test_loader, criterion, device, opt, writer)

    writer.close()
    if log_fp is not None:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_fp.close()


if __name__ == "__main__":
    main()
