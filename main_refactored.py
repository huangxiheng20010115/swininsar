from __future__ import annotations

import argparse
import math
import os
import time
import warnings
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from dataset.dataset import InsarDataset, train_transform, test_transform
from models.network_swinir import SwinIR
from models.utils import save_image_comparison
from tools import (
    calculate_phase_derivative_variance,
    calculate_pseudocoherence,
    compute_residue_points,
)

import pynvml

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# -----------------------------------------------------------------------------
# Configuration dataclass
# -----------------------------------------------------------------------------
@dataclass
class Options:
    mode: str = "train"
    traindata_dir: str = "data/clean/train"
    valdata_dir: str = "data/clean/val"
    testdata_dir: str = "data/clean/test"
    threads: int = 8
    batchSize: int = 8
    testBatchSize: int = 1
    valBatchSize: int = 1
    nEpochs: int = 20
    lr: float = 1e-3
    seed: int = 123
    save_interval: int = 1
    model_dir: str = "savemodel"
    early_stop_patience: int = 10
    fixed_noise_dir: str = "fixed_noises_o"
    noise_repeats: int = 3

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
    parser.add_argument("--seed", type=int, default=Options.seed)
    parser.add_argument("--save_interval", type=int, default=Options.save_interval)
    parser.add_argument("--model_dir", type=str, default=Options.model_dir)
    parser.add_argument("--early_stop_patience", type=int, default=Options.early_stop_patience)
    parser.add_argument("--fixed_noise_dir", type=str, default=Options.fixed_noise_dir)
    parser.add_argument("--noise_repeats", type=int, default=Options.noise_repeats)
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
            noise_sigma_std=1,

            transform=train_transform,
            num_noises=opt.noise_repeats,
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
            noise_sigma_std=1,
            transform=test_transform,
            fixed_noise_dir=opt.fixed_noise_dir,
            num_noises=opt.noise_repeats,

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
            noise_sigma_std=1,
            transform=test_transform,
            fixed_noise_dir=opt.fixed_noise_dir,
            num_noises=opt.noise_repeats,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=opt.testBatchSize,
            shuffle=False,
            num_workers=opt.threads,
            pin_memory=True,
        )

    return train_loader, val_loader, test_loader


def build_model(device: torch.device) -> nn.Module:
    """Instantiate the original SwinIR model."""
    model = SwinIR(
        upscale=1,
        in_chans=1,
        img_size=64,
        window_size=8,
        img_range=1,
        depths=[6, 6, 6, 6],
        embed_dim=48,
        num_heads=[6, 6, 6, 6],
        mlp_ratio=2,
        upsampler="",
        resi_connection="1conv",
        use_checkpoint=True,
    )
    return model.to(device)


# -----------------------------------------------------------------------------
# Loss Function
# -----------------------------------------------------------------------------
class CustomLoss(nn.Module):
    """Composite loss combining several phase-based metrics."""

    def __init__(
        self,
        k_val: int = 3,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 1.0,
        delta: float = 1.0,
    ) -> None:
        super().__init__()
        self.k_val = k_val
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta

        # Convolution kernels pre-registered for efficiency
        kernel_x = torch.tensor([[1, -1]], dtype=torch.float32).view(1, 1, 1, 2)
        kernel_y = torch.tensor([[1], [-1]], dtype=torch.float32).view(1, 1, 2, 1)
        pc_kernel = torch.ones((1, 1, k_val, k_val), dtype=torch.float32)
        self.register_buffer("kernel_x", kernel_x)
        self.register_buffer("kernel_y", kernel_y)
        self.register_buffer("pc_kernel", pc_kernel)


    def forward(self, outputs: torch.Tensor, targets: torch.Tensor):
        phase_diff = torch.angle(torch.exp(1j * (outputs - targets)))
        mse_loss = torch.mean(phase_diff ** 2)

        pd_loss = self._phase_derivative_variance(outputs)
        pseudo_loss = self._pseudocoherence(outputs)
        res_loss = self._residue_ratio(outputs)

        total_loss = (
            self.alpha * mse_loss
            + self.beta * pd_loss
            + self.gamma * (1 - pseudo_loss)
            + self.delta * res_loss
        )

        return total_loss, mse_loss, res_loss, pd_loss, pseudo_loss

    # ------------------------------------------------------------------
    # Metric helpers
    # ------------------------------------------------------------------
    def _phase_derivative_variance(self, img: torch.Tensor) -> torch.Tensor:
        """Average phase derivative variance over batch."""
        x = img
        delta_x = F.conv2d(x, self.kernel_x, padding=(0, 1))
        delta_y = F.conv2d(x, self.kernel_y, padding=(1, 0))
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
        sin_sum = F.conv2d(torch.sin(x), self.pc_kernel, padding=self.k_val // 2)
        cos_sum = F.conv2d(torch.cos(x), self.pc_kernel, padding=self.k_val // 2)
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



# -----------------------------------------------------------------------------
# Training and Evaluation Routines
# -----------------------------------------------------------------------------
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: CustomLoss,
    optimizer: AdamW,
    scheduler: OneCycleLR | None,
    scaler: GradScaler,
    device: torch.device,
) -> dict:
    model.train()
    total = {"loss": 0.0, "mse": 0.0, "res": 0.0, "pd": 0.0, "pseudo": 0.0}
    for clean, noisy in tqdm(loader, desc="Training", leave=False):
        clean, noisy = clean.to(device), noisy.to(device)
        optimizer.zero_grad()
        with autocast(device_type="cuda", dtype=torch.float16):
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
    model: nn.Module, loader: DataLoader, criterion: CustomLoss, device: torch.device
) -> dict:
    model.eval()
    total = {"loss": 0.0, "mse": 0.0, "res": 0.0, "pd": 0.0, "pseudo": 0.0}
    with torch.no_grad():
        for clean, noisy in tqdm(loader, desc="Evaluating", leave=False):
            clean, noisy = clean.to(device), noisy.to(device)
            outputs = model(noisy)
            loss, mse, res, pd, pseudo = criterion(outputs, clean)
            total["loss"] += loss.item()
            total["mse"] += mse.item()
            total["res"] += res.item()
            total["pd"] += pd.item()
            total["pseudo"] += pseudo.item()
    num = len(loader)
    return {k: v / num for k, v in total.items()}


def test(model: nn.Module, loader: DataLoader, criterion: CustomLoss, device: torch.device, opt: Options) -> None:
    model.eval()
    start_time = time.time()
    total_loss = total_psnr = total_ssim = 0.0
    total_rmse = total_pd = total_pseudo = total_res = 0.0
    with torch.no_grad():
        for i, (clean, noisy) in enumerate(tqdm(loader, desc="Testing", unit="batch")):
            clean, noisy = clean.to(device), noisy.to(device)
            outputs = model(noisy)
            loss, _, _, _, _ = criterion(outputs, clean)
            total_loss += loss.item()

            clean_np = clean.squeeze().cpu().numpy()
            out_np = outputs.squeeze().cpu().numpy()
            data_range = 2 * math.pi
            total_psnr += psnr(clean_np, out_np, data_range=data_range)
            total_ssim += ssim(clean_np, out_np, data_range=data_range)
            total_rmse += np.sqrt(np.mean((clean_np - out_np) ** 2))
            total_pd += calculate_phase_derivative_variance(out_np, 3)
            total_pseudo += calculate_pseudocoherence(out_np, 3)
            total_res += compute_residue_points(out_np)

            if i < 10:
                save_image_comparison(clean, noisy, outputs, i, "SwinIR")

    num = len(loader)
    avg_loss = total_loss / num
    avg_psnr = total_psnr / num
    avg_ssim = total_ssim / num
    avg_rmse = total_rmse / num
    avg_pd = total_pd / num
    avg_pseudo = total_pseudo / num
    avg_res = total_res / num

    elapsed = time.time() - start_time
    avg_time = elapsed / num

    print("\n===== Test Metrics =====")
    print(
        f"Loss: {avg_loss:.4f}, PSNR: {avg_psnr:.2f}, SSIM: {avg_ssim:.4f}, RMSE: {avg_rmse:.4f}"
    )
    print(
        f"PhaseDerivVar: {avg_pd:.4f}, Pseudocoherence: {avg_pseudo:.4f}, ResidueCount: {avg_res:.4f}"
    )
    print(f"Average inference time: {avg_time:.4f}s")


# -----------------------------------------------------------------------------
# Main entry point
# -----------------------------------------------------------------------------
def main() -> None:
    opt = parse_args()
    torch.manual_seed(opt.seed)

    selected_device = get_free_gpu()
    device = torch.device(
        f"cuda:{selected_device}" if torch.cuda.is_available() else "cpu"
    )
    model = build_model(device)

    train_loader, val_loader, test_loader = create_dataloaders(opt)

    criterion = CustomLoss()
    optimizer = AdamW(model.parameters(), lr=opt.lr, weight_decay=1e-4)
    steps_per_epoch = len(train_loader) if train_loader is not None else 1
    scheduler = OneCycleLR(
        optimizer,
        max_lr=opt.lr,
        steps_per_epoch=steps_per_epoch,
        epochs=opt.nEpochs,
        anneal_strategy="cos",
    )
    scaler = GradScaler()
    writer = SummaryWriter(f"runs/{'SwinIR'}")
    os.makedirs(opt.model_dir, exist_ok=True)

    best_val = float("inf")
    no_improve = 0

    if opt.mode in {"train", "both"}:
        for epoch in range(opt.nEpochs):
            if hasattr(train_loader.dataset, "refresh_epoch_noise"):
                train_loader.dataset.refresh_epoch_noise()
            train_metrics = train_one_epoch(
                model, train_loader, criterion, optimizer, scheduler, scaler, device
            )
            val_metrics = evaluate(model, val_loader, criterion, device)

            writer.add_scalar("Loss/train", train_metrics["loss"], epoch)
            writer.add_scalar("Loss/val", val_metrics["loss"], epoch)
            print(
                f"Epoch {epoch+1}/{opt.nEpochs} - TrainLoss: {train_metrics['loss']:.4f} - ValLoss: {val_metrics['loss']:.4f}"
            )

            if val_metrics["loss"] < best_val:
                best_val = val_metrics["loss"]
                torch.save(model.state_dict(), os.path.join(opt.model_dir, "best_model.pth"))
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= opt.early_stop_patience:
                    print("Early stopping triggered")
                    break

    if opt.mode in {"test", "both"}:
        best_model_path = os.path.join(opt.model_dir, "best_model.pth")
        if os.path.exists(best_model_path):
            model.load_state_dict(torch.load(best_model_path, map_location=device))
        test(model, test_loader, criterion, device, opt)

    writer.close()


if __name__ == "__main__":
    main()
