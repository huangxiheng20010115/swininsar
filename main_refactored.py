from __future__ import annotations

import argparse
import math
import os
import time
import warnings
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from dataset.dataset import InsarDataset
from models.network_swinir import SwinIR
from models.utils import save_phase_results
from models.phase_utils import (
    angular_loss,
    complex_loss,
    mean_angular_error,
    mse_angular_error,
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
    in_chans: int = 2
    out_chans: int = 2
    loss: str = "angular"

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
    parser.add_argument("--in_chans", type=int, default=Options.in_chans)
    parser.add_argument("--out_chans", type=int, default=Options.out_chans)
    parser.add_argument("--loss", choices=["angular", "complex"], default=Options.loss)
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


def build_model(device: torch.device, opt: Options) -> nn.Module:
    """Instantiate the SwinIR model with configurable channels."""
    model = SwinIR(
        upscale=1,
        in_chans=opt.in_chans,
        out_chans=opt.out_chans,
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


def get_loss_fn(name: str):
    if name == "angular":
        return angular_loss
    if name == "complex":
        return complex_loss
    raise ValueError(f"Unknown loss type: {name}")



# -----------------------------------------------------------------------------
# Training and Evaluation Routines
# -----------------------------------------------------------------------------
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion,
    optimizer: AdamW,
    scheduler: OneCycleLR | None,
    scaler: GradScaler,
    device: torch.device,
) -> dict:
    model.train()
    total = {"loss": 0.0, "mae": 0.0, "mse_ang": 0.0}
    for clean, noisy in tqdm(loader, desc="Training", leave=False):
        clean, noisy = clean.to(device), noisy.to(device)
        optimizer.zero_grad()
        with autocast(device_type="cuda", dtype=torch.float16):
            outputs = model(noisy)
            loss = criterion(outputs, clean)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()
        total["loss"] += loss.item()
        total["mae"] += mean_angular_error(outputs, clean).item()
        total["mse_ang"] += mse_angular_error(outputs, clean).item()
    num = len(loader)
    return {k: v / num for k, v in total.items()}


def evaluate(
    model: nn.Module, loader: DataLoader, criterion, device: torch.device
) -> dict:
    model.eval()
    total = {"loss": 0.0, "mae": 0.0, "mse_ang": 0.0}
    with torch.no_grad():
        for clean, noisy in tqdm(loader, desc="Evaluating", leave=False):
            clean, noisy = clean.to(device), noisy.to(device)
            outputs = model(noisy)
            loss = criterion(outputs, clean)
            total["loss"] += loss.item()
            total["mae"] += mean_angular_error(outputs, clean).item()
            total["mse_ang"] += mse_angular_error(outputs, clean).item()
    num = len(loader)
    return {k: v / num for k, v in total.items()}


def test(model: nn.Module, loader: DataLoader, criterion, device: torch.device, opt: Options) -> None:
    model.eval()
    start_time = time.time()
    total_loss = total_mae = total_mse_ang = 0.0
    with torch.no_grad():
        for i, (clean, noisy) in enumerate(tqdm(loader, desc="Testing", unit="batch")):
            clean, noisy = clean.to(device), noisy.to(device)
            outputs = model(noisy)
            loss = criterion(outputs, clean)
            total_loss += loss.item()
            total_mae += mean_angular_error(outputs, clean).item()
            total_mse_ang += mse_angular_error(outputs, clean).item()
            if i < 5:
                save_phase_results(outputs[0].cpu(), "test_results", f"sample_{i}")

    num = len(loader)
    avg_loss = total_loss / num
    avg_mae = total_mae / num
    avg_mse = total_mse_ang / num
    elapsed = time.time() - start_time
    avg_time = elapsed / num
    print("\n===== Test Metrics =====")
    print(
        f"Loss: {avg_loss:.4f}, MAE(rad): {avg_mae:.4f}, MSE_ang: {avg_mse:.4f}"
    )
    print(f"MAE(deg): {avg_mae * 180 / math.pi:.2f}")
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
    model = build_model(device, opt)

    train_loader, val_loader, test_loader = create_dataloaders(opt)

    criterion = get_loss_fn(opt.loss)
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
            writer.add_scalar("MAE/train", train_metrics["mae"], epoch)
            writer.add_scalar("MAE/val", val_metrics["mae"], epoch)
            print(
                f"Epoch {epoch+1}/{opt.nEpochs} - TrainLoss: {train_metrics['loss']:.4f} - ValLoss: {val_metrics['loss']:.4f} - ValMAE(deg): {val_metrics['mae']*180/math.pi:.2f}"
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
