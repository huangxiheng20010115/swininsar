import os
import random
import math

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torch

from models.phase_utils import phase_to_cossin, rotate_phase

class InsarDataset(Dataset):
    def __init__(
        self,
        root_dir,
        mode="train",
        noise_sigma_mean=0,
        noise_sigma_std=0.2,
        local_noise_scale=5,
        fixed_noise_dir="fixed_noises",
        noise_mode="anisotropic",
        use_fixed_noise=True,
        num_noises: int = 3,
    ):
        self.root_dir = os.path.abspath(root_dir)
        self.mode = mode  # train / val / test
        self.noise_sigma_mean = noise_sigma_mean
        self.noise_sigma_std = noise_sigma_std
        self.local_noise_scale = local_noise_scale
        self.noise_mode = noise_mode
        self.num_noises = num_noises

        # **获取所有图像路径**
        self.image_paths = sorted(
            [
                os.path.join(root_dir, f)
                for f in os.listdir(root_dir)
                if f.lower().endswith((".tif", ".tiff"))
            ],
            key=lambda x: os.path.basename(x),
        )

        if self.mode in ["val", "test"] and use_fixed_noise:
            self.fixed_noise_dir = os.path.abspath(f"{fixed_noise_dir}/{mode}")
            os.makedirs(self.fixed_noise_dir, exist_ok=True)
            print(f"📂 Loading fixed noise maps from: {self.fixed_noise_dir}")
            self.fixed_noises = self.load_fixed_noises()
        else:
            self.fixed_noise_dir = None
            self.fixed_noises = None

        # For training we regenerate noise maps each epoch
        if self.mode == "train":
            self.current_noises = []
            self.refresh_epoch_noise()
        else:
            self.current_noises = None

    def generate_fixed_noise(self, clean_phase, idx, mode="anisotropic"):
        """生成固定噪声图, idx 用于设置随机种子以确保可复现."""
        np.random.seed(42 + idx)
        random.seed(42 + idx)

        scale_param = 1.0
        magnitude = np.random.rayleigh(scale_param, clean_phase.shape)
        complex_number = magnitude * np.exp(1j * clean_phase)

        noise_sigma = np.abs(np.random.normal(self.noise_sigma_mean, self.noise_sigma_std))
        real_part = np.real(complex_number) + np.random.normal(0, noise_sigma, clean_phase.shape)
        imag_part = np.imag(complex_number) + np.random.normal(0, noise_sigma, clean_phase.shape)

        if mode == 'uniform':
            noisy_complex_number = real_part + 1j * imag_part
            noisy_phase = np.angle(noisy_complex_number)
            return noisy_phase

        h, w = clean_phase.shape
        center = (random.randint(1, h-1), random.randint(1, w-1))
        mask = np.zeros((h, w), dtype=np.float32)
        mask[center[0], center[1]] = 1

        sigma_x = random.uniform(10, 30)
        sigma_y = random.uniform(10, 50)
        angle = random.uniform(0, 360)
        gaussian_mask = apply_anisotropic_gaussian(mask, sigma_x, sigma_y, angle)

        random_perturb = np.random.uniform(-0.5, 0.5, (h, w))
        gaussian_mask += random_perturb
        gaussian_mask = np.clip(gaussian_mask, 0, 1)

        local_noise_real = np.random.normal(0, self.local_noise_scale * noise_sigma, clean_phase.shape)
        local_noise_imag = np.random.normal(0, self.local_noise_scale * noise_sigma, clean_phase.shape)
        real_part += local_noise_real * gaussian_mask
        imag_part += local_noise_imag * gaussian_mask

        noisy_complex_number = real_part + 1j * imag_part
        noisy_phase = np.angle(noisy_complex_number)
        return noisy_phase

    def generate_random_noise(self, clean_phase):
        """仅用于训练阶段的随机噪声生成"""
        scale_param = 1.0
        magnitude = np.random.rayleigh(scale_param, clean_phase.shape)
        complex_number = magnitude * np.exp(1j * clean_phase)

        noise_sigma = np.abs(np.random.normal(self.noise_sigma_mean, self.noise_sigma_std))
        real_part = np.real(complex_number) + np.random.normal(0, noise_sigma, clean_phase.shape)
        imag_part = np.imag(complex_number) + np.random.normal(0, noise_sigma, clean_phase.shape)

        if self.noise_mode == 'uniform':
            noisy_complex_number = real_part + 1j * imag_part
            return np.angle(noisy_complex_number)

        h, w = clean_phase.shape
        center = (random.randint(1, h-1), random.randint(1, w-1))
        mask = np.zeros((h, w), dtype=np.float32)
        mask[center[0], center[1]] = 1

        sigma_x = random.uniform(10, 30)
        sigma_y = random.uniform(10, 50)
        angle = random.uniform(0, 360)
        gaussian_mask = apply_anisotropic_gaussian(mask, sigma_x, sigma_y, angle)

        random_perturb = np.random.uniform(-0.5, 0.5, (h, w))
        gaussian_mask += random_perturb
        gaussian_mask = np.clip(gaussian_mask, 0, 1)

        local_noise_real = np.random.normal(0, self.local_noise_scale * noise_sigma, clean_phase.shape)
        local_noise_imag = np.random.normal(0, self.local_noise_scale * noise_sigma, clean_phase.shape)
        real_part += local_noise_real * gaussian_mask
        imag_part += local_noise_imag * gaussian_mask

        noisy_complex_number = real_part + 1j * imag_part
        return np.angle(noisy_complex_number)

    def refresh_epoch_noise(self):
        """Regenerate a fresh set of noisy phases for training each epoch."""
        if self.mode != "train":
            return
        self.current_noises = []
        for img_path in self.image_paths:
            img = Image.open(img_path)
            clean_phase = np.array(img).astype(np.float32)
            for _ in range(self.num_noises):
                self.current_noises.append(self.generate_random_noise(clean_phase))

    def load_fixed_noises(self):
        """从磁盘加载固定噪声，如果不存在，则生成并存储。

        每个原始图像会生成 ``num_noises`` 份噪声, 最终返回的列表长度为
        ``len(image_paths) * num_noises``，顺序为 [img1_noise1, img1_noise2, ...].
        """
        fixed_noises = []
        for img_idx, img_path in enumerate(self.image_paths):
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            img = Image.open(img_path)
            clean_phase = np.array(img).astype(np.float32)

            for n_idx in range(self.num_noises):
                noise_filename = f"{base_name}_noise_{n_idx}.npy"
                noise_path = os.path.join(self.fixed_noise_dir, noise_filename)

                if os.path.exists(noise_path):
                    noisy_phase = np.load(noise_path)
                else:
                    print(
                        f"⚠️ Noise not found for {img_path} ({n_idx}), generating new noise..."
                    )
                    unique_idx = img_idx * self.num_noises + n_idx
                    noisy_phase = self.generate_fixed_noise(
                        clean_phase, idx=unique_idx, mode=self.noise_mode
                    )
                    np.save(noise_path, noisy_phase)
                    print(f"✅ Saved fixed noise to: {noise_path}")

                fixed_noises.append(noisy_phase)

        return fixed_noises

    def __len__(self):
        return len(self.image_paths) * self.num_noises

    def __getitem__(self, idx):
        image_idx = idx // self.num_noises
        image_path = self.image_paths[image_idx]
        image = Image.open(image_path)
        clean_phase = np.array(image).astype(np.float32)

        if self.mode == "train":
            noisy_phase = self.current_noises[idx]
        else:
            noisy_phase = self.fixed_noises[idx]

        clean = phase_to_cossin(torch.from_numpy(clean_phase))
        noisy = phase_to_cossin(torch.from_numpy(noisy_phase))

        if self.mode == "train":
            if random.random() < 0.5:
                clean = torch.flip(clean, [1])
                noisy = torch.flip(noisy, [1])
            if random.random() < 0.5:
                clean = torch.flip(clean, [2])
                noisy = torch.flip(noisy, [2])
            k = random.randint(0, 3)
            clean = torch.rot90(clean, k, [1, 2])
            noisy = torch.rot90(noisy, k, [1, 2])
            delta = random.uniform(-math.pi, math.pi)
            clean = rotate_phase(clean, delta)
            noisy = rotate_phase(noisy, delta)

        assert clean.shape[0] == 2 and noisy.shape[0] == 2, "Expected [2,H,W] tensors"
        return clean.float(), noisy.float()


def apply_anisotropic_gaussian(mask, sigma_x, sigma_y, angle):
    """
    应用椭圆形高斯核，生成非对称高斯分布。
    :param mask: 初始掩膜（中心点为1）
    :param sigma_x: 水平方向的标准差
    :param sigma_y: 垂直方向的标准差
    :param angle: 椭圆的旋转角度（度数）
    :return: 非对称高斯分布的掩膜
    """
    h, w = mask.shape
    y, x = np.indices((h, w))
    x_center, y_center = np.argwhere(mask == 1)[0]

    # 旋转角度（转为弧度）
    theta = np.radians(angle)
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)

    # 坐标旋转
    x_rot = (x - x_center) * cos_theta + (y - y_center) * sin_theta
    y_rot = -(x - x_center) * sin_theta + (y - y_center) * cos_theta

    # 应用高斯公式
    gaussian = np.exp(-((x_rot / sigma_x) ** 2 + (y_rot / sigma_y) ** 2) / 2)
    return gaussian / gaussian.max()  # 归一化到 [0, 1]

class RandomFixedRotation:
    def __init__(self, angles=[0, 90, 180, 270]):
        self.angles = angles

    def __call__(self, img):
        angle = random.choice(self.angles)
        return img.rot90(angle // 90, [0, 1])


# placeholders kept for compatibility
train_transform = test_transform = None
transform = train_transform
