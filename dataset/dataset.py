import os
import random

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision.transforms.functional as TF
import torch
from scipy.ndimage import uniform_filter

class InsarDataset(Dataset):
    def __init__(
        self,
        root_dir,
        mode="train",
        noise_sigma_mean=0,
        noise_sigma_std=0.2,
        local_noise_scale=5,
        transform=None,
        fixed_noise_dir="fixed_noises",
        noise_mode="anisotropic",
        use_fixed_noise=True,
        num_noises: int = 3,
        return_prior: bool = False,
        prior_window: int = 5,
    ):
        self.root_dir = os.path.abspath(root_dir)
        self.mode = mode  # train / val / test
        self.transform = transform
        self.noise_sigma_mean = noise_sigma_mean
        self.noise_sigma_std = noise_sigma_std
        self.local_noise_scale = local_noise_scale
        self.noise_mode = noise_mode
        self.num_noises = num_noises
        self.return_prior = return_prior
        self.prior_window = max(int(prior_window), 1)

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

    def refresh_epoch_noise(self, seed: int | None = None):
        """Regenerate a fresh set of noisy phases for training each epoch.

        If ``seed`` is provided, numpy/random seeds are set for reproducibility
        while still changing across epochs (seed should incorporate epoch).
        """
        if self.mode != "train":
            return
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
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

        prior_phase = None
        if self.return_prior:
            prior_phase = circular_mean_filter_np(noisy_phase, self.prior_window)

        if self.transform:
            clean_phase = self.transform(clean_phase)
            noisy_tensor = self.transform(noisy_phase)
            if prior_phase is not None:
                prior_tensor = self.transform(prior_phase)
            else:
                prior_tensor = None
        else:
            clean_phase = torch.from_numpy(clean_phase).unsqueeze(0)
            noisy_tensor = torch.from_numpy(noisy_phase).unsqueeze(0)
            prior_tensor = torch.from_numpy(prior_phase).unsqueeze(0) if prior_phase is not None else None

        if prior_tensor is not None:
            return clean_phase.float(), noisy_tensor.float(), prior_tensor.float()

        return clean_phase.float(), noisy_tensor.float()  # (1, H, W)


def circular_mean_filter_np(phase_image: np.ndarray, window_size: int = 5) -> np.ndarray:
    """Compute circular mean filtered phase using local mean of unit phasors."""
    window_size = max(int(window_size), 1)
    complex_phase = np.exp(1j * phase_image)
    real_filtered = uniform_filter(complex_phase.real, size=window_size, mode='wrap')
    imag_filtered = uniform_filter(complex_phase.imag, size=window_size, mode='wrap')
    filtered = np.angle(real_filtered + 1j * imag_filtered)
    return filtered.astype(np.float32)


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
        return TF.rotate(img, angle, expand=False)


# # 训练用的随机增强
# train_transform = transforms.Compose([
#     transforms.ToTensor(),
#     RandomFixedRotation(),
#     transforms.RandomHorizontalFlip(),
#     transforms.RandomVerticalFlip(),
# ])

# 训练用的随机增强
train_transform = transforms.Compose([
    transforms.ToTensor(),
])

# 验证/测试用的固定变换（不包含随机增强）
test_transform = transforms.Compose([
    transforms.ToTensor(),
])

# 默认导出的 transform 与旧脚本保持兼容
transform = train_transform
