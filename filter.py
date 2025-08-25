import os
import numpy as np
import torch
import tifffile as tiff
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from scipy.ndimage import convolve
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter
from scipy.ndimage import variance
from scipy.fftpack import fft2, ifft2, fftshift
from scipy.ndimage import gaussian_filter
import bm3d

# 圆周期均值滤波函数

def circular_mean_filter(phase_image, window_size=5):
    
    # 计算单位振幅相位矢量
    def compute_phase_vector(phase_image):
        return np.exp(1j * phase_image)

    # 计算主矢量
    def compute_d(phase_image, window_size):
        window = compute_phase_vector(phase_image)
        d = uniform_filter(window, size=window_size, mode='wrap')
        return d

    # 开始滤波过程
    m = window_size // 2
    d = compute_d(phase_image, window_size)  # 计算主矢量
    d_angle = np.angle(d)

    # 计算窗口内的相位
    exp_phase = compute_phase_vector(phase_image) / d
    filtered_angle = np.angle(exp_phase)

    # 使用均值滤波计算
    filtered_phase = np.mean(filtered_angle, axis=0) + d_angle
    return filtered_phase

# 圆周期均值滤波函数
def circular_median_filter(phase_image, window_size=5):
    
    # 计算单位振幅相位矢量
    def compute_phase_vector(phase_image):
        return np.exp(1j * phase_image)

    # 计算主矢量
    def compute_d(phase_image, window_size):
        window = compute_phase_vector(phase_image)
        d = uniform_filter(window, size=window_size, mode='wrap')
        return d

    # 开始滤波过程
    m = window_size // 2
    d = compute_d(phase_image, window_size)  # 计算主矢量
    d_angle = np.angle(d)

    # 计算窗口内的相位
    exp_phase = compute_phase_vector(phase_image) / d
    filtered_angle = np.angle(exp_phase)

    # 使用均值滤波计算
    filtered_phase = np.median(filtered_angle, axis=0) + d_angle
    return filtered_phase

def goldstein_filter(I, alpha=0.8, window_size=32, overlap=0.75, sigma_u=10, sigma_v=10, rho=0.5):
    """
    Goldstein 滤波实现。
    I: 输入的干涉相位图像
    alpha: 滤波系数，默认为 0.5
    window_size: 分块的大小
    overlap: 重叠率，默认为 75%
    """
    # Step 1: 将干涉相位图转换为矢量空间 E(f,g)
    E = np.exp(1j * I)
    # plt.imshow(np.angle(E), cmap='gray')
    # plt.title('Step 1: Vector Space E(f,g)')
    # plt.colorbar()
    # plt.savefig(os.path.join(output_dir, 'step1_vector_space.png'))
    # plt.close()

    def anisotropic_gaussian_kernel(size, sigma_u, sigma_v, rho):
        """
        生成二维各向异性高斯核函数。
        size: 核函数大小
        sigma_u: u 方向的标准差
        sigma_v: v 方向的标准差
        rho: u 和 v 之间的相关系数
        """
        u, v = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size))
        Z = np.exp(-((u**2 / sigma_u**2) - (2 * u * v / (sigma_u * sigma_v)) + (v**2 / sigma_v**2)) / (2 * (1 - rho**2)))
        return Z
    
    # 获取图像大小
    h, w = I.shape
    step_size = int(window_size * (1 - overlap))

    # 创建一个空的滤波结果矩阵
    E_filtered = np.zeros_like(E, dtype=complex)

    # 创建高斯核
    kernel_size = window_size  # 以块大小为基准创建核
    gaussian_kernel = anisotropic_gaussian_kernel(kernel_size, sigma_u, sigma_v, rho)

    # Step 2-5: 对每个块进行频域滤波
    for i in range(0, h - window_size + 1, step_size):
        for j in range(0, w - window_size + 1, step_size):
            # 提取块
            E_block = E[i:i + window_size, j:j + window_size]

            # Step 2: 对 E_block 进行二维 FFT
            F_block = fft2(E_block)
            F_block_shifted = fftshift(F_block)


            # Step 3: 计算频谱幅值
            F_block_abs = np.abs(F_block_shifted)

            # Step 4: 与核函数 K 进行计算
            F_block_K = F_block_abs * gaussian_kernel
            
            # 对 F_block_K 进行归一化
            F_block_K_normalized = F_block_K / np.max(F_block_K)

            # Step 5: 构建加权函数并应用
            F_weighted = F_block_shifted * (F_block_K_normalized ** alpha)

            # Step 6: 进行二维逆 FFT 得到滤波后的块
            E_block_filtered = ifft2(fftshift(F_weighted))

            # 将滤波后的块放回对应的位置
            E_filtered[i:i + window_size, j:j + window_size] += E_block_filtered

    # Step 7: 对所有块进行合并，得到完整的滤波结果
    # 提取相位主值
    I_filtered = np.angle(E_filtered)

    return I_filtered

def boxcar_filter(phase_image, window_size=5):
    """
    对 InSAR 相位图像应用 Boxcar 滤波器以减少噪声。
    
    参数：
        phase_image (ndarray): 输入的相位图像，形状为 (H, W)。
        window_size (int): 滤波窗口的大小，必须为奇数。
        
    返回：
        ndarray: 经过 Boxcar 滤波后的相位图像。
    """
    # 确保窗口大小为奇数
    if window_size % 2 == 0:
        raise ValueError("窗口大小必须为奇数。")
    
    # 计算复数表示的相位图像
    complex_phase = np.exp(1j * phase_image)
    
    # 对实部和虚部分别应用均值滤波
    real_filtered = uniform_filter(complex_phase.real, size=window_size)
    imag_filtered = uniform_filter(complex_phase.imag, size=window_size)
    
    # 重新组合实部和虚部
    filtered_complex_phase = real_filtered + 1j * imag_filtered
    
    # 计算滤波后的相位图像
    filtered_phase_image = np.angle(filtered_complex_phase)
    
    return filtered_phase_image



def bm3d_filter(noisy_phase_np, sigma_psd=0.1):
    """
    使用 BM3D 算法对 SAR/InSAR 图像进行去噪
    :param noisy_phase_np: 输入噪声图像 (numpy.ndarray)
    :param sigma_psd: 估计的噪声标准差
    :return: 去噪后的 NumPy 数组
    """
    # 运行 BM3D 去噪算法
    denoised_phase = bm3d.bm3d(noisy_phase_np, sigma_psd, stage_arg=bm3d.BM3DStages.ALL_STAGES)
    return denoised_phase

