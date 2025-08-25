# 定义计算相位导数变化的函数
import numpy as np
from scipy.ndimage import convolve
def calculate_derivative_variance(images, k):
    """
    批量计算图像的相位导数变化，考虑相位的周期性。
    Args:
        images (ndarray): 输入的批量相位图像，形状为 (batch_size, height, width)，取值范围为 [-pi, pi]。
        k (int): 窗口大小，用于控制卷积核的区域范围。
    Returns:
        ndarray: 每个图像的相位导数变化的均方值（考虑周期性），形状为 (batch_size,)。
    """
    # 如果输入是二维图像，增加一个维度以支持批量处理
    if images.ndim == 2:
        images = np.expand_dims(images, axis=0)
    # 创建用于计算梯度的卷积核
    kernel_x = np.array([[1, -1]])  # x方向的差分核
    kernel_y = np.array([[1], [-1]])  # y方向的差分核
    # 批量处理
    batch_size = images.shape[0]
    phase_derivative_variances = np.zeros(batch_size)

    for i in range(batch_size):
        image = images[i]
        # 如果图像是 float16，将其转换为 float32
        original_dtype = image.dtype
        if original_dtype == np.float16:
            image = image.astype(np.float32)
        # 计算 x 和 y 方向的相位变化率
        delta_x = convolve(image, kernel_x, mode='constant', cval=0.0)
        delta_y = convolve(image, kernel_y, mode='constant', cval=0.0)

        # 计算均值
        mean_delta_x = np.mean(delta_x)
        mean_delta_y = np.mean(delta_y)

        # 计算平方和
        variance_x = (delta_x - mean_delta_x) ** 2
        variance_y = (delta_y - mean_delta_y) ** 2

        # 计算相位导数变化值
        phase_derivative_variances[i] = np.sqrt(np.mean(variance_x + variance_y))
    # 如果原始数据是 float16，将结果转换回 float16
        if original_dtype == np.float16:
            phase_derivative_variances = phase_derivative_variances.astype(np.float16)

    return phase_derivative_variances

def calculate_phase_derivative_variance(images, k):
    """
    批量计算图像的相位导数变化，考虑相位的周期性。
    Args:
        images (ndarray): 输入的批量相位图像，形状为 (batch_size, height, width)，取值范围为 [-pi, pi]。
        k (int): 窗口大小，用于控制卷积核的区域范围。
    Returns:
        ndarray: 每个图像的相位导数变化的均方值（考虑周期性），形状为 (batch_size,)。
    """
    # 如果输入是二维图像，增加一个维度以支持批量处理
    if images.ndim == 2:
        images = np.expand_dims(images, axis=0)
    # 创建用于计算梯度的卷积核
    kernel_x = np.array([[1, -1]])  # x方向的差分核
    kernel_y = np.array([[1], [-1]])  # y方向的差分核
    # 批量处理
    batch_size = images.shape[0]
    phase_derivative_variances = np.zeros(batch_size)

    for i in range(batch_size):
        image = images[i]
        # 如果图像是 float16，将其转换为 float32
        original_dtype = image.dtype
        if original_dtype == np.float16:
            image = image.astype(np.float32)
        # 计算 x 和 y 方向的相位变化率
        delta_x = convolve(image, kernel_x, mode='constant', cval=0.0)
        delta_y = convolve(image, kernel_y, mode='constant', cval=0.0)

        # 使用周期性处理限制相位差在 [-pi, pi] 范围内
        delta_x = np.angle(np.exp(1j * delta_x))
        delta_y = np.angle(np.exp(1j * delta_y))

        # 计算均值
        mean_delta_x = np.mean(delta_x)
        mean_delta_y = np.mean(delta_y)

        # 计算平方和
        variance_x = (delta_x - mean_delta_x) ** 2
        variance_y = (delta_y - mean_delta_y) ** 2

        # 计算相位导数变化值
        phase_derivative_variances[i] = np.sqrt(np.mean(variance_x + variance_y))
    # 如果原始数据是 float16，将结果转换回 float16
        if original_dtype == np.float16:
            phase_derivative_variances = phase_derivative_variances.astype(np.float16)

    return phase_derivative_variances

#----------------------------------------------------------------------------------------------------


import numpy as np
from scipy.ndimage import convolve

def calculate_pseudocoherence(interference_phases, k):
    """
    批量计算伪相干度。
    Args:
        interference_phases (ndarray): 输入的批量相位干涉图，形状为 (batch_size, height, width)。
        k (int): 窗口大小。
    Returns:
        ndarray: 每张图像的平均伪相干度，形状为 (batch_size,)。
    """
     # 如果输入是二维图像，增加一个维度以支持批量处理
    if interference_phases.ndim == 2:
        interference_phases = np.expand_dims(interference_phases, axis=0)
    batch_size = interference_phases.shape[0]
    pseudocoherences = np.zeros(batch_size)

    # 创建卷积核
    kernel = np.ones((k, k))

    for i in range(batch_size):
        phase = interference_phases[i]
        original_dtype = phase.dtype
        if original_dtype == np.float16:
            phase = phase.astype(np.float32)
        # 计算正弦和余弦值
        sin_values = np.sin(phase)
        cos_values = np.cos(phase)

        # 卷积计算正弦和余弦的局部和
        sin_sum = convolve(sin_values, kernel, mode='constant', cval=0)
        cos_sum = convolve(cos_values, kernel, mode='constant', cval=0)

        # 计算伪相干度
        pseudocoherence = np.sqrt(sin_sum**2 + cos_sum**2) / (k**2)

        # 计算伪相干度的均值
        pseudocoherences[i] = np.mean(pseudocoherence)
        # 如果原始数据是 float16，将结果转换回 float16
        if original_dtype == np.float16:
            pseudocoherences = pseudocoherences.astype(np.float16)

    return pseudocoherences

#----------------------------------------------------------------------------------------------------

def compute_residue_points(phase_matrices):
    """
    批量计算驻留点统计。
    Args:
        phase_matrices (ndarray): 输入的批量相位矩阵，形状为 (batch_size, height, width)。
    Returns:
        tuple: (总驻留点数，总正驻留点数，总负驻留点数)，均为 ndarray，形状为 (batch_size,)。
    """
    # 如果输入是二维图像，增加一个维度以支持批量处理
    if phase_matrices.ndim == 2:
        phase_matrices = np.expand_dims(phase_matrices, axis=0)
    batch_size = phase_matrices.shape[0]
    residue_counts = np.zeros(batch_size)
    positive_residue_counts = np.zeros(batch_size)
    negative_residue_counts = np.zeros(batch_size)

    for i in range(batch_size):
        phase_matrix = phase_matrices[i]

        # 计算相位差
        delta_1 = np.angle(np.exp(1j * (phase_matrix[:-1, 1:] - phase_matrix[:-1, :-1])))  # right
        delta_2 = np.angle(np.exp(1j * (phase_matrix[1:, 1:] - phase_matrix[:-1, 1:])))    # down-right
        delta_3 = np.angle(np.exp(1j * (phase_matrix[1:, :-1] - phase_matrix[1:, 1:])))    # down
        delta_4 = np.angle(np.exp(1j * (phase_matrix[:-1, :-1] - phase_matrix[1:, :-1])))  # down-left

        # 计算总变化
        c = delta_1 + delta_2 + delta_3 + delta_4
        c[np.abs(c) < 1e-6] = 0  # 忽略小噪声值

        # 计算驻留点
        residue_counts[i] = np.count_nonzero(c)
        positive_residue_counts[i] = np.count_nonzero(c > 0)
        negative_residue_counts[i] = np.count_nonzero(c < 0)

    return residue_counts


def compute_residue_points1(phase_matrices):
    """
    计算相位驻留点（residue points）。
    Args:
        phase_matrices (ndarray): 输入相位矩阵，形状为 (batch_size, height, width)。
    Returns:
        tuple: (总驻留点数，总正驻留点数，总负驻留点数)，形状均为 (batch_size,)。
    """
    if phase_matrices.ndim == 2:
        phase_matrices = np.expand_dims(phase_matrices, axis=0)
    
    batch_size = phase_matrices.shape[0]
    residue_counts = np.zeros(batch_size)
    positive_residue_counts = np.zeros(batch_size)
    negative_residue_counts = np.zeros(batch_size)

    for i in range(batch_size):
        phase_matrix = phase_matrices[i]

        # 1️⃣ 进行相位展开，避免 -π 和 π 之间的跳变
        phase_matrix = np.unwrap(phase_matrix, axis=0)
        phase_matrix = np.unwrap(phase_matrix, axis=1)

        # 2️⃣ 计算相位差（相位导数）
        delta_1 = np.angle(np.exp(1j * (phase_matrix[:-1, 1:] - phase_matrix[:-1, :-1])))  # right
        delta_2 = np.angle(np.exp(1j * (phase_matrix[1:, 1:] - phase_matrix[:-1, 1:])))    # down-right
        delta_3 = np.angle(np.exp(1j * (phase_matrix[1:, :-1] - phase_matrix[1:, 1:])))    # down
        delta_4 = np.angle(np.exp(1j * (phase_matrix[:-1, :-1] - phase_matrix[1:, :-1])))  # down-left

        # 3️⃣ 计算旋度 (sum of phase differences around a pixel)
        c = (delta_1 + delta_2 + delta_3 + delta_4) % (2 * np.pi)  # 限制范围在 [-π, π]

        # 4️⃣ 设定动态阈值（中位数的 10% ）
        threshold = np.median(np.abs(c)) * 0.1
        c[np.abs(c) < threshold] = 0  # 过滤掉噪声值

        # 5️⃣ 计算驻留点
        residue_counts[i] = np.count_nonzero(c)
        positive_residue_counts[i] = np.count_nonzero(c > 0)
        negative_residue_counts[i] = np.count_nonzero(c < 0)

    return residue_counts, positive_residue_counts, negative_residue_counts
#----------------------------------------------------------------------------------------------------
# 定义归一化和反归一化函数
def normalize_to_01(image, min_val=-np.pi, max_val=np.pi):
    """将数据从 [-π, π] 归一化到 [0, 1]"""
    return (image - min_val) / (max_val - min_val)

def stretch_and_denormalize(image, min_val=-np.pi, max_val=np.pi):
    """将数据从 [0, 1] 反归一化到 [-π, π]"""
    return image * (max_val - min_val) + min_val

