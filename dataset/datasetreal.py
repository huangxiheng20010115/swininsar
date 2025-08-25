import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import torch

class InsarDatasetFromDisk(Dataset):
    """
    从磁盘上加载成对的 (noisy, clean) InSAR 图像文件，不做额外噪声生成，
    直接返回 (clean, noisy) 以供网络训练或推理。
    """
    def __init__(self, clean_dir, noisy_dir, transform=None):
        """
        :param noisy_dir: 存放 noisy (含噪相位) TIFF 文件的目录
        :param clean_dir: 存放 clean (干净相位) TIFF 文件的目录
        :param transform: torchvision.transforms 或自定义 transform，用于将图片转 Tensor 等
        """
        super().__init__()
        
        self.clean_dir = clean_dir
        self.noisy_dir = noisy_dir
        self.transform = transform

        # 收集并排序文件路径，确保 noisy 与 clean 的文件名对应
        self.noisy_paths = sorted(
            [os.path.join(noisy_dir, f) for f in os.listdir(noisy_dir) 
             if f.lower().endswith(('.tif', '.tiff'))]
        )
        self.clean_paths = sorted(
            [os.path.join(clean_dir, f) for f in os.listdir(clean_dir) 
             if f.lower().endswith(('.tif', '.tiff'))]
        )

        # 确保数量一致
        assert len(self.noisy_paths) == len(self.clean_paths), (
            f"noisy_dir 与 clean_dir 内文件数不匹配！"
            f"noisy={len(self.noisy_paths)}, clean={len(self.clean_paths)}"
        )

    def __len__(self):
        return len(self.noisy_paths)

    def __getitem__(self, idx):
        # 读取 noisy 与 clean 图像路径
        noisy_path = self.noisy_paths[idx]
        clean_path = self.clean_paths[idx]

        # 用 PIL 打开
        noisy_img = Image.open(noisy_path)
        clean_img = Image.open(clean_path)

        # 转成 numpy array (float32)，若是 float32 TIFF 也要再转一次以防万一
        noisy_arr = np.array(noisy_img, dtype=np.float32)
        clean_arr = np.array(clean_img, dtype=np.float32)

        # （可选）对图像进行 transform，比如 ToTensor()、数据增广等
        if self.transform is not None:
            # 如果 transform 是 torchvision.transforms.Compose([...])
            # 需要先把 numpy array 转回 PIL Image 再输入 transform
            # 或者使用自定义方法将 numpy array -> Tensor

            noisy_pil = Image.fromarray(noisy_arr)  # 单通道 float32
            clean_pil = Image.fromarray(clean_arr)

            noisy_tensor = self.transform(noisy_pil)
            clean_tensor = self.transform(clean_pil)
        else:
            # 不用 transform 时，直接用 torch.from_numpy
            noisy_tensor = torch.from_numpy(noisy_arr).unsqueeze(0)  # shape: (1, H, W)
            clean_tensor = torch.from_numpy(clean_arr).unsqueeze(0)  # shape: (1, H, W)

        return clean_tensor, noisy_tensor

