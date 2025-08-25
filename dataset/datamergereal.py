import os
import re
import shutil
import argparse

def parse_args():
    """
    原先是 required=True，现在假设我们给这三个参数添加默认值，
    并将它们设为可选（不再强制要求命令行传入）。
    """
    parser = argparse.ArgumentParser(description='Merge single InSAR dataset into a big dataset.')
    
    parser.add_argument('--big_dataset_path', type=str, default='/home/huangxiheng/vscode/denoising_project/mnt/hxh/insar/datan',
                        help='Path to the big dataset directory. '
                             'Default: /home/huangxiheng/vscode/denoising_project/datareal')
    
    parser.add_argument('--new_dataset_path', type=str, default='/home/huangxiheng/mnt/hxh/SLC_sentinel/6/IW3/datan',
                        help='Path to the new single dataset to merge. '
                             'Default: (empty string, meaning you must specify later or have fallback logic).')

    return parser.parse_args()

def read_appended_datasets(txt_path):
    """读取已经合并过的数据集名称列表"""
    if not os.path.isfile(txt_path):
        return set()
    with open(txt_path, 'r', encoding='utf-8') as f:
        lines = f.read().splitlines()
        return set(line.strip() for line in lines if line.strip())

def write_appended_dataset(txt_path, dataset_name):
    """将新的数据集名称写入 txt 文件"""
    with open(txt_path, 'a', encoding='utf-8') as f:
        f.write(dataset_name + '\n')

def ensure_big_dataset_structure(big_dataset_path):
    """确保 big_dataset 下 train/val/test, 以及 o/dt/diff 目录都存在"""
    subsets = ['train', 'val', 'test']
    data_types = ['o', 'dt', 'diff']
    for s in subsets:
        for d in data_types:
            dir_path = os.path.join(big_dataset_path, s, d)
            os.makedirs(dir_path, exist_ok=True)

def get_current_max_index(folder_path):
    """
    获取指定文件夹下已有patch的最大编号 + 1 作为下一个起始编号。
    例如, 文件名形如: o_patch_0.tiff / o_patch_1.tiff ... 
    """
    # 正则匹配类似 o_patch_XXXX.tiff 中的 XXXX
    pattern = re.compile(r'.*_patch_(\d+)\.tiff$', re.IGNORECASE)

    max_idx = -1
    for file in os.listdir(folder_path):
        match = pattern.match(file)
        if match:
            idx = int(match.group(1))
            max_idx = max(max_idx, idx)
    return max_idx + 1  # 若没有文件, 则返回 0

def merge_subset(big_dataset_path, new_dataset_path, subset):
    """
    将 new_dataset_path/subset 目录中的 (o/dt/diff) 
    合并到 big_dataset_path/subset 相应目录下, 并重新编号
    """
    data_types = ['o', 'dt', 'diff']
    for d_type in data_types:
        # 源文件夹
        src_dir = os.path.join(new_dataset_path, subset, d_type)
        # 目标文件夹
        dst_dir = os.path.join(big_dataset_path, subset, d_type)

        # 若源文件夹不存在，跳过 (例如部分数据集没有 diff)
        if not os.path.isdir(src_dir):
            continue

        # 获取目标文件夹当前最大的 patch 索引
        next_idx = get_current_max_index(dst_dir)

        # 按照文件名排序，保证 o/dt/diff 一一对应的顺序(可选)
        files = sorted(os.listdir(src_dir))

        for f in files:
            # 只处理 .tif/.tiff
            if not f.lower().endswith(('.tif', '.tiff')):
                continue
            # 根据 d_type 生成新的文件名
            # 例如 d_type = "o" => o_patch_xxx.tiff
            new_filename = f"{d_type}_patch_{next_idx}.tiff"
            next_idx += 1

            # 拷贝
            src_file = os.path.join(src_dir, f)
            dst_file = os.path.join(dst_dir, new_filename)
            shutil.copyfile(src_file, dst_file)

def main():
    args = parse_args()

    big_dataset_path = args.big_dataset_path
    new_dataset_path = args.new_dataset_path

    # 1. 创建 big_dataset 的目录结构
    ensure_big_dataset_structure(big_dataset_path)

    # 2. 检查 appended_datasets.txt，避免重复
    appended_txt = os.path.join(big_dataset_path, 'appended_datasets.txt')
    appended_sets = read_appended_datasets(appended_txt)
    if new_dataset_path in appended_sets:
        print(f"Dataset '{new_dataset_path}' 已经合并过，跳过。")
        return

    # 3. 合并 train/val/test
    subsets = ['train', 'val', 'test']
    for subset in subsets:
        src_subset_dir = os.path.join(new_dataset_path, subset)
        if not os.path.isdir(src_subset_dir):
            # 如果 new_dataset 没有这个子集，就跳过
            continue
        merge_subset(big_dataset_path, new_dataset_path, subset)

    # 4. 将 dataset_name 记录到 appended_datasets.txt
    write_appended_dataset(appended_txt, new_dataset_path)
    print(f"数据集 '{new_dataset_path}' 合并完成，并记录到 {appended_txt}")

if __name__ == '__main__':
    main()