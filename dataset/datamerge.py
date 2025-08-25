import os
import re
import shutil

def ensure_dataset_structure(dataset_path):
    """
    确保主数据集具有 train/val/test 目录结构。
    """
    subsets = ['train', 'val', 'test']
    for subset in subsets:
        subset_path = os.path.join(dataset_path, subset)
        os.makedirs(subset_path, exist_ok=True)

def read_appended_datasets(log_file):
    """
    读取已经合并过的子数据集名称。
    """
    if not os.path.exists(log_file):
        return set()
    with open(log_file, 'r') as f:
        return set(line.strip() for line in f if line.strip())

def write_appended_dataset(log_file, dataset_name):
    """
    将新数据集名称写入日志文件，记录已合并的子数据集。
    """
    with open(log_file, 'a') as f:
        f.write(dataset_name + '\n')

def get_next_index(output_dir):
    """
    获取目标文件夹下已有文件的最大编号 + 1，用于重命名新文件。
    """
    pattern = re.compile(r'_(\d+)\.tiff$')
    max_index = -1

    for filename in os.listdir(output_dir):
        match = pattern.search(filename)
        if match:
            max_index = max(max_index, int(match.group(1)))

    return max_index + 1

def merge_diff_images(fixed_dataset_path, new_dataset_path, subset):
    """
    将 new_dataset_path 下的 train/val/test 的 diff 中的图片直接合并到主数据集子目录。
    """
    src_dir = os.path.join(new_dataset_path, subset, "diff")
    dst_dir = os.path.join(fixed_dataset_path, subset)

    if not os.path.exists(src_dir):
        print(f"子集 {subset} 的 diff 不存在于 {new_dataset_path}，跳过。")
        return

    # 获取目标目录下的下一个可用编号
    next_index = get_next_index(dst_dir)

    # 遍历源目录的所有文件并重命名后合并
    for filename in sorted(os.listdir(src_dir)):
        if filename.endswith(('.tiff', '.tif')):
            src_file = os.path.join(src_dir, filename)
            new_filename = f"{subset}_patch_{next_index}.tiff"
            dst_file = os.path.join(dst_dir, new_filename)
            shutil.copyfile(src_file, dst_file)
            next_index += 1

def main():
    # 固定主数据集路径
    fixed_dataset_path = "/home/huangxiheng/vscode/denoising_project/mnt/insar/datareal/clean"
    # 新数据集路径
    new_dataset_path = "/home/huangxiheng/vscode/insardata/SLC_sentinel/4.1/IW3"

    # 确保主数据集目录结构存在
    ensure_dataset_structure(fixed_dataset_path)

    # 检查记录文件，避免重复合并
    log_file = os.path.join(fixed_dataset_path, 'merged_datasets.txt')
    merged_datasets = read_appended_datasets(log_file)

    if new_dataset_path in merged_datasets:
        print(f"数据集 {new_dataset_path} 已经合并过，跳过。")
        return

    # 合并 train/val/test 的 diff 中的图片
    for subset in ['train', 'val', 'test']:
        merge_diff_images(fixed_dataset_path, new_dataset_path, subset)

    # 记录合并完成的数据集
    write_appended_dataset(log_file, new_dataset_path)
    print(f"数据集 {new_dataset_path} 的 diff 图片已成功合并到 {fixed_dataset_path}。")

if __name__ == "__main__":
    main()