#!/usr/bin/env python3
"""
直接检查图片文件数量
"""

import os
import glob

def count_images_in_directory(root_dir):
    """统计目录中的图片文件数量"""
    total = 0
    for split in ['train', 'val', 'test']:
        split_dir = os.path.join(root_dir, split)
        if not os.path.exists(split_dir):
            continue
            
        for class_dir in os.listdir(split_dir):
            class_path = os.path.join(split_dir, class_dir)
            if not os.path.isdir(class_path):
                continue
                
            # 统计 .ppm 文件
            ppm_files = glob.glob(os.path.join(class_path, "*.ppm"))
            ppm_files_upper = glob.glob(os.path.join(class_path, "*.PPM"))
            total += len(ppm_files) + len(ppm_files_upper)
            
            print(f"  {split}/{class_dir}: {len(ppm_files) + len(ppm_files_upper)} 张图片")
    
    return total

def main():
    print("检查 cifar10_images 目录中的图片数量")
    print("=" * 60)
    
    data_dir = 'cifar10_images'
    
    # 检查每个分割的图片数量
    for split in ['train', 'val', 'test']:
        split_dir = os.path.join(data_dir, split)
        if not os.path.exists(split_dir):
            print(f"警告: {split_dir} 不存在")
            continue
            
        split_total = 0
        print(f"\n{split} 集:")
        
        for class_name in os.listdir(split_dir):
            class_dir = os.path.join(split_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
                
            ppm_files = glob.glob(os.path.join(class_dir, "*.ppm"))
            ppm_files_upper = glob.glob(os.path.join(class_dir, "*.PPM"))
            class_count = len(ppm_files) + len(ppm_files_upper)
            split_total += class_count
            
            print(f"  {class_name}: {class_count} 张图片")
        
        print(f"  {split} 集总计: {split_total} 张图片")
    
    # 总计
    total = count_images_in_directory(data_dir)
    print(f"\n所有图片总计: {total} 张图片")
    
    # 从 dataset_info.json 读取预期数量
    import json
    with open(os.path.join(data_dir, 'dataset_info.json'), 'r', encoding='utf-8') as f:
        dataset_info = json.load(f)
    
    print(f"\n从 dataset_info.json 读取的预期数量:")
    print(f"  训练集: {dataset_info['train_images']}")
    print(f"  验证集: {dataset_info['val_images']}")
    print(f"  测试集: {dataset_info['test_images']}")
    print(f"  总计: {dataset_info['total_images']}")
    
    # 验证
    expected_total = dataset_info['total_images']
    if total == expected_total:
        print(f"\n✅ 验证通过: 实际图片数量 ({total}) 与预期 ({expected_total}) 一致")
    else:
        print(f"\n❌ 验证失败: 实际图片数量 ({total}) 与预期 ({expected_total}) 不一致")

if __name__ == '__main__':
    main()
