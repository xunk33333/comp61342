#!/usr/bin/env python3
"""
CIFAR-10 数据集转换为图片格式脚本
将 CIFAR-10 二进制数据转换为 PPM 图片格式，以便 CIFARFormatDataset 可以加载
"""

import pickle
import os
import numpy as np
from PIL import Image
import json
import argparse
import sys


def load_cifar10_batch(filepath):
    """加载单个 CIFAR-10 批次文件
    
    Args:
        filepath: 批次文件路径
        
    Returns:
        dict: 包含数据和标签的字典
    """
    try:
        with open(filepath, 'rb') as f:
            data = pickle.load(f, encoding='bytes')
        return data
    except Exception as e:
        print(f"错误：无法加载文件 {filepath}: {e}")
        return None


def convert_to_images(data, labels, label_names):
    """将二进制数据转换为图像列表
    
    Args:
        data: 图像数据数组，形状为 (num_samples, 3072)
        labels: 标签列表
        label_names: 类别名称列表
        
    Returns:
        list: 包含 (图像数组, 标签索引, 类别名称) 的元组列表
    """
    images = []
    num_samples = data.shape[0]
    
    print(f"  转换 {num_samples} 张图片...")
    
    for i in range(num_samples):
        # 获取单个图像数据
        img_data = data[i]
        
        # 重塑为 32x32x3 (RGB)
        # CIFAR-10 数据格式：3072 = 3 * 32 * 32，按通道顺序存储
        # 先重塑为 3x32x32，然后转置为 32x32x3
        img = img_data.reshape(3, 32, 32).transpose(1, 2, 0)
        
        # 确保数据类型为 uint8
        img = img.astype(np.uint8)
        
        label_idx = labels[i]
        class_name = label_names[label_idx]
        
        images.append((img, label_idx, class_name))
    
    return images


def save_images(images, output_dir, start_index=0):
    """保存图像到指定目录
    
    Args:
        images: 图像列表，每个元素为 (图像数组, 标签索引, 类别名称)
        output_dir: 输出目录
        start_index: 起始索引（用于文件名编号）
        
    Returns:
        dict: 每个类别的图片数量统计
    """
    counts = {}
    
    for i, (img_array, label, class_name) in enumerate(images):
        if class_name not in counts:
            counts[class_name] = 0
        
        counts[class_name] += 1
        
        # 创建图像对象
        img = Image.fromarray(img_array)
        
        # 构建文件路径 - 确保使用小写 .ppm 扩展名
        filename = f"{class_name}_{counts[class_name]:04d}.ppm"
        filepath = os.path.join(output_dir, class_name, filename)
        
        # 保存为 PPM 格式
        img.save(filepath, format='PPM')
        
        # 每100张图片显示一次进度
        if (i + 1) % 100 == 0:
            print(f"    已保存 {i + 1}/{len(images)} 张图片")
    
    return counts


def create_directory_structure(base_dir, classes):
    """创建目录结构
    
    Args:
        base_dir: 基础目录
        classes: 类别名称列表
    """
    print(f"创建目录结构: {base_dir}")
    
    for split in ['train', 'val', 'test']:
        split_dir = os.path.join(base_dir, split)
        os.makedirs(split_dir, exist_ok=True)
        
        for class_name in classes:
            class_dir = os.path.join(split_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)
    
    print("  目录结构创建完成")


def load_label_names(input_dir):
    """加载类别名称
    
    Args:
        input_dir: 输入目录（包含 batches.meta 文件）
        
    Returns:
        list: 类别名称列表
    """
    meta_file = os.path.join(input_dir, 'batches.meta')
    
    try:
        with open(meta_file, 'rb') as f:
            meta = pickle.load(f, encoding='bytes')
        
        # 解码字节字符串为普通字符串
        label_names = []
        for name_bytes in meta[b'label_names']:
            if isinstance(name_bytes, bytes):
                label_names.append(name_bytes.decode('utf-8'))
            else:
                label_names.append(str(name_bytes))
        
        print(f"加载了 {len(label_names)} 个类别: {', '.join(label_names)}")
        return label_names
    
    except Exception as e:
        print(f"错误：无法加载类别名称文件 {meta_file}: {e}")
        # 返回默认的 CIFAR-10 类别名称
        return ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                'dog', 'frog', 'horse', 'ship', 'truck']


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='将 CIFAR-10 数据集转换为图片格式')
    parser.add_argument('--input-dir', default='cifar-10-batches-py',
                       help='CIFAR-10 二进制文件目录 (默认: cifar-10-batches-py)')
    parser.add_argument('--output-dir', default='cifar10_images',
                       help='输出图片目录 (默认: cifar10_images)')
    parser.add_argument('--train-split', type=float, default=0.9,
                       help='训练集比例 (默认: 0.9)')
    parser.add_argument('--val-split', type=float, default=0.1,
                       help='验证集比例 (默认: 0.1)')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子 (默认: 42)')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("CIFAR-10 数据集转换为图片格式")
    print("=" * 60)
    print(f"输入目录: {args.input_dir}")
    print(f"输出目录: {args.output_dir}")
    print(f"训练集比例: {args.train_split}")
    print(f"验证集比例: {args.val_split}")
    print(f"随机种子: {args.seed}")
    print()
    
    # 设置随机种子
    np.random.seed(args.seed)
    
    # 检查输入目录是否存在
    if not os.path.exists(args.input_dir):
        print(f"错误：输入目录不存在: {args.input_dir}")
        sys.exit(1)
    
    # 加载类别名称
    label_names = load_label_names(args.input_dir)
    
    # 创建目录结构
    create_directory_structure(args.output_dir, label_names)
    
    # 加载所有训练数据
    print("\n加载训练数据...")
    all_train_images = []
    
    for i in range(1, 6):
        batch_file = os.path.join(args.input_dir, f'data_batch_{i}')
        print(f"  加载批次 {i}: {batch_file}")
        
        data = load_cifar10_batch(batch_file)
        if data is None:
            continue
        
        batch_data = data[b'data']
        batch_labels = data[b'labels']
        
        # 转换为图像
        batch_images = convert_to_images(batch_data, batch_labels, label_names)
        all_train_images.extend(batch_images)
        
        print(f"    批次 {i} 完成: {len(batch_images)} 张图片")
    
    print(f"训练数据加载完成: 总共 {len(all_train_images)} 张图片")
    
    # 加载测试数据
    print("\n加载测试数据...")
    test_batch_file = os.path.join(args.input_dir, 'test_batch')
    print(f"  加载测试批次: {test_batch_file}")
    
    test_data = load_cifar10_batch(test_batch_file)
    if test_data is None:
        print("错误：无法加载测试数据")
        sys.exit(1)
    
    test_images = convert_to_images(test_data[b'data'], test_data[b'labels'], label_names)
    print(f"测试数据加载完成: {len(test_images)} 张图片")
    
    # 打乱训练数据
    print("\n打乱训练数据...")
    np.random.shuffle(all_train_images)
    
    # 分割训练数据为训练集和验证集
    num_train_total = len(all_train_images)
    num_train = int(num_train_total * args.train_split)
    num_val = num_train_total - num_train
    
    print(f"分割训练数据: {num_train} 张训练, {num_val} 张验证")
    
    train_set = all_train_images[:num_train]
    val_set = all_train_images[num_train:]
    
    # 保存图像
    print("\n保存图像...")
    
    print("保存训练集...")
    train_counts = save_images(train_set, os.path.join(args.output_dir, 'train'))
    
    print("保存验证集...")
    val_counts = save_images(val_set, os.path.join(args.output_dir, 'val'))
    
    print("保存测试集...")
    test_counts = save_images(test_images, os.path.join(args.output_dir, 'test'))
    
    # 创建数据集信息文件
    info = {
        'total_images': len(all_train_images) + len(test_images),
        'train_images': len(train_set),
        'val_images': len(val_set),
        'test_images': len(test_images),
        'classes': label_names,
        'class_distribution': {
            'train': train_counts,
            'val': val_counts,
            'test': test_counts
        },
        'image_format': 'PPM',
        'image_size': '32x32',
        'source': 'CIFAR-10 dataset',
        'split_ratios': {
            'train': args.train_split,
            'val': args.val_split,
            'test': 1.0  # 测试集使用原始测试数据
        },
        'random_seed': args.seed
    }
    
    info_file = os.path.join(args.output_dir, 'dataset_info.json')
    with open(info_file, 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    
    print("\n" + "=" * 60)
    print("转换完成！")
    print("=" * 60)
    print(f"输出目录: {args.output_dir}")
    print(f"训练集: {len(train_set)} 张图片")
    print(f"验证集: {len(val_set)} 张图片")
    print(f"测试集: {len(test_images)} 张图片")
    print(f"总计: {info['total_images']} 张图片")
    print(f"数据集信息文件: {info_file}")
    print()
    
    # 打印类别分布
    print("类别分布:")
    for split_name, counts in [('训练集', train_counts), ('验证集', val_counts), ('测试集', test_counts)]:
        print(f"  {split_name}:")
        for class_name in label_names:
            count = counts.get(class_name, 0)
            print(f"    {class_name}: {count} 张")
    
    print("\n✅ 转换完成！现在可以使用 CIFARFormatDataset 加载数据了。")
    print(f"   数据目录: {args.output_dir}")
    print(f"   类别: {', '.join(label_names)}")


if __name__ == '__main__':
    main()
