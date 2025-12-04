import os
import random
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import yaml
import glob


def set_random_seed(seed=42):
    """设置所有随机种子以确保可重复性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 如果使用多GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seed set to: {seed}")


class CIFARFormatDataset(Dataset):
    """CIFAR格式数据集加载器"""
    
    def __init__(self, data_dir, classes, transform=None, mode='train'):
        """
        初始化CIFAR格式数据集
        
        Args:
            data_dir: 数据集根目录（包含train/, val/, test/子目录）
            classes: 类别列表
            transform: 数据增强变换
            mode: 'train', 'val', 或 'test'
        """
        self.data_dir = data_dir
        self.classes = classes
        self.transform = transform
        self.mode = mode
        
        # 收集所有图片路径和标签
        self.image_paths = []
        self.labels = []
        self.class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
        
        self._load_cifar_format_data()
        
        print(f"Loaded {len(self.image_paths)} images for {mode} set")
        print(f"Class distribution: {self._get_class_distribution()}")
    
    def _load_cifar_format_data(self):
        """加载CIFAR格式数据"""
        mode_dir = os.path.join(self.data_dir, self.mode)
        
        if not os.path.exists(mode_dir):
            raise ValueError(f"Directory {mode_dir} does not exist. "
                           f"Please check if data is in CIFAR format.")
        
        for class_name in self.classes:
            class_dir = os.path.join(mode_dir, class_name)
            
            if not os.path.exists(class_dir):
                print(f"Warning: Class directory {class_dir} does not exist. Skipping.")
                continue
            
            # 获取所有图片文件
            image_extensions = ['.ppm', '.jpg', '.jpeg', '.png', '.bmp', '.tiff']
            image_files = []
            for ext in image_extensions:
                # 使用小写扩展名搜索
                image_files.extend(glob.glob(os.path.join(class_dir, f"*{ext}")))
            
            # 去重（Windows上glob可能对大小写不敏感）
            image_files = list(set(image_files))
            
            # 添加到数据集
            for img_path in image_files:
                self.image_paths.append(img_path)
                self.labels.append(self.class_to_idx[class_name])
        
        # 打乱数据以确保随机性
        combined = list(zip(self.image_paths, self.labels))
        random.shuffle(combined)
        if combined:
            self.image_paths, self.labels = zip(*combined)
            self.image_paths = list(self.image_paths)
            self.labels = list(self.labels)
    
    def _get_class_distribution(self):
        """获取类别分布"""
        distribution = {}
        for label in self.labels:
            class_name = self.classes[label]
            distribution[class_name] = distribution.get(class_name, 0) + 1
        return distribution
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # 加载图片
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


class ICubDataset(Dataset):
    """iCubWorld28 数据集加载器（原始格式，保留以向后兼容）"""
    
    # 类级别缓存，用于存储已加载的数据，避免重复加载和打乱
    _data_cache = {}
    
    def __init__(self, data_dir, classes, days, max_samples_per_class=300, 
                 transform=None, mode='train', train_ratio=0.7, val_ratio=0.15):
        """
        初始化数据集
        
        Args:
            data_dir: 数据集根目录
            classes: 选择的类别列表
            days: 选择的天数列表
            max_samples_per_class: 每个类别最大样本数
            transform: 数据增强变换
            mode: 'train', 'val', 或 'test'
            train_ratio: 训练集比例
            val_ratio: 验证集比例
        """
        self.data_dir = data_dir
        self.classes = classes
        self.days = days
        self.max_samples_per_class = max_samples_per_class
        self.transform = transform
        self.mode = mode
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        
        # 收集所有图片路径和标签
        self.image_paths = []
        self.labels = []
        self.class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
        
        self._load_and_split_data()
        
        print(f"Loaded {len(self.image_paths)} images for {mode} set")
        print(f"Class distribution: {self._get_class_distribution()}")
    
    def _load_and_split_data(self):
        """加载并分割数据，使用缓存避免重复加载和打乱"""
        # 创建缓存键
        cache_key = (self.data_dir, tuple(self.classes), tuple(self.days), self.max_samples_per_class)
        
        # 检查缓存中是否已有数据
        if cache_key not in ICubDataset._data_cache:
            # 加载原始数据
            all_paths = []
            all_labels = []
            
            for class_name in self.classes:
                class_idx = self.class_to_idx[class_name]
                class_count = 0
                
                for day in self.days:
                    # 构建类别路径模式：train/day1/cup/cup1/, train/day1/cup/cup2/, 等
                    class_pattern = os.path.join(self.data_dir, 'train', day, class_name, f"{class_name}*")
                    instance_dirs = glob.glob(class_pattern)
                    
                    for instance_dir in instance_dirs:
                        if os.path.isdir(instance_dir):
                            # 获取所有 .ppm 文件
                            ppm_files = glob.glob(os.path.join(instance_dir, "*.ppm"))
                            
                            for ppm_file in ppm_files:
                                if class_count < self.max_samples_per_class:
                                    all_paths.append(ppm_file)
                                    all_labels.append(class_idx)
                                    class_count += 1
                                else:
                                    break
                        
                        if class_count >= self.max_samples_per_class:
                            break
                    
                    if class_count >= self.max_samples_per_class:
                        break
            
            # 打乱数据（使用固定的随机种子确保可重复性）
            combined = list(zip(all_paths, all_labels))
            random.shuffle(combined)
            all_paths, all_labels = zip(*combined)
            
            # 存储到缓存
            ICubDataset._data_cache[cache_key] = {
                'all_paths': list(all_paths),
                'all_labels': list(all_labels)
            }
            print(f"Data loaded and cached for key: {cache_key[:3]}...")
        
        # 从缓存获取数据
        cached_data = ICubDataset._data_cache[cache_key]
        all_paths = cached_data['all_paths']
        all_labels = cached_data['all_labels']
        
        # 根据模式划分数据
        total_samples = len(all_paths)
        train_end = int(total_samples * self.train_ratio)
        val_end = train_end + int(total_samples * self.val_ratio)
        
        if self.mode == 'train':
            self.image_paths = all_paths[:train_end]
            self.labels = all_labels[:train_end]
        elif self.mode == 'val':
            self.image_paths = all_paths[train_end:val_end]
            self.labels = all_labels[train_end:val_end]
        elif self.mode == 'test':
            self.image_paths = all_paths[val_end:]
            self.labels = all_labels[val_end:]
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
    
    def _get_class_distribution(self):
        """获取类别分布"""
        distribution = {}
        for label in self.labels:
            class_name = self.classes[label]
            distribution[class_name] = distribution.get(class_name, 0) + 1
        return distribution
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # 加载图片
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_transforms(image_size=128, augment=True):
    """获取数据转换"""
    if augment:
        train_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform


def detect_data_format(data_dir):
    """检测数据格式：'cifar' 或 'original'"""
    # 检查是否是CIFAR格式（包含train/, val/, test/目录）
    cifar_dirs = ['train', 'val', 'test']
    cifar_format = all(os.path.exists(os.path.join(data_dir, d)) for d in cifar_dirs)
    
    if cifar_format:
        return 'cifar'
    
    # 检查是否是原始格式（包含train/day1/等目录）
    train_dir = os.path.join(data_dir, 'train')
    if os.path.exists(train_dir):
        # 检查是否有day1, day2等子目录
        subdirs = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
        if any(d.startswith('day') for d in subdirs):
            return 'original'
    
    # 无法确定格式
    return 'unknown'


def create_data_loaders(config, data_dir, data_format='auto'):
    """
    创建数据加载器
    
    Args:
        config: 配置字典
        data_dir: 数据集目录
        data_format: 数据格式，'auto'（自动检测），'cifar' 或 'original'
    """
    # 从配置中获取参数
    classes = config['data']['selected_classes']
    batch_size = config['training']['batch_size']
    image_size = config['data']['image_size']
    
    # 设置随机种子以确保可重复性
    seed = config['training'].get('random_seed', 42)
    set_random_seed(seed)
    
    # 自动检测数据格式
    if data_format == 'auto':
        data_format = detect_data_format(data_dir)
        print(f"Auto-detected data format: {data_format}")
    
    # 获取数据转换
    train_transform, val_transform = get_transforms(image_size, augment=True)
    
    if data_format == 'cifar':
        # 使用CIFAR格式数据集
        print(f"Using CIFAR format dataset from: {data_dir}")
        
        # 创建数据集
        train_dataset = CIFARFormatDataset(
            data_dir=data_dir,
            classes=classes,
            transform=train_transform,
            mode='train'
        )
        
        val_dataset = CIFARFormatDataset(
            data_dir=data_dir,
            classes=classes,
            transform=val_transform,
            mode='val'
        )
        
        test_dataset = CIFARFormatDataset(
            data_dir=data_dir,
            classes=classes,
            transform=val_transform,
            mode='test'
        )
        
    elif data_format == 'original':
        # 使用原始格式数据集
        print(f"Using original format dataset from: {data_dir}")
        
        # 从配置中获取原始格式特有的参数
        days = config['data']['days_to_use']
        max_samples = config['data']['max_samples_per_class']
        train_ratio = config['data']['train_ratio']
        val_ratio = config['data']['val_ratio']
        
        # 创建数据集
        train_dataset = ICubDataset(
            data_dir=data_dir,
            classes=classes,
            days=days,
            max_samples_per_class=max_samples,
            transform=train_transform,
            mode='train',
            train_ratio=train_ratio,
            val_ratio=val_ratio
        )
        
        val_dataset = ICubDataset(
            data_dir=data_dir,
            classes=classes,
            days=days,
            max_samples_per_class=max_samples,
            transform=val_transform,
            mode='val',
            train_ratio=train_ratio,
            val_ratio=val_ratio
        )
        
        test_dataset = ICubDataset(
            data_dir=data_dir,
            classes=classes,
            days=days,
            max_samples_per_class=max_samples,
            transform=val_transform,
            mode='test',
            train_ratio=train_ratio,
            val_ratio=val_ratio
        )
        
    else:
        raise ValueError(f"Unknown data format: {data_format}. "
                       f"Supported formats: 'cifar', 'original', 'auto'")
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Windows 上设置为 0
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


def load_config(config_path='config.yaml'):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def export_to_cifar_format(config, data_dir, output_dir='icub_cifar_format'):
    """
    将分割后的数据集导出为CIFAR格式的目录结构
    
    Args:
        config: 配置字典
        data_dir: 原始数据集目录
        output_dir: 输出目录
    """
    import shutil
    from tqdm import tqdm
    
    print(f"Exporting dataset to CIFAR format in: {output_dir}")
    
    # 从配置中获取参数
    classes = config['data']['selected_classes']
    days = config['data']['days_to_use']
    max_samples = config['data']['max_samples_per_class']
    train_ratio = config['data']['train_ratio']
    val_ratio = config['data']['val_ratio']
    
    # 设置随机种子以确保可重复性
    seed = config['training'].get('random_seed', 42)
    set_random_seed(seed)
    
    # 创建输出目录结构
    train_dir = os.path.join(output_dir, 'train')
    val_dir = os.path.join(output_dir, 'val')
    test_dir = os.path.join(output_dir, 'test')
    
    for dir_path in [train_dir, val_dir, test_dir]:
        os.makedirs(dir_path, exist_ok=True)
        # 为每个类别创建子目录
        for class_name in classes:
            os.makedirs(os.path.join(dir_path, class_name), exist_ok=True)
    
    # 创建数据集以获取分割信息
    train_dataset = ICubDataset(
        data_dir=data_dir,
        classes=classes,
        days=days,
        max_samples_per_class=max_samples,
        transform=None,
        mode='train',
        train_ratio=train_ratio,
        val_ratio=val_ratio
    )
    
    val_dataset = ICubDataset(
        data_dir=data_dir,
        classes=classes,
        days=days,
        max_samples_per_class=max_samples,
        transform=None,
        mode='val',
        train_ratio=train_ratio,
        val_ratio=val_ratio
    )
    
    test_dataset = ICubDataset(
        data_dir=data_dir,
        classes=classes,
        days=days,
        max_samples_per_class=max_samples,
        transform=None,
        mode='test',
        train_ratio=train_ratio,
        val_ratio=val_ratio
    )
    
    def copy_dataset(dataset, target_dir, dataset_name):
        """复制数据集到目标目录"""
        print(f"\nCopying {dataset_name} set ({len(dataset)} images)...")
        
        # 统计每个类别的数量
        class_counts = {class_name: 0 for class_name in classes}
        
        for idx in tqdm(range(len(dataset)), desc=f"Copying {dataset_name}"):
            img_path = dataset.image_paths[idx]
            label = dataset.labels[idx]
            class_name = classes[label]
            
            # 生成目标文件名
            class_counts[class_name] += 1
            filename = os.path.basename(img_path)
            # 确保文件名唯一
            new_filename = f"{class_name}_{class_counts[class_name]:04d}{os.path.splitext(filename)[1]}"
            
            target_path = os.path.join(target_dir, class_name, new_filename)
            
            # 复制文件
            shutil.copy2(img_path, target_path)
        
        print(f"{dataset_name} class distribution: {class_counts}")
        return class_counts
    
    # 复制各个数据集
    train_counts = copy_dataset(train_dataset, train_dir, "train")
    val_counts = copy_dataset(val_dataset, val_dir, "val")
    test_counts = copy_dataset(test_dataset, test_dir, "test")
    
    # 保存数据集信息
    info = {
        'total_images': len(train_dataset) + len(val_dataset) + len(test_dataset),
        'train_images': len(train_dataset),
        'val_images': len(val_dataset),
        'test_images': len(test_dataset),
        'classes': classes,
        'class_distribution': {
            'train': train_counts,
            'val': val_counts,
            'test': test_counts
        },
        'config': {
            'data_dir': data_dir,
            'days': days,
            'max_samples_per_class': max_samples,
            'train_ratio': train_ratio,
            'val_ratio': val_ratio,
            'random_seed': seed
        }
    }
    
    # 保存信息文件
    import json
    info_file = os.path.join(output_dir, 'dataset_info.json')
    with open(info_file, 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Dataset exported successfully to: {output_dir}")
    print(f"   - Train: {len(train_dataset)} images")
    print(f"   - Val: {len(val_dataset)} images")
    print(f"   - Test: {len(test_dataset)} images")
    print(f"   - Total: {info['total_images']} images")
    print(f"   - Info file: {info_file}")
    
    return output_dir


if __name__ == "__main__":
    # 测试数据加载器
    config = load_config('config.yaml')
    data_dir = '../iCubWorld28_128x128'  # 相对于当前目录的数据集路径
    
    print("Testing data loader...")
    train_loader, val_loader, test_loader = create_data_loaders(config, data_dir)
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # 检查一个批次
    for images, labels in train_loader:
        print(f"Batch shape: {images.shape}")
        print(f"Labels: {labels[:10]}")
        break
    
    # 测试导出功能
    print("\n" + "="*60)
    print("Testing export to CIFAR format...")
    export_to_cifar_format(config, data_dir, output_dir='test_cifar_format')
