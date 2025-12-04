"""
测试Bag of Visual Words系统
使用test_cifar_format数据集进行测试
"""

import numpy as np
import cv2
import os
import sys
import logging
from pathlib import Path
from typing import List, Tuple

# 添加当前目录到路径
sys.path.append('.')

from bovw_pipeline import BoVWPipeline
from bovw_config_manager import ConfigManager

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_test_cifar_format_dataset(data_dir: str = 'test_cifar_format', 
                                  max_images_per_class: int = 50) -> Tuple[List[np.ndarray], List[int], List[str]]:
    """
    加载test_cifar_format数据集
    
    参数:
        data_dir: 数据集目录
        max_images_per_class: 每个类别的最大图像数量
    
    返回:
        images: 图像列表
        labels: 标签列表
        class_names: 类别名称列表
    """
    images = []
    labels = []
    class_names = []
    
    # 获取类别目录
    train_dir = os.path.join(data_dir, 'train')
    if not os.path.exists(train_dir):
        raise ValueError(f"训练目录不存在: {train_dir}")
    
    # 获取类别
    classes = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])
    class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}
    class_names = classes
    
    logger.info(f"找到 {len(classes)} 个类别: {classes}")
    
    # 加载图像
    for cls_name in classes:
        cls_dir = os.path.join(train_dir, cls_name)
        cls_idx = class_to_idx[cls_name]
        
        # 获取图像文件
        image_files = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.ppm', '.jpg', '.jpeg', '.png'))]
        
        # 限制每个类别的图像数量
        if max_images_per_class > 0:
            image_files = image_files[:max_images_per_class]
        
        logger.info(f"加载类别 '{cls_name}' 的图像: {len(image_files)} 张")
        
        for img_file in image_files:
            img_path = os.path.join(cls_dir, img_file)
            
            try:
                # 读取图像
                img = cv2.imread(img_path)
                if img is None:
                    logger.warning(f"无法读取图像: {img_path}")
                    continue
                
                # 调整图像大小以加快处理速度
                img_resized = cv2.resize(img, (128, 128))
                
                images.append(img_resized)
                labels.append(cls_idx)
                
            except Exception as e:
                logger.error(f"处理图像时出错 {img_path}: {e}")
    
    logger.info(f"总共加载 {len(images)} 张图像，{len(classes)} 个类别")
    
    return images, labels, class_names


def split_dataset(images: List[np.ndarray], labels: List[int], 
                 train_ratio: float = 0.8) -> Tuple:
    """
    分割数据集为训练集和测试集
    
    参数:
        images: 图像列表
        labels: 标签列表
        train_ratio: 训练集比例
    
    返回:
        train_images, train_labels, test_images, test_labels
    """
    from sklearn.model_selection import train_test_split
    
    # 转换为numpy数组
    images_array = np.array(images)
    labels_array = np.array(labels)
    
    # 分割数据集
    train_images, test_images, train_labels, test_labels = train_test_split(
        images_array, labels_array, 
        train_size=train_ratio, 
        stratify=labels_array,
        random_state=42
    )
    
    # 转换回列表
    train_images_list = [img for img in train_images]
    test_images_list = [img for img in test_images]
    
    logger.info(f"数据集分割: 训练集 {len(train_images_list)} 张, 测试集 {len(test_images_list)} 张")
    
    return train_images_list, train_labels.tolist(), test_images_list, test_labels.tolist()


def test_basic_pipeline():
    """测试基本管道"""
    logger.info("=" * 60)
    logger.info("测试基本BoVW管道")
    logger.info("=" * 60)
    
    # 加载数据集
    try:
        images, labels, class_names = load_test_cifar_format_dataset(
            data_dir='test_cifar_format',
            max_images_per_class=30  # 限制数量以加快测试
        )
        
        if len(images) == 0:
            logger.error("没有加载到图像，请检查数据集路径")
            return
        
        # 分割数据集
        train_images, train_labels, test_images, test_labels = split_dataset(
            images, labels, train_ratio=0.7
        )
        
    except Exception as e:
        logger.error(f"加载数据集时出错: {e}")
        # 使用模拟数据作为备选
        logger.info("使用模拟数据进行测试")
        np.random.seed(42)
        n_train = 50
        n_test = 15
        image_size = (64, 64, 3)
        
        train_images = [np.random.randint(0, 255, image_size, dtype=np.uint8) for _ in range(n_train)]
        test_images = [np.random.randint(0, 255, image_size, dtype=np.uint8) for _ in range(n_test)]
        
        train_labels = np.random.randint(0, 7, n_train).tolist()
        test_labels = np.random.randint(0, 7, n_test).tolist()
        class_names = [f'class_{i}' for i in range(7)]
    
    # 创建配置
    config = {
        'experiment': 'bovw_test_experiment',
        'output_dir': 'bovw_test_results',
        'feature_extractor': {
            'type': 'sift',
            'n_features': 100
        },
        'vocabulary': {
            'type': 'kmeans',
            'size': 100,
            'max_iter': 50,
            'random_state': 42
        },
        'encoder': {
            'type': 'bow',
            'normalization': 'l2',
            'use_tfidf': False
        },
        'classifier': {
            'type': 'svm',
            'svm_c': 1.0,
            'svm_kernel': 'rbf',
            'svm_gamma': 'scale'
        },
        'training': {
            'grid_search': False,
            'cv_folds': 3
        }
    }
    
    # 保存配置
    config_path = 'bovw_test_config.yaml'
    config_manager = ConfigManager()
    # 创建配置对象
    from bovw_config_manager import BoVWConfig
    # 由于BoVWConfig需要复杂的结构，我们直接保存字典
    import yaml
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    logger.info(f"配置已保存到 {config_path}")
    
    # 创建并运行管道
    pipeline = BoVWPipeline(config)
    
    try:
        summary = pipeline.run_full_pipeline(
            train_images, train_labels,
            test_images, test_labels,
            grid_search=False
        )
        
        logger.info("\n" + "=" * 60)
        logger.info("测试结果摘要")
        logger.info("=" * 60)
        logger.info(f"实验名称: {summary['experiment_name']}")
        logger.info(f"类别数量: {len(class_names)}")
        logger.info(f"类别名称: {class_names}")
        logger.info(f"视觉词典大小: {summary['vocabulary_size']}")
        logger.info(f"训练样本数: {summary['training_samples']}")
        logger.info(f"测试样本数: {summary['test_samples']}")
        logger.info(f"训练准确率: {summary['train_accuracy']:.4f}")
        logger.info(f"测试准确率: {summary['test_accuracy']:.4f}")
        logger.info(f"总时间: {summary['total_time_seconds']:.2f} 秒")
        
        # 测试预测功能
        if len(test_images) > 5:
            test_samples = test_images[:5]
            predictions = pipeline.predict(test_samples)
            logger.info(f"\n前5个测试样本的预测: {predictions}")
            logger.info(f"真实标签: {test_labels[:5]}")
            
            # 计算准确率
            correct = sum(1 for pred, true in zip(predictions, test_labels[:5]) if pred == true)
            logger.info(f"前5个样本的准确率: {correct}/5 = {correct/5:.2f}")
        
        return summary
        
    except Exception as e:
        logger.error(f"运行管道时出错: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_different_configurations():
    """测试不同的配置"""
    logger.info("\n" + "=" * 60)
    logger.info("测试不同配置")
    logger.info("=" * 60)
    
    # 创建模拟数据
    np.random.seed(42)
    n_train = 80
    n_test = 20
    image_size = (64, 64, 3)
    
    train_images = [np.random.randint(0, 255, image_size, dtype=np.uint8) for _ in range(n_train)]
    test_images = [np.random.randint(0, 255, image_size, dtype=np.uint8) for _ in range(n_test)]
    
    train_labels = np.random.randint(0, 5, n_train).tolist()
    test_labels = np.random.randint(0, 5, n_test).tolist()
    
    # 不同的配置
    configs = [
        {
            'experiment': 'config1_sift_kmeans_svm',
            'feature_extractor': {'type': 'sift', 'n_features': 100},
            'vocabulary': {'type': 'kmeans', 'size': 100},
            'encoder': {'type': 'bow', 'normalization': 'l2'},
            'classifier': {'type': 'svm', 'svm_c': 1.0}
        },
        {
            'experiment': 'config2_orb_kmeans_rf',
            'feature_extractor': {'type': 'orb', 'n_features': 100},
            'vocabulary': {'type': 'kmeans', 'size': 100},
            'encoder': {'type': 'bow', 'normalization': 'l1'},
            'classifier': {'type': 'random_forest', 'rf_n_estimators': 50}
        },
        {
            'experiment': 'config3_sift_gmm_lr',
            'feature_extractor': {'type': 'sift', 'n_features': 100},
            'vocabulary': {'type': 'gmm', 'size': 50},
            'encoder': {'type': 'bow', 'normalization': 'l2'},
            'classifier': {'type': 'logistic_regression', 'lr_c': 1.0}
        }
    ]
    
    results = []
    
    for config in configs:
        logger.info(f"\n测试配置: {config['experiment']}")
        
        # 添加公共配置
        full_config = {
            'experiment': config['experiment'],
            'output_dir': 'config_test_results',
            'feature_extractor': config['feature_extractor'],
            'vocabulary': config['vocabulary'],
            'encoder': config['encoder'],
            'classifier': config['classifier'],
            'training': {'grid_search': False}
        }
        
        try:
            pipeline = BoVWPipeline(full_config)
            summary = pipeline.run_full_pipeline(
                train_images, train_labels,
                test_images, test_labels,
                grid_search=False
            )
            
            results.append({
                'experiment': config['experiment'],
                'test_accuracy': summary['test_accuracy'],
                'train_accuracy': summary['train_accuracy'],
                'vocabulary_size': summary['vocabulary_size'],
                'time': summary['total_time_seconds']
            })
            
            logger.info(f"  测试准确率: {summary['test_accuracy']:.4f}")
            logger.info(f"  训练准确率: {summary['train_accuracy']:.4f}")
            logger.info(f"  时间: {summary['total_time_seconds']:.2f} 秒")
            
        except Exception as e:
            logger.error(f"  配置测试失败: {e}")
            results.append({
                'experiment': config['experiment'],
                'error': str(e),
                'success': False
            })
    
    # 打印结果比较
    logger.info("\n" + "=" * 60)
    logger.info("配置比较结果")
    logger.info("=" * 60)
    
    successful_results = [r for r in results if 'test_accuracy' in r]
    if successful_results:
        successful_results.sort(key=lambda x: x['test_accuracy'], reverse=True)
        
        for i, result in enumerate(successful_results, 1):
            logger.info(f"{i}. {result['experiment']}: "
                       f"测试准确率={result['test_accuracy']:.4f}, "
                       f"训练准确率={result['train_accuracy']:.4f}, "
                       f"时间={result['time']:.2f}秒")
    
    return results


def test_system_components():
    """测试系统各个组件"""
    logger.info("\n" + "=" * 60)
    logger.info("测试系统组件")
    logger.info("=" * 60)
    
    # 测试特征提取器
    logger.info("测试特征提取器...")
    from feature_extractors import FeatureExtractorFactory
    
    test_image = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
    
    extractor_types = ['sift', 'orb']
    for extractor_type in extractor_types:
        try:
            extractor = FeatureExtractorFactory.create(extractor_type, {'n_features': 50})
            feature = extractor.extract_features(test_image)
            if feature:
                logger.info(f"  {extractor_type.upper()}: 提取到 {len(feature.keypoints)} 个关键点")
            else:
                logger.warning(f"  {extractor_type.upper()}: 未提取到特征")
        except Exception as e:
            logger.error(f"  {extractor_type.upper()}: 错误 - {e}")
    
    # 测试视觉词典构建器
    logger.info("\n测试视觉词典构建器...")
    from vocabulary_builders import VocabularyBuilderFactory
    
    test_descriptors = np.random.randn(100, 128).astype(np.float32)
    
    builder_types = ['kmeans', 'minibatch_kmeans']
    for builder_type in builder_types:
        try:
            builder = VocabularyBuilderFactory.create(builder_type, {'size': 50, 'max_iter': 10})
            vocabulary = builder.build_vocabulary(test_descriptors)
            logger.info(f"  {builder_type}: 构建词典大小 {vocabulary.shape}")
        except Exception as e:
            logger.error(f"  {builder_type}: 错误 - {e}")
    
    # 测试编码器
    logger.info("\n测试编码器...")
    from encoders import EncoderFactory
    
    test_vocabulary = np.random.randn(50, 128).astype(np.float32)
    
    encoder_types = ['bow']
    for encoder_type in encoder_types:
        try:
            encoder = EncoderFactory.create(encoder_type, {'normalization': 'l2'})
            encoder.set_vocabulary(test_vocabulary)
            features = encoder.encode(test_descriptors[:10])
            logger.info(f"  {encoder_type.upper()}: 编码特征维度 {features.shape}")
        except Exception as e:
            logger.error(f"  {encoder_type.upper()}: 错误 - {e}")
    
    # 测试分类器
    logger.info("\n测试分类器...")
    from classifiers import ClassifierFactory
    
    X_train = np.random.randn(50, 100)
    y_train = np.random.randint(0, 5, 50)
    
    classifier_types = ['svm', 'random_forest']
    for classifier_type in classifier_types:
        try:
            classifier = ClassifierFactory.create(classifier_type, {})
            train_result = classifier.train(X_train, y_train, grid_search=False)
            logger.info(f"  {classifier_type}: 训练准确率 {train_result['train_accuracy']:.4f}")
        except Exception as e:
            logger.error(f"  {classifier_type}: 错误 - {e}")
    
    logger.info("\n所有组件测试完成！")


def main():
    """主函数"""
    logger.info("开始测试Bag of Visual Words系统")
    
    # 测试系统组件
    test_system_components()
    
    # 测试基本管道
    summary = test_basic_pipeline()
    
    # 测试不同配置
    if summary and summary.get('test_accuracy', 0) > 0.3:  # 如果基本管道工作正常
        test_different_configurations()
    
    logger.info("\n" + "=" * 60)
    logger.info("测试完成！")
    logger.info("=" * 60)
    
    # 检查生成的文件
    output_dirs = ['bovw_test_results', 'config_test_results']
    for output_dir in output_dirs:
        if os.path.exists(output_dir):
            files = os.listdir(output_dir)
            logger.info(f"\n{output_dir} 中的文件:")
            for file in files:
                file_path = os.path.join(output_dir, file)
                size = os.path.getsize(file_path) if os.path.isfile(file_path) else 0
                logger.info(f"  {file} ({size} 字节)")


if __name__ == "__main__":
    main()
