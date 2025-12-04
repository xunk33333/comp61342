"""
超参数搜索实验
运行bovw_config.yaml中定义的所有超参数组合
"""

import numpy as np
import cv2
import os
import sys
import logging
import json
import yaml
from pathlib import Path
from typing import List, Dict, Any, Tuple
import itertools
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# 添加当前目录到路径
sys.path.append('.')

from bovw_pipeline import BoVWPipeline
from test_bovw_system import load_test_cifar_format_dataset, split_dataset

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = 'bovw_config.yaml') -> Dict[str, Any]:
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def generate_hyperparameter_combinations(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """生成所有超参数组合"""
    hyperparam_config = config.get('hyperparameter_search', {})
    
    # 获取搜索空间
    feature_extractor_types = hyperparam_config.get('feature_extractor_types', ['sift'])
    vocabulary_sizes = hyperparam_config.get('vocabulary_sizes', [500])
    classifier_types = hyperparam_config.get('classifier_types', ['svm'])
    svm_c_values = hyperparam_config.get('svm_c_values', [1.0])
    svm_kernels = hyperparam_config.get('svm_kernels', ['rbf'])
    random_forest_n_estimators = hyperparam_config.get('random_forest_n_estimators', [100])
    
    combinations = []
    
    # 生成所有组合
    for feat_type in feature_extractor_types:
        for vocab_size in vocabulary_sizes:
            for clf_type in classifier_types:
                if clf_type == 'svm':
                    for c_value in svm_c_values:
                        for kernel in svm_kernels:
                            config_dict = create_config_dict(
                                config, feat_type, vocab_size, clf_type,
                                svm_c=c_value, svm_kernel=kernel
                            )
                            combinations.append(config_dict)
                elif clf_type == 'random_forest':
                    for n_estimators in random_forest_n_estimators:
                        config_dict = create_config_dict(
                            config, feat_type, vocab_size, clf_type,
                            rf_n_estimators=n_estimators
                        )
                        combinations.append(config_dict)
                else:  # logistic_regression 或其他
                    config_dict = create_config_dict(
                        config, feat_type, vocab_size, clf_type
                    )
                    combinations.append(config_dict)
    
    logger.info(f"生成了 {len(combinations)} 个超参数组合")
    return combinations


def create_config_dict(base_config: Dict[str, Any], 
                      feature_extractor_type: str,
                      vocabulary_size: int,
                      classifier_type: str,
                      **kwargs) -> Dict[str, Any]:
    """创建单个实验配置"""
    # 基础配置
    bovw_config = base_config.get('bovw', {})
    
    # 创建新配置
    config = {
        'experiment': f"hp_search_{feature_extractor_type}_vocab{vocabulary_size}_{classifier_type}",
        'output_dir': 'hyperparameter_search_results',
        'feature_extractor': {
            'type': feature_extractor_type,
            'n_features': bovw_config.get('feature_extractor', {}).get('n_features', 0)
        },
        'vocabulary': {
            'type': bovw_config.get('vocabulary', {}).get('type', 'kmeans'),
            'size': vocabulary_size,
            'max_iter': bovw_config.get('vocabulary', {}).get('max_iter', 300),
            'random_state': bovw_config.get('vocabulary', {}).get('random_state', 42)
        },
        'encoder': {
            'type': bovw_config.get('encoding', {}).get('type', 'bow'),
            'normalization': bovw_config.get('encoding', {}).get('normalization', 'l2')
        },
        'classifier': {
            'type': classifier_type
        },
        'training': {
            'grid_search': False,  # 我们手动进行网格搜索
            'cv_folds': 3
        }
    }
    
    # 设置分类器特定参数
    if classifier_type == 'svm':
        config['classifier']['svm_c'] = kwargs.get('svm_c', 1.0)
        config['classifier']['svm_kernel'] = kwargs.get('svm_kernel', 'rbf')
        config['classifier']['svm_gamma'] = 'scale'
    elif classifier_type == 'random_forest':
        config['classifier']['rf_n_estimators'] = kwargs.get('rf_n_estimators', 100)
    elif classifier_type == 'logistic_regression':
        config['classifier']['lr_c'] = 1.0
    
    # 添加额外参数到实验名称
    if classifier_type == 'svm':
        config['experiment'] += f"_C{kwargs.get('svm_c', 1.0)}_{kwargs.get('svm_kernel', 'rbf')}"
    elif classifier_type == 'random_forest':
        config['experiment'] += f"_est{kwargs.get('rf_n_estimators', 100)}"
    
    return config


def run_hyperparameter_search(train_images: List[np.ndarray],
                             train_labels: List[int],
                             test_images: List[np.ndarray],
                             test_labels: List[int],
                             config_combinations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """运行超参数搜索"""
    results = []
    
    for i, config in enumerate(config_combinations):
        logger.info(f"\n{'='*60}")
        logger.info(f"运行实验 {i+1}/{len(config_combinations)}")
        logger.info(f"配置: {config['experiment']}")
        logger.info(f"特征提取器: {config['feature_extractor']['type']}")
        logger.info(f"词典大小: {config['vocabulary']['size']}")
        logger.info(f"分类器: {config['classifier']['type']}")
        
        if config['classifier']['type'] == 'svm':
            logger.info(f"SVM参数: C={config['classifier'].get('svm_c', 1.0)}, "
                       f"kernel={config['classifier'].get('svm_kernel', 'rbf')}")
        elif config['classifier']['type'] == 'random_forest':
            logger.info(f"随机森林参数: n_estimators={config['classifier'].get('rf_n_estimators', 100)}")
        
        try:
            # 创建并运行管道
            pipeline = BoVWPipeline(config)
            summary = pipeline.run_full_pipeline(
                train_images, train_labels,
                test_images, test_labels,
                grid_search=False
            )
            
            # 获取详细评估结果
            eval_result = pipeline.evaluate(
                pipeline.encode_features(pipeline.test_features, split='test'),
                np.array(test_labels)
            )
            
            # 保存混淆矩阵图像
            confusion_matrix = eval_result['confusion_matrix']
            save_confusion_matrix(
                confusion_matrix,
                config['experiment'],
                config['output_dir']
            )
            
            # 收集结果
            result = {
                'experiment_id': i + 1,
                'experiment_name': config['experiment'],
                'feature_extractor': config['feature_extractor']['type'],
                'vocabulary_size': config['vocabulary']['size'],
                'classifier': config['classifier']['type'],
                'classifier_params': config['classifier'],
                'train_accuracy': summary['train_accuracy'],
                'test_accuracy': summary['test_accuracy'],
                'training_time': summary['total_time_seconds'],
                'vocabulary_built': True,
                'classifier_trained': True,
                'confusion_matrix_path': os.path.join(
                    config['output_dir'], 
                    f"{config['experiment']}_confusion_matrix.png"
                ),
                'success': True
            }
            
            results.append(result)
            
            logger.info(f"  训练准确率: {summary['train_accuracy']:.4f}")
            logger.info(f"  测试准确率: {summary['test_accuracy']:.4f}")
            logger.info(f"  训练时间: {summary['total_time_seconds']:.2f} 秒")
            
        except Exception as e:
            logger.error(f"  实验失败: {e}")
            import traceback
            traceback.print_exc()
            
            results.append({
                'experiment_id': i + 1,
                'experiment_name': config['experiment'],
                'feature_extractor': config['feature_extractor']['type'],
                'vocabulary_size': config['vocabulary']['size'],
                'classifier': config['classifier']['type'],
                'error': str(e),
                'success': False
            })
    
    return results


def save_confusion_matrix(confusion_matrix: np.ndarray,
                         experiment_name: str,
                         output_dir: str) -> None:
    """保存混淆矩阵图像"""
    os.makedirs(output_dir, exist_ok=True)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(confusion_matrix, 
                annot=True, 
                fmt='d',
                cmap='Blues',
                cbar=True,
                square=True)
    
    plt.title(f'Confusion Matrix - {experiment_name}', fontsize=16)
    plt.xlabel('Predicted Label', fontsize=14)
    plt.ylabel('True Label', fontsize=14)
    
    # 保存图像
    output_path = os.path.join(output_dir, f"{experiment_name}_confusion_matrix.png")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"混淆矩阵已保存到: {output_path}")


def analyze_results(results: List[Dict[str, Any]], 
                   output_dir: str = 'hyperparameter_search_results') -> None:
    """分析并汇总结果"""
    successful_results = [r for r in results if r.get('success', False)]
    
    if not successful_results:
        logger.error("没有成功的实验结果可供分析")
        return
    
    # 按测试准确率排序
    successful_results.sort(key=lambda x: x['test_accuracy'], reverse=True)
    
    # 保存详细结果
    results_file = os.path.join(output_dir, 'hyperparameter_search_results.json')
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, default=str)
    
    logger.info(f"详细结果已保存到: {results_file}")
    
    # 生成汇总报告
    generate_summary_report(successful_results, output_dir)
    
    # 生成可视化图表
    generate_visualizations(successful_results, output_dir)


def generate_summary_report(results: List[Dict[str, Any]], output_dir: str) -> None:
    """生成汇总报告"""
    report_lines = [
        "# 超参数搜索实验汇总报告",
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"总实验数: {len(results)}",
        "",
        "## 最佳配置排名",
        ""
    ]
    
    # 添加排名表
    report_lines.append("| 排名 | 实验名称 | 特征提取器 | 词典大小 | 分类器 | 测试准确率 | 训练时间 |")
    report_lines.append("|------|----------|------------|----------|--------|------------|----------|")
    
    for i, result in enumerate(results[:10], 1):  # 显示前10个
        report_lines.append(
            f"| {i} | {result['experiment_name']} | "
            f"{result['feature_extractor']} | {result['vocabulary_size']} | "
            f"{result['classifier']} | {result['test_accuracy']:.4f} | "
            f"{result['training_time']:.2f}秒 |"
        )
    
    # 按特征提取器分析
    report_lines.extend([
        "",
        "## 按特征提取器分析",
        ""
    ])
    
    feat_groups = {}
    for result in results:
        feat_type = result['feature_extractor']
        if feat_type not in feat_groups:
            feat_groups[feat_type] = []
        feat_groups[feat_type].append(result)
    
    for feat_type, group_results in feat_groups.items():
        accuracies = [r['test_accuracy'] for r in group_results]
        report_lines.append(f"### {feat_type.upper()}特征提取器")
        report_lines.append(f"- 实验数量: {len(group_results)}")
        report_lines.append(f"- 平均准确率: {np.mean(accuracies):.4f}")
        report_lines.append(f"- 最高准确率: {np.max(accuracies):.4f}")
        report_lines.append(f"- 最低准确率: {np.min(accuracies):.4f}")
        report_lines.append("")
    
    # 按词典大小分析
    report_lines.extend([
        "## 按词典大小分析",
        ""
    ])
    
    vocab_groups = {}
    for result in results:
        vocab_size = result['vocabulary_size']
        if vocab_size not in vocab_groups:
            vocab_groups[vocab_size] = []
        vocab_groups[vocab_size].append(result)
    
    for vocab_size, group_results in sorted(vocab_groups.items()):
        accuracies = [r['test_accuracy'] for r in group_results]
        report_lines.append(f"### 词典大小: {vocab_size}")
        report_lines.append(f"- 实验数量: {len(group_results)}")
        report_lines.append(f"- 平均准确率: {np.mean(accuracies):.4f}")
        report_lines.append(f"- 最高准确率: {np.max(accuracies):.4f}")
        report_lines.append(f"- 最低准确率: {np.min(accuracies):.4f}")
        report_lines.append("")
    
    # 按分类器分析
    report_lines.extend([
        "## 按分类器分析",
        ""
    ])
    
    clf_groups = {}
    for result in results:
        clf_type = result['classifier']
        if clf_type not in clf_groups:
            clf_groups[clf_type] = []
        clf_groups[clf_type].append(result)
    
    for clf_type, group_results in clf_groups.items():
        accuracies = [r['test_accuracy'] for r in group_results]
        report_lines.append(f"### {clf_type}分类器")
        report_lines.append(f"- 实验数量: {len(group_results)}")
        report_lines.append(f"- 平均准确率: {np.mean(accuracies):.4f}")
        report_lines.append(f"- 最高准确率: {np.max(accuracies):.4f}")
        report_lines.append(f"- 最低准确率: {np.min(accuracies):.4f}")
        report_lines.append("")
    
    # 保存报告
    report_file = os.path.join(output_dir, 'hyperparameter_search_report.md')
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    logger.info(f"汇总报告已保存到: {report_file}")


def generate_visualizations(results: List[Dict[str, Any]], output_dir: str) -> None:
    """Generate visualization charts"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Prepare data
    feat_types = list(set([r['feature_extractor'] for r in results]))
    vocab_sizes = list(set([r['vocabulary_size'] for r in results]))
    clf_types = list(set([r['classifier'] for r in results]))
    
    # 1. Accuracy distribution plot
    plt.figure(figsize=(12, 6))
    
    accuracies = [r['test_accuracy'] for r in results]
    plt.hist(accuracies, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    plt.axvline(np.mean(accuracies), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(accuracies):.3f}')
    plt.axvline(np.max(accuracies), color='green', linestyle='--', linewidth=2, label=f'Max: {np.max(accuracies):.3f}')
    
    plt.title('Test Accuracy Distribution', fontsize=16)
    plt.xlabel('Test Accuracy', fontsize=14)
    plt.ylabel('Number of Experiments', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig(os.path.join(output_dir, 'accuracy_distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Feature extractor comparison
    plt.figure(figsize=(10, 6))
    
    feat_data = {}
    for feat_type in feat_types:
        feat_accuracies = [r['test_accuracy'] for r in results if r['feature_extractor'] == feat_type]
        if feat_accuracies:
            feat_data[feat_type] = feat_accuracies
    
    positions = range(1, len(feat_data) + 1)
    plt.boxplot(feat_data.values(), labels=feat_data.keys())
    plt.title('Accuracy Comparison by Feature Extractor', fontsize=16)
    plt.xlabel('Feature Extractor', fontsize=14)
    plt.ylabel('Test Accuracy', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    plt.savefig(os.path.join(output_dir, 'feature_extractor_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Vocabulary size comparison
    plt.figure(figsize=(10, 6))
    
    vocab_data = {}
    for vocab_size in sorted(vocab_sizes):
        vocab_accuracies = [r['test_accuracy'] for r in results if r['vocabulary_size'] == vocab_size]
        if vocab_accuracies:
            vocab_data[str(vocab_size)] = vocab_accuracies
    
    positions = range(1, len(vocab_data) + 1)
    plt.boxplot(vocab_data.values(), labels=vocab_data.keys())
    plt.title('Accuracy Comparison by Vocabulary Size', fontsize=16)
    plt.xlabel('Vocabulary Size', fontsize=14)
    plt.ylabel('Test Accuracy', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    plt.savefig(os.path.join(output_dir, 'vocabulary_size_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Classifier comparison
    plt.figure(figsize=(10, 6))
    
    clf_data = {}
    for clf_type in clf_types:
        clf_accuracies = [r['test_accuracy'] for r in results if r['classifier'] == clf_type]
        if clf_accuracies:
            clf_data[clf_type] = clf_accuracies
    
    positions = range(1, len(clf_data) + 1)
    plt.boxplot(clf_data.values(), labels=clf_data.keys())
    plt.title('Accuracy Comparison by Classifier', fontsize=16)
    plt.xlabel('Classifier', fontsize=14)
    plt.ylabel('Test Accuracy', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    plt.savefig(os.path.join(output_dir, 'classifier_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. Training time vs accuracy relationship
    plt.figure(figsize=(10, 6))
    
    training_times = [r['training_time'] for r in results]
    test_accuracies = [r['test_accuracy'] for r in results]
    
    plt.scatter(training_times, test_accuracies, alpha=0.6, s=50)
    
    # Add labels
    for i, result in enumerate(results[:5]):  # Label only top 5
        plt.annotate(f"{i+1}", 
                    (result['training_time'], result['test_accuracy']),
                    fontsize=10, alpha=0.8)
    
    plt.title('Training Time vs Test Accuracy', fontsize=16)
    plt.xlabel('Training Time (seconds)', fontsize=14)
    plt.ylabel('Test Accuracy', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    plt.savefig(os.path.join(output_dir, 'training_time_vs_accuracy.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Visualization charts saved to {output_dir} directory")


def main():
    """主函数"""
    logger.info("开始超参数搜索实验")
    
    # 加载配置
    config = load_config('bovw_config.yaml')
    
    # 生成超参数组合
    config_combinations = generate_hyperparameter_combinations(config)
    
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
        
        logger.info(f"数据集加载完成: 训练集 {len(train_images)} 张, 测试集 {len(test_images)} 张")
        
    except Exception as e:
        logger.error(f"加载数据集时出错: {e}")
        logger.info("使用模拟数据进行测试")
        np.random.seed(42)
        n_train = 100
        n_test = 30
        image_size = (64, 64, 3)
        
        train_images = [np.random.randint(0, 255, image_size, dtype=np.uint8) for _ in range(n_train)]
        test_images = [np.random.randint(0, 255, image_size, dtype=np.uint8) for _ in range(n_test)]
        
        train_labels = np.random.randint(0, 7, n_train).tolist()
        test_labels = np.random.randint(0, 7, n_test).tolist()
        class_names = [f'class_{i}' for i in range(7)]
    
    # 运行超参数搜索
    results = run_hyperparameter_search(
        train_images, train_labels,
        test_images, test_labels,
        config_combinations
    )
    
    # 分析结果
    analyze_results(results)
    
    logger.info("\n" + "="*60)
    logger.info("超参数搜索实验完成！")
    logger.info("="*60)


if __name__ == "__main__":
    main()
