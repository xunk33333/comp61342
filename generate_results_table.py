"""
生成超参数搜索结果表格
"""

import json
import os
from datetime import datetime

def load_results():
    """加载实验结果"""
    results_file = 'hyperparameter_search_results/hyperparameter_search_results.json'
    with open(results_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    return results

def filter_successful_results(results):
    """过滤成功的实验结果"""
    successful = [r for r in results if r.get('success', False)]
    failed = [r for r in results if not r.get('success', False)]
    
    print(f"总实验数: {len(results)}")
    print(f"成功实验数: {len(successful)}")
    print(f"失败实验数: {len(failed)}")
    
    return successful

def extract_classifier_params(result):
    """提取分类器参数"""
    classifier_params = result.get('classifier_params', {})
    classifier_type = result.get('classifier', '')
    
    params_str = ""
    if classifier_type == 'svm':
        c_value = classifier_params.get('svm_c', '')
        kernel = classifier_params.get('svm_kernel', '')
        params_str = f"C={c_value}, kernel={kernel}"
    elif classifier_type == 'random_forest':
        n_estimators = classifier_params.get('rf_n_estimators', '')
        params_str = f"n_estimators={n_estimators}"
    elif classifier_type == 'logistic_regression':
        c_value = classifier_params.get('lr_c', '')
        params_str = f"C={c_value}"
    
    return params_str

def generate_markdown_table(results):
    """生成Markdown表格"""
    # 按测试准确率排序
    sorted_results = sorted(results, key=lambda x: x.get('test_accuracy', 0), reverse=True)
    
    table_lines = [
        "# 超参数搜索结果汇总表",
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"总成功实验数: {len(results)}",
        "",
        "| 排名 | 实验ID | 实验名称 | 特征提取器 | 词典大小 | 分类器 | 分类器参数 | 训练准确率 | 测试准确率 | 训练时间(秒) |",
        "|------|--------|----------|------------|----------|--------|------------|------------|------------|--------------|"
    ]
    
    for i, result in enumerate(sorted_results, 1):
        experiment_id = result.get('experiment_id', '')
        experiment_name = result.get('experiment_name', '')
        feature_extractor = result.get('feature_extractor', '')
        vocabulary_size = result.get('vocabulary_size', '')
        classifier = result.get('classifier', '')
        classifier_params = extract_classifier_params(result)
        train_accuracy = result.get('train_accuracy', 0)
        test_accuracy = result.get('test_accuracy', 0)
        training_time = result.get('training_time', 0)
        
        # 格式化数据
        train_acc_pct = f"{train_accuracy*100:.2f}%"
        test_acc_pct = f"{test_accuracy*100:.2f}%"
        training_time_str = f"{training_time:.2f}"
        
        table_lines.append(
            f"| {i} | {experiment_id} | {experiment_name} | {feature_extractor} | {vocabulary_size} | "
            f"{classifier} | {classifier_params} | {train_acc_pct} | {test_acc_pct} | {training_time_str} |"
        )
    
    return '\n'.join(table_lines)

def generate_summary_statistics(results):
    """生成统计摘要"""
    if not results:
        return "没有成功实验结果"
    
    # 计算统计数据
    test_accuracies = [r.get('test_accuracy', 0) for r in results]
    training_times = [r.get('training_time', 0) for r in results]
    
    avg_test_accuracy = sum(test_accuracies) / len(test_accuracies) if test_accuracies else 0
    max_test_accuracy = max(test_accuracies) if test_accuracies else 0
    min_test_accuracy = min(test_accuracies) if test_accuracies else 0
    
    avg_training_time = sum(training_times) / len(training_times) if training_times else 0
    max_training_time = max(training_times) if training_times else 0
    min_training_time = min(training_times) if training_times else 0
    
    # 按特征提取器分组
    feat_groups = {}
    for result in results:
        feat_type = result.get('feature_extractor', '')
        if feat_type not in feat_groups:
            feat_groups[feat_type] = []
        feat_groups[feat_type].append(result)
    
    # 按词典大小分组
    vocab_groups = {}
    for result in results:
        vocab_size = result.get('vocabulary_size', '')
        if vocab_size not in vocab_groups:
            vocab_groups[vocab_size] = []
        vocab_groups[vocab_size].append(result)
    
    # 按分类器分组
    clf_groups = {}
    for result in results:
        clf_type = result.get('classifier', '')
        if clf_type not in clf_groups:
            clf_groups[clf_type] = []
        clf_groups[clf_type].append(result)
    
    summary_lines = [
        "\n## 统计摘要",
        "",
        "### 总体统计",
        f"- 平均测试准确率: {avg_test_accuracy*100:.2f}%",
        f"- 最高测试准确率: {max_test_accuracy*100:.2f}%",
        f"- 最低测试准确率: {min_test_accuracy*100:.2f}%",
        f"- 平均训练时间: {avg_training_time:.2f}秒",
        f"- 最长训练时间: {max_training_time:.2f}秒",
        f"- 最短训练时间: {min_training_time:.2f}秒",
        "",
        "### 按特征提取器统计"
    ]
    
    for feat_type, group_results in feat_groups.items():
        accuracies = [r.get('test_accuracy', 0) for r in group_results]
        avg_acc = sum(accuracies) / len(accuracies) if accuracies else 0
        max_acc = max(accuracies) if accuracies else 0
        min_acc = min(accuracies) if accuracies else 0
        
        summary_lines.append(f"#### {feat_type.upper()}")
        summary_lines.append(f"- 实验数量: {len(group_results)}")
        summary_lines.append(f"- 平均测试准确率: {avg_acc*100:.2f}%")
        summary_lines.append(f"- 最高测试准确率: {max_acc*100:.2f}%")
        summary_lines.append(f"- 最低测试准确率: {min_acc*100:.2f}%")
        summary_lines.append("")
    
    summary_lines.append("### 按词典大小统计")
    
    for vocab_size, group_results in sorted(vocab_groups.items()):
        accuracies = [r.get('test_accuracy', 0) for r in group_results]
        avg_acc = sum(accuracies) / len(accuracies) if accuracies else 0
        max_acc = max(accuracies) if accuracies else 0
        min_acc = min(accuracies) if accuracies else 0
        
        summary_lines.append(f"#### 词典大小: {vocab_size}")
        summary_lines.append(f"- 实验数量: {len(group_results)}")
        summary_lines.append(f"- 平均测试准确率: {avg_acc*100:.2f}%")
        summary_lines.append(f"- 最高测试准确率: {max_acc*100:.2f}%")
        summary_lines.append(f"- 最低测试准确率: {min_acc*100:.2f}%")
        summary_lines.append("")
    
    summary_lines.append("### 按分类器统计")
    
    for clf_type, group_results in clf_groups.items():
        accuracies = [r.get('test_accuracy', 0) for r in group_results]
        avg_acc = sum(accuracies) / len(accuracies) if accuracies else 0
        max_acc = max(accuracies) if accuracies else 0
        min_acc = min(accuracies) if accuracies else 0
        
        summary_lines.append(f"#### {clf_type}")
        summary_lines.append(f"- 实验数量: {len(group_results)}")
        summary_lines.append(f"- 平均测试准确率: {avg_acc*100:.2f}%")
        summary_lines.append(f"- 最高测试准确率: {max_acc*100:.2f}%")
        summary_lines.append(f"- 最低测试准确率: {min_acc*100:.2f}%")
        summary_lines.append("")
    
    return '\n'.join(summary_lines)

def main():
    """主函数"""
    print("开始生成超参数搜索结果表格...")
    
    # 加载结果
    results = load_results()
    
    # 过滤成功实验
    successful_results = filter_successful_results(results)
    
    if not successful_results:
        print("没有成功的实验结果")
        return
    
    # 生成表格
    table_content = generate_markdown_table(successful_results)
    
    # 生成统计摘要
    summary_content = generate_summary_statistics(successful_results)
    
    # 合并内容
    full_content = table_content + summary_content
    
    # 保存到文件
    output_file = 'hyperparameter_search_results/results_summary_table.md'
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(full_content)
    
    print(f"结果表格已保存到: {output_file}")
    
    # 显示前10名
    print("\n前10名最佳配置:")
    print("=" * 120)
    print(f"{'排名':<4} {'实验名称':<50} {'测试准确率':<12} {'训练时间':<10}")
    print("=" * 120)
    
    sorted_results = sorted(successful_results, key=lambda x: x.get('test_accuracy', 0), reverse=True)
    for i, result in enumerate(sorted_results[:10], 1):
        exp_name = result.get('experiment_name', '')[:48]
        test_acc = f"{result.get('test_accuracy', 0)*100:.2f}%"
        train_time = f"{result.get('training_time', 0):.2f}s"
        print(f"{i:<4} {exp_name:<50} {test_acc:<12} {train_time:<10}")

if __name__ == "__main__":
    main()
