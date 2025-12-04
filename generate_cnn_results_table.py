"""
为all_results.json生成CNN超参数调优结果表格
"""

import json
import os
from datetime import datetime

def load_results():
    """加载CNN实验结果"""
    results_file = 'all_results.json'
    with open(results_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    return results

def format_conv_channels(channels):
    """格式化卷积通道列表"""
    if isinstance(channels, list):
        return '→'.join(str(c) for c in channels)
    return str(channels)

def generate_markdown_table(results):
    """生成Markdown表格"""
    # 按最佳验证准确率排序
    sorted_results = sorted(results, key=lambda x: x.get('best_val_accuracy', 0), reverse=True)
    
    table_lines = [
        "# CNN超参数调优结果汇总表",
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"总实验数: {len(results)}",
        "",
        "| 排名 | 学习率 | 批大小 | 卷积通道 | Dropout率 | 优化器 | 最佳验证准确率 | 最终验证准确率 | 最终训练准确率 | 时间戳 |",
        "|------|--------|--------|----------|-----------|--------|----------------|----------------|----------------|--------|"
    ]
    
    for i, result in enumerate(sorted_results, 1):
        hyperparams = result.get('hyperparameters', {})
        
        learning_rate = hyperparams.get('learning_rate', '')
        batch_size = hyperparams.get('batch_size', '')
        conv_channels = format_conv_channels(hyperparams.get('conv_channels', []))
        dropout_rate = hyperparams.get('dropout_rate', '')
        optimizer = hyperparams.get('optimizer', '')
        
        best_val_accuracy = result.get('best_val_accuracy', 0)
        final_val_accuracy = result.get('final_val_accuracy', 0)
        final_train_accuracy = result.get('final_train_accuracy', 0)
        timestamp = result.get('timestamp', '')
        
        # 格式化时间戳
        if timestamp:
            try:
                dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                time_str = dt.strftime('%m-%d %H:%M')
            except:
                time_str = timestamp[:16]
        else:
            time_str = ''
        
        # 格式化准确率为百分比
        best_val_pct = f"{best_val_accuracy:.2f}%"
        final_val_pct = f"{final_val_accuracy:.2f}%"
        final_train_pct = f"{final_train_accuracy:.2f}%"
        
        table_lines.append(
            f"| {i} | {learning_rate} | {batch_size} | {conv_channels} | {dropout_rate} | {optimizer} | "
            f"{best_val_pct} | {final_val_pct} | {final_train_pct} | {time_str} |"
        )
    
    return '\n'.join(table_lines)

def generate_summary_statistics(results):
    """生成统计摘要"""
    if not results:
        return "没有实验结果"
    
    # 计算统计数据
    best_val_accuracies = [r.get('best_val_accuracy', 0) for r in results]
    final_val_accuracies = [r.get('final_val_accuracy', 0) for r in results]
    final_train_accuracies = [r.get('final_train_accuracy', 0) for r in results]
    
    avg_best_val = sum(best_val_accuracies) / len(best_val_accuracies) if best_val_accuracies else 0
    max_best_val = max(best_val_accuracies) if best_val_accuracies else 0
    min_best_val = min(best_val_accuracies) if best_val_accuracies else 0
    
    avg_final_val = sum(final_val_accuracies) / len(final_val_accuracies) if final_val_accuracies else 0
    avg_final_train = sum(final_train_accuracies) / len(final_train_accuracies) if final_train_accuracies else 0
    
    # 按优化器分组
    optimizer_groups = {}
    for result in results:
        optimizer = result.get('hyperparameters', {}).get('optimizer', '')
        if optimizer not in optimizer_groups:
            optimizer_groups[optimizer] = []
        optimizer_groups[optimizer].append(result)
    
    # 按学习率分组
    lr_groups = {}
    for result in results:
        lr = result.get('hyperparameters', {}).get('learning_rate', '')
        if lr not in lr_groups:
            lr_groups[lr] = []
        lr_groups[lr].append(result)
    
    # 按批大小分组
    bs_groups = {}
    for result in results:
        bs = result.get('hyperparameters', {}).get('batch_size', '')
        if bs not in bs_groups:
            bs_groups[bs] = []
        bs_groups[bs].append(result)
    
    summary_lines = [
        "\n## 统计摘要",
        "",
        "### 总体统计",
        f"- 平均最佳验证准确率: {avg_best_val:.2f}%",
        f"- 最高最佳验证准确率: {max_best_val:.2f}%",
        f"- 最低最佳验证准确率: {min_best_val:.2f}%",
        f"- 平均最终验证准确率: {avg_final_val:.2f}%",
        f"- 平均最终训练准确率: {avg_final_train:.2f}%",
        f"- 平均过拟合程度: {(avg_final_train - avg_final_val):.2f}%",
        "",
        "### 按优化器统计"
    ]
    
    for optimizer, group_results in optimizer_groups.items():
        accuracies = [r.get('best_val_accuracy', 0) for r in group_results]
        avg_acc = sum(accuracies) / len(accuracies) if accuracies else 0
        max_acc = max(accuracies) if accuracies else 0
        min_acc = min(accuracies) if accuracies else 0
        
        summary_lines.append(f"#### {optimizer.upper()}")
        summary_lines.append(f"- 实验数量: {len(group_results)}")
        summary_lines.append(f"- 平均最佳验证准确率: {avg_acc:.2f}%")
        summary_lines.append(f"- 最高最佳验证准确率: {max_acc:.2f}%")
        summary_lines.append(f"- 最低最佳验证准确率: {min_acc:.2f}%")
        summary_lines.append("")
    
    summary_lines.append("### 按学习率统计")
    
    for lr, group_results in sorted(lr_groups.items()):
        accuracies = [r.get('best_val_accuracy', 0) for r in group_results]
        avg_acc = sum(accuracies) / len(accuracies) if accuracies else 0
        max_acc = max(accuracies) if accuracies else 0
        min_acc = min(accuracies) if accuracies else 0
        
        summary_lines.append(f"#### 学习率: {lr}")
        summary_lines.append(f"- 实验数量: {len(group_results)}")
        summary_lines.append(f"- 平均最佳验证准确率: {avg_acc:.2f}%")
        summary_lines.append(f"- 最高最佳验证准确率: {max_acc:.2f}%")
        summary_lines.append(f"- 最低最佳验证准确率: {min_acc:.2f}%")
        summary_lines.append("")
    
    summary_lines.append("### 按批大小统计")
    
    for bs, group_results in sorted(bs_groups.items()):
        accuracies = [r.get('best_val_accuracy', 0) for r in group_results]
        avg_acc = sum(accuracies) / len(accuracies) if accuracies else 0
        max_acc = max(accuracies) if accuracies else 0
        min_acc = min(accuracies) if accuracies else 0
        
        summary_lines.append(f"#### 批大小: {bs}")
        summary_lines.append(f"- 实验数量: {len(group_results)}")
        summary_lines.append(f"- 平均最佳验证准确率: {avg_acc:.2f}%")
        summary_lines.append(f"- 最高最佳验证准确率: {max_acc:.2f}%")
        summary_lines.append(f"- 最低最佳验证准确率: {min_acc:.2f}%")
        summary_lines.append("")
    
    # 分析最佳配置
    best_result = max(results, key=lambda x: x.get('best_val_accuracy', 0))
    best_hyperparams = best_result.get('hyperparameters', {})
    
    summary_lines.append("### 最佳配置分析")
    summary_lines.append(f"- **最佳验证准确率**: {best_result.get('best_val_accuracy', 0):.2f}%")
    summary_lines.append(f"- **学习率**: {best_hyperparams.get('learning_rate', '')}")
    summary_lines.append(f"- **批大小**: {best_hyperparams.get('batch_size', '')}")
    summary_lines.append(f"- **卷积通道**: {format_conv_channels(best_hyperparams.get('conv_channels', []))}")
    summary_lines.append(f"- **Dropout率**: {best_hyperparams.get('dropout_rate', '')}")
    summary_lines.append(f"- **优化器**: {best_hyperparams.get('optimizer', '')}")
    summary_lines.append(f"- **最终验证准确率**: {best_result.get('final_val_accuracy', 0):.2f}%")
    summary_lines.append(f"- **最终训练准确率**: {best_result.get('final_train_accuracy', 0):.2f}%")
    summary_lines.append(f"- **过拟合程度**: {(best_result.get('final_train_accuracy', 0) - best_result.get('final_val_accuracy', 0)):.2f}%")
    
    return '\n'.join(summary_lines)

def main():
    """主函数"""
    print("开始生成CNN超参数调优结果表格...")
    
    # 加载结果
    results = load_results()
    
    if not results:
        print("没有实验结果")
        return
    
    print(f"加载了 {len(results)} 个CNN超参数调优实验")
    
    # 生成表格
    table_content = generate_markdown_table(results)
    
    # 生成统计摘要
    summary_content = generate_summary_statistics(results)
    
    # 合并内容
    full_content = table_content + summary_content
    
    # 保存到文件
    output_file = 'cnn_hyperparameter_results_table.md'
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(full_content)
    
    print(f"CNN结果表格已保存到: {output_file}")
    
    # 显示前5名
    print("\n前5名最佳配置:")
    print("=" * 100)
    print(f"{'排名':<4} {'学习率':<8} {'批大小':<8} {'卷积通道':<15} {'Dropout':<8} {'优化器':<8} {'最佳验证准确率':<15}")
    print("=" * 100)
    
    sorted_results = sorted(results, key=lambda x: x.get('best_val_accuracy', 0), reverse=True)
    for i, result in enumerate(sorted_results[:5], 1):
        hyperparams = result.get('hyperparameters', {})
        lr = hyperparams.get('learning_rate', '')
        bs = hyperparams.get('batch_size', '')
        channels = format_conv_channels(hyperparams.get('conv_channels', []))[:13]
        dropout = hyperparams.get('dropout_rate', '')
        optimizer = hyperparams.get('optimizer', '')[:6]
        best_acc = f"{result.get('best_val_accuracy', 0):.2f}%"
        
        print(f"{i:<4} {lr:<8} {bs:<8} {channels:<15} {dropout:<8} {optimizer:<8} {best_acc:<15}")

if __name__ == "__main__":
    main()
