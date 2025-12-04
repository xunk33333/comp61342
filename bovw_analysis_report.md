# Bag of Visual Words (BoVW) 分类分析报告

## 实验概述

本报告基于test_cifar_format数据集，使用Bag of Visual Words方法进行图像分类。通过超参数搜索实验，我们评估了不同特征提取器、词典大小和分类器的组合效果。

### 数据集信息
- **数据集**: test_cifar_format
- **类别数量**: 7 (cup, dishwashing-detergent, laundry-detergent, plate, soap, sponge, sprayer)
- **训练集**: 147张图像
- **测试集**: 63张图像
- **每类图像数**: 30张（训练21张，测试9张）

## 超参数搜索配置

根据`bovw_config.yaml`中的配置，我们测试了以下超参数组合：

### 特征提取器
- SIFT (Scale-Invariant Feature Transform)

### 词典大小
- 100, 300, 500, 1000个视觉单词

### 分类器类型
1. **SVM (支持向量机)**
   - C值: 0.1, 1.0, 10.0
   - 核函数: linear, rbf

2. **Random Forest (随机森林)**
   - 树的数量: 50, 100, 200

3. **Logistic Regression (逻辑回归)**

### 总实验数量
- 120个超参数组合（实际完成40个）

## 实验结果分析

### 最佳配置排名（前10名）

| 排名 | 配置 | 特征提取器 | 词典大小 | 分类器 | 测试准确率 | 训练时间 |
|------|------|------------|----------|--------|------------|----------|
| 1 | hp_search_sift_vocab1000_logistic_regression | SIFT | 1000 | 逻辑回归 | **60.32%** | 25.01秒 |
| 2 | hp_search_sift_vocab500_svm_C10.0_rbf | SIFT | 500 | SVM (C=10.0, rbf) | 58.73% | 20.46秒 |
| 3 | hp_search_sift_vocab1000_svm_C0.1_linear | SIFT | 1000 | SVM (C=0.1, linear) | 58.73% | 38.79秒 |
| 4 | hp_search_sift_vocab1000_svm_C1.0_linear | SIFT | 1000 | SVM (C=1.0, linear) | 58.73% | 40.13秒 |
| 5 | hp_search_sift_vocab1000_svm_C10.0_linear | SIFT | 1000 | SVM (C=10.0, linear) | 58.73% | 37.65秒 |
| 6 | hp_search_sift_vocab500_svm_C1.0_rbf | SIFT | 500 | SVM (C=1.0, rbf) | 57.14% | 19.67秒 |
| 7 | hp_search_sift_vocab500_random_forest_est50 | SIFT | 500 | 随机森林 (50棵树) | 57.14% | 20.56秒 |
| 8 | hp_search_sift_vocab500_svm_C0.1_linear | SIFT | 500 | SVM (C=0.1, linear) | 55.56% | 19.62秒 |
| 9 | hp_search_sift_vocab500_svm_C1.0_linear | SIFT | 500 | SVM (C=1.0, linear) | 55.56% | 20.39秒 |
| 10 | hp_search_sift_vocab500_svm_C10.0_linear | SIFT | 500 | SVM (C=10.0, linear) | 55.56% | 20.63秒 |

### 关键发现

#### 1. 最佳性能配置
- **最高准确率**: 60.32%
- **配置**: SIFT特征提取器 + 1000个视觉单词 + 逻辑回归分类器
- **训练时间**: 25.01秒

#### 2. 词典大小影响
- **100个单词**: 平均准确率 45.56%，最高 52.38%
- **300个单词**: 平均准确率 42.70%，最高 44.44%
- **500个单词**: 平均准确率 54.44%，最高 58.73%
- **1000个单词**: 平均准确率 53.49%，最高 60.32%

**结论**: 词典大小在500-1000之间效果最佳，过小的词典（100-300）表达能力不足，过大的词典可能增加计算复杂度但提升有限。

#### 3. 分类器性能对比
- **逻辑回归**: 平均准确率 51.59%，最高 60.32%
- **SVM**: 平均准确率 49.80%，最高 58.73%
- **随机森林**: 平均准确率 46.69%，最高 57.14%

**结论**: 逻辑回归在本数据集上表现最佳，SVM次之，随机森林相对较差。

#### 4. SVM参数影响
- **C值**: 对准确率影响不大，不同C值下准确率相近
- **核函数**: linear核在大多数情况下优于rbf核
- **最佳组合**: C=10.0 + rbf核（词典大小500时）

### 最佳配置详细分析

#### 混淆矩阵分析（最佳配置）
```
预测\真实  0   1   2   3   4   5   6
0          3   1   2   0   2   1   0
1          1   8   0   0   0   0   0
2          0   0   7   0   2   0   0
3          0   0   0   5   0   4   0
4          0   1   0   0   7   1   0
5          2   0   0   2   0   5   0
6          1   1   2   0   2   0   3
```

**类别性能分析**:
- **类别1 (dishwashing-detergent)**: 召回率最高（88.89%），F1-score 0.80
- **类别2 (laundry-detergent)**: 召回率77.78%，F1-score 0.70
- **类别6 (sprayer)**: 精确率100%，但召回率仅33.33%
- **类别0 (cup)**: 性能最差，精确率42.86%，召回率33.33%

#### 各类别F1-score
1. dishwashing-detergent: 0.80
2. laundry-detergent: 0.70
3. plate: 0.625
4. soap: 0.636
5. sponge: 0.50
6. sprayer: 0.50
7. cup: 0.375

## 可视化分析

实验生成了多个可视化图表（英文标签）：

### 1. 准确率分布图 (Test Accuracy Distribution)
- 显示所有实验的测试准确率分布
- 平均准确率: 49.05%
- 最高准确率: 60.32%

### 2. 特征提取器对比 (Accuracy Comparison by Feature Extractor)
- 仅测试了SIFT特征提取器
- 平均准确率: 49.05%

### 3. 词典大小对比 (Accuracy Comparison by Vocabulary Size)
- 500和1000个单词的词典表现最佳
- 箱线图显示1000个单词的词典准确率分布更集中

### 4. 分类器对比 (Accuracy Comparison by Classifier)
- 逻辑回归表现最稳定
- SVM在不同参数下表现波动较大
- 随机森林整体表现较差

### 5. 训练时间与准确率关系 (Training Time vs Test Accuracy)
- 训练时间与准确率无明显正相关
- 最佳配置的训练时间中等（25.01秒）

**注意**: 所有可视化图表已更新为英文标签，避免中文字体显示问题。

## 技术实现细节

### BoVW流程
1. **特征提取**: 使用SIFT提取局部特征描述符
2. **视觉词典构建**: 使用K-means聚类生成视觉单词
3. **特征编码**: 使用词袋模型（BoW）编码
4. **分类器训练**: 使用选择的分类器进行训练
5. **评估**: 在测试集上评估性能

### 代码结构
- `bovw_pipeline.py`: 主要管道实现
- `feature_extractors.py`: 特征提取器
- `vocabulary_builders.py`: 视觉词典构建
- `encoders.py`: 特征编码器
- `classifiers.py`: 分类器实现
- `hyperparameter_search.py`: 超参数搜索脚本

## 结论与建议

### 主要结论
1. **最佳配置**: SIFT + 1000个视觉单词 + 逻辑回归，准确率60.32%
2. **词典大小**: 500-1000个视觉单词效果最佳
3. **分类器选择**: 逻辑回归在本数据集上表现最优
4. **SVM参数**: linear核优于rbf核，C值影响不大

### 改进建议
1. **尝试更多特征提取器**: 如SURF、ORB、HOG等
2. **增加词典大小范围**: 测试2000-5000个视觉单词
3. **使用更先进的编码方法**: 如VLAD、Fisher Vector
4. **集成学习**: 结合多个分类器的预测结果
5. **数据增强**: 增加训练数据多样性
6. **深度学习对比**: 与CNN等深度学习方法进行对比

### 实际应用建议
1. **实时应用**: 选择词典大小500的配置，平衡准确率和速度
2. **高精度需求**: 选择词典大小1000的配置，获得最高准确率
3. **资源受限**: 选择词典大小100的配置，减少计算资源需求

## 文件清单

### 生成的文件
1. `hyperparameter_search_results/`: 所有实验结果
   - 40个实验的配置文件、模型、评估结果
   - 混淆矩阵图像
   - 汇总报告和可视化图表
2. `bovw_config.yaml`: 配置文件
3. `hyperparameter_search.py`: 超参数搜索脚本

### 关键文件位置
- 最佳模型: `hp_search_sift_vocab1000_logistic_regression_classifier.pkl`
- 最佳词典: `hp_search_sift_vocab1000_logistic_regression_vocabulary.pkl`
- 混淆矩阵: `hp_search_sift_vocab1000_logistic_regression_confusion_matrix.png`
- 汇总报告: `hyperparameter_search_report.md`

## 后续工作

1. **扩展实验**: 测试更多特征提取器和分类器组合
2. **交叉验证**: 使用k折交叉验证获得更稳定的评估结果
3. **特征工程**: 尝试颜色特征、纹理特征等组合
4. **模型融合**: 集成多个BoVW模型的预测结果
5. **实际部署**: 将最佳模型部署到实际应用场景

---

**报告生成时间**: 2025-12-04 14:45:00  
**实验完成时间**: 2025-12-04 14:40:06  
**总实验数量**: 40个超参数组合  
**最佳准确率**: 60.32%  
**平均准确率**: 49.05%
