"""
Bag of Visual Words 配置管理模块
提供配置加载、验证和管理的功能
"""

import os
import yaml
import logging
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from pathlib import Path

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class FeatureExtractorConfig:
    """特征提取器配置"""
    type: str = "sift"  # sift, surf, orb, hog
    n_features: int = 0  # 0表示提取所有特征
    contrast_threshold: float = 0.04
    edge_threshold: float = 10
    n_octave_layers: int = 3
    sigma: float = 1.6
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'FeatureExtractorConfig':
        """从字典创建配置"""
        return cls(**config_dict)


@dataclass
class VocabularyConfig:
    """视觉词典配置"""
    type: str = "kmeans"  # kmeans, hierarchical, gmm
    size: int = 500  # 词典大小
    max_iter: int = 300
    n_init: int = 10
    random_state: int = 42
    tol: float = 1e-4
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'VocabularyConfig':
        """从字典创建配置"""
        return cls(**config_dict)


@dataclass
class EncodingConfig:
    """特征编码配置"""
    type: str = "bow"  # bow, vlad, fisher
    normalization: str = "l2"  # l1, l2, none
    spatial_pyramid: bool = False
    pyramid_levels: list = field(default_factory=lambda: [1, 2, 4])
    vlad_k: int = 64  # VLAD编码的聚类数
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'EncodingConfig':
        """从字典创建配置"""
        return cls(**config_dict)


@dataclass
class ClassifierConfig:
    """分类器配置"""
    type: str = "svm"  # svm, random_forest, logistic_regression, knn
    
    # SVM特定参数
    svm_c: float = 1.0
    svm_kernel: str = "rbf"  # linear, rbf, poly, sigmoid
    svm_gamma: str = "scale"  # scale, auto 或具体数值
    svm_degree: int = 3  # poly核的度数
    svm_probability: bool = True
    
    # 随机森林特定参数
    rf_n_estimators: int = 100
    rf_max_depth: Optional[int] = None
    rf_min_samples_split: int = 2
    rf_min_samples_leaf: int = 1
    rf_random_state: int = 42
    
    # 逻辑回归特定参数
    lr_c: float = 1.0
    lr_penalty: str = "l2"
    lr_solver: str = "lbfgs"
    lr_max_iter: int = 1000
    lr_random_state: int = 42
    
    # KNN特定参数
    knn_n_neighbors: int = 5
    knn_weights: str = "uniform"  # uniform, distance
    knn_algorithm: str = "auto"
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ClassifierConfig':
        """从字典创建配置"""
        # 处理嵌套的配置结构
        classifier_type = config_dict.get('type', 'svm')
        classifier_config = config_dict.get(classifier_type, {})
        
        # 创建基础配置
        config = cls(type=classifier_type)
        
        # 根据分类器类型设置特定参数
        if classifier_type == 'svm':
            config.svm_c = classifier_config.get('C', 1.0)
            config.svm_kernel = classifier_config.get('kernel', 'rbf')
            config.svm_gamma = classifier_config.get('gamma', 'scale')
            config.svm_degree = classifier_config.get('degree', 3)
            config.svm_probability = classifier_config.get('probability', True)
        elif classifier_type == 'random_forest':
            config.rf_n_estimators = classifier_config.get('n_estimators', 100)
            config.rf_max_depth = classifier_config.get('max_depth', None)
            config.rf_min_samples_split = classifier_config.get('min_samples_split', 2)
            config.rf_min_samples_leaf = classifier_config.get('min_samples_leaf', 1)
            config.rf_random_state = classifier_config.get('random_state', 42)
        elif classifier_type == 'logistic_regression':
            config.lr_c = classifier_config.get('C', 1.0)
            config.lr_penalty = classifier_config.get('penalty', 'l2')
            config.lr_solver = classifier_config.get('solver', 'lbfgs')
            config.lr_max_iter = classifier_config.get('max_iter', 1000)
            config.lr_random_state = classifier_config.get('random_state', 42)
        elif classifier_type == 'knn':
            config.knn_n_neighbors = classifier_config.get('n_neighbors', 5)
            config.knn_weights = classifier_config.get('weights', 'uniform')
            config.knn_algorithm = classifier_config.get('algorithm', 'auto')
        
        return config


@dataclass
class TrainingConfig:
    """训练配置"""
    use_tfidf: bool = True
    cross_validation_folds: int = 5
    grid_search: bool = True
    grid_search_cv: int = 3
    n_jobs: int = -1  # 使用所有CPU核心
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'TrainingConfig':
        """从字典创建配置"""
        return cls(**config_dict)


@dataclass
class PreprocessingConfig:
    """数据预处理配置"""
    resize: bool = True
    target_size: tuple = (128, 128)
    convert_to_grayscale: bool = False
    normalize: bool = True
    normalize_mean: tuple = (0.485, 0.456, 0.406)
    normalize_std: tuple = (0.229, 0.224, 0.225)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'PreprocessingConfig':
        """从字典创建配置"""
        config = cls()
        config.resize = config_dict.get('resize', True)
        
        # 处理target_size
        target_size = config_dict.get('target_size', [128, 128])
        config.target_size = tuple(target_size)
        
        config.convert_to_grayscale = config_dict.get('convert_to_grayscale', False)
        config.normalize = config_dict.get('normalize', True)
        
        # 处理normalize_mean和normalize_std
        normalize_mean = config_dict.get('normalize_mean', [0.485, 0.456, 0.406])
        normalize_std = config_dict.get('normalize_std', [0.229, 0.224, 0.225])
        config.normalize_mean = tuple(normalize_mean)
        config.normalize_std = tuple(normalize_std)
        
        return config


@dataclass
class EvaluationConfig:
    """评估配置"""
    save_confusion_matrix: bool = True
    save_classification_report: bool = True
    save_roc_curve: bool = True
    figure_format: str = "png"
    figure_dpi: int = 300
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'EvaluationConfig':
        """从字典创建配置"""
        return cls(**config_dict)


@dataclass
class ExperimentConfig:
    """实验跟踪配置"""
    name: str = "bovw_experiment_1"
    save_model: bool = True
    save_vocabulary: bool = True
    save_features: bool = False
    output_dir: str = "bovw_results"
    log_level: str = "INFO"
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ExperimentConfig':
        """从字典创建配置"""
        return cls(**config_dict)


@dataclass
class BoVWConfig:
    """完整的BoVW配置"""
    feature_extractor: FeatureExtractorConfig
    vocabulary: VocabularyConfig
    encoding: EncodingConfig
    classifier: ClassifierConfig
    training: TrainingConfig
    preprocessing: PreprocessingConfig
    evaluation: EvaluationConfig
    experiment: ExperimentConfig
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'BoVWConfig':
        """从字典创建完整配置"""
        bovw_config = config_dict.get('bovw', {})
        
        return cls(
            feature_extractor=FeatureExtractorConfig.from_dict(
                bovw_config.get('feature_extractor', {})
            ),
            vocabulary=VocabularyConfig.from_dict(
                bovw_config.get('vocabulary', {})
            ),
            encoding=EncodingConfig.from_dict(
                bovw_config.get('encoding', {})
            ),
            classifier=ClassifierConfig.from_dict(
                bovw_config.get('classifier', {})
            ),
            training=TrainingConfig.from_dict(
                bovw_config.get('training', {})
            ),
            preprocessing=PreprocessingConfig.from_dict(
                bovw_config.get('preprocessing', {})
            ),
            evaluation=EvaluationConfig.from_dict(
                bovw_config.get('evaluation', {})
            ),
            experiment=ExperimentConfig.from_dict(
                bovw_config.get('experiment', {})
            )
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """将配置转换为字典"""
        return {
            'bovw': {
                'feature_extractor': {
                    'type': self.feature_extractor.type,
                    'n_features': self.feature_extractor.n_features,
                    'contrast_threshold': self.feature_extractor.contrast_threshold,
                    'edge_threshold': self.feature_extractor.edge_threshold,
                    'n_octave_layers': self.feature_extractor.n_octave_layers,
                    'sigma': self.feature_extractor.sigma,
                },
                'vocabulary': {
                    'type': self.vocabulary.type,
                    'size': self.vocabulary.size,
                    'max_iter': self.vocabulary.max_iter,
                    'n_init': self.vocabulary.n_init,
                    'random_state': self.vocabulary.random_state,
                    'tol': self.vocabulary.tol,
                },
                'encoding': {
                    'type': self.encoding.type,
                    'normalization': self.encoding.normalization,
                    'spatial_pyramid': self.encoding.spatial_pyramid,
                    'pyramid_levels': self.encoding.pyramid_levels,
                    'vlad_k': self.encoding.vlad_k,
                },
                'classifier': {
                    'type': self.classifier.type,
                },
                'training': {
                    'use_tfidf': self.training.use_tfidf,
                    'cross_validation_folds': self.training.cross_validation_folds,
                    'grid_search': self.training.grid_search,
                    'grid_search_cv': self.training.grid_search_cv,
                    'n_jobs': self.training.n_jobs,
                },
                'preprocessing': {
                    'resize': self.preprocessing.resize,
                    'target_size': list(self.preprocessing.target_size),
                    'convert_to_grayscale': self.preprocessing.convert_to_grayscale,
                    'normalize': self.preprocessing.normalize,
                    'normalize_mean': list(self.preprocessing.normalize_mean),
                    'normalize_std': list(self.preprocessing.normalize_std),
                },
                'evaluation': {
                    'save_confusion_matrix': self.evaluation.save_confusion_matrix,
                    'save_classification_report': self.evaluation.save_classification_report,
                    'save_roc_curve': self.evaluation.save_roc_curve,
                    'figure_format': self.evaluation.figure_format,
                    'figure_dpi': self.evaluation.figure_dpi,
                },
                'experiment': {
                    'name': self.experiment.name,
                    'save_model': self.experiment.save_model,
                    'save_vocabulary': self.experiment.save_vocabulary,
                    'save_features': self.experiment.save_features,
                    'output_dir': self.experiment.output_dir,
                    'log_level': self.experiment.log_level,
                }
            }
        }


class ConfigManager:
    """配置管理器"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path
        self.config: Optional[BoVWConfig] = None
        
    def load_config(self, config_path: Optional[str] = None) -> BoVWConfig:
        """加载配置文件"""
        if config_path is None:
            config_path = self.config_path
            
        if config_path is None:
            # 使用默认配置
            logger.info("No config path provided, using default configuration")
            self.config = self.create_default_config()
            return self.config
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config_dict = yaml.safe_load(f)
            
            self.config = BoVWConfig.from_dict(config_dict)
            logger.info(f"Configuration loaded from {config_path}")
            return self.config
            
        except FileNotFoundError:
            logger.warning(f"Config file {config_path} not found, using default configuration")
            self.config = self.create_default_config()
            return self.config
        except yaml.YAMLError as e:
            logger.error(f"Error parsing YAML config file: {e}")
            raise
        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
            raise
    
    def create_default_config(self) -> BoVWConfig:
        """创建默认配置"""
        return BoVWConfig.from_dict({})
    
    def save_config(self, config: BoVWConfig, output_path: str) -> None:
        """保存配置到文件"""
        try:
            config_dict = config.to_dict()
            
            # 确保输出目录存在
            output_dir = os.path.dirname(output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)
            
            logger.info(f"Configuration saved to {output_path}")
            
        except Exception as e:
            logger.error(f"Error saving configuration: {e}")
            raise
    
    def validate_config(self, config: BoVWConfig) -> bool:
        """验证配置的有效性"""
        try:
            # 验证特征提取器类型
            valid_feature_extractors = ['sift', 'surf', 'orb', 'hog']
            if config.feature_extractor.type not in valid_feature_extractors:
                logger.error(f"Invalid feature extractor type: {config.feature_extractor.type}")
                return False
            
            # 验证词典类型
            valid_vocabulary_types = ['kmeans', 'hierarchical', 'gmm']
            if config.vocabulary.type not in valid_vocabulary_types:
                logger.error(f"Invalid vocabulary type: {config.vocabulary.type}")
                return False
            
            # 验证编码类型
            valid_encoding_types = ['bow', 'vlad', 'fisher']
            if config.encoding.type not in valid_encoding_types:
                logger.error(f"Invalid encoding type: {config.encoding.type}")
                return False
            
            # 验证分类器类型
            valid_classifier_types = ['svm', 'random_forest', 'logistic_regression', 'knn']
            if config.classifier.type not in valid_classifier_types:
                logger.error(f"Invalid classifier type: {config.classifier.type}")
                return False
            
            # 验证词典大小
            if config.vocabulary.size <= 0:
                logger.error(f"Invalid vocabulary size: {config.vocabulary.size}")
                return False
            
            logger.info("Configuration validation passed")
            return True
            
        except Exception as e:
            logger.error(f"Error validating configuration: {e}")
            return False
    
    def get_config_summary(self) -> str:
        """获取配置摘要"""
        if self.config is None:
            return "No configuration loaded"
        
        summary = [
            "=" * 60,
            "BoVW Configuration Summary",
            "=" * 60,
            f"Feature Extractor: {self.config.feature_extractor.type}",
            f"Vocabulary: {self.config.vocabulary.type} (size: {self.config.vocabulary.size})",
            f"Encoding: {self.config.encoding.type}",
            f"Classifier: {self.config.classifier.type}",
            f"Training: CV folds={self.config.training.cross_validation_folds}, Grid Search={self.config.training.grid_search}",
            f"Experiment: {self.config.experiment.name}",
            f"Output Directory: {self.config.experiment.output_dir}",
            "=" * 60
        ]
        
        return "\n".join(summary)


# 使用示例
if __name__ == "__main__":
    # 测试配置管理器
    config_manager = ConfigManager("bovw_config.yaml")
    
    try:
        # 加载配置
        config = config_manager.load_config()
        
        # 验证配置
        if config_manager.validate_config(config):
            print("Configuration is valid")
        else:
            print("Configuration validation failed")
        
        # 打印配置摘要
        print(config_manager.get_config_summary())
        
        # 测试保存配置
        config_manager.save_config(config, "test_config_output.yaml")
        print("Configuration saved to test_config_output.yaml")
        
    except Exception as e:
        print(f"Error: {e}")
