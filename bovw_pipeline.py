"""
Bag of Visual Words Main Pipeline
Integrates all components to provide a complete BoVW classification workflow
"""

import numpy as np
from typing import List, Optional, Dict, Any, Tuple
import logging
import os
import pickle
import json
from datetime import datetime
from pathlib import Path

from feature_extractors import FeatureExtractorFactory, BatchFeatureExtractor
from vocabulary_builders import VocabularyBuilderFactory, VocabularyManager
from encoders import EncoderFactory, BatchEncoder
from classifiers import ClassifierFactory, EnsembleClassifier

logger = logging.getLogger(__name__)


class BoVWPipeline:
    """Bag of Visual Words Main Pipeline"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.experiment_name = config.get('experiment', 'bovw_experiment')
        self.output_dir = config.get('output_dir', 'bovw_results')
        
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Initialize components
        self.feature_extractor = None
        self.vocabulary_manager = None
        self.encoder = None
        self.classifier = None
        
        # State tracking
        self.is_vocabulary_built = False
        self.is_classifier_trained = False
        
        # Data storage
        self.train_features = None
        self.train_labels = None
        self.test_features = None
        self.test_labels = None
        
        logger.info(f"BoVW Pipeline initialized for experiment: {self.experiment_name}")
    
    def setup_components(self) -> None:
        """Set up all components"""
        # Feature extractor
        extractor_config = self.config.get('feature_extractor', {})
        extractor_type = extractor_config.get('type', 'sift')
        self.feature_extractor = FeatureExtractorFactory.create(extractor_type, extractor_config)
        logger.info(f"Feature extractor created: {self.feature_extractor}")
        
        # Visual vocabulary builder
        vocabulary_config = self.config.get('vocabulary', {})
        vocabulary_type = vocabulary_config.get('type', 'kmeans')
        vocabulary_builder = VocabularyBuilderFactory.create(vocabulary_type, vocabulary_config)
        self.vocabulary_manager = VocabularyManager(vocabulary_builder)
        logger.info(f"Vocabulary manager created: {self.vocabulary_manager}")
        
        # Encoder
        encoder_config = self.config.get('encoder', {})
        encoder_type = encoder_config.get('type', 'bow')
        self.encoder = EncoderFactory.create(encoder_type, encoder_config)
        logger.info(f"Encoder created: {self.encoder}")
        
        # Classifier
        classifier_config = self.config.get('classifier', {})
        classifier_type = classifier_config.get('type', 'svm')
        self.classifier = ClassifierFactory.create(classifier_type, classifier_config)
        logger.info(f"Classifier created: {self.classifier}")
    
    def extract_features(self, images: List[np.ndarray], 
                        labels: Optional[List[int]] = None,
                        split: str = 'train') -> List[np.ndarray]:
        """Extract features"""
        if self.feature_extractor is None:
            self.setup_components()
        
        logger.info(f"Extracting features for {split} set ({len(images)} images)...")
        
        # Batch feature extraction
        batch_extractor = BatchFeatureExtractor(self.feature_extractor)
        features = batch_extractor.extract_batch(images, show_progress=True)
        
        # Extract descriptors
        descriptors_list = []
        valid_indices = []
        
        for i, feature in enumerate(features):
            if feature is not None and feature.descriptors is not None:
                descriptors_list.append(feature.descriptors)
                valid_indices.append(i)
        
        logger.info(f"Extracted features from {len(descriptors_list)}/{len(images)} images")
        
        # Filter labels (if provided)
        if labels is not None:
            filtered_labels = [labels[i] for i in valid_indices]
        else:
            filtered_labels = None
        
        # Save features
        if split == 'train':
            self.train_features = descriptors_list
            self.train_labels = filtered_labels
        elif split == 'test':
            self.test_features = descriptors_list
            self.test_labels = filtered_labels
        
        return descriptors_list
    
    def build_vocabulary(self, descriptors_list: Optional[List[np.ndarray]] = None) -> np.ndarray:
        """Build visual vocabulary"""
        if self.vocabulary_manager is None:
            self.setup_components()
        
        if descriptors_list is None:
            if self.train_features is None:
                raise ValueError("No training features available. Call extract_features first.")
            descriptors_list = self.train_features
        
        # Concatenate all descriptors
        all_descriptors = np.vstack(descriptors_list)
        logger.info(f"Building vocabulary from {len(all_descriptors)} descriptors...")
        
        # Build vocabulary
        vocabulary = self.vocabulary_manager.build_from_descriptors(all_descriptors)
        
        # Set vocabulary for encoder
        self.encoder.set_vocabulary(vocabulary)
        
        self.is_vocabulary_built = True
        
        # Save vocabulary
        vocab_path = os.path.join(self.output_dir, f"{self.experiment_name}_vocabulary.pkl")
        self.vocabulary_manager.save_vocabulary(vocab_path)
        
        logger.info(f"Vocabulary built and saved to {vocab_path}")
        return vocabulary
    
    def encode_features(self, descriptors_list: List[np.ndarray], 
                       split: str = 'train') -> np.ndarray:
        """Encode features"""
        if not self.is_vocabulary_built:
            raise ValueError("Vocabulary not built yet. Call build_vocabulary first.")
        
        logger.info(f"Encoding features for {split} set ({len(descriptors_list)} images)...")
        
        # Batch encoding
        batch_encoder = BatchEncoder(self.encoder)
        encoded_features = batch_encoder.encode_batch(descriptors_list, show_progress=True)
        
        # Convert to numpy array
        X = np.array(encoded_features)
        
        logger.info(f"Encoded features shape: {X.shape}")
        return X
    
    def train_classifier(self, X_train: Optional[np.ndarray] = None,
                        y_train: Optional[np.ndarray] = None,
                        grid_search: bool = False) -> Dict[str, Any]:
        """Train classifier"""
        if self.classifier is None:
            self.setup_components()
        
        if X_train is None or y_train is None:
            if self.train_features is None or self.train_labels is None:
                raise ValueError("No training data available. Call extract_features first.")
            
            # Encode training features
            X_train = self.encode_features(self.train_features, split='train')
            y_train = np.array(self.train_labels)
        
        logger.info(f"Training classifier with {len(X_train)} samples...")
        
        # Train classifier
        train_result = self.classifier.train(X_train, y_train, grid_search=grid_search)
        
        self.is_classifier_trained = True
        
        # Save classifier
        classifier_path = os.path.join(self.output_dir, f"{self.experiment_name}_classifier.pkl")
        self.classifier.save(classifier_path)
        
        logger.info(f"Classifier trained and saved to {classifier_path}")
        logger.info(f"Training accuracy: {train_result['train_accuracy']:.4f}")
        
        return train_result
    
    def evaluate(self, X_test: Optional[np.ndarray] = None,
                y_test: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Evaluate classifier"""
        if not self.is_classifier_trained:
            raise ValueError("Classifier not trained yet. Call train_classifier first.")
        
        if X_test is None or y_test is None:
            if self.test_features is None or self.test_labels is None:
                raise ValueError("No test data available. Call extract_features first.")
            
            # Encode test features
            X_test = self.encode_features(self.test_features, split='test')
            y_test = np.array(self.test_labels)
        
        logger.info(f"Evaluating classifier on {len(X_test)} test samples...")
        
        # Evaluate classifier
        eval_result = self.classifier.evaluate(X_test, y_test)
        
        logger.info(f"Test accuracy: {eval_result['accuracy']:.4f}")
        
        # Save evaluation results
        eval_path = os.path.join(self.output_dir, f"{self.experiment_name}_evaluation.json")
        with open(eval_path, 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            eval_result_serializable = {
                'accuracy': float(eval_result['accuracy']),
                'classification_report': eval_result['classification_report'],
                'confusion_matrix': eval_result['confusion_matrix'].tolist(),
                'predictions': eval_result['predictions'].tolist()
            }
            json.dump(eval_result_serializable, f, indent=2)
        
        logger.info(f"Evaluation results saved to {eval_path}")
        
        return eval_result
    
    def run_full_pipeline(self, train_images: List[np.ndarray], 
                         train_labels: List[int],
                         test_images: List[np.ndarray],
                         test_labels: List[int],
                         grid_search: bool = False) -> Dict[str, Any]:
        """Run full pipeline"""
        start_time = datetime.now()
        logger.info(f"Starting BoVW pipeline at {start_time}")
        
        # 1. Extract features
        logger.info("Step 1: Extracting features...")
        train_descriptors = self.extract_features(train_images, train_labels, split='train')
        test_descriptors = self.extract_features(test_images, test_labels, split='test')
        
        # 2. Build visual vocabulary
        logger.info("Step 2: Building vocabulary...")
        vocabulary = self.build_vocabulary(train_descriptors)
        
        # 3. Encode features
        logger.info("Step 3: Encoding features...")
        X_train = self.encode_features(train_descriptors, split='train')
        X_test = self.encode_features(test_descriptors, split='test')
        
        # 4. Train classifier
        logger.info("Step 4: Training classifier...")
        train_result = self.train_classifier(X_train, np.array(train_labels), grid_search=grid_search)
        
        # 5. Evaluate
        logger.info("Step 5: Evaluating classifier...")
        eval_result = self.evaluate(X_test, np.array(test_labels))
        
        # Calculate total time
        end_time = datetime.now()
        total_time = (end_time - start_time).total_seconds()
        
        # Summarize results
        summary = {
            'experiment_name': self.experiment_name,
            'start_time': start_time.isoformat(),
            'end_time': end_time.isoformat(),
            'total_time_seconds': total_time,
            'config': self.config,
            'vocabulary_size': len(vocabulary),
            'training_samples': len(train_images),
            'test_samples': len(test_images),
            'train_accuracy': train_result['train_accuracy'],
            'test_accuracy': eval_result['accuracy'],
            'feature_extractor': str(self.feature_extractor),
            'vocabulary_builder': str(self.vocabulary_manager.builder),
            'encoder': str(self.encoder),
            'classifier': str(self.classifier)
        }
        
        # Save summary
        summary_path = os.path.join(self.output_dir, f"{self.experiment_name}_summary.json")
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        logger.info(f"Pipeline completed in {total_time:.2f} seconds")
        logger.info(f"Summary saved to {summary_path}")
        
        return summary
    
    def predict(self, images: List[np.ndarray]) -> np.ndarray:
        """Predict new images"""
        if not self.is_classifier_trained:
            raise ValueError("Classifier not trained yet. Call train_classifier first.")
        
        # Extract features
        descriptors_list = self.extract_features(images, split='predict')
        
        # Encode features
        X = self.encode_features(descriptors_list, split='predict')
        
        # Predict
        predictions = self.classifier.predict(X)
        
        return predictions
    
    def predict_proba(self, images: List[np.ndarray]) -> np.ndarray:
        """Predict probabilities for new images"""
        if not self.is_classifier_trained:
            raise ValueError("Classifier not trained yet. Call train_classifier first.")
        
        # Extract features
        descriptors_list = self.extract_features(images, split='predict')
        
        # Encode features
        X = self.encode_features(descriptors_list, split='predict')
        
        # Predict probabilities
        probabilities = self.classifier.predict_proba(X)
        
        return probabilities
    
    def save_pipeline(self, filepath: str) -> bool:
        """Save entire pipeline"""
        try:
            save_data = {
                'config': self.config,
                'experiment_name': self.experiment_name,
                'output_dir': self.output_dir,
                'is_vocabulary_built': self.is_vocabulary_built,
                'is_classifier_trained': self.is_classifier_trained,
                'feature_extractor_config': self.config.get('feature_extractor', {}),
                'vocabulary_config': self.config.get('vocabulary', {}),
                'encoder_config': self.config.get('encoder', {}),
                'classifier_config': self.config.get('classifier', {})
            }
            
            with open(filepath, 'wb') as f:
                pickle.dump(save_data, f)
            
            logger.info(f"Pipeline saved to {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving pipeline: {e}")
            return False
    
    @classmethod
    def load_pipeline(cls, config_file: str, pipeline_file: str) -> Optional['BoVWPipeline']:
        """Load pipeline"""
        try:
            # Load configuration
            with open(config_file, 'r') as f:
                config = json.load(f)
            
            # Create pipeline
            pipeline = cls(config)
            
            # Load pipeline state
            with open(pipeline_file, 'rb') as f:
                save_data = pickle.load(f)
            
            # Restore state
            pipeline.is_vocabulary_built = save_data.get('is_vocabulary_built', False)
            pipeline.is_classifier_trained = save_data.get('is_classifier_trained', False)
            
            # Setup components
            pipeline.setup_components()
            
            # Load vocabulary (if built)
            if pipeline.is_vocabulary_built:
                vocab_path = os.path.join(pipeline.output_dir, f"{pipeline.experiment_name}_vocabulary.pkl")
                if os.path.exists(vocab_path):
                    pipeline.vocabulary_manager = VocabularyManager.load_vocabulary(vocab_path)
                    if pipeline.vocabulary_manager and pipeline.vocabulary_manager.builder.vocabulary is not None:
                        pipeline.encoder.set_vocabulary(pipeline.vocabulary_manager.builder.vocabulary)
            
            # Load classifier (if trained)
            if pipeline.is_classifier_trained:
                classifier_path = os.path.join(pipeline.output_dir, f"{pipeline.experiment_name}_classifier.pkl")
                if os.path.exists(classifier_path):
                    pipeline.classifier = pipeline.classifier.load(classifier_path)
            
            logger.info(f"Pipeline loaded from {pipeline_file}")
            return pipeline
            
        except Exception as e:
            logger.error(f"Error loading pipeline: {e}")
            return None


class ExperimentRunner:
    """Experiment Runner"""
    
    def __init__(self, configs: List[Dict[str, Any]]):
        self.configs = configs
        self.results = []
    
    def run_experiments(self, train_images: List[np.ndarray], 
                       train_labels: List[int],
                       test_images: List[np.ndarray],
                       test_labels: List[int]) -> List[Dict[str, Any]]:
        """Run multiple experiments"""
        for i, config in enumerate(self.configs):
            logger.info(f"Running experiment {i+1}/{len(self.configs)}")
            logger.info(f"Config: {config}")
            
            try:
                # Create pipeline
                pipeline = BoVWPipeline(config)
                
                # Run full pipeline
                result = pipeline.run_full_pipeline(
                    train_images, train_labels,
                    test_images, test_labels,
                    grid_search=config.get('training', {}).get('grid_search', False)
                )
                
                self.results.append(result)
                
                logger.info(f"Experiment {i+1} completed. Test accuracy: {result['test_accuracy']:.4f}")
                
            except Exception as e:
                logger.error(f"Error in experiment {i+1}: {e}")
                self.results.append({
                    'experiment_name': config.get('experiment', f'experiment_{i+1}'),
                    'error': str(e),
                    'success': False
                })
        
        return self.results
    
    def save_results(self, output_dir: str = 'experiment_results') -> str:
        """Save experiment results"""
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = os.path.join(output_dir, f"experiment_results_{timestamp}.json")
        
        with open(results_file, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        logger.info(f"Experiment results saved to {results_file}")
        return results_file
    
    def get_best_experiment(self) -> Optional[Dict[str, Any]]:
        """Get best experiment"""
        successful_results = [r for r in self.results if 'test_accuracy' in r]
        
        if not successful_results:
            return None
        
        return max(successful_results, key=lambda x: x['test_accuracy'])


# Usage example
if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Create test data
    np.random.seed(42)
    
    # Simulate image data (in real applications, load real images)
    n_train = 100
    n_test = 20
    image_size = (64, 64, 3)
    
    train_images = [np.random.randint(0, 255, image_size, dtype=np.uint8) for _ in range(n_train)]
    test_images = [np.random.randint(0, 255, image_size, dtype=np.uint8) for _ in range(n_test)]
    
    train_labels = np.random.randint(0, 10, n_train)
    test_labels = np.random.randint(0, 10, n_test)
    
    print(f"Train images: {len(train_images)}, shape: {train_images[0].shape}")
    print(f"Test images: {len(test_images)}, shape: {test_images[0].shape}")
    
    # Create configuration
    config = {
        'experiment': 'test_bovw_pipeline',
        'output_dir': 'test_results',
        'feature_extractor': {
            'type': 'sift',
            'n_features': 100
        },
        'vocabulary': {
            'type': 'kmeans',
            'size': 50
        },
        'encoder': {
            'type': 'bow',
            'normalization': 'l2'
        },
        'classifier': {
            'type': 'svm',
            'svm_c': 1.0,
            'svm_kernel': 'rbf'
        },
        'training': {
            'grid_search': False
        }
    }
    
    # Run pipeline
    pipeline = BoVWPipeline(config)
    summary = pipeline.run_full_pipeline(
        train_images, train_labels.tolist(),
        test_images, test_labels.tolist(),
        grid_search=False
    )
    
    print("\nPipeline Summary:")
    print(f"Experiment: {summary['experiment_name']}")
    print(f"Vocabulary size: {summary['vocabulary_size']}")
    print(f"Training accuracy: {summary['train_accuracy']:.4f}")
    print(f"Test accuracy: {summary['test_accuracy']:.4f}")
    print(f"Total time: {summary['total_time_seconds']:.2f} seconds")
    
    # Test prediction
    test_predictions = pipeline.predict(test_images[:5])
    print(f"\nPredictions for first 5 test images: {test_predictions}")
    print(f"True labels: {test_labels[:5]}")
