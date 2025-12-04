"""
Classifier factory module
Provides implementations of various classifiers and factory pattern
"""

import numpy as np
from typing import List, Optional, Dict, Any, Tuple, Union
import logging
from abc import ABC, abstractmethod
import pickle
import os
import warnings

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


class BaseClassifier(ABC):
    """Base classifier class"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.classifier_type = self.__class__.__name__.replace('Classifier', '').lower()
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
    
    @abstractmethod
    def create_model(self) -> Any:
        """Create classifier model"""
        pass
    
    def train(self, X: np.ndarray, y: np.ndarray, 
              grid_search: bool = False, cv: int = 5) -> Dict[str, Any]:
        """Train classifier"""
        # Data standardization
        X_scaled = self.scaler.fit_transform(X)
        
        # Create model
        self.model = self.create_model()
        
        # Grid search
        if grid_search and hasattr(self, 'get_param_grid'):
            param_grid = self.get_param_grid()
            grid_search_cv = GridSearchCV(
                self.model, param_grid, cv=cv, n_jobs=-1, verbose=1
            )
            grid_search_cv.fit(X_scaled, y)
            self.model = grid_search_cv.best_estimator_
            best_params = grid_search_cv.best_params_
            best_score = grid_search_cv.best_score_
            
            logger.info(f"Grid search completed. Best params: {best_params}, Best score: {best_score:.4f}")
        else:
            # Regular training
            self.model.fit(X_scaled, y)
            best_params = self.model.get_params()
            best_score = None
        
        self.is_trained = True
        
        # Calculate training accuracy
        y_pred = self.predict(X)
        train_accuracy = accuracy_score(y, y_pred)
        
        return {
            'best_params': best_params,
            'best_score': best_score,
            'train_accuracy': train_accuracy
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict"""
        if not self.is_trained:
            raise ValueError("Classifier not trained yet. Call train first.")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities"""
        if not self.is_trained:
            raise ValueError("Classifier not trained yet. Call train first.")
        
        X_scaled = self.scaler.transform(X)
        
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X_scaled)
        else:
            # For classifiers that don't support probability prediction, return pseudo-probabilities
            predictions = self.predict(X)
            n_classes = len(np.unique(predictions))
            proba = np.zeros((len(predictions), n_classes))
            for i, pred in enumerate(predictions):
                proba[i, pred] = 1.0
            return proba
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Evaluate classifier"""
        if not self.is_trained:
            raise ValueError("Classifier not trained yet. Call train first.")
        
        y_pred = self.predict(X)
        y_pred_proba = self.predict_proba(X)
        
        accuracy = accuracy_score(y, y_pred)
        report = classification_report(y, y_pred, output_dict=True)
        cm = confusion_matrix(y, y_pred)
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
    
    def cross_validate(self, X: np.ndarray, y: np.ndarray, 
                      cv: int = 5) -> Dict[str, Any]:
        """Cross-validation"""
        X_scaled = self.scaler.fit_transform(X)
        model = self.create_model()
        
        scores = cross_val_score(model, X_scaled, y, cv=cv, n_jobs=-1)
        
        return {
            'cv_scores': scores,
            'mean_score': np.mean(scores),
            'std_score': np.std(scores),
            'cv_folds': cv
        }
    
    def save(self, filepath: str) -> bool:
        """Save classifier"""
        try:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            save_data = {
                'model': self.model,
                'scaler': self.scaler,
                'config': self.config,
                'classifier_type': self.classifier_type,
                'is_trained': self.is_trained
            }
            
            with open(filepath, 'wb') as f:
                pickle.dump(save_data, f)
            
            logger.info(f"Classifier saved to {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving classifier: {e}")
            return False
    
    @classmethod
    def load(cls, filepath: str) -> Optional['BaseClassifier']:
        """Load classifier"""
        try:
            with open(filepath, 'rb') as f:
                save_data = pickle.load(f)
            
            classifier_type = save_data.get('classifier_type', 'svm')
            config = save_data.get('config', {})
            
            # Create corresponding type of classifier
            if classifier_type == 'svm':
                classifier = SVMClassifier(config)
            elif classifier_type == 'random_forest':
                classifier = RandomForestClassifierWrapper(config)
            elif classifier_type == 'logistic_regression':
                classifier = LogisticRegressionClassifier(config)
            elif classifier_type == 'knn':
                classifier = KNNClassifier(config)
            else:
                logger.error(f"Unknown classifier type: {classifier_type}")
                return None
            
            # Restore state
            classifier.model = save_data['model']
            classifier.scaler = save_data['scaler']
            classifier.is_trained = save_data.get('is_trained', False)
            
            logger.info(f"Classifier loaded from {filepath}")
            return classifier
            
        except Exception as e:
            logger.error(f"Error loading classifier: {e}")
            return None
    
    def __str__(self):
        trained = "trained" if self.is_trained else "untrained"
        return f"{self.classifier_type.capitalize()}Classifier({trained}, config={self.config})"


class SVMClassifier(BaseClassifier):
    """SVM classifier"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.C = config.get('svm_c', 1.0)
        self.kernel = config.get('svm_kernel', 'rbf')
        self.gamma = config.get('svm_gamma', 'scale')
        self.degree = config.get('svm_degree', 3)
        self.probability = config.get('svm_probability', True)
    
    def create_model(self) -> SVC:
        """Create SVM model"""
        return SVC(
            C=self.C,
            kernel=self.kernel,
            gamma=self.gamma,
            degree=self.degree,
            probability=self.probability,
            random_state=42
        )
    
    def get_param_grid(self) -> Dict[str, List]:
        """Get grid search parameter grid"""
        return {
            'C': [0.1, 1.0, 10.0],
            'kernel': ['linear', 'rbf'],
            'gamma': ['scale', 'auto']
        }


class RandomForestClassifierWrapper(BaseClassifier):
    """Random Forest classifier"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.n_estimators = config.get('rf_n_estimators', 100)
        self.max_depth = config.get('rf_max_depth', None)
        self.min_samples_split = config.get('rf_min_samples_split', 2)
        self.min_samples_leaf = config.get('rf_min_samples_leaf', 1)
        self.random_state = config.get('rf_random_state', 42)
    
    def create_model(self) -> RandomForestClassifier:
        """Create Random Forest model"""
        return RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
            n_jobs=-1
        )
    
    def get_param_grid(self) -> Dict[str, List]:
        """Get grid search parameter grid"""
        return {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5, 10]
        }


class LogisticRegressionClassifier(BaseClassifier):
    """Logistic Regression classifier"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.C = config.get('lr_c', 1.0)
        self.penalty = config.get('lr_penalty', 'l2')
        self.solver = config.get('lr_solver', 'lbfgs')
        self.max_iter = config.get('lr_max_iter', 1000)
        self.random_state = config.get('lr_random_state', 42)
    
    def create_model(self) -> LogisticRegression:
        """Create Logistic Regression model"""
        return LogisticRegression(
            C=self.C,
            penalty=self.penalty,
            solver=self.solver,
            max_iter=self.max_iter,
            random_state=self.random_state,
            n_jobs=-1
        )
    
    def get_param_grid(self) -> Dict[str, List]:
        """Get grid search parameter grid"""
        return {
            'C': [0.1, 1.0, 10.0],
            'penalty': ['l2'],
            'solver': ['lbfgs', 'liblinear']
        }


class KNNClassifier(BaseClassifier):
    """K-Nearest Neighbors classifier"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.n_neighbors = config.get('knn_n_neighbors', 5)
        self.weights = config.get('knn_weights', 'uniform')
        self.algorithm = config.get('knn_algorithm', 'auto')
    
    def create_model(self) -> KNeighborsClassifier:
        """Create KNN model"""
        return KNeighborsClassifier(
            n_neighbors=self.n_neighbors,
            weights=self.weights,
            algorithm=self.algorithm,
            n_jobs=-1
        )
    
    def get_param_grid(self) -> Dict[str, List]:
        """Get grid search parameter grid"""
        return {
            'n_neighbors': [3, 5, 7, 9],
            'weights': ['uniform', 'distance'],
            'algorithm': ['auto', 'ball_tree', 'kd_tree']
        }


class ClassifierFactory:
    """Classifier factory"""
    
    _classifiers = {
        'svm': SVMClassifier,
        'random_forest': RandomForestClassifierWrapper,
        'logistic_regression': LogisticRegressionClassifier,
        'knn': KNNClassifier
    }
    
    @classmethod
    def create(cls, classifier_type: str, config: Dict[str, Any]) -> BaseClassifier:
        """Create classifier"""
        classifier_type = classifier_type.lower()
        
        if classifier_type not in cls._classifiers:
            available = list(cls._classifiers.keys())
            logger.warning(f"Unknown classifier type: {classifier_type}. Available: {available}")
            logger.warning(f"Using svm as default")
            classifier_type = 'svm'
        
        classifier_class = cls._classifiers[classifier_type]
        return classifier_class(config)
    
    @classmethod
    def get_available_classifiers(cls) -> List[str]:
        """Get list of available classifiers"""
        return list(cls._classifiers.keys())
    
    @classmethod
    def validate_classifier_type(cls, classifier_type: str) -> bool:
        """Validate if classifier type is valid"""
        return classifier_type.lower() in cls._classifiers


class EnsembleClassifier:
    """Ensemble classifier"""
    
    def __init__(self, classifiers: List[BaseClassifier], 
                 voting: str = 'soft'):
        self.classifiers = classifiers
        self.voting = voting  # 'hard' or 'soft'
        self.is_trained = False
    
    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train all classifiers"""
        for i, clf in enumerate(self.classifiers):
            logger.info(f"Training classifier {i+1}/{len(self.classifiers)}: {clf}")
            clf.train(X, y, grid_search=False)
        
        self.is_trained = True
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Ensemble prediction"""
        if not self.is_trained:
            raise ValueError("Ensemble not trained yet. Call train first.")
        
        if self.voting == 'hard':
            # Hard voting: majority vote
            predictions = np.array([clf.predict(X) for clf in self.classifiers])
            # Majority vote for each sample
            final_predictions = []
            for sample_idx in range(len(X)):
                votes = predictions[:, sample_idx]
                final_predictions.append(np.bincount(votes.astype(int)).argmax())
            
            return np.array(final_predictions)
        
        else:  # soft voting
            # Soft voting: average probabilities
            probabilities = np.array([clf.predict_proba(X) for clf in self.classifiers])
            avg_probabilities = np.mean(probabilities, axis=0)
            return np.argmax(avg_probabilities, axis=1)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Evaluate ensemble classifier"""
        y_pred = self.predict(X)
        accuracy = accuracy_score(y, y_pred)
        
        return {
            'accuracy': accuracy,
            'predictions': y_pred
        }


# Usage example
if __name__ == "__main__":
    # Test classifiers
    np.random.seed(42)
    
    # Create test data
    n_samples = 1000
    n_features = 50
    n_classes = 5
    
    X_train = np.random.randn(n_samples, n_features)
    y_train = np.random.randint(0, n_classes, n_samples)
    
    X_test = np.random.randn(200, n_features)
    y_test = np.random.randint(0, n_classes, 200)
    
    print(f"Train data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")
    
    # Test various classifiers
    classifier_types = ['svm', 'random_forest', 'logistic_regression']
    
    for classifier_type in classifier_types:
        print(f"\nTesting {classifier_type} classifier:")
        
        # Create configuration
        config = {
            'svm_c': 1.0,
            'svm_kernel': 'rbf',
            'rf_n_estimators': 100,
            'lr_c': 1.0
        }
        
        # Create classifier
        classifier = ClassifierFactory.create(classifier_type, config)
        print(f"Created classifier: {classifier}")
        
        # Train
        train_result = classifier.train(X_train, y_train, grid_search=False)
        print(f"  Training accuracy: {train_result['train_accuracy']:.4f}")
        
        # Evaluate
        eval_result = classifier.evaluate(X_test, y_test)
        print(f"  Test accuracy: {eval_result['accuracy']:.4f}")
        
        # Cross-validation
        cv_result = classifier.cross_validate(X_train, y_train, cv=3)
        print(f"  CV mean score: {cv_result['mean_score']:.4f} (+/- {cv_result['std_score']:.4f})")
    
    print("\nAvailable classifiers:", ClassifierFactory.get_available_classifiers())
    
    # Test ensemble classifier
    print("\nTesting ensemble classifier:")
    classifiers = [
        ClassifierFactory.create('svm', {'svm_c': 1.0}),
        ClassifierFactory.create('random_forest', {'rf_n_estimators': 50}),
        ClassifierFactory.create('logistic_regression', {'lr_c': 1.0})
    ]
    
    ensemble = EnsembleClassifier(classifiers, voting='soft')
    ensemble.train(X_train[:500], y_train[:500])  # Use partial data for training
    
    ensemble_result = ensemble.evaluate(X_test, y_test)
    print(f"  Ensemble accuracy: {ensemble_result['accuracy']:.4f}")
