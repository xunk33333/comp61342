"""
Feature Encoder Module
Provides various feature encoding methods (BOW, VLAD, Fisher vectors, etc.)
"""

import numpy as np
from typing import List, Optional, Dict, Any, Tuple
import logging
from abc import ABC, abstractmethod
import pickle
import os

from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import cdist

logger = logging.getLogger(__name__)


class BaseEncoder(ABC):
    """Base feature encoder class"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.encoder_type = self.__class__.__name__.replace('Encoder', '').lower()
        self.vocabulary: Optional[np.ndarray] = None
        self.vocabulary_size: int = 0
    
    @abstractmethod
    def encode(self, descriptors: np.ndarray) -> np.ndarray:
        """Encode descriptors"""
        pass
    
    def set_vocabulary(self, vocabulary: np.ndarray) -> None:
        """Set visual vocabulary"""
        self.vocabulary = vocabulary
        self.vocabulary_size = len(vocabulary)
        logger.info(f"Vocabulary set for {self.encoder_type} encoder. Size: {self.vocabulary_size}")
    
    def save(self, filepath: str) -> bool:
        """Save encoder"""
        try:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            save_data = {
                'vocabulary': self.vocabulary,
                'config': self.config,
                'encoder_type': self.encoder_type,
                'vocabulary_size': self.vocabulary_size
            }
            
            with open(filepath, 'wb') as f:
                pickle.dump(save_data, f)
            
            logger.info(f"Encoder saved to {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving encoder: {e}")
            return False
    
    @classmethod
    def load(cls, filepath: str) -> Optional['BaseEncoder']:
        """Load encoder"""
        try:
            with open(filepath, 'rb') as f:
                save_data = pickle.load(f)
            
            encoder_type = save_data.get('encoder_type', 'bow')
            config = save_data.get('config', {})
            
            # Create encoder of corresponding type
            if encoder_type == 'bow':
                encoder = BOWEncoder(config)
            elif encoder_type == 'vlad':
                encoder = VLADEncoder(config)
            elif encoder_type == 'fisher':
                encoder = FisherEncoder(config)
            else:
                logger.error(f"Unknown encoder type: {encoder_type}")
                return None
            
            # Restore state
            encoder.vocabulary = save_data['vocabulary']
            encoder.vocabulary_size = save_data.get('vocabulary_size', 0)
            
            logger.info(f"Encoder loaded from {filepath}")
            return encoder
            
        except Exception as e:
            logger.error(f"Error loading encoder: {e}")
            return None
    
    def __str__(self):
        return f"{self.encoder_type.capitalize()}Encoder(vocab_size={self.vocabulary_size}, config={self.config})"


class BOWEncoder(BaseEncoder):
    """Bag of Words encoder"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.normalization = config.get('normalization', 'l2')  # l1, l2, none
        self.use_tfidf = config.get('use_tfidf', False)
        self.idf_weights: Optional[np.ndarray] = None
        
    def encode(self, descriptors: np.ndarray) -> np.ndarray:
        """BOW encoding"""
        if self.vocabulary is None:
            raise ValueError("Vocabulary not set. Call set_vocabulary first.")
        
        # Find nearest visual word for each descriptor
        nn = NearestNeighbors(n_neighbors=1)
        nn.fit(self.vocabulary)
        distances, indices = nn.kneighbors(descriptors)
        
        # Create histogram
        histogram = np.zeros(self.vocabulary_size)
        for idx in indices.flatten():
            histogram[idx] += 1
        
        # Apply TF-IDF weights
        if self.use_tfidf and self.idf_weights is not None:
            histogram = histogram * self.idf_weights
        
        # Normalize
        histogram = self._normalize(histogram)
        
        return histogram
    
    def compute_idf_weights(self, all_histograms: List[np.ndarray]) -> None:
        """Compute IDF weights"""
        if not all_histograms:
            return
        
        n_documents = len(all_histograms)
        document_frequency = np.zeros(self.vocabulary_size)
        
        # Count how many documents each word appears in
        for hist in all_histograms:
            document_frequency += (hist > 0).astype(float)
        
        # Compute IDF weights (avoid division by zero)
        self.idf_weights = np.log((n_documents + 1) / (document_frequency + 1)) + 1
        logger.info(f"IDF weights computed. Shape: {self.idf_weights.shape}")
    
    def _normalize(self, vector: np.ndarray) -> np.ndarray:
        """Normalize vector"""
        if self.normalization == 'l1':
            norm = np.sum(np.abs(vector))
            if norm > 0:
                return vector / norm
        elif self.normalization == 'l2':
            norm = np.linalg.norm(vector)
            if norm > 0:
                return vector / norm
        # 'none' or unknown type: no normalization
        return vector


class VLADEncoder(BaseEncoder):
    """VLAD (Vector of Locally Aggregated Descriptors) encoder"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.normalization = config.get('normalization', 'l2')
        self.vlad_k = config.get('vlad_k', 64)  # VLAD sub-vocabulary size
        self.sub_vocabularies: Optional[List[np.ndarray]] = None
        
    def set_vocabulary(self, vocabulary: np.ndarray) -> None:
        """Set visual vocabulary and create sub-vocabularies"""
        super().set_vocabulary(vocabulary)
        
        # Create VLAD sub-vocabularies
        if self.vocabulary_size < self.vlad_k:
            logger.warning(f"Vocabulary size ({self.vocabulary_size}) is smaller than vlad_k ({self.vlad_k}). Using all words.")
            self.vlad_k = self.vocabulary_size
        
        # Use KMeans to create sub-vocabularies
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=self.vlad_k, random_state=42)
        kmeans.fit(self.vocabulary)
        self.sub_vocabularies = kmeans.cluster_centers_
        
        logger.info(f"VLAD sub-vocabularies created. Shape: {self.sub_vocabularies.shape}")
    
    def encode(self, descriptors: np.ndarray) -> np.ndarray:
        """VLAD encoding"""
        if self.vocabulary is None or self.sub_vocabularies is None:
            raise ValueError("Vocabulary not set. Call set_vocabulary first.")
        
        # Find nearest visual word for each descriptor
        nn = NearestNeighbors(n_neighbors=1)
        nn.fit(self.vocabulary)
        distances, indices = nn.kneighbors(descriptors)
        
        # Find nearest sub-vocabulary word for each descriptor
        nn_sub = NearestNeighbors(n_neighbors=1)
        nn_sub.fit(self.sub_vocabularies)
        distances_sub, indices_sub = nn_sub.kneighbors(descriptors)
        
        # Compute VLAD vector
        vlad_vector = np.zeros((self.vlad_k, self.vocabulary.shape[1]))
        
        for i, (word_idx, sub_idx) in enumerate(zip(indices.flatten(), indices_sub.flatten())):
            residual = descriptors[i] - self.vocabulary[word_idx]
            vlad_vector[sub_idx] += residual
        
        # Flatten and normalize
        vlad_vector = vlad_vector.flatten()
        vlad_vector = self._normalize(vlad_vector)
        
        return vlad_vector
    
    def _normalize(self, vector: np.ndarray) -> np.ndarray:
        """Normalize vector"""
        if self.normalization == 'l1':
            norm = np.sum(np.abs(vector))
            if norm > 0:
                return vector / norm
        elif self.normalization == 'l2':
            norm = np.linalg.norm(vector)
            if norm > 0:
                return vector / norm
        # 'none' or unknown type: no normalization
        return vector


class FisherEncoder(BaseEncoder):
    """Fisher vector encoder"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.normalization = config.get('normalization', 'l2')
        self.gmm = None
        
    def set_vocabulary(self, vocabulary: np.ndarray) -> None:
        """Set visual vocabulary and train GMM"""
        super().set_vocabulary(vocabulary)
        
        # Use GMM as visual vocabulary
        from sklearn.mixture import GaussianMixture
        
        n_components = min(self.vocabulary_size, 256)  # Limit number of components
        self.gmm = GaussianMixture(
            n_components=n_components,
            covariance_type='diag',
            random_state=42
        )
        
        # Train GMM using visual vocabulary
        self.gmm.fit(self.vocabulary)
        logger.info(f"GMM trained for Fisher encoding. Components: {n_components}")
    
    def encode(self, descriptors: np.ndarray) -> np.ndarray:
        """Fisher vector encoding"""
        if self.gmm is None:
            raise ValueError("GMM not trained. Call set_vocabulary first.")
        
        # Compute posterior probabilities
        responsibilities = self.gmm.predict_proba(descriptors)
        n_components = self.gmm.n_components
        n_features = descriptors.shape[1]
        
        # Compute Fisher vector
        fisher_vector = []
        
        for k in range(n_components):
            # Weight gradient
            r_k = responsibilities[:, k]
            grad_weight = r_k.sum() - len(descriptors) * self.gmm.weights_[k]
            fisher_vector.append(grad_weight)
            
            # Mean gradient
            mu_k = self.gmm.means_[k]
            sigma_k = np.sqrt(self.gmm.covariances_[k])
            
            grad_mu = np.zeros(n_features)
            for i in range(len(descriptors)):
                grad_mu += r_k[i] * (descriptors[i] - mu_k) / sigma_k
            
            fisher_vector.extend(grad_mu)
            
            # Variance gradient
            grad_sigma = np.zeros(n_features)
            for i in range(len(descriptors)):
                diff = descriptors[i] - mu_k
                grad_sigma += r_k[i] * (diff**2 / sigma_k**2 - 1)
            
            fisher_vector.extend(grad_sigma)
        
        fisher_vector = np.array(fisher_vector)
        
        # Normalize
        fisher_vector = self._normalize(fisher_vector)
        
        return fisher_vector
    
    def _normalize(self, vector: np.ndarray) -> np.ndarray:
        """Normalize vector"""
        if self.normalization == 'l1':
            norm = np.sum(np.abs(vector))
            if norm > 0:
                return vector / norm
        elif self.normalization == 'l2':
            norm = np.linalg.norm(vector)
            if norm > 0:
                return vector / norm
        # 'none' or unknown type: no normalization
        return vector


class SpatialPyramidEncoder:
    """Spatial pyramid encoder (wrapper)"""
    
    def __init__(self, base_encoder: BaseEncoder, levels: List[int] = [1, 2, 4]):
        self.base_encoder = base_encoder
        self.levels = levels
    
    def encode(self, descriptors: np.ndarray, 
               keypoints: List[Any], 
               image_shape: Tuple[int, int]) -> np.ndarray:
        """Spatial pyramid encoding"""
        if not keypoints:
            return self.base_encoder.encode(descriptors)
        
        # Get keypoint positions
        positions = np.array([(kp.pt[0], kp.pt[1]) for kp in keypoints])
        
        all_features = []
        
        for level in self.levels:
            # Divide image into level x level grid
            h, w = image_shape[:2]
            cell_h = h / level
            cell_w = w / level
            
            for i in range(level):
                for j in range(level):
                    # Current grid boundaries
                    y_min = i * cell_h
                    y_max = (i + 1) * cell_h
                    x_min = j * cell_w
                    x_max = (j + 1) * cell_w
                    
                    # Select keypoints within current grid
                    mask = ((positions[:, 0] >= x_min) & (positions[:, 0] < x_max) &
                           (positions[:, 1] >= y_min) & (positions[:, 1] < y_max))
                    
                    if mask.any():
                        grid_descriptors = descriptors[mask]
                        grid_features = self.base_encoder.encode(grid_descriptors)
                    else:
                        grid_features = np.zeros_like(self.base_encoder.encode(descriptors[:1]))
                    
                    # Weight by pyramid level
                    weight = 1.0 / (2 ** (len(self.levels) - np.log2(level) - 1))
                    grid_features = grid_features * weight
                    
                    all_features.append(grid_features)
        
        # Concatenate all features
        pyramid_features = np.concatenate(all_features)
        
        return pyramid_features


class EncoderFactory:
    """Encoder factory"""
    
    _encoders = {
        'bow': BOWEncoder,
        'vlad': VLADEncoder,
        'fisher': FisherEncoder
    }
    
    @classmethod
    def create(cls, encoder_type: str, config: Dict[str, Any]) -> BaseEncoder:
        """Create encoder"""
        encoder_type = encoder_type.lower()
        
        if encoder_type not in cls._encoders:
            available = list(cls._encoders.keys())
            logger.warning(f"Unknown encoder type: {encoder_type}. Available: {available}")
            logger.warning(f"Using bow as default")
            encoder_type = 'bow'
        
        encoder_class = cls._encoders[encoder_type]
        return encoder_class(config)
    
    @classmethod
    def get_available_encoders(cls) -> List[str]:
        """Get list of available encoders"""
        return list(cls._encoders.keys())
    
    @classmethod
    def validate_encoder_type(cls, encoder_type: str) -> bool:
        """Validate if encoder type is valid"""
        return encoder_type.lower() in cls._encoders


class BatchEncoder:
    """Batch encoder"""
    
    def __init__(self, encoder: BaseEncoder):
        self.encoder = encoder
    
    def encode_batch(self, descriptors_list: List[np.ndarray],
                    show_progress: bool = True) -> List[np.ndarray]:
        """Batch encoding"""
        from tqdm import tqdm
        
        features = []
        
        if show_progress:
            iterator = tqdm(descriptors_list, desc=f"Encoding with {self.encoder.encoder_type.upper()}")
        else:
            iterator = descriptors_list
        
        for i, descriptors in enumerate(iterator):
            try:
                if descriptors is None or len(descriptors) == 0:
                    # Create zero vector
                    if self.encoder.encoder_type == 'bow':
                        feature = np.zeros(self.encoder.vocabulary_size)
                    elif self.encoder.encoder_type == 'vlad':
                        feature = np.zeros(self.encoder.vlad_k * self.encoder.vocabulary.shape[1])
                    elif self.encoder.encoder_type == 'fisher':
                        n_components = min(self.encoder.vocabulary_size, 256)
                        feature = np.zeros(n_components * (1 + 2 * self.encoder.vocabulary.shape[1]))
                    else:
                        feature = np.zeros(100)  # Default size
                else:
                    feature = self.encoder.encode(descriptors)
                
                features.append(feature)
                
                if show_progress and hasattr(iterator, 'set_postfix'):
                    iterator.set_postfix({
                        'feature_dim': len(feature),
                        'desc_count': len(descriptors) if descriptors is not None else 0
                    })
                    
            except Exception as e:
                logger.error(f"Error encoding batch {i}: {e}")
                # Create zero vector as placeholder
                if self.encoder.vocabulary is not None:
                    feature = np.zeros(self.encoder.vocabulary_size * 10)  # Conservative estimate
                else:
                    feature = np.zeros(100)
                features.append(feature)
        
        return features


# Usage example
if __name__ == "__main__":
    # Test encoders
    np.random.seed(42)
    
    # Create test data
    n_descriptors = 100
    n_features = 128
    vocabulary_size = 50
    
    test_descriptors = np.random.randn(n_descriptors, n_features).astype(np.float32)
    test_vocabulary = np.random.randn(vocabulary_size, n_features).astype(np.float32)
    
    print(f"Test descriptors shape: {test_descriptors.shape}")
    print(f"Test vocabulary shape: {test_vocabulary.shape}")
    
    # Test various encoders
    encoder_types = ['bow', 'vlad']
    
    for encoder_type in encoder_types:
        print(f"\nTesting {encoder_type} encoder:")
        
        # Create configuration
        config = {
            'normalization': 'l2',
            'use_tfidf': False
        }
        
        # Create encoder
        encoder = EncoderFactory.create(encoder_type, config)
        encoder.set_vocabulary(test_vocabulary)
        print(f"Created encoder: {encoder}")
        
        # Encode
        features = encoder.encode(test_descriptors)
        print(f"  Features shape: {features.shape}")
        print(f"  Features type: {features.dtype}")
        print(f"  Features norm: {np.linalg.norm(features):.4f}")
    
    print("\nAvailable encoders:", EncoderFactory.get_available_encoders())
    
    # Test batch encoder
    print("\nTesting batch encoder:")
    encoder = EncoderFactory.create('bow', {'normalization': 'l2'})
    encoder.set_vocabulary(test_vocabulary)
    batch_encoder = BatchEncoder(encoder)
    
    descriptors_list = [test_descriptors[:10], test_descriptors[10:30], test_descriptors[30:60]]
    batch_features = batch_encoder.encode_batch(descriptors_list, show_progress=False)
    
    print(f"  Batch features count: {len(batch_features)}")
    for i, feat in enumerate(batch_features):
        print(f"    Feature {i} shape: {feat.shape}")
