"""
Feature Extractor Factory Module
Provides implementations of various feature extractors and factory pattern
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
import logging
from dataclasses import dataclass
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


@dataclass
class FeatureDescriptor:
    """Feature descriptor"""
    keypoints: List[cv2.KeyPoint]
    descriptors: np.ndarray
    image_shape: Tuple[int, int]
    extractor_type: str


class BaseFeatureExtractor(ABC):
    """Base feature extractor class"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.extractor_type = self.__class__.__name__.replace('Extractor', '').lower()
    
    @abstractmethod
    def detect_and_compute(self, image: np.ndarray) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
        """Detect keypoints and compute descriptors"""
        pass
    
    def extract_features(self, image: np.ndarray) -> Optional[FeatureDescriptor]:
        """Extract features"""
        try:
            # Ensure image is grayscale (for most feature extractors)
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            # Detect keypoints and compute descriptors
            keypoints, descriptors = self.detect_and_compute(gray)
            
            if descriptors is None or len(descriptors) == 0:
                logger.warning(f"No features detected in image (shape: {image.shape})")
                return None
            
            return FeatureDescriptor(
                keypoints=keypoints,
                descriptors=descriptors,
                image_shape=image.shape,
                extractor_type=self.extractor_type
            )
            
        except Exception as e:
            logger.error(f"Error extracting features with {self.extractor_type}: {e}")
            return None
    
    def __str__(self):
        return f"{self.extractor_type.upper()}Extractor(config={self.config})"


class SIFTExtractor(BaseFeatureExtractor):
    """SIFT feature extractor"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.n_features = config.get('n_features', 0)
        self.contrast_threshold = config.get('contrast_threshold', 0.04)
        self.edge_threshold = config.get('edge_threshold', 10)
        self.n_octave_layers = config.get('n_octave_layers', 3)
        self.sigma = config.get('sigma', 1.6)
        
        # Create SIFT detector
        self.sift = cv2.SIFT_create(
            nfeatures=self.n_features if self.n_features > 0 else 0,
            contrastThreshold=self.contrast_threshold,
            edgeThreshold=self.edge_threshold,
            nOctaveLayers=self.n_octave_layers,
            sigma=self.sigma
        )
    
    def detect_and_compute(self, image: np.ndarray) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
        """SIFT feature detection and computation"""
        return self.sift.detectAndCompute(image, None)


class SURFExtractor(BaseFeatureExtractor):
    """SURF feature extractor"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.hessian_threshold = config.get('hessian_threshold', 100)
        self.n_octaves = config.get('n_octaves', 4)
        self.n_octave_layers = config.get('n_octave_layers', 3)
        self.extended = config.get('extended', False)
        self.upright = config.get('upright', False)
        
        # Create SURF detector
        try:
            self.surf = cv2.xfeatures2d.SURF_create(
                hessianThreshold=self.hessian_threshold,
                nOctaves=self.n_octaves,
                nOctaveLayers=self.n_octave_layers,
                extended=self.extended,
                upright=self.upright
            )
        except AttributeError:
            # If OpenCV version doesn't support SURF, use SIFT as alternative
            logger.warning("SURF not available in this OpenCV version, using SIFT instead")
            self.surf = cv2.SIFT_create()
    
    def detect_and_compute(self, image: np.ndarray) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
        """SURF feature detection and computation"""
        return self.surf.detectAndCompute(image, None)


class ORBExtractor(BaseFeatureExtractor):
    """ORB feature extractor"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.n_features = config.get('n_features', 500)
        self.scale_factor = config.get('scale_factor', 1.2)
        self.n_levels = config.get('n_levels', 8)
        self.edge_threshold = config.get('edge_threshold', 31)
        self.first_level = config.get('first_level', 0)
        self.wta_k = config.get('wta_k', 2)
        self.score_type = config.get('score_type', cv2.ORB_HARRIS_SCORE)
        self.patch_size = config.get('patch_size', 31)
        self.fast_threshold = config.get('fast_threshold', 20)
        
        # Create ORB detector
        self.orb = cv2.ORB_create(
            nfeatures=self.n_features,
            scaleFactor=self.scale_factor,
            nlevels=self.n_levels,
            edgeThreshold=self.edge_threshold,
            firstLevel=self.first_level,
            WTA_K=self.wta_k,
            scoreType=self.score_type,
            patchSize=self.patch_size,
            fastThreshold=self.fast_threshold
        )
    
    def detect_and_compute(self, image: np.ndarray) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
        """ORB feature detection and computation"""
        return self.orb.detectAndCompute(image, None)


class HOGExtractor(BaseFeatureExtractor):
    """HOG feature extractor"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.win_size = config.get('win_size', (64, 64))
        self.block_size = config.get('block_size', (16, 16))
        self.block_stride = config.get('block_stride', (8, 8))
        self.cell_size = config.get('cell_size', (8, 8))
        self.nbins = config.get('nbins', 9)
        
        # Create HOG descriptor
        self.hog = cv2.HOGDescriptor(
            _winSize=self.win_size,
            _blockSize=self.block_size,
            _blockStride=self.block_stride,
            _cellSize=self.cell_size,
            _nbins=self.nbins
        )
    
    def detect_and_compute(self, image: np.ndarray) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
        """HOG feature detection and computation"""
        # HOG doesn't detect keypoints, only computes descriptors
        # We create a dummy keypoint list
        height, width = image.shape[:2]
        center_x, center_y = width // 2, height // 2
        keypoint = cv2.KeyPoint(center_x, center_y, min(width, height) / 2)
        
        # Compute HOG descriptor
        hog_descriptor = self.hog.compute(image)
        if hog_descriptor is not None:
            hog_descriptor = hog_descriptor.flatten()
        
        return [keypoint], hog_descriptor
    
    def extract_features(self, image: np.ndarray) -> Optional[FeatureDescriptor]:
        """HOG feature extraction (override base class method)"""
        try:
            # Resize image to HOG window size
            resized = cv2.resize(image, self.win_size)
            
            # Ensure image is grayscale
            if len(resized.shape) == 3:
                gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            else:
                gray = resized
            
            # Detect keypoints and compute descriptors
            keypoints, descriptors = self.detect_and_compute(gray)
            
            if descriptors is None or len(descriptors) == 0:
                logger.warning(f"No HOG features computed for image (shape: {image.shape})")
                return None
            
            return FeatureDescriptor(
                keypoints=keypoints,
                descriptors=descriptors,
                image_shape=image.shape,
                extractor_type=self.extractor_type
            )
            
        except Exception as e:
            logger.error(f"Error extracting HOG features: {e}")
            return None


class FeatureExtractorFactory:
    """Feature extractor factory"""
    
    _extractors = {
        'sift': SIFTExtractor,
        'surf': SURFExtractor,
        'orb': ORBExtractor,
        'hog': HOGExtractor
    }
    
    @classmethod
    def create(cls, extractor_type: str, config: Dict[str, Any]) -> BaseFeatureExtractor:
        """Create feature extractor"""
        extractor_type = extractor_type.lower()
        
        if extractor_type not in cls._extractors:
            available = list(cls._extractors.keys())
            logger.warning(f"Unknown extractor type: {extractor_type}. Available: {available}")
            logger.warning(f"Using SIFT as default")
            extractor_type = 'sift'
        
        extractor_class = cls._extractors[extractor_type]
        return extractor_class(config)
    
    @classmethod
    def get_available_extractors(cls) -> List[str]:
        """Get list of available feature extractors"""
        return list(cls._extractors.keys())
    
    @classmethod
    def validate_extractor_type(cls, extractor_type: str) -> bool:
        """Validate if feature extractor type is valid"""
        return extractor_type.lower() in cls._extractors


class BatchFeatureExtractor:
    """Batch feature extractor"""
    
    def __init__(self, extractor: BaseFeatureExtractor):
        self.extractor = extractor
    
    def extract_batch(self, images: List[np.ndarray], 
                     show_progress: bool = True) -> List[Optional[FeatureDescriptor]]:
        """Extract features in batch"""
        from tqdm import tqdm
        
        features = []
        
        if show_progress:
            iterator = tqdm(images, desc=f"Extracting {self.extractor.extractor_type.upper()} features")
        else:
            iterator = images
        
        for i, image in enumerate(iterator):
            try:
                feature = self.extractor.extract_features(image)
                features.append(feature)
                
                if feature is None:
                    logger.warning(f"No features extracted from image {i}")
                elif show_progress:
                    # Update progress bar description
                    if hasattr(iterator, 'set_postfix'):
                        iterator.set_postfix({
                            'features': len(feature.keypoints),
                            'desc_dim': feature.descriptors.shape[1] if feature.descriptors is not None else 0
                        })
                        
            except Exception as e:
                logger.error(f"Error processing image {i}: {e}")
                features.append(None)
        
        return features
    
    def extract_and_concatenate(self, images: List[np.ndarray]) -> Optional[np.ndarray]:
        """Extract features and concatenate all descriptors"""
        features = self.extract_batch(images, show_progress=True)
        
        # Filter out None values
        valid_features = [f for f in features if f is not None and f.descriptors is not None]
        
        if not valid_features:
            logger.error("No valid features extracted from any image")
            return None
        
        # Concatenate all descriptors
        all_descriptors = np.vstack([f.descriptors for f in valid_features])
        
        logger.info(f"Extracted {len(all_descriptors)} descriptors from {len(valid_features)} images")
        logger.info(f"Descriptor shape: {all_descriptors.shape}")
        
        return all_descriptors


# Usage example
if __name__ == "__main__":
    # Test feature extractors
    import matplotlib.pyplot as plt
    
    # Create test image
    test_image = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
    
    # Test various feature extractors
    extractor_types = ['sift', 'orb', 'hog']
    
    for extractor_type in extractor_types:
        print(f"\nTesting {extractor_type.upper()} extractor:")
        
        # Create configuration
        config = {
            'n_features': 100 if extractor_type in ['sift', 'orb'] else 0,
            'contrast_threshold': 0.04 if extractor_type == 'sift' else None,
            'hessian_threshold': 100 if extractor_type == 'surf' else None
        }
        
        # Create extractor
        extractor = FeatureExtractorFactory.create(extractor_type, config)
        print(f"Created extractor: {extractor}")
        
        # Extract features
        feature = extractor.extract_features(test_image)
        
        if feature:
            print(f"  Keypoints: {len(feature.keypoints)}")
            print(f"  Descriptors shape: {feature.descriptors.shape}")
            print(f"  Descriptor type: {feature.descriptors.dtype}")
        else:
            print("  No features extracted")
    
    print("\nAvailable extractors:", FeatureExtractorFactory.get_available_extractors())
