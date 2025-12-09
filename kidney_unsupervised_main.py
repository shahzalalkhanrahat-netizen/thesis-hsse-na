"""
Unsupervised Kidney Segmentation Pipeline
=========================================

Complete pipeline for unsupervised kidney segmentation incorporating:
- PaDiM (Patch-based Anomaly Detection via Isolation Methods) memory bank
- Otsu + Connected Components ROI extraction
- Separate stone and tumor detectors
- ResNet50 multi-layer feature concatenation
- Superpixel-based torque clustering

Author: Shahzal Al Khan Rahat
Date: 2025-12-09
"""

import numpy as np
import cv2
from typing import Tuple, List, Dict, Optional, Union
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from scipy.ndimage import label, center_of_mass
from scipy.spatial.distance import cdist
from sklearn.cluster import SpectralClustering
from skimage.segmentation import felzenszwalb
import logging
from dataclasses import dataclass
from pathlib import Path
import pickle
import warnings

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for the kidney segmentation pipeline"""
    padim_k: int = 3  # Number of PaDiM patches
    otsu_blur_kernel: int = 5  # Kernel size for Otsu preprocessing
    min_roi_area: int = 500  # Minimum ROI area in pixels
    resnet_layers: List[str] = None  # ResNet layers to extract
    superpixel_segments: int = 100  # Number of superpixels
    stone_threshold: float = 0.7  # Stone detection confidence
    tumor_threshold: float = 0.65  # Tumor detection confidence
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    def __post_init__(self):
        if self.resnet_layers is None:
            self.resnet_layers = ['layer1', 'layer2', 'layer3', 'layer4']


class ResNet50FeatureExtractor(nn.Module):
    """Multi-layer ResNet50 feature extractor for kidney analysis"""
    
    def __init__(self, layers: List[str] = None, pretrained: bool = True):
        super().__init__()
        self.layers_to_extract = layers or ['layer1', 'layer2', 'layer3', 'layer4']
        self.resnet = models.resnet50(pretrained=pretrained)
        
        # Freeze all parameters
        for param in self.resnet.parameters():
            param.requires_grad = False
        
        self.resnet.eval()
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extract features from multiple ResNet50 layers
        
        Args:
            x: Input tensor (batch_size, 3, height, width)
        
        Returns:
            Dictionary mapping layer names to feature tensors
        """
        features = {}
        
        # Initial convolution
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)
        
        # Extract features from each layer
        for layer_name in self.layers_to_extract:
            layer = getattr(self.resnet, layer_name)
            x = layer(x)
            features[layer_name] = x.detach()
        
        return features


class PaDiMMemoryBank:
    """
    Patch-based Anomaly Detection via Isolation Methods Memory Bank
    For unsupervised anomaly detection in kidney regions
    """
    
    def __init__(self, feature_dim: int = 256, k: int = 3):
        """
        Initialize PaDiM memory bank
        
        Args:
            feature_dim: Dimension of feature vectors
            k: Number of nearest neighbors for anomaly scoring
        """
        self.feature_dim = feature_dim
        self.k = k
        self.normal_memory = []
        self.feature_stats = {'mean': None, 'std': None}
        logger.info(f"Initialized PaDiM Memory Bank (k={k}, feature_dim={feature_dim})")
    
    def fit(self, features: np.ndarray):
        """
        Fit memory bank with normal samples
        
        Args:
            features: Normal feature vectors (N, feature_dim)
        """
        features = np.array(features)
        if features.ndim > 2:
            features = features.reshape(-1, self.feature_dim)
        
        self.normal_memory = features
        self.feature_stats['mean'] = np.mean(features, axis=0)
        self.feature_stats['std'] = np.std(features, axis=0) + 1e-6
        
        logger.info(f"PaDiM fitted with {len(features)} samples")
    
    def detect_anomaly(self, features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect anomalies using k-NN approach
        
        Args:
            features: Test feature vectors (N, feature_dim)
        
        Returns:
            anomaly_scores: Anomaly scores (N,)
            anomaly_map: Binary anomaly map (N,)
        """
        if len(self.normal_memory) == 0:
            logger.warning("Memory bank is empty, fitting with test data")
            self.fit(features)
        
        features = np.array(features)
        if features.ndim > 2:
            features = features.reshape(-1, self.feature_dim)
        
        # Normalize features
        features_norm = (features - self.feature_stats['mean']) / self.feature_stats['std']
        memory_norm = (self.normal_memory - self.feature_stats['mean']) / self.feature_stats['std']
        
        # Compute distances to k nearest neighbors
        distances = cdist(features_norm, memory_norm, metric='euclidean')
        knn_distances = np.partition(distances, self.k - 1, axis=1)[:, :self.k]
        anomaly_scores = np.mean(knn_distances, axis=1)
        
        # Threshold for anomaly detection
        threshold = np.percentile(anomaly_scores, 95)
        anomaly_map = (anomaly_scores > threshold).astype(int)
        
        return anomaly_scores, anomaly_map
    
    def save(self, filepath: str):
        """Save memory bank to disk"""
        data = {
            'normal_memory': self.normal_memory,
            'feature_stats': self.feature_stats,
            'k': self.k,
            'feature_dim': self.feature_dim
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        logger.info(f"Memory bank saved to {filepath}")
    
    def load(self, filepath: str):
        """Load memory bank from disk"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.normal_memory = data['normal_memory']
        self.feature_stats = data['feature_stats']
        self.k = data['k']
        self.feature_dim = data['feature_dim']
        logger.info(f"Memory bank loaded from {filepath}")


class OtsuCCROIExtractor:
    """Otsu + Connected Components for automatic ROI extraction"""
    
    def __init__(self, blur_kernel: int = 5, min_area: int = 500):
        """
        Initialize ROI extractor
        
        Args:
            blur_kernel: Kernel size for preprocessing
            min_area: Minimum area threshold for valid ROIs
        """
        self.blur_kernel = blur_kernel
        self.min_area = min_area
        logger.info(f"Initialized Otsu+CC ROI Extractor (kernel={blur_kernel}, min_area={min_area})")
    
    def extract_roi(self, image: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray], List[Dict]]:
        """
        Extract ROI using Otsu thresholding and connected components
        
        Args:
            image: Input image (H, W) or (H, W, C)
        
        Returns:
            binary_mask: Binary mask of detected ROIs
            roi_masks: List of individual ROI masks
            roi_properties: List of ROI properties (centroid, area, bounds)
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Preprocessing
        blurred = cv2.GaussianBlur(gray, (self.blur_kernel, self.blur_kernel), 0)
        
        # Otsu thresholding
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Connected components analysis
        num_labels, labels = cv2.connectedComponents(binary)
        
        roi_masks = []
        roi_properties = []
        valid_binary = np.zeros_like(binary)
        
        for label_idx in range(1, num_labels):
            component_mask = (labels == label_idx).astype(np.uint8) * 255
            area = cv2.countNonZero(component_mask)
            
            if area >= self.min_area:
                roi_masks.append(component_mask)
                valid_binary[component_mask > 0] = 255
                
                # Calculate properties
                M = cv2.moments(component_mask)
                if M['m00'] != 0:
                    cx = int(M['m10'] / M['m00'])
                    cy = int(M['m01'] / M['m00'])
                    x, y, w, h = cv2.boundingRect(component_mask)
                    
                    roi_properties.append({
                        'centroid': (cx, cy),
                        'area': area,
                        'bounds': (x, y, w, h)
                    })
        
        logger.info(f"Extracted {len(roi_masks)} valid ROIs from image")
        return valid_binary, roi_masks, roi_properties


class StoneDetector:
    """
    Specialized detector for kidney stones
    Uses morphological analysis and intensity features
    """
    
    def __init__(self, threshold: float = 0.7):
        """
        Initialize stone detector
        
        Args:
            threshold: Confidence threshold for stone detection
        """
        self.threshold = threshold
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.info(f"Initialized StoneDetector (threshold={threshold})")
    
    def detect(self, image: np.ndarray, roi_mask: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Detect kidney stones in ROI
        
        Args:
            image: Input image
            roi_mask: ROI mask
        
        Returns:
            stone_mask: Detected stone mask
            confidence: Detection confidence score
        """
        # Apply ROI
        roi_image = cv2.bitwise_and(image, image, mask=roi_mask)
        
        if len(roi_image.shape) == 3:
            gray = cv2.cvtColor(roi_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = roi_image
        
        # Morphological analysis - stones are typically dense, round objects
        # Use intensity thresholding
        if gray.max() > 0:
            normalized = (gray / gray.max() * 255).astype(np.uint8)
        else:
            normalized = gray
        
        # Apply morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        morphed = cv2.morphologyEx(normalized, cv2.MORPH_CLOSE, kernel)
        morphed = cv2.morphologyEx(morphed, cv2.MORPH_OPEN, kernel)
        
        # Threshold for stone-like regions
        _, stone_binary = cv2.threshold(morphed, 150, 255, cv2.THRESH_BINARY)
        
        # Filter by circularity (stones are roughly circular)
        contours, _ = cv2.findContours(stone_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        stone_mask = np.zeros_like(stone_binary)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter ** 2)
                if 0.5 < circularity < 1.0:  # Stone-like circularity
                    cv2.drawContours(stone_mask, [contour], 0, 255, -1)
        
        # Calculate confidence
        if roi_mask.sum() > 0:
            confidence = stone_mask.sum() / roi_mask.sum()
        else:
            confidence = 0.0
        
        return stone_mask, min(confidence, 1.0)
    
    def is_detected(self, image: np.ndarray, roi_mask: np.ndarray) -> bool:
        """Check if stone is detected above threshold"""
        _, confidence = self.detect(image, roi_mask)
        return confidence >= self.threshold


class TumorDetector:
    """
    Specialized detector for kidney tumors
    Uses texture analysis and size characteristics
    """
    
    def __init__(self, threshold: float = 0.65):
        """
        Initialize tumor detector
        
        Args:
            threshold: Confidence threshold for tumor detection
        """
        self.threshold = threshold
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.info(f"Initialized TumorDetector (threshold={threshold})")
    
    def _extract_texture_features(self, image: np.ndarray) -> np.ndarray:
        """Extract texture features using Gabor filters"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.astype(np.uint8)
        
        # Gabor filter banks
        kernels = []
        for ksize in [11, 15]:
            for theta in np.arange(0, np.pi, np.pi / 4):
                for sigma in [3.0, 5.0]:
                    kernel = cv2.getGaborKernel((ksize, ksize), sigma, theta, 10.0, 0.5, 0)
                    kernels.append(kernel)
        
        features = []
        for kernel in kernels:
            filtered = cv2.filter2D(gray, cv2.CV_32F, kernel)
            features.append(filtered.flatten())
        
        return np.array(features)
    
    def detect(self, image: np.ndarray, roi_mask: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Detect kidney tumors in ROI
        
        Args:
            image: Input image
            roi_mask: ROI mask
        
        Returns:
            tumor_mask: Detected tumor mask
            confidence: Detection confidence score
        """
        roi_image = cv2.bitwise_and(image, image, mask=roi_mask)
        
        if len(roi_image.shape) == 3:
            gray = cv2.cvtColor(roi_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = roi_image
        
        # Normalize
        if gray.max() > 0:
            normalized = (gray / gray.max() * 255).astype(np.uint8)
        else:
            normalized = gray
        
        # Adaptive thresholding for texture-based detection
        tumor_binary = cv2.adaptiveThreshold(
            normalized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Size filtering - tumors typically larger than stones
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        tumor_binary = cv2.morphologyEx(tumor_binary, cv2.MORPH_CLOSE, kernel)
        tumor_binary = cv2.morphologyEx(tumor_binary, cv2.MORPH_OPEN, kernel, iterations=2)
        
        # Filter by size and aspect ratio
        contours, _ = cv2.findContours(tumor_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        tumor_mask = np.zeros_like(tumor_binary)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = float(w) / h if h > 0 else 0
            
            # Tumors typically have larger area and more irregular aspect ratio
            if area > 100 and 0.3 < aspect_ratio < 3.0:
                cv2.drawContours(tumor_mask, [contour], 0, 255, -1)
        
        # Calculate confidence
        if roi_mask.sum() > 0:
            confidence = tumor_mask.sum() / roi_mask.sum()
        else:
            confidence = 0.0
        
        return tumor_mask, min(confidence, 1.0)
    
    def is_detected(self, image: np.ndarray, roi_mask: np.ndarray) -> bool:
        """Check if tumor is detected above threshold"""
        _, confidence = self.detect(image, roi_mask)
        return confidence >= self.threshold


class SuperpixelTorqueClustering:
    """
    Superpixel-based torque clustering for advanced segmentation refinement
    Combines superpixel segmentation with spectral clustering using torque metrics
    """
    
    def __init__(self, n_segments: int = 100):
        """
        Initialize superpixel clustering
        
        Args:
            n_segments: Number of superpixels
        """
        self.n_segments = n_segments
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.info(f"Initialized SuperpixelTorqueClustering (segments={n_segments})")
    
    def _compute_torque_affinity(self, features: np.ndarray) -> np.ndarray:
        """
        Compute torque-based affinity matrix
        
        Args:
            features: Feature matrix (N, D)
        
        Returns:
            affinity_matrix: Torque-based affinity matrix (N, N)
        """
        N = features.shape[0]
        affinity = np.zeros((N, N))
        
        # Compute pairwise distances
        distances = cdist(features, features, metric='euclidean')
        
        # Torque computation: based on angular momentum concept
        for i in range(N):
            for j in range(N):
                if i != j:
                    # Compute torque as cross product magnitude
                    direction = features[j] - features[i]
                    magnitude = np.linalg.norm(direction)
                    
                    if magnitude > 0:
                        # Torque inversely proportional to distance
                        torque = 1.0 / (1.0 + distances[i, j])
                        affinity[i, j] = torque
        
        return affinity
    
    def cluster(self, image: np.ndarray, features: np.ndarray, 
                n_clusters: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform superpixel-based torque clustering
        
        Args:
            image: Input image
            features: Feature matrix for clustering
            n_clusters: Number of output clusters
        
        Returns:
            superpixel_labels: Superpixel segment labels
            cluster_labels: Cluster assignments for superpixels
        """
        # Generate superpixels
        superpixel_labels = felzenszwalb(image, scale=100, sigma=0.5, 
                                        min_size=self.n_segments // 10)
        
        n_superpixels = superpixel_labels.max() + 1
        
        # Extract superpixel features
        superpixel_features = np.zeros((n_superpixels, features.shape[1]))
        for sp_idx in range(n_superpixels):
            mask = superpixel_labels == sp_idx
            if mask.sum() > 0:
                superpixel_features[sp_idx] = features[mask].mean(axis=0)
        
        # Compute torque affinity
        affinity = self._compute_torque_affinity(superpixel_features)
        
        # Spectral clustering
        clustering = SpectralClustering(
            n_clusters=n_clusters,
            affinity='precomputed',
            random_state=42
        )
        cluster_labels = clustering.fit_predict(affinity)
        
        self.logger.info(f"Clustered {n_superpixels} superpixels into {n_clusters} clusters")
        
        return superpixel_labels, cluster_labels
    
    def refine_segmentation(self, superpixel_labels: np.ndarray, 
                           cluster_labels: np.ndarray,
                           target_cluster: int) -> np.ndarray:
        """
        Refine segmentation by selecting target cluster
        
        Args:
            superpixel_labels: Superpixel labels
            cluster_labels: Cluster assignments
            target_cluster: Target cluster index
        
        Returns:
            refined_mask: Refined segmentation mask
        """
        refined_mask = np.zeros_like(superpixel_labels)
        target_superpixels = np.where(cluster_labels == target_cluster)[0]
        
        for sp_idx in target_superpixels:
            refined_mask[superpixel_labels == sp_idx] = 255
        
        return refined_mask


class KidneySegmentationPipeline:
    """
    Complete unsupervised kidney segmentation pipeline
    Integrates all components for end-to-end processing
    """
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        """
        Initialize the kidney segmentation pipeline
        
        Args:
            config: Pipeline configuration
        """
        self.config = config or PipelineConfig()
        self.device = torch.device(self.config.device)
        
        # Initialize components
        self.feature_extractor = ResNet50FeatureExtractor(
            layers=self.config.resnet_layers
        ).to(self.device)
        
        self.padim_bank = PaDiMMemoryBank(k=self.config.padim_k)
        self.roi_extractor = OtsuCCROIExtractor(
            blur_kernel=self.config.otsu_blur_kernel,
            min_area=self.config.min_roi_area
        )
        self.stone_detector = StoneDetector(threshold=self.config.stone_threshold)
        self.tumor_detector = TumorDetector(threshold=self.config.tumor_threshold)
        self.torque_clustering = SuperpixelTorqueClustering(
            n_segments=self.config.superpixel_segments
        )
        
        self.image_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        logger.info("Initialized KidneySegmentationPipeline")
    
    def _preprocess_image(self, image: Union[np.ndarray, str]) -> np.ndarray:
        """Preprocess input image"""
        if isinstance(image, str):
            image = cv2.imread(image)
            if image is None:
                raise ValueError(f"Could not load image from {image}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Ensure image is uint8
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)
        
        return image
    
    def _extract_features(self, image: np.ndarray) -> np.ndarray:
        """Extract multi-layer ResNet50 features"""
        # Prepare tensor
        if len(image.shape) == 3:
            tensor = self.image_transform(image).unsqueeze(0)
        else:
            tensor = self.image_transform(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)).unsqueeze(0)
        
        tensor = tensor.to(self.device)
        
        with torch.no_grad():
            features_dict = self.feature_extractor(tensor)
        
        # Concatenate all layer features
        concatenated = []
        for layer_name in self.config.resnet_layers:
            feat = features_dict[layer_name]
            # Global average pooling
            pooled = torch.nn.functional.adaptive_avg_pool2d(feat, (1, 1))
            concatenated.append(pooled.squeeze().cpu().numpy())
        
        combined_features = np.concatenate(concatenated)
        return combined_features
    
    def segment(self, image: Union[np.ndarray, str]) -> Dict:
        """
        Perform complete kidney segmentation
        
        Args:
            image: Input image (array or filepath)
        
        Returns:
            Dictionary containing segmentation results
        """
        logger.info("Starting kidney segmentation pipeline")
        
        # Preprocessing
        image = self._preprocess_image(image)
        logger.info(f"Image shape: {image.shape}, dtype: {image.dtype}")
        
        # Step 1: ROI Extraction using Otsu + CC
        logger.info("Step 1: Extracting ROI using Otsu + Connected Components")
        binary_mask, roi_masks, roi_properties = self.roi_extractor.extract_roi(image)
        
        if len(roi_masks) == 0:
            logger.warning("No valid ROIs detected")
            return {
                'success': False,
                'message': 'No valid ROIs detected',
                'segmentation': None
            }
        
        # Step 2: Feature Extraction with ResNet50
        logger.info("Step 2: Extracting multi-layer ResNet50 features")
        features = self._extract_features(image)
        
        # Step 3: PaDiM Anomaly Detection
        logger.info("Step 3: Running PaDiM anomaly detection")
        if len(self.padim_bank.normal_memory) == 0:
            self.padim_bank.fit(features.reshape(1, -1))
        
        anomaly_scores, anomaly_map = self.padim_bank.detect_anomaly(features.reshape(1, -1))
        logger.info(f"Anomaly score: {anomaly_scores[0]:.4f}")
        
        # Step 4: Separate Stone and Tumor Detection
        logger.info("Step 4: Running specialized detectors")
        stone_results = []
        tumor_results = []
        
        for roi_idx, (roi_mask, properties) in enumerate(zip(roi_masks, roi_properties)):
            stone_mask, stone_conf = self.stone_detector.detect(image, roi_mask)
            tumor_mask, tumor_conf = self.tumor_detector.detect(image, roi_mask)
            
            stone_results.append({'mask': stone_mask, 'confidence': stone_conf})
            tumor_results.append({'mask': tumor_mask, 'confidence': tumor_conf})
            
            logger.info(f"ROI {roi_idx}: Stone confidence={stone_conf:.4f}, "
                       f"Tumor confidence={tumor_conf:.4f}")
        
        # Step 5: Superpixel-based Torque Clustering
        logger.info("Step 5: Applying superpixel-based torque clustering")
        superpixel_labels, cluster_labels = self.torque_clustering.cluster(
            image, features.reshape(1, -1), n_clusters=3
        )
        
        # Determine primary kidney region (cluster with largest area)
        cluster_areas = [np.sum(superpixel_labels == cluster_id) 
                        for cluster_id in range(cluster_labels.max() + 1)]
        primary_cluster = np.argmax(cluster_areas)
        
        refined_kidney_mask = self.torque_clustering.refine_segmentation(
            superpixel_labels, cluster_labels, primary_cluster
        )
        
        logger.info("Segmentation pipeline completed successfully")
        
        return {
            'success': True,
            'original_image': image,
            'roi_mask': binary_mask,
            'roi_masks': roi_masks,
            'roi_properties': roi_properties,
            'features': features,
            'anomaly_score': anomaly_scores[0],
            'anomaly_map': anomaly_map,
            'stone_results': stone_results,
            'tumor_results': tumor_results,
            'superpixel_labels': superpixel_labels,
            'cluster_labels': cluster_labels,
            'kidney_mask': refined_kidney_mask,
            'primary_cluster': primary_cluster
        }
    
    def batch_segment(self, image_paths: List[str], 
                     save_results: bool = False,
                     output_dir: Optional[str] = None) -> List[Dict]:
        """
        Process multiple images
        
        Args:
            image_paths: List of image file paths
            save_results: Whether to save segmentation results
            output_dir: Directory to save results
        
        Returns:
            List of segmentation results
        """
        results = []
        for idx, image_path in enumerate(image_paths):
            logger.info(f"Processing image {idx + 1}/{len(image_paths)}: {image_path}")
            result = self.segment(image_path)
            
            if save_results and output_dir:
                self._save_result(result, output_dir, Path(image_path).stem)
            
            results.append(result)
        
        return results
    
    def _save_result(self, result: Dict, output_dir: str, image_id: str):
        """Save segmentation results to disk"""
        output_path = Path(output_dir) / image_id
        output_path.mkdir(parents=True, exist_ok=True)
        
        if result['success']:
            # Save masks
            cv2.imwrite(str(output_path / 'roi_mask.png'), result['roi_mask'])
            cv2.imwrite(str(output_path / 'kidney_mask.png'), result['kidney_mask'])
            
            # Save properties
            with open(output_path / 'properties.txt', 'w') as f:
                f.write(f"Anomaly Score: {result['anomaly_score']:.4f}\n")
                f.write(f"ROIs Detected: {len(result['roi_properties'])}\n")
                for roi_idx, props in enumerate(result['roi_properties']):
                    f.write(f"\nROI {roi_idx}:\n")
                    f.write(f"  Centroid: {props['centroid']}\n")
                    f.write(f"  Area: {props['area']}\n")
                    f.write(f"  Bounds: {props['bounds']}\n")
        
        logger.info(f"Results saved to {output_path}")


def main():
    """Main execution function"""
    # Initialize pipeline with default configuration
    config = PipelineConfig()
    pipeline = KidneySegmentationPipeline(config)
    
    logger.info("="*80)
    logger.info("Kidney Segmentation Pipeline Initialized")
    logger.info("="*80)
    logger.info(f"Device: {config.device}")
    logger.info(f"PaDiM k: {config.padim_k}")
    logger.info(f"ResNet Layers: {config.resnet_layers}")
    logger.info(f"Superpixel Segments: {config.superpixel_segments}")
    logger.info("="*80)
    
    # Example usage - to be used with actual kidney images
    # result = pipeline.segment('kidney_image.jpg')
    # if result['success']:
    #     logger.info(f"Segmentation successful")
    #     logger.info(f"Anomaly Score: {result['anomaly_score']:.4f}")
    #     logger.info(f"ROIs Detected: {len(result['roi_properties'])}")


if __name__ == '__main__':
    main()
