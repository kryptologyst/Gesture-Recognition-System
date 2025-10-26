"""
Test suite for the Gesture Recognition System

Comprehensive tests for all major components and functionality.
"""

import pytest
import numpy as np
import cv2
import json
import tempfile
import os
from unittest.mock import Mock, patch
import sys

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from gesture_recognition import (
    GestureClassifier, 
    GestureRecognitionSystem, 
    GestureType, 
    HandLandmark,
    GestureResult
)
from synthetic_dataset import SyntheticDatasetGenerator, SyntheticGesture


class TestHandLandmark:
    """Test HandLandmark dataclass."""
    
    def test_hand_landmark_creation(self):
        """Test HandLandmark object creation."""
        landmark = HandLandmark(x=0.5, y=0.5, z=0.0, visibility=1.0)
        assert landmark.x == 0.5
        assert landmark.y == 0.5
        assert landmark.z == 0.0
        assert landmark.visibility == 1.0


class TestGestureClassifier:
    """Test GestureClassifier functionality."""
    
    @pytest.fixture
    def classifier(self):
        """Create a GestureClassifier instance for testing."""
        return GestureClassifier()
    
    @pytest.fixture
    def sample_landmarks(self):
        """Create sample landmarks for testing."""
        landmarks = []
        for i in range(21):
            landmarks.append(HandLandmark(
                x=0.5 + i * 0.01,
                y=0.5 + i * 0.01,
                z=0.0,
                visibility=1.0
            ))
        return landmarks
    
    def test_classifier_initialization(self, classifier):
        """Test classifier initialization."""
        assert classifier is not None
        assert classifier.mp_hands is not None
        assert classifier.hands is not None
    
    def test_config_loading(self):
        """Test configuration loading."""
        # Test with default config
        classifier = GestureClassifier()
        assert 'min_detection_confidence' in classifier.config
        assert 'gesture_thresholds' in classifier.config
    
    def test_finger_extension_detection(self, classifier, sample_landmarks):
        """Test finger extension detection logic."""
        # Modify landmarks to simulate extended finger
        sample_landmarks[8].y = 0.3  # Index tip
        sample_landmarks[5].y = 0.4  # Index MCP
        
        is_extended = classifier._is_finger_extended(sample_landmarks, 8, 5)
        assert is_extended is True
    
    def test_distance_calculation(self, classifier):
        """Test distance calculation between landmarks."""
        lm1 = HandLandmark(x=0.0, y=0.0, z=0.0, visibility=1.0)
        lm2 = HandLandmark(x=3.0, y=4.0, z=0.0, visibility=1.0)
        
        distance = classifier._calculate_distance(lm1, lm2)
        assert abs(distance - 5.0) < 0.001  # 3-4-5 triangle
    
    def test_gesture_classification_open_palm(self, classifier):
        """Test open palm gesture classification."""
        # Create landmarks for open palm (all fingers extended)
        landmarks = []
        for i in range(21):
            landmarks.append(HandLandmark(
                x=0.5,
                y=0.5,
                z=0.0,
                visibility=1.0
            ))
        
        # Set finger tips above their MCP joints
        finger_tips = [8, 12, 16, 20]  # Index, Middle, Ring, Pinky tips
        finger_mcps = [5, 9, 13, 17]   # Corresponding MCP joints
        
        for tip, mcp in zip(finger_tips, finger_mcps):
            landmarks[tip].y = 0.3
            landmarks[mcp].y = 0.4
        
        result = classifier.classify_gesture(landmarks)
        assert result.gesture == GestureType.OPEN_PALM
        assert result.confidence > 0.8
    
    def test_gesture_classification_fist(self, classifier):
        """Test fist gesture classification."""
        # Create landmarks for fist (all fingers curled)
        landmarks = []
        for i in range(21):
            landmarks.append(HandLandmark(
                x=0.5,
                y=0.5,
                z=0.0,
                visibility=1.0
            ))
        
        # Set finger tips below their MCP joints
        finger_tips = [8, 12, 16, 20]
        finger_mcps = [5, 9, 13, 17]
        
        for tip, mcp in zip(finger_tips, finger_mcps):
            landmarks[tip].y = 0.6
            landmarks[mcp].y = 0.4
        
        result = classifier.classify_gesture(landmarks)
        assert result.gesture == GestureType.FIST
        assert result.confidence > 0.8
    
    def test_invalid_landmarks(self, classifier):
        """Test handling of invalid landmark data."""
        # Test with wrong number of landmarks
        invalid_landmarks = [HandLandmark(0.5, 0.5, 0.0, 1.0) for _ in range(10)]
        result = classifier.classify_gesture(invalid_landmarks)
        assert result.gesture == GestureType.UNKNOWN
        assert result.confidence == 0.0


class TestGestureRecognitionSystem:
    """Test GestureRecognitionSystem functionality."""
    
    @pytest.fixture
    def system(self):
        """Create a GestureRecognitionSystem instance for testing."""
        return GestureRecognitionSystem()
    
    def test_system_initialization(self, system):
        """Test system initialization."""
        assert system is not None
        assert system.classifier is not None
        assert system.camera_id == 0
    
    @patch('cv2.VideoCapture')
    def test_camera_start(self, mock_capture, system):
        """Test camera initialization."""
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        mock_capture.return_value = mock_cap
        
        result = system.start_camera()
        assert result is True
        mock_capture.assert_called_once_with(0)
    
    @patch('cv2.VideoCapture')
    def test_camera_start_failure(self, mock_capture, system):
        """Test camera initialization failure."""
        mock_cap = Mock()
        mock_cap.isOpened.return_value = False
        mock_capture.return_value = mock_cap
        
        result = system.start_camera()
        assert result is False
    
    def test_process_image_nonexistent(self, system):
        """Test processing nonexistent image."""
        results = system.process_image("nonexistent.jpg")
        assert results == []
    
    def test_cleanup(self, system):
        """Test system cleanup."""
        # This should not raise any exceptions
        system.cleanup()


class TestSyntheticDatasetGenerator:
    """Test SyntheticDatasetGenerator functionality."""
    
    @pytest.fixture
    def generator(self):
        """Create a SyntheticDatasetGenerator instance for testing."""
        with tempfile.TemporaryDirectory() as temp_dir:
            yield SyntheticDatasetGenerator(output_dir=temp_dir)
    
    def test_generator_initialization(self, generator):
        """Test generator initialization."""
        assert generator is not None
        assert generator.output_dir is not None
        assert len(generator.gesture_patterns) > 0
    
    def test_gesture_patterns(self, generator):
        """Test gesture pattern generation."""
        for gesture_type, pattern in generator.gesture_patterns.items():
            assert len(pattern) == 21  # 21 hand landmarks
            for x, y, z in pattern:
                assert 0 <= x <= 1
                assert 0 <= y <= 1
                assert isinstance(z, (int, float))
    
    def test_noise_addition(self, generator):
        """Test noise addition to landmarks."""
        original_pattern = generator.gesture_patterns[GestureType.OPEN_PALM]
        noisy_pattern = generator._add_noise(original_pattern)
        
        assert len(original_pattern) == len(noisy_pattern)
        
        # Check that noise was added (values should be different)
        differences = []
        for orig, noisy in zip(original_pattern, noisy_pattern):
            diff = abs(orig[0] - noisy[0]) + abs(orig[1] - noisy[1]) + abs(orig[2] - noisy[2])
            differences.append(diff)
        
        # At least some landmarks should have noise
        assert max(differences) > 0
    
    def test_dataset_generation(self, generator):
        """Test synthetic dataset generation."""
        dataset = generator.generate_dataset(samples_per_gesture=5)
        
        assert len(dataset) > 0
        assert all(isinstance(sample, SyntheticGesture) for sample in dataset)
        
        # Check that all gesture types are represented
        gesture_types = set(sample.gesture_type for sample in dataset)
        expected_types = {gt.value for gt in GestureType if gt != GestureType.UNKNOWN}
        assert gesture_types == expected_types
    
    def test_dataset_saving(self, generator):
        """Test dataset saving functionality."""
        dataset = generator.generate_dataset(samples_per_gesture=2)
        dataset_path = generator.save_dataset(dataset)
        
        assert os.path.exists(dataset_path)
        
        # Load and verify saved data
        with open(dataset_path, 'r') as f:
            saved_data = json.load(f)
        
        assert 'metadata' in saved_data
        assert 'samples' in saved_data
        assert saved_data['metadata']['total_samples'] == len(dataset)


class TestIntegration:
    """Integration tests for the complete system."""
    
    def test_end_to_end_classification(self):
        """Test end-to-end gesture classification."""
        classifier = GestureClassifier()
        
        # Create synthetic landmarks for open palm
        landmarks = []
        for i in range(21):
            landmarks.append(HandLandmark(
                x=0.5,
                y=0.5,
                z=0.0,
                visibility=1.0
            ))
        
        # Modify for open palm
        finger_tips = [8, 12, 16, 20]
        finger_mcps = [5, 9, 13, 17]
        
        for tip, mcp in zip(finger_tips, finger_mcps):
            landmarks[tip].y = 0.3
            landmarks[mcp].y = 0.4
        
        result = classifier.classify_gesture(landmarks)
        assert result.gesture == GestureType.OPEN_PALM
        assert result.confidence > 0.5
    
    def test_synthetic_data_compatibility(self):
        """Test compatibility between synthetic data and classifier."""
        with tempfile.TemporaryDirectory() as temp_dir:
            generator = SyntheticDatasetGenerator(output_dir=temp_dir)
            dataset = generator.generate_dataset(samples_per_gesture=1)
            
            classifier = GestureClassifier()
            
            for sample in dataset:
                # Convert synthetic landmarks to HandLandmark objects
                landmarks = [
                    HandLandmark(
                        x=lm['x'],
                        y=lm['y'],
                        z=lm['z'],
                        visibility=lm['visibility']
                    )
                    for lm in sample.landmarks
                ]
                
                result = classifier.classify_gesture(landmarks)
                
                # Should classify without errors
                assert result.gesture is not None
                assert 0 <= result.confidence <= 1


if __name__ == "__main__":
    pytest.main([__file__])
