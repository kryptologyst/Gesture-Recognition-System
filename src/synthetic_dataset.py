"""
Synthetic Dataset Generator for Gesture Recognition

Creates synthetic hand gesture data for testing and demonstration purposes.
"""

import numpy as np
import cv2
import json
import os
from typing import List, Dict, Tuple
from dataclasses import dataclass, asdict
import logging
from src.gesture_recognition import GestureType, HandLandmark


@dataclass
class SyntheticGesture:
    """Represents a synthetic gesture sample."""
    gesture_type: str
    landmarks: List[Dict[str, float]]
    image_path: str
    metadata: Dict[str, any]


class SyntheticDatasetGenerator:
    """Generates synthetic gesture data for testing and demonstration."""
    
    def __init__(self, output_dir: str = "data/synthetic"):
        """
        Initialize the synthetic dataset generator.
        
        Args:
            output_dir: Directory to save generated data
        """
        self.output_dir = output_dir
        self.logger = logging.getLogger(__name__)
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(f"{output_dir}/images", exist_ok=True)
        
        # Define synthetic landmark patterns for different gestures
        self.gesture_patterns = {
            GestureType.OPEN_PALM: self._generate_open_palm_pattern(),
            GestureType.FIST: self._generate_fist_pattern(),
            GestureType.THUMBS_UP: self._generate_thumbs_up_pattern(),
            GestureType.THUMBS_DOWN: self._generate_thumbs_down_pattern(),
            GestureType.PEACE: self._generate_peace_pattern(),
            GestureType.ROCK: self._generate_rock_pattern(),
            GestureType.POINTING: self._generate_pointing_pattern(),
        }
    
    def _generate_open_palm_pattern(self) -> List[Tuple[float, float, float]]:
        """Generate landmark pattern for open palm gesture."""
        # All fingers extended, palm facing camera
        landmarks = [
            (0.5, 0.8, 0.0),    # Wrist
            (0.45, 0.7, 0.0),   # Thumb CMC
            (0.4, 0.65, 0.0),   # Thumb MCP
            (0.35, 0.6, 0.0),   # Thumb IP
            (0.3, 0.55, 0.0),   # Thumb tip
            (0.55, 0.6, 0.0),   # Index MCP
            (0.6, 0.5, 0.0),    # Index PIP
            (0.65, 0.4, 0.0),   # Index DIP
            (0.7, 0.3, 0.0),    # Index tip
            (0.6, 0.55, 0.0),   # Middle MCP
            (0.65, 0.45, 0.0),  # Middle PIP
            (0.7, 0.35, 0.0),   # Middle DIP
            (0.75, 0.25, 0.0),  # Middle tip
            (0.65, 0.6, 0.0),   # Ring MCP
            (0.7, 0.5, 0.0),    # Ring PIP
            (0.75, 0.4, 0.0),   # Ring DIP
            (0.8, 0.3, 0.0),    # Ring tip
            (0.7, 0.65, 0.0),   # Pinky MCP
            (0.75, 0.55, 0.0),  # Pinky PIP
            (0.8, 0.45, 0.0),   # Pinky DIP
            (0.85, 0.35, 0.0),  # Pinky tip
        ]
        return landmarks
    
    def _generate_fist_pattern(self) -> List[Tuple[float, float, float]]:
        """Generate landmark pattern for fist gesture."""
        # All fingers curled, thumb across palm
        landmarks = [
            (0.5, 0.8, 0.0),    # Wrist
            (0.45, 0.7, 0.0),   # Thumb CMC
            (0.4, 0.65, 0.0),   # Thumb MCP
            (0.35, 0.6, 0.0),   # Thumb IP
            (0.3, 0.55, 0.0),   # Thumb tip
            (0.55, 0.6, 0.0),   # Index MCP
            (0.6, 0.65, 0.0),   # Index PIP
            (0.65, 0.7, 0.0),   # Index DIP
            (0.7, 0.75, 0.0),   # Index tip
            (0.6, 0.55, 0.0),   # Middle MCP
            (0.65, 0.6, 0.0),   # Middle PIP
            (0.7, 0.65, 0.0),   # Middle DIP
            (0.75, 0.7, 0.0),   # Middle tip
            (0.65, 0.6, 0.0),   # Ring MCP
            (0.7, 0.65, 0.0),   # Ring PIP
            (0.75, 0.7, 0.0),   # Ring DIP
            (0.8, 0.75, 0.0),   # Ring tip
            (0.7, 0.65, 0.0),   # Pinky MCP
            (0.75, 0.7, 0.0),   # Pinky PIP
            (0.8, 0.75, 0.0),   # Pinky DIP
            (0.85, 0.8, 0.0),   # Pinky tip
        ]
        return landmarks
    
    def _generate_thumbs_up_pattern(self) -> List[Tuple[float, float, float]]:
        """Generate landmark pattern for thumbs up gesture."""
        landmarks = [
            (0.5, 0.8, 0.0),    # Wrist
            (0.45, 0.7, 0.0),   # Thumb CMC
            (0.4, 0.65, 0.0),   # Thumb MCP
            (0.35, 0.6, 0.0),   # Thumb IP
            (0.3, 0.4, 0.0),    # Thumb tip (extended up)
            (0.55, 0.6, 0.0),   # Index MCP
            (0.6, 0.65, 0.0),   # Index PIP
            (0.65, 0.7, 0.0),   # Index DIP
            (0.7, 0.75, 0.0),   # Index tip (curled)
            (0.6, 0.55, 0.0),   # Middle MCP
            (0.65, 0.6, 0.0),   # Middle PIP
            (0.7, 0.65, 0.0),   # Middle DIP
            (0.75, 0.7, 0.0),   # Middle tip (curled)
            (0.65, 0.6, 0.0),   # Ring MCP
            (0.7, 0.65, 0.0),   # Ring PIP
            (0.75, 0.7, 0.0),   # Ring DIP
            (0.8, 0.75, 0.0),   # Ring tip (curled)
            (0.7, 0.65, 0.0),   # Pinky MCP
            (0.75, 0.7, 0.0),   # Pinky PIP
            (0.8, 0.75, 0.0),   # Pinky DIP
            (0.85, 0.8, 0.0),   # Pinky tip (curled)
        ]
        return landmarks
    
    def _generate_thumbs_down_pattern(self) -> List[Tuple[float, float, float]]:
        """Generate landmark pattern for thumbs down gesture."""
        landmarks = [
            (0.5, 0.8, 0.0),    # Wrist
            (0.45, 0.7, 0.0),   # Thumb CMC
            (0.4, 0.65, 0.0),   # Thumb MCP
            (0.35, 0.6, 0.0),   # Thumb IP
            (0.3, 0.8, 0.0),    # Thumb tip (extended down)
            (0.55, 0.6, 0.0),   # Index MCP
            (0.6, 0.65, 0.0),   # Index PIP
            (0.65, 0.7, 0.0),   # Index DIP
            (0.7, 0.75, 0.0),   # Index tip (curled)
            (0.6, 0.55, 0.0),   # Middle MCP
            (0.65, 0.6, 0.0),   # Middle PIP
            (0.7, 0.65, 0.0),   # Middle DIP
            (0.75, 0.7, 0.0),   # Middle tip (curled)
            (0.65, 0.6, 0.0),   # Ring MCP
            (0.7, 0.65, 0.0),   # Ring PIP
            (0.75, 0.7, 0.0),   # Ring DIP
            (0.8, 0.75, 0.0),   # Ring tip (curled)
            (0.7, 0.65, 0.0),   # Pinky MCP
            (0.75, 0.7, 0.0),   # Pinky PIP
            (0.8, 0.75, 0.0),   # Pinky DIP
            (0.85, 0.8, 0.0),   # Pinky tip (curled)
        ]
        return landmarks
    
    def _generate_peace_pattern(self) -> List[Tuple[float, float, float]]:
        """Generate landmark pattern for peace sign gesture."""
        landmarks = [
            (0.5, 0.8, 0.0),    # Wrist
            (0.45, 0.7, 0.0),   # Thumb CMC
            (0.4, 0.65, 0.0),   # Thumb MCP
            (0.35, 0.6, 0.0),   # Thumb IP
            (0.3, 0.55, 0.0),   # Thumb tip (curled)
            (0.55, 0.6, 0.0),   # Index MCP
            (0.6, 0.5, 0.0),    # Index PIP
            (0.65, 0.4, 0.0),   # Index DIP
            (0.7, 0.3, 0.0),    # Index tip (extended)
            (0.6, 0.55, 0.0),   # Middle MCP
            (0.65, 0.45, 0.0),  # Middle PIP
            (0.7, 0.35, 0.0),   # Middle DIP
            (0.75, 0.25, 0.0),  # Middle tip (extended)
            (0.65, 0.6, 0.0),   # Ring MCP
            (0.7, 0.65, 0.0),   # Ring PIP
            (0.75, 0.7, 0.0),   # Ring DIP
            (0.8, 0.75, 0.0),   # Ring tip (curled)
            (0.7, 0.65, 0.0),   # Pinky MCP
            (0.75, 0.7, 0.0),   # Pinky PIP
            (0.8, 0.75, 0.0),   # Pinky DIP
            (0.85, 0.8, 0.0),   # Pinky tip (curled)
        ]
        return landmarks
    
    def _generate_rock_pattern(self) -> List[Tuple[float, float, float]]:
        """Generate landmark pattern for rock sign gesture."""
        landmarks = [
            (0.5, 0.8, 0.0),    # Wrist
            (0.45, 0.7, 0.0),   # Thumb CMC
            (0.4, 0.65, 0.0),   # Thumb MCP
            (0.35, 0.6, 0.0),   # Thumb IP
            (0.3, 0.55, 0.0),   # Thumb tip (curled)
            (0.55, 0.6, 0.0),   # Index MCP
            (0.6, 0.5, 0.0),    # Index PIP
            (0.65, 0.4, 0.0),   # Index DIP
            (0.7, 0.3, 0.0),    # Index tip (extended)
            (0.6, 0.55, 0.0),   # Middle MCP
            (0.65, 0.6, 0.0),   # Middle PIP
            (0.7, 0.65, 0.0),   # Middle DIP
            (0.75, 0.7, 0.0),   # Middle tip (curled)
            (0.65, 0.6, 0.0),   # Ring MCP
            (0.7, 0.65, 0.0),   # Ring PIP
            (0.75, 0.7, 0.0),   # Ring DIP
            (0.8, 0.75, 0.0),   # Ring tip (curled)
            (0.7, 0.65, 0.0),   # Pinky MCP
            (0.75, 0.55, 0.0),  # Pinky PIP
            (0.8, 0.45, 0.0),   # Pinky DIP
            (0.85, 0.35, 0.0),  # Pinky tip (extended)
        ]
        return landmarks
    
    def _generate_pointing_pattern(self) -> List[Tuple[float, float, float]]:
        """Generate landmark pattern for pointing gesture."""
        landmarks = [
            (0.5, 0.8, 0.0),    # Wrist
            (0.45, 0.7, 0.0),   # Thumb CMC
            (0.4, 0.65, 0.0),   # Thumb MCP
            (0.35, 0.6, 0.0),   # Thumb IP
            (0.3, 0.55, 0.0),   # Thumb tip (curled)
            (0.55, 0.6, 0.0),   # Index MCP
            (0.6, 0.5, 0.0),    # Index PIP
            (0.65, 0.4, 0.0),   # Index DIP
            (0.7, 0.3, 0.0),    # Index tip (extended)
            (0.6, 0.55, 0.0),   # Middle MCP
            (0.65, 0.6, 0.0),   # Middle PIP
            (0.7, 0.65, 0.0),   # Middle DIP
            (0.75, 0.7, 0.0),   # Middle tip (curled)
            (0.65, 0.6, 0.0),   # Ring MCP
            (0.7, 0.65, 0.0),   # Ring PIP
            (0.75, 0.7, 0.0),   # Ring DIP
            (0.8, 0.75, 0.0),   # Ring tip (curled)
            (0.7, 0.65, 0.0),   # Pinky MCP
            (0.75, 0.7, 0.0),   # Pinky PIP
            (0.8, 0.75, 0.0),   # Pinky DIP
            (0.85, 0.8, 0.0),   # Pinky tip (curled)
        ]
        return landmarks
    
    def _add_noise(self, landmarks: List[Tuple[float, float, float]], noise_level: float = 0.02) -> List[Tuple[float, float, float]]:
        """Add random noise to landmark positions."""
        noisy_landmarks = []
        for x, y, z in landmarks:
            noise_x = np.random.normal(0, noise_level)
            noise_y = np.random.normal(0, noise_level)
            noise_z = np.random.normal(0, noise_level * 0.5)  # Less noise in Z
            
            noisy_landmarks.append((
                max(0, min(1, x + noise_x)),
                max(0, min(1, y + noise_y)),
                z + noise_z
            ))
        return noisy_landmarks
    
    def generate_dataset(self, samples_per_gesture: int = 50) -> List[SyntheticGesture]:
        """
        Generate synthetic dataset with specified number of samples per gesture.
        
        Args:
            samples_per_gesture: Number of samples to generate for each gesture type
            
        Returns:
            List of synthetic gesture samples
        """
        self.logger.info(f"Generating {samples_per_gesture} samples per gesture type")
        
        dataset = []
        
        for gesture_type, pattern in self.gesture_patterns.items():
            for i in range(samples_per_gesture):
                # Add noise to create variation
                noisy_pattern = self._add_noise(pattern)
                
                # Convert to landmark format
                landmarks = [
                    {"x": x, "y": y, "z": z, "visibility": 1.0}
                    for x, y, z in noisy_pattern
                ]
                
                # Create synthetic gesture
                gesture = SyntheticGesture(
                    gesture_type=gesture_type.value,
                    landmarks=landmarks,
                    image_path=f"{self.output_dir}/images/{gesture_type.value.lower().replace(' ', '_')}_{i:03d}.jpg",
                    metadata={
                        "generated": True,
                        "sample_id": i,
                        "gesture_type": gesture_type.value,
                        "noise_level": 0.02
                    }
                )
                
                dataset.append(gesture)
        
        return dataset
    
    def save_dataset(self, dataset: List[SyntheticGesture]) -> str:
        """
        Save the generated dataset to files.
        
        Args:
            dataset: List of synthetic gesture samples
            
        Returns:
            Path to the saved dataset file
        """
        # Save dataset metadata
        dataset_path = f"{self.output_dir}/synthetic_dataset.json"
        
        dataset_dict = {
            "metadata": {
                "total_samples": len(dataset),
                "gesture_types": list(set(g.gesture_type for g in dataset)),
                "generated_at": str(np.datetime64('now')),
                "description": "Synthetic gesture recognition dataset"
            },
            "samples": [asdict(gesture) for gesture in dataset]
        }
        
        with open(dataset_path, 'w') as f:
            json.dump(dataset_dict, f, indent=2)
        
        self.logger.info(f"Dataset saved to {dataset_path}")
        return dataset_path
    
    def create_visualization_images(self, dataset: List[SyntheticGesture], num_samples: int = 5) -> None:
        """
        Create visualization images for the synthetic dataset.
        
        Args:
            dataset: List of synthetic gesture samples
            num_samples: Number of visualization images to create per gesture type
        """
        self.logger.info("Creating visualization images")
        
        # Group samples by gesture type
        gesture_groups = {}
        for sample in dataset:
            if sample.gesture_type not in gesture_groups:
                gesture_groups[sample.gesture_type] = []
            gesture_groups[sample.gesture_type].append(sample)
        
        # Create visualization for each gesture type
        for gesture_type, samples in gesture_groups.items():
            for i, sample in enumerate(samples[:num_samples]):
                # Create a simple visualization
                img = np.zeros((480, 640, 3), dtype=np.uint8)
                
                # Draw landmarks
                for landmark in sample.landmarks:
                    x = int(landmark['x'] * 640)
                    y = int(landmark['y'] * 480)
                    cv2.circle(img, (x, y), 3, (0, 255, 0), -1)
                
                # Add gesture label
                cv2.putText(img, gesture_type, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                
                # Save image
                cv2.imwrite(sample.image_path, img)


def main():
    """Generate synthetic dataset for testing."""
    logging.basicConfig(level=logging.INFO)
    
    generator = SyntheticDatasetGenerator()
    dataset = generator.generate_dataset(samples_per_gesture=20)
    dataset_path = generator.save_dataset(dataset)
    generator.create_visualization_images(dataset, num_samples=3)
    
    print(f"Synthetic dataset generated with {len(dataset)} samples")
    print(f"Dataset saved to: {dataset_path}")


if __name__ == "__main__":
    main()
