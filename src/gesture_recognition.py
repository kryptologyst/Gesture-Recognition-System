"""
Modern Gesture Recognition System

A comprehensive gesture recognition system using MediaPipe and OpenCV
with enhanced classification capabilities and modern Python practices.
"""

import cv2
import mediapipe as mp
import numpy as np
import logging
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
from enum import Enum
import json
import os


class GestureType(Enum):
    """Enumeration of supported gesture types."""
    OPEN_PALM = "Open Palm"
    FIST = "Fist"
    THUMBS_UP = "Thumbs Up"
    THUMBS_DOWN = "Thumbs Down"
    PEACE = "Peace"
    ROCK = "Rock"
    POINTING = "Pointing"
    UNKNOWN = "Unknown"


@dataclass
class HandLandmark:
    """Represents a single hand landmark with coordinates and confidence."""
    x: float
    y: float
    z: float
    visibility: float


@dataclass
class GestureResult:
    """Result of gesture classification."""
    gesture: GestureType
    confidence: float
    landmarks: List[HandLandmark]
    bounding_box: Optional[Tuple[int, int, int, int]] = None


class GestureClassifier:
    """Advanced gesture classifier using hand landmark analysis."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the gesture classifier.
        
        Args:
            config_path: Path to configuration file with gesture thresholds
        """
        self.logger = logging.getLogger(__name__)
        self.config = self._load_config(config_path)
        
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=self.config.get('min_detection_confidence', 0.7),
            min_tracking_confidence=self.config.get('min_tracking_confidence', 0.7)
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Hand landmark indices
        self.THUMB_TIP = 4
        self.INDEX_TIP = 8
        self.MIDDLE_TIP = 12
        self.RING_TIP = 16
        self.PINKY_TIP = 20
        
        self.THUMB_MCP = 3
        self.INDEX_MCP = 5
        self.MIDDLE_MCP = 9
        self.RING_MCP = 13
        self.PINKY_MCP = 17
        
        self.WRIST = 0
        
    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """Load configuration from JSON file."""
        default_config = {
            'min_detection_confidence': 0.7,
            'min_tracking_confidence': 0.7,
            'gesture_thresholds': {
                'finger_extended_threshold': 0.1,
                'thumb_up_threshold': 0.2,
                'peace_threshold': 0.15
            }
        }
        
        if config_path and os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    config = json.load(f)
                return {**default_config, **config}
            except Exception as e:
                self.logger.warning(f"Failed to load config: {e}. Using defaults.")
        
        return default_config
    
    def _landmarks_to_list(self, landmarks) -> List[HandLandmark]:
        """Convert MediaPipe landmarks to HandLandmark objects."""
        return [
            HandLandmark(
                x=lm.x,
                y=lm.y,
                z=lm.z,
                visibility=getattr(lm, 'visibility', 1.0)
            )
            for lm in landmarks
        ]
    
    def _is_finger_extended(self, landmarks: List[HandLandmark], tip_idx: int, mcp_idx: int) -> bool:
        """Check if a finger is extended based on landmark positions."""
        threshold = self.config['gesture_thresholds']['finger_extended_threshold']
        return landmarks[tip_idx].y < landmarks[mcp_idx].y - threshold
    
    def _calculate_distance(self, lm1: HandLandmark, lm2: HandLandmark) -> float:
        """Calculate Euclidean distance between two landmarks."""
        return np.sqrt(
            (lm1.x - lm2.x) ** 2 + 
            (lm1.y - lm2.y) ** 2 + 
            (lm1.z - lm2.z) ** 2
        )
    
    def classify_gesture(self, landmarks: List[HandLandmark]) -> GestureResult:
        """
        Classify hand gesture based on landmark positions.
        
        Args:
            landmarks: List of hand landmarks
            
        Returns:
            GestureResult with classification and confidence
        """
        if len(landmarks) != 21:
            return GestureResult(
                gesture=GestureType.UNKNOWN,
                confidence=0.0,
                landmarks=landmarks
            )
        
        # Check finger extensions
        thumb_extended = self._is_finger_extended(landmarks, self.THUMB_TIP, self.THUMB_MCP)
        index_extended = self._is_finger_extended(landmarks, self.INDEX_TIP, self.INDEX_MCP)
        middle_extended = self._is_finger_extended(landmarks, self.MIDDLE_TIP, self.MIDDLE_MCP)
        ring_extended = self._is_finger_extended(landmarks, self.RING_TIP, self.RING_MCP)
        pinky_extended = self._is_finger_extended(landmarks, self.PINKY_TIP, self.PINKY_MCP)
        
        extended_fingers = [index_extended, middle_extended, ring_extended, pinky_extended]
        extended_count = sum(extended_fingers)
        
        # Gesture classification logic
        gesture, confidence = self._classify_by_fingers(
            thumb_extended, extended_fingers, extended_count, landmarks
        )
        
        return GestureResult(
            gesture=gesture,
            confidence=confidence,
            landmarks=landmarks
        )
    
    def _classify_by_fingers(
        self, 
        thumb_extended: bool, 
        extended_fingers: List[bool], 
        extended_count: int,
        landmarks: List[HandLandmark]
    ) -> Tuple[GestureType, float]:
        """Classify gesture based on finger extension patterns."""
        
        # Thumbs Up/Down
        if not any(extended_fingers) and thumb_extended:
            thumb_y = landmarks[self.THUMB_TIP].y
            wrist_y = landmarks[self.WRIST].y
            if thumb_y < wrist_y - self.config['gesture_thresholds']['thumb_up_threshold']:
                return GestureType.THUMBS_UP, 0.9
            else:
                return GestureType.THUMBS_DOWN, 0.8
        
        # Peace sign (index and middle extended)
        elif extended_count == 2 and extended_fingers[0] and extended_fingers[1]:
            return GestureType.PEACE, 0.9
        
        # Rock sign (index and pinky extended)
        elif extended_count == 2 and extended_fingers[0] and extended_fingers[3]:
            return GestureType.ROCK, 0.9
        
        # Pointing (only index extended)
        elif extended_count == 1 and extended_fingers[0]:
            return GestureType.POINTING, 0.8
        
        # Open Palm (all fingers extended)
        elif extended_count >= 4:
            return GestureType.OPEN_PALM, 0.9
        
        # Fist (no fingers extended)
        elif extended_count == 0:
            return GestureType.FIST, 0.9
        
        # Unknown gesture
        else:
            return GestureType.UNKNOWN, 0.3
    
    def process_frame(self, frame: np.ndarray) -> List[GestureResult]:
        """
        Process a single frame and return gesture recognition results.
        
        Args:
            frame: Input frame as numpy array
            
        Returns:
            List of GestureResult objects for detected hands
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        results = self.hands.process(rgb_frame)
        
        gesture_results = []
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                landmarks = self._landmarks_to_list(hand_landmarks.landmark)
                gesture_result = self.classify_gesture(landmarks)
                gesture_results.append(gesture_result)
        
        return gesture_results
    
    def draw_landmarks(self, frame: np.ndarray, gesture_results: List[GestureResult]) -> np.ndarray:
        """
        Draw hand landmarks and gesture labels on the frame.
        
        Args:
            frame: Input frame
            gesture_results: List of gesture recognition results
            
        Returns:
            Frame with drawn landmarks and labels
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        
        if results.multi_hand_landmarks:
            for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
                # Draw landmarks
                self.mp_drawing.draw_landmarks(
                    frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                )
                
                # Draw gesture label
                if i < len(gesture_results):
                    gesture = gesture_results[i]
                    label = f"{gesture.gesture.value} ({gesture.confidence:.2f})"
                    
                    # Get hand bounding box for label placement
                    h, w = frame.shape[:2]
                    x = int(hand_landmarks.landmark[0].x * w)
                    y = int(hand_landmarks.landmark[0].y * h) - 20
                    
                    cv2.putText(
                        frame, label, (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
                    )
        
        return frame
    
    def cleanup(self):
        """Clean up resources."""
        if hasattr(self, 'hands'):
            self.hands.close()


class GestureRecognitionSystem:
    """Main system class for gesture recognition with camera input."""
    
    def __init__(self, camera_id: int = 0, config_path: Optional[str] = None):
        """
        Initialize the gesture recognition system.
        
        Args:
            camera_id: Camera device ID
            config_path: Path to configuration file
        """
        self.logger = logging.getLogger(__name__)
        self.camera_id = camera_id
        self.classifier = GestureClassifier(config_path)
        self.cap: Optional[cv2.VideoCapture] = None
        
    def start_camera(self) -> bool:
        """Initialize camera capture."""
        try:
            self.cap = cv2.VideoCapture(self.camera_id)
            if not self.cap.isOpened():
                self.logger.error(f"Failed to open camera {self.camera_id}")
                return False
            return True
        except Exception as e:
            self.logger.error(f"Camera initialization error: {e}")
            return False
    
    def run_realtime(self) -> None:
        """Run real-time gesture recognition."""
        if not self.start_camera():
            return
        
        self.logger.info("Starting real-time gesture recognition. Press ESC to quit.")
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Process frame
                gesture_results = self.classifier.process_frame(frame)
                
                # Draw results
                frame = self.classifier.draw_landmarks(frame, gesture_results)
                
                # Display frame
                cv2.imshow("Gesture Recognition System", frame)
                
                # Check for exit
                if cv2.waitKey(1) & 0xFF == 27:  # ESC key
                    break
                    
        except KeyboardInterrupt:
            self.logger.info("Interrupted by user")
        finally:
            self.cleanup()
    
    def process_image(self, image_path: str) -> List[GestureResult]:
        """
        Process a single image file.
        
        Args:
            image_path: Path to image file
            
        Returns:
            List of gesture recognition results
        """
        frame = cv2.imread(image_path)
        if frame is None:
            self.logger.error(f"Failed to load image: {image_path}")
            return []
        
        return self.classifier.process_frame(frame)
    
    def cleanup(self):
        """Clean up resources."""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        self.classifier.cleanup()


def main():
    """Main function for command-line usage."""
    logging.basicConfig(level=logging.INFO)
    
    # Initialize and run the system
    system = GestureRecognitionSystem()
    system.run_realtime()


if __name__ == "__main__":
    main()
