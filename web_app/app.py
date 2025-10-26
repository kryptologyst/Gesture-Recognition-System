"""
Streamlit Web Interface for Gesture Recognition System

A modern web interface for demonstrating gesture recognition capabilities.
"""

import streamlit as st
import cv2
import numpy as np
import json
import logging
from typing import List, Optional
import sys
import os

# Add src directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from gesture_recognition import GestureRecognitionSystem, GestureType, GestureResult
from synthetic_dataset import SyntheticDatasetGenerator


def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def load_config() -> dict:
    """Load configuration from file."""
    config_path = os.path.join(os.path.dirname(__file__), '..', 'config', 'config.json')
    try:
        with open(config_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        st.error("Configuration file not found. Using default settings.")
        return {}


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Gesture Recognition System",
        page_icon="✋",
        layout="wide"
    )
    
    setup_logging()
    config = load_config()
    
    st.title("🤖 Gesture Recognition System")
    st.markdown("---")
    
    # Sidebar for configuration
    st.sidebar.header("Configuration")
    
    # Camera settings
    camera_id = st.sidebar.number_input("Camera ID", min_value=0, max_value=10, value=0)
    detection_confidence = st.sidebar.slider("Detection Confidence", 0.1, 1.0, 0.7)
    tracking_confidence = st.sidebar.slider("Tracking Confidence", 0.1, 1.0, 0.7)
    
    # Gesture settings
    st.sidebar.header("Gesture Settings")
    show_landmarks = st.sidebar.checkbox("Show Landmarks", value=True)
    show_confidence = st.sidebar.checkbox("Show Confidence", value=True)
    
    # Main content area
    tab1, tab2, tab3, tab4 = st.tabs(["🎥 Live Camera", "📸 Image Upload", "📊 Dataset Generator", "ℹ️ About"])
    
    with tab1:
        st.header("Live Camera Gesture Recognition")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Camera feed placeholder
            camera_placeholder = st.empty()
            
            # Control buttons
            col_start, col_stop, col_status = st.columns([1, 1, 2])
            
            with col_start:
                start_camera = st.button("🎥 Start Camera", type="primary")
            
            with col_stop:
                stop_camera = st.button("⏹️ Stop Camera")
            
            with col_status:
                if 'camera_running' not in st.session_state:
                    st.session_state.camera_running = False
                
                if st.session_state.camera_running:
                    st.success("Camera is running")
                else:
                    st.info("Camera is stopped")
        
        with col2:
            st.subheader("Detected Gestures")
            gesture_placeholder = st.empty()
            
            # Statistics
            st.subheader("Statistics")
            if 'gesture_counts' not in st.session_state:
                st.session_state.gesture_counts = {}
            
            for gesture_type in GestureType:
                count = st.session_state.gesture_counts.get(gesture_type.value, 0)
                st.metric(gesture_type.value, count)
        
        # Camera processing
        if start_camera and not st.session_state.camera_running:
            st.session_state.camera_running = True
            st.session_state.gesture_counts = {}
            
            # Initialize gesture recognition system
            system = GestureRecognitionSystem(camera_id=camera_id)
            
            if system.start_camera():
                st.success("Camera started successfully!")
                
                # Process frames
                while st.session_state.camera_running:
                    ret, frame = system.cap.read()
                    if not ret:
                        break
                    
                    # Flip frame horizontally
                    frame = cv2.flip(frame, 1)
                    
                    # Process frame
                    gesture_results = system.classifier.process_frame(frame)
                    
                    # Update gesture counts
                    for result in gesture_results:
                        gesture_name = result.gesture.value
                        if gesture_name not in st.session_state.gesture_counts:
                            st.session_state.gesture_counts[gesture_name] = 0
                        st.session_state.gesture_counts[gesture_name] += 1
                    
                    # Draw landmarks and labels
                    if show_landmarks:
                        frame = system.classifier.draw_landmarks(frame, gesture_results)
                    
                    # Convert to RGB for display
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    
                    # Display frame
                    camera_placeholder.image(frame_rgb, channels="RGB", use_column_width=True)
                    
                    # Display current gestures
                    if gesture_results:
                        gesture_text = "\n".join([
                            f"• {result.gesture.value} ({result.confidence:.2f})"
                            for result in gesture_results
                        ])
                        gesture_placeholder.text(gesture_text)
                    else:
                        gesture_placeholder.text("No gestures detected")
                    
                    # Check for stop
                    if stop_camera:
                        st.session_state.camera_running = False
                        break
                
                system.cleanup()
            else:
                st.error("Failed to start camera!")
                st.session_state.camera_running = False
        
        elif stop_camera:
            st.session_state.camera_running = False
            st.info("Camera stopped")
    
    with tab2:
        st.header("Image Upload and Analysis")
        
        uploaded_file = st.file_uploader(
            "Upload an image with hand gestures",
            type=['png', 'jpg', 'jpeg'],
            help="Upload an image containing hand gestures for analysis"
        )
        
        if uploaded_file is not None:
            # Read image
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, 1)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Original Image")
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                st.image(image_rgb, channels="RGB", use_column_width=True)
            
            with col2:
                st.subheader("Analysis Results")
                
                # Process image
                system = GestureRecognitionSystem()
                gesture_results = system.classifier.process_frame(image)
                
                if gesture_results:
                    st.success(f"Detected {len(gesture_results)} hand(s)")
                    
                    for i, result in enumerate(gesture_results):
                        st.write(f"**Hand {i+1}:**")
                        st.write(f"• Gesture: {result.gesture.value}")
                        st.write(f"• Confidence: {result.confidence:.2f}")
                        
                        if show_landmarks:
                            # Draw landmarks on image
                            annotated_image = system.classifier.draw_landmarks(image.copy(), [result])
                            annotated_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
                            st.image(annotated_rgb, channels="RGB", use_column_width=True)
                else:
                    st.warning("No hand gestures detected in the image")
    
    with tab3:
        st.header("Synthetic Dataset Generator")
        
        st.write("Generate synthetic gesture data for testing and demonstration.")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Generation Settings")
            samples_per_gesture = st.number_input(
                "Samples per gesture", 
                min_value=1, 
                max_value=100, 
                value=20,
                help="Number of synthetic samples to generate for each gesture type"
            )
            
            generate_dataset = st.button("🔄 Generate Dataset", type="primary")
        
        with col2:
            st.subheader("Available Gestures")
            for gesture_type in GestureType:
                if gesture_type != GestureType.UNKNOWN:
                    st.write(f"• {gesture_type.value}")
        
        if generate_dataset:
            with st.spinner("Generating synthetic dataset..."):
                try:
                    generator = SyntheticDatasetGenerator()
                    dataset = generator.generate_dataset(samples_per_gesture)
                    dataset_path = generator.save_dataset(dataset)
                    generator.create_visualization_images(dataset, num_samples=3)
                    
                    st.success(f"Dataset generated successfully!")
                    st.write(f"**Total samples:** {len(dataset)}")
                    st.write(f"**Samples per gesture:** {samples_per_gesture}")
                    st.write(f"**Dataset saved to:** `{dataset_path}`")
                    
                    # Show sample statistics
                    gesture_counts = {}
                    for sample in dataset:
                        gesture_type = sample.gesture_type
                        gesture_counts[gesture_type] = gesture_counts.get(gesture_type, 0) + 1
                    
                    st.subheader("Dataset Statistics")
                    for gesture_type, count in gesture_counts.items():
                        st.metric(gesture_type, count)
                        
                except Exception as e:
                    st.error(f"Error generating dataset: {str(e)}")
    
    with tab4:
        st.header("About the Gesture Recognition System")
        
        st.markdown("""
        ## Overview
        
        This gesture recognition system uses **MediaPipe** and **OpenCV** to detect and classify hand gestures in real-time. 
        It's designed with modern Python practices and includes comprehensive features for both research and practical applications.
        
        ## Features
        
        ### 🎯 Gesture Recognition
        - **7 Gesture Types**: Open Palm, Fist, Thumbs Up/Down, Peace, Rock, Pointing
        - **Real-time Processing**: Live camera feed analysis
        - **High Accuracy**: Advanced landmark-based classification
        - **Confidence Scoring**: Reliability metrics for each detection
        
        ### 🛠️ Technical Features
        - **Type Hints**: Full type annotation for better code maintainability
        - **Configuration**: JSON-based configuration system
        - **Logging**: Comprehensive logging for debugging and monitoring
        - **Modular Design**: Clean separation of concerns
        
        ### 📊 Data & Testing
        - **Synthetic Dataset**: Generate test data for validation
        - **Visualization**: Landmark visualization and gesture overlays
        - **Statistics**: Real-time gesture detection statistics
        
        ### 🌐 Web Interface
        - **Streamlit UI**: Modern, responsive web interface
        - **Live Camera**: Real-time gesture recognition
        - **Image Upload**: Analyze static images
        - **Interactive Controls**: Adjustable parameters
        
        ## Usage
        
        ### Command Line
        ```bash
        python src/gesture_recognition.py
        ```
        
        ### Web Interface
        ```bash
        streamlit run web_app/app.py
        ```
        
        ### Generate Synthetic Data
        ```bash
        python src/synthetic_dataset.py
        ```
        
        ## Architecture
        
        The system is organized into several key components:
        
        - **`GestureClassifier`**: Core classification logic
        - **`GestureRecognitionSystem`**: Main system interface
        - **`SyntheticDatasetGenerator`**: Test data generation
        - **`StreamlitApp`**: Web interface
        
        ## Configuration
        
        System behavior can be customized through `config/config.json`:
        
        - Detection/tracking confidence thresholds
        - Gesture classification parameters
        - Camera settings
        - Logging configuration
        
        ## Dependencies
        
        - **MediaPipe**: Hand landmark detection
        - **OpenCV**: Computer vision operations
        - **NumPy**: Numerical computations
        - **Streamlit**: Web interface
        - **Python 3.8+**: Modern Python features
        
        ## Future Enhancements
        
        - Machine learning-based gesture classification
        - Multi-hand gesture recognition
        - Gesture sequence recognition
        - Integration with IoT devices
        - Mobile app development
        """)


if __name__ == "__main__":
    main()
