#!/usr/bin/env python3
"""
Command Line Interface for Gesture Recognition System

A simple CLI for running gesture recognition without the web interface.
"""

import argparse
import logging
import sys
import os
from pathlib import Path

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from gesture_recognition import GestureRecognitionSystem
from synthetic_dataset import SyntheticDatasetGenerator


def setup_logging(verbose: bool = False):
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def run_camera(args):
    """Run real-time camera gesture recognition."""
    print(f"Starting gesture recognition with camera {args.camera_id}")
    print("Press ESC to quit")
    
    system = GestureRecognitionSystem(camera_id=args.camera_id)
    system.run_realtime()


def process_image(args):
    """Process a single image file."""
    if not os.path.exists(args.image):
        print(f"Error: Image file '{args.image}' not found")
        return
    
    print(f"Processing image: {args.image}")
    
    system = GestureRecognitionSystem()
    results = system.process_image(args.image)
    
    if results:
        print(f"Detected {len(results)} hand(s):")
        for i, result in enumerate(results):
            print(f"  Hand {i+1}: {result.gesture.value} (confidence: {result.confidence:.2f})")
    else:
        print("No hand gestures detected")


def generate_dataset(args):
    """Generate synthetic dataset."""
    print(f"Generating synthetic dataset with {args.samples} samples per gesture")
    
    generator = SyntheticDatasetGenerator()
    dataset = generator.generate_dataset(samples_per_gesture=args.samples)
    dataset_path = generator.save_dataset(dataset)
    
    if args.visualize:
        generator.create_visualization_images(dataset, num_samples=3)
        print("Visualization images created")
    
    print(f"Dataset generated successfully!")
    print(f"Total samples: {len(dataset)}")
    print(f"Saved to: {dataset_path}")


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="Gesture Recognition System CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run real-time camera recognition
  python cli.py camera

  # Process a single image
  python cli.py image path/to/image.jpg

  # Generate synthetic dataset
  python cli.py dataset --samples 50 --visualize

  # Run with verbose logging
  python cli.py camera --verbose
        """
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Camera command
    camera_parser = subparsers.add_parser('camera', help='Run real-time camera recognition')
    camera_parser.add_argument(
        '--camera-id', '-c',
        type=int,
        default=0,
        help='Camera device ID (default: 0)'
    )
    
    # Image command
    image_parser = subparsers.add_parser('image', help='Process a single image')
    image_parser.add_argument(
        'image',
        help='Path to image file'
    )
    
    # Dataset command
    dataset_parser = subparsers.add_parser('dataset', help='Generate synthetic dataset')
    dataset_parser.add_argument(
        '--samples', '-s',
        type=int,
        default=20,
        help='Number of samples per gesture type (default: 20)'
    )
    dataset_parser.add_argument(
        '--visualize', '-viz',
        action='store_true',
        help='Create visualization images'
    )
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    setup_logging(args.verbose)
    
    try:
        if args.command == 'camera':
            run_camera(args)
        elif args.command == 'image':
            process_image(args)
        elif args.command == 'dataset':
            generate_dataset(args)
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"Error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
