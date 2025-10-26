#!/usr/bin/env python3
"""
Setup script for Gesture Recognition System

Installs dependencies and sets up the project environment.
"""

import subprocess
import sys
import os
from pathlib import Path


def run_command(command: str, description: str) -> bool:
    """Run a command and return success status."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed:")
        print(f"   Error: {e.stderr}")
        return False


def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        print(f"   Current version: {sys.version}")
        return False
    print(f"✅ Python version {sys.version.split()[0]} is compatible")
    return True


def install_dependencies():
    """Install project dependencies."""
    requirements_file = Path(__file__).parent / "requirements.txt"
    if not requirements_file.exists():
        print("❌ requirements.txt not found")
        return False
    
    return run_command(
        f"{sys.executable} -m pip install -r {requirements_file}",
        "Installing dependencies"
    )


def create_directories():
    """Create necessary directories."""
    directories = ["data", "data/synthetic", "data/synthetic/images", "models", "logs"]
    
    for directory in directories:
        dir_path = Path(__file__).parent / directory
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"✅ Created directory: {directory}")


def generate_sample_data():
    """Generate sample synthetic data."""
    print("🔄 Generating sample synthetic data...")
    try:
        sys.path.append(str(Path(__file__).parent / "src"))
        from synthetic_dataset import SyntheticDatasetGenerator
        
        generator = SyntheticDatasetGenerator()
        dataset = generator.generate_dataset(samples_per_gesture=10)
        dataset_path = generator.save_dataset(dataset)
        generator.create_visualization_images(dataset, num_samples=2)
        
        print(f"✅ Sample data generated: {dataset_path}")
        return True
    except Exception as e:
        print(f"❌ Failed to generate sample data: {e}")
        return False


def run_tests():
    """Run the test suite."""
    return run_command(
        f"{sys.executable} -m pytest tests/ -v",
        "Running tests"
    )


def main():
    """Main setup function."""
    print("🚀 Setting up Gesture Recognition System")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create directories
    print("\n📁 Creating project directories...")
    create_directories()
    
    # Install dependencies
    print("\n📦 Installing dependencies...")
    if not install_dependencies():
        print("❌ Setup failed during dependency installation")
        sys.exit(1)
    
    # Generate sample data
    print("\n📊 Generating sample data...")
    generate_sample_data()
    
    # Run tests
    print("\n🧪 Running tests...")
    if not run_tests():
        print("⚠️  Some tests failed, but setup can continue")
    
    print("\n" + "=" * 50)
    print("🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Run the web interface: streamlit run web_app/app.py")
    print("2. Or use the CLI: python cli.py camera")
    print("3. Check the README.md for more information")


if __name__ == "__main__":
    main()
