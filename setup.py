#!/usr/bin/env python3
"""
Setup Script for YOLO Helmet Detection
=====================================

This script sets up the complete environment for YOLO helmet detection.
Run this after cloning the repository.
"""

import os
import sys
import subprocess
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error in {description}: {e}")
        if e.stdout:
            print(f"Output: {e.stdout}")
        if e.stderr:
            print(f"Error: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 9):
        print(f"❌ Python 3.9+ required. Current version: {version.major}.{version.minor}")
        return False
    print(f"✅ Python version {version.major}.{version.minor}.{version.micro} is compatible")
    return True

def setup_environment():
    """Set up the complete environment"""
    print("🎯 YOLO HELMET DETECTION SETUP")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create necessary directories
    dirs_to_create = ["outputs", "downloads"]
    for dir_name in dirs_to_create:
        Path(dir_name).mkdir(exist_ok=True)
    
    # Install requirements
    if not run_command("pip install -r requirements.txt", "Installing requirements"):
        print("⚠️  Some packages may not have installed correctly")
    
    # Download models
    print(f"\n📥 Downloading YOLO models...")
    try:
        from download_models import download_models
        download_models()
    except Exception as e:
        print(f"❌ Error downloading models: {e}")
        print("💡 You can download models manually later with: python download_models.py")
    
    # Test installation
    print(f"\n🧪 Testing installation...")
    try:
        from ultralytics import YOLO
        import cv2
        import torch
        print(f"✅ All packages imported successfully")
        print(f"🔥 PyTorch version: {torch.__version__}")
        print(f"🎥 OpenCV version: {cv2.__version__}")
        
        # Test MPS on Apple Silicon
        if torch.backends.mps.is_available():
            print(f"⚡ Apple Silicon MPS acceleration available!")
        elif torch.cuda.is_available():
            print(f"⚡ CUDA acceleration available!")
        else:
            print(f"💻 Using CPU (consider GPU for better performance)")
            
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print(f"💡 Try reinstalling requirements: pip install -r requirements.txt")
    
    # Check for trained model
    trained_model = Path("models/helmet_v2_trained.pt")
    if trained_model.exists():
        print(f"✅ Trained helmet model found: {trained_model}")
    else:
        print(f"⚠️  Trained helmet model not found at: {trained_model}")
        print(f"💡 The repository should include this model. Check the models/ directory.")
    
    print(f"\n🎉 SETUP COMPLETE!")
    print(f"=" * 50)
    print(f"🚀 You can now run:")
    print(f"   python helmet_detection_complete.py --source 0  # Webcam")
    print(f"   python helmet_detection_complete.py --source video.mp4  # Video")
    print(f"   python helmet_detection_complete.py --benchmark  # Performance test")
    print(f"\n📖 See README.md for more usage examples")

if __name__ == "__main__":
    setup_environment()
