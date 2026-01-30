#!/usr/bin/env python3
"""
Demo script to test all YOLO functionality
Author: Elena Pashkova
Date: January 29, 2026
"""

import sys
import time
from ultralytics import YOLO
import cv2
import numpy as np


def test_installation():
    """Test if all required packages are installed"""
    print("🔍 Testing installation...")
    
    try:
        from ultralytics import YOLO
        print("✅ Ultralytics imported successfully")
    except ImportError:
        print("❌ Ultralytics not found. Run: pip3 install ultralytics")
        return False
    
    try:
        import cv2
        print("✅ OpenCV imported successfully")
    except ImportError:
        print("❌ OpenCV not found. Run: pip3 install opencv-python")
        return False
    
    try:
        import torch
        print(f"✅ PyTorch {torch.__version__} imported successfully")
        
        # Check for Apple Silicon support
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            print("✅ Apple MPS (Metal Performance Shaders) available")
        elif torch.cuda.is_available():
            print("✅ CUDA available")
        else:
            print("ℹ️  Using CPU (no GPU acceleration detected)")
            
    except ImportError:
        print("❌ PyTorch not found. Run: pip3 install torch torchvision")
        return False
    
    return True


def test_model_loading():
    """Test loading YOLO models"""
    print("\n🤖 Testing model loading...")
    
    models = ['yolov8n.pt', 'yolov8s.pt']
    
    for model_name in models:
        try:
            print(f"   Loading {model_name}...")
            model = YOLO(model_name)
            print(f"   ✅ {model_name} loaded successfully")
            
            # Test inference with dummy data
            dummy_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            start_time = time.time()
            results = model(dummy_image, verbose=False)
            inference_time = time.time() - start_time
            
            print(f"   📊 Inference time: {inference_time*1000:.1f}ms")
            
        except Exception as e:
            print(f"   ❌ Error loading {model_name}: {e}")


def test_webcam():
    """Test webcam availability"""
    print("\n📹 Testing webcam...")
    
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"✅ Webcam detected: {width}x{height} @ {fps:.1f}fps")
        
        # Try to capture a frame
        ret, frame = cap.read()
        if ret:
            print("✅ Successfully captured test frame")
        else:
            print("⚠️  Could not capture frame (camera might be in use)")
            
        cap.release()
    else:
        print("❌ No webcam detected or permission denied")
        print("   💡 Check camera permissions in System Preferences (Mac)")


def main():
    """Run all tests"""
    print("🚀 YOLO Demo Test Suite")
    print("=" * 40)
    
    # Test 1: Installation
    if not test_installation():
        print("\n❌ Installation test failed. Please install missing packages.")
        sys.exit(1)
    
    # Test 2: Model loading
    test_model_loading()
    
    # Test 3: Webcam
    test_webcam()
    
    # Summary
    print("\n" + "=" * 40)
    print("🎉 Test suite completed!")
    print("\n📋 Next steps:")
    print("   1. Run webcam demo: python3 run_webcam.py")
    print("   2. Benchmark system: python3 bench.py --comprehensive")
    print("   3. Process video: python3 run_video.py --input your_video.mp4")
    print("\n💡 Check README.md for detailed usage instructions")


if __name__ == "__main__":
    main()
