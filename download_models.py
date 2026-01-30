#!/usr/bin/env python3
"""
Download Standard YOLO Models
============================

This script downloads the standard YOLO models that are excluded from the repository
to keep the repository size manageable.

Run this after cloning the repository to get the standard YOLO models.
"""

import os
from pathlib import Path
from ultralytics import YOLO

def download_models():
    """Download standard YOLO models to the models directory"""
    
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    # Standard YOLO models to download
    models_to_download = [
        "yolov8n.pt",  # Nano - fastest, smallest
        "yolov8s.pt",  # Small - good balance
        "yolov8m.pt",  # Medium - better accuracy
    ]
    
    print("🔄 Downloading standard YOLO models...")
    print("=" * 50)
    
    for model_name in models_to_download:
        model_path = models_dir / model_name
        
        if model_path.exists():
            print(f"✅ {model_name} already exists, skipping...")
            continue
            
        try:
            print(f"📥 Downloading {model_name}...")
            # This will automatically download the model
            model = YOLO(model_name)
            
            # Move to models directory if not already there
            if not model_path.exists():
                # The model is usually downloaded to the current directory
                if Path(model_name).exists():
                    Path(model_name).rename(model_path)
            
            print(f"✅ {model_name} downloaded successfully!")
            
        except Exception as e:
            print(f"❌ Error downloading {model_name}: {e}")
    
    print(f"\n🏁 Model download complete!")
    print(f"📁 Models available in: {models_dir.absolute()}")
    
    # List all models
    print(f"\n📊 Available models:")
    for model_file in models_dir.glob("*.pt"):
        size_mb = model_file.stat().st_size / (1024 * 1024)
        print(f"   {model_file.name} ({size_mb:.1f} MB)")

if __name__ == "__main__":
    download_models()
