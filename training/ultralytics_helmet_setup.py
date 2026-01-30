#!/usr/bin/env python3
"""
Ultralytics Safety Helmet Model Downloader
==========================================

This script helps you find and download safety helmet models from Ultralytics Hub
and test them immediately with your existing YOLO application.
"""

import subprocess
import sys
import os
from pathlib import Path

def install_ultralytics_hub():
    """Install/upgrade ultralytics with hub support"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-U", "ultralytics"])
        return True
    except subprocess.CalledProcessError:
        return False

def search_hub_models():
    """Guide user to search Ultralytics Hub"""
    print("=== ULTRALYTICS HUB SAFETY HELMET MODELS ===\n")
    
    print("🔍 HOW TO FIND MODELS:")
    print("1. Visit: https://hub.ultralytics.com/")
    print("2. Click 'Models' or 'Browse Models'")
    print("3. Search for:")
    print("   - 'safety helmet'")
    print("   - 'hard hat'") 
    print("   - 'PPE detection'")
    print("   - 'construction helmet'")
    print()
    
    print("📥 DOWNLOAD PROCESS:")
    print("1. Find a model you like")
    print("2. Click the model name")
    print("3. Look for 'Download' or '.pt file' link")
    print("4. Save to this folder: /Users/elenapashkova/yolo/")
    print()
    
    print("🎯 WHAT TO LOOK FOR:")
    print("Models should have classes like:")
    print("- person_with_helmet")
    print("- person_without_helmet") 
    print("- helmet")
    print("- hard_hat")
    print()

def test_model(model_path):
    """Test a helmet model"""
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return False
    
    print(f"🧪 TESTING MODEL: {model_path}")
    
    try:
        from ultralytics import YOLO
        model = YOLO(model_path)
        
        print(f"✅ Model loaded successfully!")
        print(f"📊 Classes ({len(model.names)}):")
        
        helmet_classes = []
        person_classes = []
        
        for idx, name in model.names.items():
            name_lower = name.lower()
            if 'helmet' in name_lower or 'hat' in name_lower:
                helmet_classes.append(f"  {idx}: {name} ✅")
            elif 'person' in name_lower:
                person_classes.append(f"  {idx}: {name}")
            else:
                print(f"  {idx}: {name}")
        
        if helmet_classes:
            print("\n🎯 HELMET-RELATED CLASSES:")
            for cls in helmet_classes:
                print(cls)
        
        if person_classes:
            print("\n👤 PERSON-RELATED CLASSES:")
            for cls in person_classes:
                print(cls)
        
        if helmet_classes:
            print(f"\n✅ PERFECT! This model can detect helmets!")
            print(f"🚀 Run: python3 safety_helmet_real.py --model {model_path} --source 0")
        else:
            print(f"\n⚠️  This model might not have helmet-specific classes.")
            print(f"   It may still work for general PPE detection.")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing model: {e}")
        return False

def show_usage_examples(model_name):
    """Show how to use the model"""
    print(f"\n=== USAGE EXAMPLES ===")
    print(f"📹 Webcam detection:")
    print(f"   python3 safety_helmet_real.py --model {model_name} --source 0")
    print(f"   python3 run_webcam.py --model {model_name}")
    print()
    print(f"🎬 Video processing:")
    print(f"   python3 safety_helmet_real.py --model {model_name} --source use-cases/safety-helmets.mp4 --save")
    print(f"   python3 run_video.py --model {model_name} --input use-cases/safety-helmets.mp4")
    print()
    print(f"📊 Performance benchmarking:")
    print(f"   python3 bench.py --model {model_name}")
    print()
    print(f"🎯 Object tracking:")
    print(f"   python3 run_webcam_tracking.py --model {model_name}")

def main():
    print("🤖 ULTRALYTICS SAFETY HELMET MODEL SETUP\n")
    
    # Check if ultralytics is installed
    try:
        from ultralytics import YOLO
        print("✅ Ultralytics already installed")
    except ImportError:
        print("📦 Installing Ultralytics...")
        if install_ultralytics_hub():
            print("✅ Ultralytics installed successfully")
        else:
            print("❌ Failed to install Ultralytics")
            return
    
    # Show search guidance
    search_hub_models()
    
    # Check for existing models
    current_dir = Path("/Users/elenapashkova/yolo")
    helmet_models = []
    
    for pt_file in current_dir.glob("*.pt"):
        if pt_file.name not in ['yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt']:
            helmet_models.append(pt_file.name)
    
    if helmet_models:
        print("🔍 FOUND POTENTIAL HELMET MODELS:")
        for model in helmet_models:
            print(f"   - {model}")
        print()
        
        # Test first model found
        test_model_path = helmet_models[0]
        if test_model(test_model_path):
            show_usage_examples(test_model_path)
    else:
        print("📥 NO HELMET MODELS FOUND")
        print("   Download a model from Ultralytics Hub first!")
        print()
        print("🎯 QUICK TEST COMMANDS (once you download a model):")
        print("   python3 ultralytics_helmet_setup.py  # Run this again")
        print("   python3 safety_helmet_real.py --model YOUR_MODEL.pt --source 0")
    
    print(f"\n💡 TIP: All your existing YOLO scripts work with helmet models!")
    print(f"   Just add: --model HELMET_MODEL.pt to any command")

if __name__ == "__main__":
    main()
