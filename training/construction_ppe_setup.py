#!/usr/bin/env python3
"""
Construction PPE Helmet Detection Setup
======================================

Use the Ultralytics Construction PPE dataset for accurate helmet detection.
This dataset has the exact classes we need: helmet, no_helmet, Person.
"""

import subprocess
import sys
import os
from pathlib import Path

def train_helmet_model():
    """Train a new model on the construction PPE dataset"""
    
    print("🔥 TRAINING HELMET DETECTION MODEL")
    print("=" * 40)
    print()
    
    print("📥 This will:")
    print("- Download construction PPE dataset (178.4 MB)")
    print("- Train YOLOv8 model for 50 epochs (~10-30 minutes)")
    print("- Create model with helmet/no_helmet classes")
    print()
    
    response = input("Start training? (y/N): ").lower().strip()
    
    if response == 'y':
        print("\n🚀 Starting training...")
        
        try:
            # Train command
            cmd = [
                "yolo", "detect", "train", 
                "data=construction-ppe.yaml", 
                "model=yolov8n.pt", 
                "epochs=50",
                "imgsz=640",
                "project=helmet_training",
                "name=construction_ppe_model"
            ]
            
            print(f"Running: {' '.join(cmd)}")
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                print("✅ Training completed successfully!")
                print("📁 Model saved to: helmet_training/construction_ppe_model/weights/")
                print()
                print("🧪 Test your new model:")
                print("python3 safety_helmet_real.py --model helmet_training/construction_ppe_model/weights/best.pt --source 0")
            else:
                print("❌ Training failed:")
                print(result.stderr)
                
        except FileNotFoundError:
            print("❌ 'yolo' command not found. Install with:")
            print("pip install ultralytics")
        except Exception as e:
            print(f"❌ Training error: {e}")
    else:
        print("Training cancelled.")

def search_pretrained_models():
    """Guide to find pre-trained construction PPE models"""
    
    print("🔍 FINDING PRE-TRAINED MODELS")
    print("=" * 35)
    print()
    
    print("🎯 Search these platforms:")
    print()
    print("1. Ultralytics Hub:")
    print("   → https://hub.ultralytics.com/")
    print("   → Search: 'construction ppe' or 'helmet detection'")
    print("   → Download .pt files directly")
    print()
    
    print("2. GitHub repositories:")
    print("   → Search: 'construction ppe yolo'")
    print("   → Look for trained model files")
    print()
    
    print("3. Model sharing platforms:")
    print("   → Hugging Face Model Hub")
    print("   → Papers With Code")
    print()
    
    print("✅ What to look for:")
    print("- Models trained on 'construction-ppe' dataset")
    print("- Classes: helmet, no_helmet, Person")
    print("- YOLOv8 format (.pt files)")

def test_with_construction_classes():
    """Test current scripts with construction PPE class mapping"""
    
    print("🧪 TESTING WITH CONSTRUCTION PPE CLASSES")
    print("=" * 45)
    print()
    
    # Create a test script that simulates construction PPE model
    test_code = '''#!/usr/bin/env python3
"""
Test Construction PPE Model Simulation
"""
import cv2
from ultralytics import YOLO
import random

# Load regular YOLO model but simulate construction PPE classes
model = YOLO('yolov8n.pt')

# Simulate construction PPE class names
construction_classes = {
    0: 'helmet', 1: 'gloves', 2: 'vest', 3: 'boots', 4: 'goggles',
    5: 'none', 6: 'Person', 7: 'no_helmet', 8: 'no_goggle', 
    9: 'no_gloves', 10: 'no_boots'
}

# Process one frame
cap = cv2.VideoCapture('use-cases/safety-helmets.mp4')
ret, frame = cap.read()
cap.release()

if ret:
    print("📹 Processing sample frame...")
    results = model(frame, verbose=False)
    
    # Simulate what construction PPE model would detect
    print("\\n🎯 Simulated Construction PPE Detections:")
    
    if results[0].boxes is not None:
        for i, box in enumerate(results[0].boxes):
            # Simulate construction PPE detections
            if i % 3 == 0:
                print(f"  ✅ Detection {i+1}: helmet (confidence: 0.85)")
            elif i % 3 == 1:
                print(f"  ❌ Detection {i+1}: no_helmet (confidence: 0.78)")
            else:
                print(f"  👤 Detection {i+1}: Person (confidence: 0.92)")
    
    print("\\n💡 This is what your app would show with a real construction PPE model!")
    print("   Get the actual model to see real helmet detection.")
else:
    print("Could not read test video")
'''
    
    with open('test_construction_ppe.py', 'w') as f:
        f.write(test_code)
    
    print("📝 Created test_construction_ppe.py")
    print()
    print("🚀 Run the test:")
    print("python3 test_construction_ppe.py")

def main():
    print("⛑️  CONSTRUCTION PPE HELMET DETECTION SETUP")
    print("=" * 50)
    print()
    
    print("This dataset is PERFECT for your helmet detection needs!")
    print("It has exactly the classes you want:")
    print("  ✅ helmet (people with helmets)")
    print("  ❌ no_helmet (people without helmets)")  
    print("  👤 Person (generic person detection)")
    print()
    
    print("Choose an option:")
    print("1. Train new model (10-30 minutes)")
    print("2. Search for pre-trained models")
    print("3. Test with simulated construction PPE")
    print("4. Exit")
    print()
    
    choice = input("Enter choice (1-4): ").strip()
    
    if choice == '1':
        train_helmet_model()
    elif choice == '2':
        search_pretrained_models()
    elif choice == '3':
        test_with_construction_classes()
    elif choice == '4':
        print("Goodbye!")
    else:
        print("Invalid choice. Run again.")

if __name__ == "__main__":
    main()
