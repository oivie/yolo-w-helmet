#!/usr/bin/env python3
"""
Quick Helmet Model Tester
=========================

Drop any .pt model file into this directory and run this script
to test if it's a proper safety helmet detection model.
"""

import sys
import os
from pathlib import Path
from ultralytics import YOLO

def test_helmet_model(model_path):
    """Test if a model is suitable for helmet detection"""
    
    print(f"🧪 TESTING MODEL: {model_path}")
    print("=" * 50)
    
    try:
        # Load model
        model = YOLO(model_path)
        
        # Analyze classes
        classes = model.names
        print(f"📊 Model has {len(classes)} classes:")
        
        helmet_classes = []
        person_classes = []
        other_classes = []
        
        for idx, name in classes.items():
            name_lower = name.lower()
            
            if any(word in name_lower for word in ['helmet', 'hat', 'hard']):
                helmet_classes.append((idx, name))
            elif 'person' in name_lower:
                person_classes.append((idx, name))
            else:
                other_classes.append((idx, name))
        
        # Check for construction PPE model specifically
        is_construction_ppe = (
            any('helmet' in name.lower() for name in classes.values()) and
            any('no_helmet' in name.lower() for name in classes.values())
        )
        
        # Display results
        if helmet_classes:
            print(f"\n🎯 HELMET CLASSES FOUND ({len(helmet_classes)}):")
            for idx, name in helmet_classes:
                print(f"   {idx}: {name} ✅")
        
        if person_classes:
            print(f"\n👤 PERSON CLASSES FOUND ({len(person_classes)}):")
            for idx, name in person_classes:
                print(f"   {idx}: {name}")
        
        if other_classes and len(other_classes) <= 10:  # Don't spam if many classes
            print(f"\n📋 OTHER CLASSES ({len(other_classes)}):")
            for idx, name in other_classes[:10]:
                print(f"   {idx}: {name}")
            if len(other_classes) > 10:
                print(f"   ... and {len(other_classes) - 10} more")
        
        # Special detection for construction PPE model
        if is_construction_ppe:
            print(f"\n🏗️  CONSTRUCTION PPE MODEL DETECTED!")
            print("   This model is PERFECT for helmet detection!")
            print("   Classes: helmet, no_helmet, Person")
        
        # Verdict
        print(f"\n🏆 VERDICT:")
        if helmet_classes:
            if is_construction_ppe:
                print("🔥 PERFECT! Construction PPE model - ideal for helmet detection!")
            else:
                print("✅ EXCELLENT! This model can detect helmets!")
            print("🚀 Ready for safety helmet detection!")
            
            print(f"\n📝 USAGE:")
            print(f"   python3 safety_helmet_real.py --model {model_path} --source 0")
            print(f"   python3 run_webcam.py --model {model_path}")
            print(f"   python3 run_video.py --model {model_path} --input use-cases/safety-helmets.mp4")
            
        elif person_classes:
            print("⚠️  This model can detect people but no helmet-specific classes.")
            print("   It might still work for general object detection.")
            
        else:
            print("❌ This doesn't appear to be a person/helmet detection model.")
            print("   Look for models with 'helmet', 'person', or 'PPE' classes.")
        
        return len(helmet_classes) > 0
        
    except Exception as e:
        print(f"❌ ERROR loading model: {e}")
        return False

def main():
    print("🔍 HELMET MODEL CHECKER")
    print("=" * 30)
    
    # Find .pt files in current directory
    current_dir = Path(".")
    pt_files = list(current_dir.glob("*.pt"))
    
    # Filter out standard YOLO models
    standard_models = {'yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt', 'yolov8x.pt'}
    custom_models = [f for f in pt_files if f.name not in standard_models]
    
    if not custom_models:
        print("📥 No custom models found!")
        print("   Standard YOLO models detected:", [f.name for f in pt_files if f.name in standard_models])
        print()
        print("🎯 TO GET HELMET MODELS:")
        print("1. Visit: https://hub.ultralytics.com/")
        print("2. Search: 'safety helmet detection'")
        print("3. Download .pt file to this folder")
        print("4. Run this script again")
        return
    
    print(f"Found {len(custom_models)} custom model(s):")
    for model in custom_models:
        print(f"  - {model.name}")
    
    print()
    
    # Test each model
    helmet_models = []
    for model_path in custom_models:
        if test_helmet_model(model_path):
            helmet_models.append(model_path.name)
        print()
    
    # Final summary
    if helmet_models:
        print("🎉 HELMET DETECTION READY!")
        print(f"✅ Found {len(helmet_models)} suitable model(s):")
        for model in helmet_models:
            print(f"   - {model}")
        print()
        print("🚀 START DETECTING:")
        print(f"   python3 safety_helmet_real.py --model {helmet_models[0]} --source 0")
    else:
        print("🔍 NEED BETTER MODEL")
        print("   Try downloading a different model from Ultralytics Hub")
        print("   Look for models specifically trained on helmet/PPE data")

if __name__ == "__main__":
    main()
