#!/usr/bin/env python3
"""
Train Construction PPE Helmet Detection Model
============================================

This script trains a YOLO model on the construction PPE dataset
to detect helmets accurately.
"""

from ultralytics import YOLO
import sys

def train_construction_ppe_model():
    """Train a model on construction PPE dataset"""
    
    print("🔥 TRAINING CONSTRUCTION PPE HELMET MODEL")
    print("=" * 50)
    print()
    
    try:
        # Initialize model
        print("📥 Loading base model (yolov8n.pt)...")
        model = YOLO('yolov8n.pt')
        
        print("🏗️  Starting training on construction-ppe dataset...")
        print("   - This will download the dataset (178.4MB)")
        print("   - Training for 50 epochs (~20-30 minutes)")
        print("   - Classes: helmet, no_helmet, Person, gloves, vest, etc.")
        print()
        
        # Train the model
        results = model.train(
            data='construction-ppe.yaml',
            epochs=50,
            imgsz=640,
            project='helmet_training',
            name='construction_ppe_model',
            verbose=True
        )
        
        print("✅ TRAINING COMPLETED!")
        print(f"📁 Model saved to: helmet_training/construction_ppe_model/weights/")
        print(f"   - best.pt (best model)")
        print(f"   - last.pt (final epoch)")
        print()
        
        # Copy best model to main directory for easy use
        import shutil
        from pathlib import Path
        
        best_model = Path("helmet_training/construction_ppe_model/weights/best.pt")
        if best_model.exists():
            shutil.copy(best_model, "construction_ppe_helmet.pt")
            print("📋 Copied best model to: construction_ppe_helmet.pt")
            print()
            print("🧪 TEST YOUR NEW MODEL:")
            print("python3 safety_helmet_real.py --model construction_ppe_helmet.pt --source 0")
            print("python3 auto_helmet_detection.py --model construction_ppe_helmet.pt --source use-cases/safety-helmets.mp4")
        
        return True
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        print()
        print("💡 Try these alternatives:")
        print("1. Check internet connection (dataset download needed)")
        print("2. Ensure enough disk space (~500MB)")
        print("3. Search for pre-trained models on Ultralytics Hub")
        return False

def quick_train():
    """Quick training with fewer epochs for testing"""
    
    print("⚡ QUICK TRAINING (10 epochs for testing)")
    print("=" * 40)
    
    try:
        model = YOLO('yolov8n.pt')
        
        results = model.train(
            data='construction-ppe.yaml',
            epochs=10,  # Much faster
            imgsz=640,
            project='helmet_training',
            name='quick_test',
            verbose=True
        )
        
        print("✅ Quick training done!")
        
        # Copy model
        import shutil
        from pathlib import Path
        
        best_model = Path("helmet_training/quick_test/weights/best.pt")
        if best_model.exists():
            shutil.copy(best_model, "helmet_test_model.pt")
            print("📋 Model saved as: helmet_test_model.pt")
            
        return True
        
    except Exception as e:
        print(f"❌ Quick training failed: {e}")
        return False

def main():
    print("⛑️  CONSTRUCTION PPE MODEL TRAINER")
    print("=" * 40)
    print()
    
    print("Choose training option:")
    print("1. Full training (50 epochs, ~30 minutes)")
    print("2. Quick test (10 epochs, ~5 minutes)")
    print("3. Exit")
    print()
    
    try:
        choice = input("Enter choice (1-3): ").strip()
        
        if choice == '1':
            train_construction_ppe_model()
        elif choice == '2':
            quick_train()
        elif choice == '3':
            print("Goodbye!")
        else:
            print("Invalid choice!")
            
    except KeyboardInterrupt:
        print("\n⏹️  Training cancelled by user")
    except EOFError:
        # Handle non-interactive mode
        print("Running quick training...")
        quick_train()

if __name__ == "__main__":
    main()
