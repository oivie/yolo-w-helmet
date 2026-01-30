# Models Directory

This directory contains the YOLO models used for helmet detection.

## 📁 Available Models

### Custom Trained Models
- **`helmet_v2_trained.pt`** - 🎯 **Main helmet detection model**
  - **Classes**: helmet, no_helmet, Person, gloves, vest, boots, goggles, etc.
  - **Training**: 25 epochs on Ultralytics construction-ppe dataset
  - **Size**: ~6MB
  - **Use**: Primary model for safety helmet detection

### Standard YOLO Models (Download Required)
These models are excluded from the repository due to size. Run `python download_models.py` to get them:

- **`yolov8n.pt`** - YOLOv8 Nano (~6MB)
  - Fastest inference, good for real-time applications
  - COCO classes (person, car, etc.) - no helmet detection
  
- **`yolov8s.pt`** - YOLOv8 Small (~22MB)  
  - Balanced speed/accuracy
  - COCO classes - fallback option
  
- **`yolov8m.pt`** - YOLOv8 Medium (~52MB)
  - Higher accuracy, slower inference
  - COCO classes - best standard model

## 🎯 Recommended Usage

### For Helmet Detection (Primary Use Case)
```bash
# Use the trained helmet model (recommended)
python helmet_detection_complete.py --model models/helmet_v2_trained.pt --source 0
```

### For General Object Detection (Fallback)
```bash
# Use standard YOLO for person detection only
python helmet_detection_complete.py --model models/yolov8n.pt --source 0
```

## 📊 Model Performance Comparison

| Model | Size | Speed (FPS) | Helmet Detection | Person Detection |
|-------|------|-------------|------------------|------------------|
| `helmet_v2_trained.pt` | 6MB | 63.7 | ✅ Yes | ✅ Yes |
| `yolov8n.pt` | 6MB | 65+ | ❌ No | ✅ Yes |
| `yolov8s.pt` | 22MB | 45+ | ❌ No | ✅ Yes |
| `yolov8m.pt` | 52MB | 35+ | ❌ No | ✅ Yes |

## 🔄 Adding Your Own Models

To add your own helmet detection model:

1. **Place the `.pt` file** in this directory
2. **Use it with any script**:
   ```bash
   python helmet_detection_complete.py --model models/your_model.pt --source 0
   ```
3. **The system automatically detects** if your model has helmet classes

## 🎯 Model Classes

### Helmet Model Classes (helmet_v2_trained.pt)
```python
{
  0: 'helmet',      # Person wearing safety helmet ✅
  1: 'gloves',      # Safety gloves
  2: 'vest',        # Safety vest  
  3: 'boots',       # Safety boots
  4: 'goggles',     # Safety goggles
  5: 'none',        # No PPE detected
  6: 'Person',      # General person detection 👤
  7: 'no_helmet',   # Person without helmet ⚠️
  8: 'no_goggle',   # No goggles
  9: 'no_gloves',   # No gloves
  10: 'no_boots'    # No boots
}
```

### Standard YOLO Classes (COCO Dataset)
Standard models detect 80 classes including:
- `person` - General person detection
- `car`, `truck`, `bus` - Vehicles
- `chair`, `laptop`, `cell phone` - Objects
- No helmet-specific classes

## 📥 Getting Models

### Option 1: Use Download Script (Recommended)
```bash
python download_models.py
```

### Option 2: Manual Download
Visit [Ultralytics Models](https://github.com/ultralytics/ultralytics) and download:
- `yolov8n.pt` for fast inference
- `yolov8s.pt` for balanced performance  
- `yolov8m.pt` for high accuracy

### Option 3: Train Your Own
Use the training scripts in the `training/` directory to train custom models on your data.

---

**💡 Tip**: Always start with `helmet_v2_trained.pt` for helmet detection, then fallback to standard models if needed.
