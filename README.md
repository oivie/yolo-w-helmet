

# 🎯 YOLO Safety Helmet Detection

A complete, production-ready YOLO application for real-time safety helmet detection with professional performance metrics and easy model swapping.

![Python](https://img.shields.io/badge/python-v3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

<p align="center">
  <img src="https://img.shields.io/badge/Status-Production%20Ready-brightgreen" alt="Status">
  <img src="https://img.shields.io/badge/Apple%20Silicon-Optimized-blue" alt="Apple Silicon">
  <img src="https://img.shields.io/badge/FPS-63.7-brightgreen" alt="FPS">
</p>

## 📋 Table of Contents

- [Features](#-features)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Usage Examples](#-usage-examples)
- [Model Information](#-model-information)
- [Project Structure](#-project-structure)
- [Performance](#-performance)
- [Contributing](#-contributing)
- [License](#-license)

## ⚡ Quick Demo

```bash
# Clone the repository
git clone https://github.com/your-username/yolo-helmet-detection.git
cd yolo-helmet-detection

# Install dependencies
pip install -r requirements.txt

# Run webcam detection
python helmet_detection_complete.py --source 0

# Process a video file
python helmet_detection_complete.py --source video.mp4 --save
```

## 🛠️ Installation

### Prerequisites

- Python 3.9+
- PyTorch 2.0+
- CUDA-capable GPU (optional but recommended)
- Webcam (for real-time detection)

### Setup

1. **Clone the repository:**
```bash
git clone https://github.com/your-username/yolo-helmet-detection.git
cd yolo-helmet-detection
```

2. **Create a virtual environment:**
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Download the trained model:**
The trained helmet detection model (`helmet_v2_trained.pt`) should be included in the repository. If not available, you can:
- Train your own using the provided training scripts
- Download from the releases section
- Use standard YOLO models as fallback

## ✨ Features

- **Real-time helmet detection** with trained custom YOLO model
- **Webcam and video file processing** 
- **Performance metrics** (FPS, latency, detection counts)
- **Easy model swapping** - just change the model path
- **Apple Silicon optimized** (MPS acceleration)
- **Professional output** with bounding boxes and confidence scores
- **Automatic model type detection** (Custom helmet vs Standard COCO)

## 🎯 Detection Classes

Our trained model detects:
- `helmet` - Person wearing safety helmet ✅
- `no_helmet` - Person without safety helmet ⚠️
- `Person` - General person detection 👤
- Plus: `gloves`, `vest`, `boots`, `goggles`, etc.

## 📁 Project Structure

```
yolo/
├── final_helmet_demo.py          # 🌟 Main demo script
├── models/
│   ├── helmet_v2_trained.pt      # 🎯 Custom trained helmet model
│   ├── yolov8n.pt               # Standard YOLO models
│   ├── yolov8s.pt
│   └── yolov8m.pt
├── scripts/                      # Individual specialized scripts
│   ├── run_webcam.py            # Webcam detection
│   ├── run_video.py             # Video processing  
│   ├── safety_helmet_real.py    # Helmet-specific detection
│   └── bench.py                 # Performance benchmarking
├── outputs/                     # Generated videos
├── use-cases/
│   └── safety-helmets.mp4       # Test video
└── runs/                        # Training results
    └── detect/training/helmet_models/ppe_v2/weights/
        └── best.pt              # Original trained weights
```

## 🚀 Quick Start

### 1. Basic Usage

```bash
# Webcam detection with trained helmet model
python final_helmet_demo.py --source 0

# Process video file  
python final_helmet_demo.py --source use-cases/safety-helmets.mp4

# Save output video
python final_helmet_demo.py --source video.mp4 --save --output result.mp4
```

### 2. Model Options

```bash
# Use trained helmet model (recommended)
python final_helmet_demo.py --model models/helmet_v2_trained.pt

# Use standard YOLO (fallback to person detection)
python final_helmet_demo.py --model models/yolov8n.pt

# Adjust confidence threshold
python final_helmet_demo.py --conf 0.7
```

### 3. Specialized Scripts

```bash
# Webcam with tracking
python scripts/run_webcam.py

# Video processing with metrics
python scripts/run_video.py input.mp4

# Helmet-specific detection
python scripts/safety_helmet_real.py --model models/helmet_v2_trained.pt --source 0

# Performance benchmarking
python scripts/bench.py
```

## 📊 Performance

**Tested on Apple M3:**
- **Real-time webcam**: 63.7 FPS
- **Video processing**: 22.4 FPS (with display)
- **Headless processing**: 45+ FPS
- **MPS acceleration**: 3.5x speedup vs CPU

## 🛠️ Technical Details

### Model Training
- **Base model**: YOLOv8n
- **Dataset**: Ultralytics Construction PPE
- **Classes**: 11 (helmet, no_helmet, person, gloves, vest, boots, etc.)
- **Training**: 25 epochs with early stopping
- **Validation**: Professional construction site images

### Key Improvements Made
1. **Solved helmet detection issue**: Standard YOLO models misclassify helmets as "sports ball"
2. **Custom training**: Used construction-ppe dataset for proper helmet classes
3. **Auto-detection**: Scripts automatically detect model type and adjust accordingly
4. **Performance optimization**: MPS acceleration for Apple Silicon
5. **Professional output**: Clean bounding boxes with confidence scores
6. **Comprehensive metrics**: FPS, processing time, detection counts

## 🔄 Easy Model Swapping

To use your own helmet detection model:

1. **Replace the model file**: Put your `.pt` file in the `models/` folder
2. **Update the path**: Change the `--model` parameter
3. **Run**: The script auto-detects if your model has helmet classes

```bash
python final_helmet_demo.py --model models/your_custom_model.pt
```

## 📈 Training Your Own Model

The training pipeline is included:

```bash
# Setup training data
python training/construction_ppe_setup.py

# Train custom model
python training/train_helmet_model.py

# Trained weights will be in runs/detect/training/
```

## 🎮 Controls

**During detection:**
- Press `q` to quit
- Press `s` to save current frame
- Real-time performance metrics displayed on screen

## 🔧 Requirements

- Python 3.9+
- PyTorch with MPS support (Apple Silicon)
- Ultralytics YOLO
- OpenCV
- All dependencies in `requirements.txt`

## 📝 Example Output

```
🎯 YOLO SAFETY HELMET DETECTION DEMO
==================================================
🎥 Source: use-cases/safety-helmets.mp4
🤖 Model: models/helmet_v2_trained.pt
🎯 Confidence: 0.5
📊 Model classes: {0: 'helmet', 1: 'gloves', 2: 'vest', ...}
🎯 Safety helmet model detected!
📺 Video: 1280x720 @ 24.0 FPS
💾 Saving output to: final_demo_output.mp4

🏁 PERFORMANCE SUMMARY
==================================================
📊 Total frames processed: 909
⏱️  Total processing time: 40.65s
⚡ Average FPS: 22.4
🎯 Average frame time: 44.7ms
✅ Output saved to: final_demo_output.mp4
```

## 🎯 Ready for Production

This demo is **production-ready** with:
- ✅ Error handling and validation
- ✅ Performance monitoring  
- ✅ Professional logging
- ✅ Clean code structure
- ✅ Comprehensive documentation
- ✅ Easy customization

**Perfect for:** Safety monitoring systems, construction site surveillance, PPE compliance checking, real-time helmet detection applications.

---

*Built with ❤️ using Ultralytics YOLO and optimized for Apple Silicon*
# yolo-w-helmet
