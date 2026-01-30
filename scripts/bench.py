#!/usr/bin/env python3
"""
Benchmark YOLO performance on your system
Author: Elena Pashkova
Date: January 29, 2026
"""

import time
import platform
import psutil
import numpy as np
import cv2
from ultralytics import YOLO
import torch
import argparse
from pathlib import Path


def get_system_info():
    """Get detailed system information"""
    info = {
        'platform': platform.platform(),
        'processor': platform.processor(),
        'architecture': platform.architecture()[0],
        'python_version': platform.python_version(),
        'cpu_count': psutil.cpu_count(logical=False),
        'cpu_threads': psutil.cpu_count(logical=True),
        'total_ram': f"{psutil.virtual_memory().total / (1024**3):.1f} GB",
        'torch_version': torch.__version__ if torch else 'Not installed',
    }
    
    # Check for Apple Silicon
    if platform.system() == 'Darwin':  # macOS
        try:
            import subprocess
            result = subprocess.run(['sysctl', 'machdep.cpu.brand_string'], 
                                  capture_output=True, text=True)
            if result.returncode == 0:
                info['cpu_model'] = result.stdout.split(': ')[1].strip()
        except:
            pass
    
    # Check for MPS (Apple Silicon GPU support)
    if torch:
        info['mps_available'] = torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False
        info['cuda_available'] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info['gpu_name'] = torch.cuda.get_device_name(0)
    
    return info


def benchmark_model(model_name, num_runs=100, image_size=(640, 640), device='cpu'):
    """
    Benchmark a YOLO model with multiple inference runs
    
    Args:
        model_name (str): YOLO model name
        num_runs (int): Number of inference runs
        image_size (tuple): Input image size
        device (str): Device to run on ('cpu', 'mps', 'cuda')
    """
    print(f"🔄 Loading model: {model_name}")
    model = YOLO(model_name)
    
    # Move model to device if supported
    if device != 'cpu' and torch:
        try:
            model.to(device)
            print(f"✅ Model moved to {device}")
        except Exception as e:
            print(f"⚠️  Could not move model to {device}: {e}")
            device = 'cpu'
            print(f"🔄 Falling back to CPU")
    
    # Create dummy image
    dummy_image = np.random.randint(0, 255, (*image_size, 3), dtype=np.uint8)
    
    print(f"🏃‍♂️ Running {num_runs} inferences on {device.upper()}...")
    print(f"📐 Image size: {image_size[0]}x{image_size[1]}")
    
    # Warmup runs
    warmup_runs = min(10, num_runs // 10)
    print(f"🔥 Warmup: {warmup_runs} runs")
    for _ in range(warmup_runs):
        model(dummy_image, verbose=False)
    
    # Benchmark runs
    inference_times = []
    start_time = time.time()
    
    for i in range(num_runs):
        inference_start = time.time()
        results = model(dummy_image, verbose=False)
        inference_end = time.time()
        
        inference_times.append(inference_end - inference_start)
        
        if (i + 1) % (num_runs // 10) == 0:
            progress = ((i + 1) / num_runs) * 100
            print(f"   Progress: {progress:.0f}%")
    
    total_time = time.time() - start_time
    
    # Calculate statistics
    inference_times = np.array(inference_times)
    stats = {
        'model': model_name,
        'device': device,
        'image_size': image_size,
        'num_runs': num_runs,
        'total_time': total_time,
        'mean_inference': np.mean(inference_times) * 1000,  # ms
        'median_inference': np.median(inference_times) * 1000,  # ms
        'std_inference': np.std(inference_times) * 1000,  # ms
        'min_inference': np.min(inference_times) * 1000,  # ms
        'max_inference': np.max(inference_times) * 1000,  # ms
        'fps_mean': 1 / np.mean(inference_times),
        'fps_median': 1 / np.median(inference_times),
        'p95_inference': np.percentile(inference_times, 95) * 1000,  # ms
        'p99_inference': np.percentile(inference_times, 99) * 1000,  # ms
    }
    
    return stats


def print_benchmark_results(stats):
    """Print formatted benchmark results"""
    print("=" * 60)
    print(f"📊 BENCHMARK RESULTS: {stats['model']}")
    print("=" * 60)
    print(f"🖥️  Device: {stats['device'].upper()}")
    print(f"📐 Image size: {stats['image_size'][0]}x{stats['image_size'][1]}")
    print(f"🔄 Runs: {stats['num_runs']}")
    print(f"⏱️  Total time: {stats['total_time']:.2f}s")
    print()
    print("🚀 INFERENCE PERFORMANCE:")
    print(f"   Mean:     {stats['mean_inference']:.2f} ms ({stats['fps_mean']:.1f} FPS)")
    print(f"   Median:   {stats['median_inference']:.2f} ms ({stats['fps_median']:.1f} FPS)")
    print(f"   Min:      {stats['min_inference']:.2f} ms")
    print(f"   Max:      {stats['max_inference']:.2f} ms")
    print(f"   Std Dev:  {stats['std_inference']:.2f} ms")
    print(f"   P95:      {stats['p95_inference']:.2f} ms")
    print(f"   P99:      {stats['p99_inference']:.2f} ms")
    print("=" * 60)


def run_comprehensive_benchmark():
    """Run benchmarks on multiple models and configurations"""
    print("🏁 YOLO PERFORMANCE BENCHMARK")
    print("=" * 60)
    
    # System info
    sys_info = get_system_info()
    print("🖥️  SYSTEM INFORMATION:")
    for key, value in sys_info.items():
        print(f"   {key.replace('_', ' ').title()}: {value}")
    print()
    
    # Models to test (from smallest to largest)
    models = ['yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt']
    image_sizes = [(320, 320), (640, 640)]
    
    # Determine available devices
    devices = ['cpu']
    if torch and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        devices.append('mps')
        print("✅ Apple MPS (Metal Performance Shaders) available")
    if torch and torch.cuda.is_available():
        devices.append('cuda')
        print("✅ CUDA available")
    
    results = []
    
    for model in models:
        for size in image_sizes:
            for device in devices:
                print(f"\n🔄 Testing {model} @ {size[0]}x{size[1]} on {device.upper()}")
                try:
                    stats = benchmark_model(model, num_runs=50, image_size=size, device=device)
                    results.append(stats)
                    print(f"✅ {stats['fps_mean']:.1f} FPS average")
                except Exception as e:
                    print(f"❌ Error: {e}")
    
    # Print summary
    print("\n" + "=" * 80)
    print("📊 BENCHMARK SUMMARY")
    print("=" * 80)
    print(f"{'Model':<12} {'Size':<10} {'Device':<8} {'Mean FPS':<10} {'Mean ms':<10} {'P95 ms':<8}")
    print("-" * 80)
    
    for stats in results:
        size_str = f"{stats['image_size'][0]}x{stats['image_size'][1]}"
        print(f"{stats['model']:<12} {size_str:<10} {stats['device']:<8} "
              f"{stats['fps_mean']:<10.1f} {stats['mean_inference']:<10.1f} {stats['p95_inference']:<8.1f}")
    
    # Find best performing configuration
    if results:
        best_fps = max(results, key=lambda x: x['fps_mean'])
        best_latency = min(results, key=lambda x: x['mean_inference'])
        
        print("\n🏆 RECOMMENDATIONS:")
        print(f"   Highest FPS: {best_fps['model']} @ {best_fps['image_size'][0]}x{best_fps['image_size'][1]} "
              f"on {best_fps['device']} ({best_fps['fps_mean']:.1f} FPS)")
        print(f"   Lowest latency: {best_latency['model']} @ {best_latency['image_size'][0]}x{best_latency['image_size'][1]} "
              f"on {best_latency['device']} ({best_latency['mean_inference']:.1f}ms)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark YOLO models")
    parser.add_argument("--model", default="yolov8n.pt", 
                       help="Specific model to benchmark")
    parser.add_argument("--runs", type=int, default=100, 
                       help="Number of inference runs")
    parser.add_argument("--size", type=int, default=640, 
                       help="Image size (square)")
    parser.add_argument("--device", default="auto", 
                       help="Device to use (cpu, mps, cuda, auto)")
    parser.add_argument("--comprehensive", action="store_true", 
                       help="Run comprehensive benchmark on all models")
    
    args = parser.parse_args()
    
    if args.comprehensive:
        run_comprehensive_benchmark()
    else:
        # Single model benchmark
        device = args.device
        if device == "auto":
            if torch and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = "mps"
            elif torch and torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        
        print("🏁 SINGLE MODEL BENCHMARK")
        sys_info = get_system_info()
        print("🖥️  System:", sys_info['platform'])
        print("🧠 CPU:", sys_info.get('cpu_model', sys_info['processor']))
        print()
        
        stats = benchmark_model(args.model, args.runs, (args.size, args.size), device)
        print_benchmark_results(stats)
