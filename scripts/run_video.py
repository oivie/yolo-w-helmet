#!/usr/bin/env python3
"""
Video file object detection using YOLOv8
Author: Elena Pashkova
Date: January 29, 2026
"""

import cv2
import time
import os
from pathlib import Path
from ultralytics import YOLO
import argparse


def run_video_detection(input_path, output_path, model_name="yolov8n.pt", conf_threshold=0.25):
    """
    Run object detection on a video file
    
    Args:
        input_path (str): Path to input video file
        output_path (str): Path to save output video
        model_name (str): YOLO model to use
        conf_threshold (float): Confidence threshold for detections
    """
    print(f"🚀 Starting video detection")
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Model: {model_name}")
    print(f"Confidence threshold: {conf_threshold}")
    
    # Check if input file exists
    if not os.path.exists(input_path):
        print(f"❌ Error: Input file not found: {input_path}")
        return False
    
    # Load YOLO model
    print("🔄 Loading model...")
    model = YOLO(model_name)
    print(f"✅ Model loaded: {model_name}")
    
    # Open input video
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"❌ Error: Could not open video file: {input_path}")
        return False
    
    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"Video info: {width}x{height} @ {fps}fps")
    print(f"⏱Duration: {duration:.2f}s ({total_frames} frames)")
    
    # Setup output video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Processing stats
    frame_count = 0
    start_time = time.time()
    
    print("Processing video...")
    print("=" * 50)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Run inference
            inference_start = time.time()
            results = model(frame, conf=conf_threshold, verbose=False)
            inference_time = time.time() - inference_start
            
            # Draw results on frame
            annotated_frame = results[0].plot()
            
            # Add frame info
            cv2.putText(annotated_frame, f"Frame: {frame_count+1}/{total_frames}", 
                       (10, height - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"Inference: {inference_time*1000:.1f}ms", 
                       (10, height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Write frame to output
            out.write(annotated_frame)
            
            frame_count += 1
            
            # Progress update every 30 frames
            if frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100
                elapsed_time = time.time() - start_time
                avg_fps = frame_count / elapsed_time if elapsed_time > 0 else 0
                eta = (total_frames - frame_count) / avg_fps if avg_fps > 0 else 0
                
                print(f"📊 Progress: {progress:.1f}% ({frame_count}/{total_frames})")
                print(f"   Processing FPS: {avg_fps:.1f} | ETA: {eta:.1f}s")
    
    except KeyboardInterrupt:
        print("\n⏹️  Processing interrupted...")
        return False
    
    finally:
        # Cleanup
        cap.release()
        out.release()
    
    # Final stats
    total_time = time.time() - start_time
    processing_fps = frame_count / total_time if total_time > 0 else 0
    
    print("=" * 50)
    print(f"✅ Video processing completed!")
    print(f"Final Statistics:")
    print(f"   Frames processed: {frame_count}")
    print(f"   Processing time: {total_time:.2f}s")
    print(f"   Processing FPS: {processing_fps:.2f}")
    print(f"   Speed ratio: {processing_fps/fps:.2f}x realtime" if fps > 0 else "")
    print(f"💾 Output saved: {output_path}")
    
    return True


def list_video_info(video_path):
    """Display information about a video file"""
    if not os.path.exists(video_path):
        print(f"❌ File not found: {video_path}")
        return
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Could not open video: {video_path}")
        return
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    file_size = os.path.getsize(video_path) / (1024 * 1024)  # MB
    
    print(f"📹 Video Information: {video_path}")
    print(f"   Resolution: {width}x{height}")
    print(f"   FPS: {fps:.2f}")
    print(f"   Duration: {duration:.2f}s")
    print(f"   Total frames: {total_frames}")
    print(f"   File size: {file_size:.1f} MB")
    
    cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Video object detection with YOLO")
    parser.add_argument("--input", "-i", required=True, help="Input video file path")
    parser.add_argument("--output", "-o", help="Output video file path (auto-generated if not specified)")
    parser.add_argument("--model", default="yolov8n.pt", 
                       help="YOLO model (yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt)")
    parser.add_argument("--conf", type=float, default=0.25, 
                       help="Confidence threshold (0.0-1.0)")
    parser.add_argument("--info", action="store_true", 
                       help="Show video information only (no processing)")
    
    args = parser.parse_args()
    
    if args.info:
        list_video_info(args.input)
    else:
        # Auto-generate output filename if not specified
        if not args.output:
            input_path = Path(args.input)
            args.output = str(input_path.with_stem(f"{input_path.stem}_detected"))
        
        run_video_detection(args.input, args.output, args.model, args.conf)
