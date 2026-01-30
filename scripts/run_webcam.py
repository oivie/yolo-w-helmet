#!/usr/bin/env python3
"""
Real-time webcam object detection using YOLOv8
Author: Elena Pashkova
Date: January 29, 2026
"""

import cv2
import time
from ultralytics import YOLO
import argparse


def run_webcam_detection(model_name="yolov8n.pt", conf_threshold=0.25, save_output=False):
    """
    Run real-time object detection on webcam feed
    
    Args:
        model_name (str): YOLO model to use (yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt)
        conf_threshold (float): Confidence threshold for detections
        save_output (bool): Whether to save output video
    """
    print(f"🚀 Starting webcam detection with {model_name}")
    print(f"Confidence threshold: {conf_threshold}")
    
    # Load YOLO model
    model = YOLO(model_name)
    print(f"✅ Model loaded: {model_name}")
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Error: Could not open webcam")
        return
    
    # Get webcam properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    
    print(f"📹 Webcam: {width}x{height} @ {fps}fps")
    
    # Setup video writer if saving output
    out = None
    if save_output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter('webcam_detection_output.mp4', fourcc, fps, (width, height))
        print("Saving output to: webcam_detection_output.mp4")
    
    # Performance tracking
    frame_count = 0
    start_time = time.time()
    
    print("🎥 Press 'q' to quit, 's' to save current frame")
    print("=" * 50)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to grab frame")
                break
            
            # Run inference
            inference_start = time.time()
            results = model(frame, conf=conf_threshold, verbose=False)
            inference_time = time.time() - inference_start
            
            # Draw results on frame
            annotated_frame = results[0].plot()
            
            # Add performance info
            frame_count += 1
            elapsed_time = time.time() - start_time
            current_fps = frame_count / elapsed_time if elapsed_time > 0 else 0
            
            # Add text overlay
            cv2.putText(annotated_frame, f"FPS: {current_fps:.1f}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"Inference: {inference_time*1000:.1f}ms", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Display frame
            cv2.imshow('YOLO Webcam Detection', annotated_frame)
            
            # Save frame if enabled
            if out is not None:
                out.write(annotated_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                timestamp = int(time.time())
                filename = f"detection_frame_{timestamp}.jpg"
                cv2.imwrite(filename, annotated_frame)
                print(f"📷 Saved frame: {filename}")
            
            # Print stats every 30 frames
            if frame_count % 30 == 0:
                print(f"📊 Frame {frame_count}: {current_fps:.1f} FPS, {inference_time*1000:.1f}ms inference")
    
    except KeyboardInterrupt:
        print("\n⏹️  Stopping detection...")
    
    finally:
        # Cleanup
        cap.release()
        if out is not None:
            out.release()
        cv2.destroyAllWindows()
        
        # Final stats
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0
        print("=" * 50)
        print(f"Final Statistics:")
        print(f"   Frames processed: {frame_count}")
        print(f"   Total time: {total_time:.2f}s")
        print(f"   Average FPS: {avg_fps:.2f}")
        print("✅ Detection completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-time webcam object detection")
    parser.add_argument("--model", default="yolov8n.pt", 
                       help="YOLO model (yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt)")
    parser.add_argument("--conf", type=float, default=0.25, 
                       help="Confidence threshold (0.0-1.0)")
    parser.add_argument("--save", action="store_true", 
                       help="Save output video")
    
    args = parser.parse_args()
    
    run_webcam_detection(args.model, args.conf, args.save)
