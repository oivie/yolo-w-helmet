#!/usr/bin/env python3
"""
Real-time webcam object detection and tracking using YOLOv8
Author: Elena Pashkova
Date: January 29, 2026
"""

import cv2
import time
from ultralytics import YOLO
import argparse
from collections import defaultdict
import numpy as np


def run_webcam_tracking(model_name="yolov8n.pt", conf_threshold=0.25, save_output=False):
    """
    Run real-time object detection and tracking on webcam feed
    
    Args:
        model_name (str): YOLO model to use
        conf_threshold (float): Confidence threshold for detections
        save_output (bool): Whether to save output video
    """
    print(f"🚀 Starting webcam tracking with {model_name}")
    print(f"📊 Confidence threshold: {conf_threshold}")
    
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
        out = cv2.VideoWriter('webcam_tracking_output.mp4', fourcc, fps, (width, height))
        print("💾 Saving output to: webcam_tracking_output.mp4")
    
    # Tracking statistics
    track_history = defaultdict(list)  # Store track paths
    object_counts = defaultdict(int)   # Count objects by class
    max_track_id = 0
    unique_objects_seen = set()
    
    # Performance tracking
    frame_count = 0
    start_time = time.time()
    
    print("🎥 Press 'q' to quit, 's' to save current frame, 'r' to reset counters")
    print("🔍 TRACKING MODE: Objects get stable IDs across frames")
    print("=" * 60)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to grab frame")
                break
            
            # Run tracking inference
            inference_start = time.time()
            results = model.track(frame, conf=conf_threshold, verbose=False, persist=True)
            inference_time = time.time() - inference_start
            
            # Draw results on frame
            annotated_frame = results[0].plot()
            
            # Extract tracking information
            current_objects = defaultdict(int)
            if results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes.xywh.cpu()
                track_ids = results[0].boxes.id.int().cpu().tolist()
                classes = results[0].boxes.cls.int().cpu().tolist()
                confidences = results[0].boxes.conf.cpu().tolist()
                
                # Update tracking history and counts
                for box, track_id, cls, conf in zip(boxes, track_ids, classes, confidences):
                    class_name = model.names[cls]
                    current_objects[class_name] += 1
                    unique_objects_seen.add(f"{class_name}_{track_id}")
                    max_track_id = max(max_track_id, track_id)
                    
                    # Store track history for trail visualization
                    x, y, w, h = box
                    track_history[track_id].append((int(x), int(y)))
                    
                    # Keep only recent history (last 30 points)
                    if len(track_history[track_id]) > 30:
                        track_history[track_id].pop(0)
            
            # Draw tracking trails
            for track_id, points in track_history.items():
                if len(points) > 1:
                    # Draw trail
                    for i in range(1, len(points)):
                        thickness = max(1, int(5 * (i / len(points))))
                        cv2.line(annotated_frame, points[i-1], points[i], 
                               (0, 255, 255), thickness)
            
            # Add performance and tracking info overlay
            frame_count += 1
            elapsed_time = time.time() - start_time
            current_fps = frame_count / elapsed_time if elapsed_time > 0 else 0
            
            # Create info panel
            info_y = 30
            line_height = 35
            
            # Performance metrics
            cv2.putText(annotated_frame, f"FPS: {current_fps:.1f}", (10, info_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            info_y += line_height
            
            cv2.putText(annotated_frame, f"Inference: {inference_time*1000:.1f}ms", (10, info_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            info_y += line_height
            
            # Tracking statistics
            cv2.putText(annotated_frame, f"Active Tracks: {len(track_history)}", (10, info_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            info_y += line_height
            
            cv2.putText(annotated_frame, f"Max Track ID: {max_track_id}", (10, info_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            info_y += line_height
            
            cv2.putText(annotated_frame, f"Unique Objects: {len(unique_objects_seen)}", (10, info_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            info_y += line_height
            
            # Current frame object counts
            for class_name, count in current_objects.items():
                cv2.putText(annotated_frame, f"{class_name}: {count}", (10, info_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                info_y += 25
            
            # Display frame
            cv2.imshow('YOLO Webcam Tracking', annotated_frame)
            
            # Save frame if enabled
            if out is not None:
                out.write(annotated_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                timestamp = int(time.time())
                filename = f"tracking_frame_{timestamp}.jpg"
                cv2.imwrite(filename, annotated_frame)
                print(f"📷 Saved frame: {filename}")
            elif key == ord('r'):
                # Reset tracking statistics
                track_history.clear()
                unique_objects_seen.clear()
                max_track_id = 0
                print("🔄 Tracking statistics reset")
            
            # Print stats every 30 frames
            if frame_count % 30 == 0:
                active_tracks = len(track_history)
                unique_count = len(unique_objects_seen)
                print(f"📊 Frame {frame_count}: {current_fps:.1f} FPS, "
                      f"{inference_time*1000:.1f}ms, {active_tracks} tracks, "
                      f"{unique_count} unique objects")
    
    except KeyboardInterrupt:
        print("\n⏹️  Stopping tracking...")
    
    finally:
        # Cleanup
        cap.release()
        if out is not None:
            out.release()
        cv2.destroyAllWindows()
        
        # Final statistics
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0
        print("=" * 60)
        print(f"📈 FINAL TRACKING STATISTICS:")
        print(f"   Frames processed: {frame_count}")
        print(f"   Total time: {total_time:.2f}s")
        print(f"   Average FPS: {avg_fps:.2f}")
        print(f"   Maximum Track ID: {max_track_id}")
        print(f"   Total unique objects detected: {len(unique_objects_seen)}")
        print(f"   Final active tracks: {len(track_history)}")
        
        # Show object type breakdown
        object_types = defaultdict(int)
        for obj_id in unique_objects_seen:
            obj_type = obj_id.split('_')[0]
            object_types[obj_type] += 1
        
        if object_types:
            print(f"📊 Objects by type:")
            for obj_type, count in sorted(object_types.items()):
                print(f"   {obj_type}: {count} unique instances")
        
        print("✅ Tracking completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-time webcam object tracking")
    parser.add_argument("--model", default="yolov8n.pt", 
                       help="YOLO model (yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt)")
    parser.add_argument("--conf", type=float, default=0.25, 
                       help="Confidence threshold (0.0-1.0)")
    parser.add_argument("--save", action="store_true", 
                       help="Save output video")
    
    args = parser.parse_args()
    
    run_webcam_tracking(args.model, args.conf, args.save)
