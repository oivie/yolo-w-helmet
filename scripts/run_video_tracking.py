#!/usr/bin/env python3
"""
Video file object detection and tracking using YOLOv8
Author: Elena Pashkova
Date: January 29, 2026
"""

import cv2
import time
import os
from pathlib import Path
from ultralytics import YOLO
import argparse
from collections import defaultdict


def run_video_tracking(input_path, output_path, model_name="yolov8n.pt", conf_threshold=0.25):
    """
    Run object detection and tracking on a video file
    
    Args:
        input_path (str): Path to input video file
        output_path (str): Path to save output video
        model_name (str): YOLO model to use
        conf_threshold (float): Confidence threshold for detections
    """
    print(f"🚀 Starting video tracking")
    print(f"📁 Input: {input_path}")
    print(f"💾 Output: {output_path}")
    print(f"🤖 Model: {model_name}")
    print(f"📊 Confidence threshold: {conf_threshold}")
    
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
    
    print(f"📹 Video info: {width}x{height} @ {fps}fps")
    print(f"⏱️  Duration: {duration:.2f}s ({total_frames} frames)")
    
    # Setup output video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Tracking statistics
    track_history = defaultdict(list)  # Store track paths
    object_journey = defaultdict(list) # Store complete object journeys
    max_track_id = 0
    unique_objects_seen = set()
    frame_stats = []
    
    # Processing stats
    frame_count = 0
    start_time = time.time()
    
    print("🔄 Processing video with tracking...")
    print("=" * 60)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Run tracking inference
            inference_start = time.time()
            results = model.track(frame, conf=conf_threshold, verbose=False, persist=True)
            inference_time = time.time() - inference_start
            
            # Draw results on frame
            annotated_frame = results[0].plot()
            
            # Extract tracking information for this frame
            frame_objects = defaultdict(int)
            if results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes.xywh.cpu()
                track_ids = results[0].boxes.id.int().cpu().tolist()
                classes = results[0].boxes.cls.int().cpu().tolist()
                confidences = results[0].boxes.conf.cpu().tolist()
                
                # Update tracking data
                for box, track_id, cls, conf in zip(boxes, track_ids, classes, confidences):
                    class_name = model.names[cls]
                    frame_objects[class_name] += 1
                    unique_objects_seen.add(f"{class_name}_{track_id}")
                    max_track_id = max(max_track_id, track_id)
                    
                    # Store position and frame info
                    x, y, w, h = box
                    position = (int(x), int(y), frame_count)
                    track_history[track_id].append(position)
                    object_journey[f"{class_name}_{track_id}"].append({
                        'frame': frame_count,
                        'position': (int(x), int(y)),
                        'confidence': float(conf),
                        'bbox': (int(x-w/2), int(y-h/2), int(w), int(h))
                    })
            
            # Draw tracking trails (last 20 positions)
            for track_id, positions in track_history.items():
                if len(positions) > 1:
                    recent_positions = positions[-20:]  # Last 20 positions
                    for i in range(1, len(recent_positions)):
                        thickness = max(1, int(3 * (i / len(recent_positions))))
                        cv2.line(annotated_frame, 
                               recent_positions[i-1][:2], recent_positions[i][:2], 
                               (0, 255, 255), thickness)
            
            # Add tracking statistics overlay
            active_tracks = len([t for t in track_history.values() if t and t[-1][2] >= frame_count - 5])
            
            # Info overlay
            cv2.putText(annotated_frame, f"Frame: {frame_count+1}/{total_frames}", 
                       (10, height - 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"Active Tracks: {active_tracks}", 
                       (10, height - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(annotated_frame, f"Total Unique: {len(unique_objects_seen)}", 
                       (10, height - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(annotated_frame, f"Inference: {inference_time*1000:.1f}ms", 
                       (10, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Write frame to output
            out.write(annotated_frame)
            
            # Store frame statistics
            frame_stats.append({
                'frame': frame_count,
                'active_tracks': active_tracks,
                'objects_by_class': dict(frame_objects),
                'inference_time': inference_time
            })
            
            frame_count += 1
            
            # Progress update every 30 frames
            if frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100
                elapsed_time = time.time() - start_time
                processing_fps = frame_count / elapsed_time if elapsed_time > 0 else 0
                eta = (total_frames - frame_count) / processing_fps if processing_fps > 0 else 0
                
                print(f"📊 Progress: {progress:.1f}% ({frame_count}/{total_frames})")
                print(f"   Processing FPS: {processing_fps:.1f} | Active Tracks: {active_tracks} | ETA: {eta:.1f}s")
    
    except KeyboardInterrupt:
        print("\n⏹️  Processing interrupted...")
        return False
    
    finally:
        # Cleanup
        cap.release()
        out.release()
    
    # Analyze tracking results
    total_time = time.time() - start_time
    processing_fps = frame_count / total_time if total_time > 0 else 0
    
    print("=" * 60)
    print(f"✅ Video tracking completed!")
    print(f"📈 PROCESSING STATISTICS:")
    print(f"   Frames processed: {frame_count}")
    print(f"   Processing time: {total_time:.2f}s")
    print(f"   Processing FPS: {processing_fps:.2f}")
    print(f"   Speed ratio: {processing_fps/fps:.2f}x realtime" if fps > 0 else "")
    
    print(f"📊 TRACKING STATISTICS:")
    print(f"   Maximum Track ID: {max_track_id}")
    print(f"   Total unique objects: {len(unique_objects_seen)}")
    print(f"   Tracks with full journey: {len(object_journey)}")
    
    # Object type breakdown
    object_types = defaultdict(int)
    for obj_id in unique_objects_seen:
        obj_type = obj_id.split('_')[0]
        object_types[obj_type] += 1
    
    if object_types:
        print(f"📋 Objects by type:")
        for obj_type, count in sorted(object_types.items()):
            print(f"   {obj_type}: {count} unique instances")
    
    # Journey analysis
    print(f"🛤️  OBJECT JOURNEY ANALYSIS:")
    for obj_id, journey in object_journey.items():
        if len(journey) > 5:  # Only show objects tracked for more than 5 frames
            start_frame = journey[0]['frame']
            end_frame = journey[-1]['frame']
            duration_frames = end_frame - start_frame + 1
            avg_confidence = sum(j['confidence'] for j in journey) / len(journey)
            
            print(f"   {obj_id}: {duration_frames} frames (F{start_frame}-{end_frame}), "
                  f"conf={avg_confidence:.2f}")
    
    print(f"💾 Output saved: {output_path}")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Video object tracking with YOLO")
    parser.add_argument("--input", "-i", required=True, help="Input video file path")
    parser.add_argument("--output", "-o", help="Output video file path (auto-generated if not specified)")
    parser.add_argument("--model", default="yolov8n.pt", 
                       help="YOLO model (yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt)")
    parser.add_argument("--conf", type=float, default=0.25, 
                       help="Confidence threshold (0.0-1.0)")
    
    args = parser.parse_args()
    
    # Auto-generate output filename if not specified
    if not args.output:
        input_path = Path(args.input)
        args.output = str(input_path.with_stem(f"{input_path.stem}_tracked"))
    
    run_video_tracking(args.input, args.output, args.model, args.conf)
