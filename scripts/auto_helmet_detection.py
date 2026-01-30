#!/usr/bin/env python3
"""
Auto Safety Helmet Detection (Headless)
=======================================

Automatically processes video without requiring OpenCV window interaction.
Works with both helmet models and COCO models automatically.
"""

import cv2
import argparse
from ultralytics import YOLO
import time
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description='Auto Safety Helmet Detection')
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                       help='Path to YOLO model')
    parser.add_argument('--source', type=str, default='use-cases/safety-helmets.mp4',
                       help='Video source: webcam number or video file path')
    parser.add_argument('--output', type=str, default='auto_helmet_detection.mp4',
                       help='Output video filename')
    parser.add_argument('--conf', type=float, default=0.5,
                       help='Confidence threshold')
    
    args = parser.parse_args()
    
    print(f"🚀 Auto Safety Helmet Detection")
    print(f"   Model: {args.model}")
    print(f"   Source: {args.source}")
    print(f"   Output: {args.output}")
    print()
    
    # Load model
    print("🔄 Loading model...")
    model = YOLO(args.model)
    
    # Auto-detect model type
    helmet_classes = [name for name in model.names.values() if 'helmet' in name.lower()]
    has_helmet_model = len(helmet_classes) > 0
    
    if has_helmet_model:
        print(f"✅ Safety helmet model detected!")
        print(f"   Helmet classes: {helmet_classes}")
    else:
        print(f"⚠️  Standard COCO model (will use person detection + demo logic)")
        print(f"   For real helmet detection, get model from: https://hub.ultralytics.com/")
    print()
    
    # Open video source
    if args.source.isdigit():
        cap = cv2.VideoCapture(int(args.source))
        print(f"📹 Using webcam: {args.source}")
    else:
        cap = cv2.VideoCapture(args.source)
        print(f"🎬 Processing video: {args.source}")
    
    if not cap.isOpened():
        print(f"❌ Error: Could not open video source: {args.source}")
        return
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not args.source.isdigit() else 0
    
    print(f"   Resolution: {width}x{height}")
    print(f"   FPS: {fps}")
    if total_frames > 0:
        duration = total_frames / fps
        print(f"   Duration: {duration:.1f}s ({total_frames} frames)")
    print()
    
    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
    
    # Processing
    print("🎯 Processing video...")
    frame_count = 0
    start_time = time.time()
    total_detections = {
        'people_with_helmets': 0,
        'people_without_helmets': 0,
        'loose_helmets': 0,
        'sports_balls': 0
    }
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_start = time.time()
            
            # Run inference
            results = model(frame, conf=args.conf, verbose=False)
            
            # Analyze compliance
            compliance = analyze_safety_compliance(results[0], model.names, has_helmet_model)
            
            # Update totals
            for key in total_detections:
                total_detections[key] += compliance['detections'].get(key, 0)
            
            # Draw results
            annotated_frame = results[0].plot()
            
            # Add overlay
            add_compliance_overlay(annotated_frame, compliance, has_helmet_model)
            
            # Add progress info
            frame_time = time.time() - frame_start
            current_fps = 1.0 / frame_time if frame_time > 0 else 0
            
            cv2.putText(annotated_frame, f"FPS: {current_fps:.1f}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Write frame
            writer.write(annotated_frame)
            frame_count += 1
            
            # Progress update
            if frame_count % 30 == 0:  # Every 30 frames
                elapsed = time.time() - start_time
                fps_avg = frame_count / elapsed
                if total_frames > 0:
                    progress = (frame_count / total_frames) * 100
                    eta = (total_frames - frame_count) / fps_avg
                    print(f"   Frame {frame_count}/{total_frames} ({progress:.1f}%) - "
                          f"{fps_avg:.1f} FPS - ETA: {eta:.1f}s")
                else:
                    print(f"   Frame {frame_count} - {fps_avg:.1f} FPS - {elapsed:.1f}s elapsed")
                    
    except KeyboardInterrupt:
        print("\n⏹️  Processing interrupted by user")
    
    finally:
        cap.release()
        writer.release()
        
        # Final summary
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0
        
        print(f"\n✅ Processing Complete!")
        print(f"   Processed: {frame_count} frames in {total_time:.1f}s")
        print(f"   Average FPS: {avg_fps:.1f}")
        print(f"   Output saved: {args.output} ({Path(args.output).stat().st_size / (1024*1024):.1f} MB)")
        print()
        
        print(f"📊 Detection Summary:")
        if has_helmet_model:
            print(f"   ✅ People with helmets: {total_detections['people_with_helmets']}")
            print(f"   ❌ People without helmets: {total_detections['people_without_helmets']}")
            print(f"   ⚠️  Loose helmets: {total_detections['loose_helmets']}")
            
            total_people = total_detections['people_with_helmets'] + total_detections['people_without_helmets']
            if total_people > 0:
                compliance_rate = total_detections['people_with_helmets'] / total_people
                print(f"   🎯 Overall compliance: {compliance_rate*100:.1f}%")
        else:
            print(f"   👤 People detected: {total_detections['people_with_helmets'] + total_detections['people_without_helmets']}")
            print(f"   ⚽ Sports balls (likely helmets): {total_detections['sports_balls']}")
            print(f"   ℹ️  Using COCO demo logic - get helmet model for accurate results")

def analyze_safety_compliance(results, class_names, has_helmet_model):
    """Analyze safety compliance from detection results"""
    
    detections = {
        'people_with_helmets': 0,
        'people_without_helmets': 0,
        'loose_helmets': 0,
        'sports_balls': 0
    }
    
    if results.boxes is not None:
        for box in results.boxes:
            class_id = int(box.cls[0])
            class_name = class_names[class_id].lower()
            confidence = float(box.conf[0])
            
            if confidence < 0.5:
                continue
            
            if has_helmet_model:
                # Real helmet model
                if 'person_with_helmet' in class_name or 'person-with-helmet' in class_name:
                    detections['people_with_helmets'] += 1
                elif 'person_without_helmet' in class_name or 'person-without-helmet' in class_name:
                    detections['people_without_helmets'] += 1
                elif 'person' in class_name and 'helmet' not in class_name:
                    detections['people_without_helmets'] += 1  # Assume non-compliant
                elif 'helmet' in class_name and 'person' not in class_name:
                    detections['loose_helmets'] += 1
            else:
                # COCO model demo
                if 'person' in class_name:
                    # Demo: 70% compliance rate
                    import random
                    random.seed(int(box.xyxy[0][0]) + int(box.xyxy[0][1]))
                    if random.random() > 0.3:
                        detections['people_with_helmets'] += 1
                    else:
                        detections['people_without_helmets'] += 1
                elif 'sports ball' in class_name:
                    detections['sports_balls'] += 1
                    detections['loose_helmets'] += 1
    
    # Calculate compliance rate
    total_people = detections['people_with_helmets'] + detections['people_without_helmets']
    compliance_rate = detections['people_with_helmets'] / total_people if total_people > 0 else 0
    
    return {
        'detections': detections,
        'compliance_rate': compliance_rate,
        'is_compliant': compliance_rate == 1.0,
        'has_violations': detections['people_without_helmets'] > 0
    }

def add_compliance_overlay(frame, compliance_status, has_helmet_model):
    """Add safety compliance information to frame"""
    
    h, w = frame.shape[:2]
    
    # Semi-transparent overlay
    overlay = frame.copy()
    overlay_height = 160 if has_helmet_model else 180
    cv2.rectangle(overlay, (10, h-overlay_height), (500, h-10), (0, 0, 0), -1)
    frame = cv2.addWeighted(frame, 0.75, overlay, 0.25, 0)
    
    # Title
    model_type = "HELMET MODEL" if has_helmet_model else "COCO DEMO"
    cv2.putText(frame, f"Safety Analysis ({model_type})", 
               (20, h-overlay_height+25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Compliance rate
    compliance_rate = compliance_status['compliance_rate']
    color = (0, 255, 0) if compliance_status['is_compliant'] else (0, 0, 255)
    cv2.putText(frame, f"Compliance: {compliance_rate*100:.1f}%", 
               (20, h-overlay_height+55), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    
    # Detection counts
    detections = compliance_status['detections']
    y_offset = h-overlay_height+85
    
    cv2.putText(frame, f"✓ With Helmets: {detections['people_with_helmets']}", 
               (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    cv2.putText(frame, f"✗ Without Helmets: {detections['people_without_helmets']}", 
               (20, y_offset+25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
    cv2.putText(frame, f"⚠ Loose Helmets: {detections['loose_helmets']}", 
               (20, y_offset+50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    
    if not has_helmet_model and detections.get('sports_balls', 0) > 0:
        cv2.putText(frame, f"⚽ Sports Balls: {detections['sports_balls']} (likely helmets)", 
                   (20, y_offset+75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)
        cv2.putText(frame, "Get helmet model for accurate detection", 
                   (20, y_offset+100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)

if __name__ == "__main__":
    main()
