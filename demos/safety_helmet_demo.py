#!/usr/bin/env python3
"""
Safety Helmet Detection Demo
Shows how to use custom YOLO weights for safety helmet detection

This demonstrates what Spencer's custom helmet detection model would do:
- Detect people wearing safety helmets (compliant)
- Detect people NOT wearing safety helmets (violation)
- Count compliance vs violations
"""

import cv2
import time
from ultralytics import YOLO
import argparse
from collections import defaultdict


def analyze_safety_compliance(results, model):
    """
    Analyze safety helmet compliance from YOLO results
    
    Args:
        results: YOLO detection results
        model: YOLO model (for class names)
    
    Returns:
        dict: Compliance statistics
    """
    stats = {
        'people_with_helmets': 0,
        'people_without_helmets': 0,
        'standalone_helmets': 0,
        'total_people': 0,
        'compliance_rate': 0.0,
        'violations': []
    }
    
    if results[0].boxes is not None:
        classes = results[0].boxes.cls.int().cpu().tolist()
        confidences = results[0].boxes.conf.cpu().tolist()
        boxes = results[0].boxes.xyxy.cpu().tolist()
        
        for i, (cls, conf, box) in enumerate(zip(classes, confidences, boxes)):
            class_name = model.names[cls]
            
            # Mock interpretation of COCO classes for demo
            # In real custom model, you'd have specific helmet classes
            if class_name == 'person':
                stats['total_people'] += 1
                # Mock logic: assume some people have helmets, some don't
                # In reality, custom model would detect this directly
                x1, y1, x2, y2 = box
                center_x = (x1 + x2) / 2
                
                # Mock heuristic for demo (in real model, this would be actual detection)
                if center_x < 640:  # Left side = helmet
                    stats['people_with_helmets'] += 1
                else:  # Right side = no helmet
                    stats['people_without_helmets'] += 1
                    stats['violations'].append({
                        'box': box,
                        'confidence': conf,
                        'type': 'person_without_helmet'
                    })
    
    # Calculate compliance rate
    if stats['total_people'] > 0:
        stats['compliance_rate'] = (stats['people_with_helmets'] / stats['total_people']) * 100
    
    return stats


def draw_safety_annotations(frame, stats):
    """Draw safety compliance information on frame"""
    # Background for text
    cv2.rectangle(frame, (10, 10), (400, 160), (0, 0, 0), -1)
    cv2.rectangle(frame, (10, 10), (400, 160), (255, 255, 255), 2)
    
    # Title
    cv2.putText(frame, "SAFETY HELMET COMPLIANCE", (15, 35), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    # Statistics
    y = 65
    cv2.putText(frame, f"With Helmets: {stats['people_with_helmets']}", (15, y), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    y += 25
    cv2.putText(frame, f"Without Helmets: {stats['people_without_helmets']}", (15, y), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    y += 25
    cv2.putText(frame, f"Compliance Rate: {stats['compliance_rate']:.1f}%", (15, y), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    # Compliance status
    y += 30
    if stats['compliance_rate'] >= 100:
        status_text = "STATUS: COMPLIANT"
        status_color = (0, 255, 0)
    elif stats['compliance_rate'] >= 80:
        status_text = "STATUS: ACCEPTABLE"
        status_color = (0, 255, 255)
    else:
        status_text = "STATUS: VIOLATIONS!"
        status_color = (0, 0, 255)
    
    cv2.putText(frame, status_text, (15, y), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
    
    # Highlight violations with red boxes
    for violation in stats['violations']:
        x1, y1, x2, y2 = [int(coord) for coord in violation['box']]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(frame, "NO HELMET!", (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


def run_safety_helmet_detection(input_path, output_path, model_name="yolov8n.pt"):
    """
    Run safety helmet compliance detection on video
    
    NOTE: This is a DEMO using COCO model with mock logic.
    Spencer's custom model would have actual helmet detection classes:
    - Class 0: person_with_helmet  
    - Class 1: person_without_helmet
    - Class 2: helmet
    """
    
    print("🚀 SAFETY HELMET COMPLIANCE DETECTION")
    print("=" * 50)
    print("⚠️  DEMO MODE: Using COCO model with mock helmet logic")
    print("🎯 Spencer's custom model would have:")
    print("   • person_with_helmet class")
    print("   • person_without_helmet class")
    print("   • helmet class")
    print("=" * 50)
    
    # Load model
    model = YOLO(model_name)
    print(f"✅ Model loaded: {model_name}")
    
    # Open video
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"❌ Error: Could not open {input_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"📹 Processing: {width}x{height}, {fps}fps, {total_frames} frames")
    
    # Setup output video
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Statistics tracking
    frame_count = 0
    total_people = 0
    total_violations = 0
    compliance_history = []
    
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Run YOLO detection
            results = model(frame, verbose=False)
            
            # Draw standard YOLO results
            annotated_frame = results[0].plot()
            
            # Analyze safety compliance (mock logic for demo)
            safety_stats = analyze_safety_compliance(results, model)
            
            # Track overall statistics
            total_people += safety_stats['total_people']
            total_violations += safety_stats['people_without_helmets']
            if safety_stats['total_people'] > 0:
                compliance_history.append(safety_stats['compliance_rate'])
            
            # Draw safety annotations
            draw_safety_annotations(annotated_frame, safety_stats)
            
            # Write frame
            out.write(annotated_frame)
            frame_count += 1
            
            # Progress update
            if frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100
                print(f"📊 Progress: {progress:.1f}% - Frame {frame_count}/{total_frames}")
                if safety_stats['people_without_helmets'] > 0:
                    print(f"⚠️  Violations detected in current frame: {safety_stats['people_without_helmets']}")
    
    except KeyboardInterrupt:
        print("\n⏹️  Processing stopped")
    
    finally:
        cap.release()
        out.release()
    
    # Final statistics
    processing_time = time.time() - start_time
    avg_compliance = sum(compliance_history) / len(compliance_history) if compliance_history else 0
    
    print("\n" + "="*50)
    print("📊 SAFETY COMPLIANCE REPORT")
    print("="*50)
    print(f"📹 Frames processed: {frame_count}")
    print(f"⏱️  Processing time: {processing_time:.2f}s")
    print(f"👥 Total people detected: {total_people}")
    print(f"⚠️  Total violations: {total_violations}")
    print(f"📈 Average compliance rate: {avg_compliance:.1f}%")
    
    if avg_compliance >= 90:
        print("✅ OVERALL STATUS: EXCELLENT COMPLIANCE")
    elif avg_compliance >= 70:
        print("⚠️  OVERALL STATUS: ACCEPTABLE COMPLIANCE")
    else:
        print("❌ OVERALL STATUS: POOR COMPLIANCE - ACTION REQUIRED")
    
    print(f"💾 Output saved: {output_path}")
    print("\n🎯 FOR SPENCER:")
    print("   Replace yolov8n.pt with custom helmet detection weights")
    print("   Custom model should have classes:")
    print("     - person_with_helmet")
    print("     - person_without_helmet") 
    print("     - helmet")
    print("   Then run: python3 safety_helmet_demo.py --input video.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Safety helmet compliance detection")
    parser.add_argument("--input", "-i", required=True, help="Input video file")
    parser.add_argument("--output", "-o", help="Output video file")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model file")
    
    args = parser.parse_args()
    
    if not args.output:
        input_name = args.input.split('/')[-1].split('.')[0]
        args.output = f"safety_compliance_{input_name}.mp4"
    
    run_safety_helmet_detection(args.input, args.output, args.model)
