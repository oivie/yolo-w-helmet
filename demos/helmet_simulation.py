#!/usr/bin/env python3
"""
Safety Helmet Detection Simulator
=================================

This simulates what proper helmet detection would look like with a custom model.
It uses the person detections and applies logic to simulate helmet detection.

This is just for DEMONSTRATION - replace with real helmet model when available.
"""

import cv2
import numpy as np
from ultralytics import YOLO
import random
import argparse
import time

def main():
    parser = argparse.ArgumentParser(description='Simulate Safety Helmet Detection')
    parser.add_argument('--source', type=str, default='0', help='Video source')
    parser.add_argument('--save', action='store_true', help='Save output')
    args = parser.parse_args()
    
    # Load standard YOLO model
    model = YOLO('yolov8n.pt')
    
    # Initialize video
    if args.source == '0':
        cap = cv2.VideoCapture(0)
    else:
        cap = cv2.VideoCapture(args.source)
    
    if not cap.isOpened():
        print(f"Error: Could not open {args.source}")
        return
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter('helmet_simulation.mp4', fourcc, fps, (width, height))
    
    print("=== HELMET DETECTION SIMULATION ===")
    print("This shows what proper helmet detection would look like!")
    print("🟢 Green = Person WITH helmet (compliant)")
    print("🔴 Red = Person WITHOUT helmet (violation)")
    print("🟡 Yellow = Loose helmet detected")
    print("Press 'q' to quit\n")
    
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_start = time.time()
            
            # Run standard YOLO detection
            results = model(frame, conf=0.5, verbose=False)
            
            # Simulate helmet detection
            simulated_detections = simulate_helmet_detection(results[0], frame_count)
            
            # Draw simulated results
            annotated_frame = draw_helmet_simulation(frame, simulated_detections)
            
            # Add performance info
            fps_current = 1.0 / (time.time() - frame_start)
            cv2.putText(annotated_frame, f"FPS: {fps_current:.1f} | SIMULATION MODE", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow('Safety Helmet Detection (SIMULATED)', annotated_frame)
            
            if writer:
                writer.write(annotated_frame)
            
            frame_count += 1
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("\nStopped by user")
    
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

def simulate_helmet_detection(results, frame_count):
    """
    Simulate helmet detection based on person detections.
    This creates fake but realistic-looking helmet detection results.
    """
    simulated = []
    
    if results.boxes is not None:
        for i, box in enumerate(results.boxes):
            class_id = int(box.cls[0])
            class_name = results.names[class_id]
            
            if class_name == 'person':
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0])
                
                # Simulate helmet status (randomly but consistently per person)
                person_id = hash((int(x1), int(y1), frame_count // 30)) % 100
                
                if person_id % 3 == 0:  # 33% without helmet
                    helmet_status = 'without_helmet'
                    color = (0, 0, 255)  # Red
                    label = 'Person WITHOUT Helmet'
                elif person_id % 3 == 1:  # 33% with helmet
                    helmet_status = 'with_helmet' 
                    color = (0, 255, 0)  # Green
                    label = 'Person WITH Helmet'
                else:  # 33% mixed detection
                    if random.random() > 0.5:
                        helmet_status = 'with_helmet'
                        color = (0, 255, 0)
                        label = 'Person WITH Helmet'
                    else:
                        helmet_status = 'without_helmet'
                        color = (0, 0, 255)
                        label = 'Person WITHOUT Helmet'
                
                simulated.append({
                    'bbox': (x1, y1, x2, y2),
                    'confidence': confidence,
                    'status': helmet_status,
                    'color': color,
                    'label': label
                })
                
                # Sometimes add a loose helmet detection
                if helmet_status == 'without_helmet' and random.random() > 0.8:
                    helmet_x = x1 + random.randint(-50, 50)
                    helmet_y = y1 - random.randint(20, 60)
                    helmet_w = random.randint(30, 60)
                    helmet_h = random.randint(20, 40)
                    
                    simulated.append({
                        'bbox': (helmet_x, helmet_y, helmet_x + helmet_w, helmet_y + helmet_h),
                        'confidence': 0.7 + random.random() * 0.2,
                        'status': 'loose_helmet',
                        'color': (0, 255, 255),  # Yellow
                        'label': 'Loose Helmet'
                    })
    
    return simulated

def draw_helmet_simulation(frame, detections):
    """Draw simulated helmet detections"""
    
    annotated = frame.copy()
    
    # Count statistics
    with_helmet = sum(1 for d in detections if d['status'] == 'with_helmet')
    without_helmet = sum(1 for d in detections if d['status'] == 'without_helmet')
    loose_helmets = sum(1 for d in detections if d['status'] == 'loose_helmet')
    
    # Draw detections
    for detection in detections:
        x1, y1, x2, y2 = [int(x) for x in detection['bbox']]
        color = detection['color']
        label = detection['label']
        conf = detection['confidence']
        
        # Draw bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        
        # Draw label
        label_text = f"{label} ({conf:.2f})"
        (text_width, text_height), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        
        cv2.rectangle(annotated, (x1, y1 - text_height - 10), 
                     (x1 + text_width, y1), color, -1)
        cv2.putText(annotated, label_text, (x1, y1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    # Add compliance overlay
    total_people = with_helmet + without_helmet
    compliance_rate = with_helmet / total_people if total_people > 0 else 0
    
    h, w = annotated.shape[:2]
    
    # Semi-transparent overlay
    overlay = annotated.copy()
    cv2.rectangle(overlay, (10, h-140), (450, h-10), (0, 0, 0), -1)
    annotated = cv2.addWeighted(annotated, 0.8, overlay, 0.2, 0)
    
    # Compliance status
    compliance_color = (0, 255, 0) if compliance_rate == 1.0 else (0, 0, 255)
    cv2.putText(annotated, f"SAFETY COMPLIANCE: {compliance_rate*100:.1f}%", 
               (20, h-110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, compliance_color, 2)
    
    cv2.putText(annotated, f"✓ With Helmets: {with_helmet}", 
               (20, h-85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    cv2.putText(annotated, f"✗ Without Helmets: {without_helmet}", 
               (20, h-65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
    cv2.putText(annotated, f"⚠ Loose Helmets: {loose_helmets}", 
               (20, h-45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    
    # Warning text
    cv2.putText(annotated, "SIMULATION - Not real helmet detection", 
               (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)
    
    return annotated

if __name__ == "__main__":
    main()
