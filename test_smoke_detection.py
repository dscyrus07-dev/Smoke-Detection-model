"""
Smoke Detection ONNX Model Test Script
Tests the best.onnx model on an input image and saves the result.
"""

import onnxruntime as ort
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os

def preprocess_image(image_path, input_size=(640, 640)):
    """Preprocess image for YOLO-style ONNX model."""
    # Load image
    img = Image.open(image_path).convert('RGB')
    original_size = img.size  # (width, height)
    
    # Resize to model input size
    img_resized = img.resize(input_size, Image.Resampling.BILINEAR)
    
    # Convert to numpy array and normalize
    img_array = np.array(img_resized).astype(np.float32) / 255.0
    
    # Transpose to CHW format (channels, height, width)
    img_array = img_array.transpose(2, 0, 1)
    
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array, img, original_size

def postprocess_detections(outputs, original_size, input_size=(640, 640), conf_threshold=0.25, iou_threshold=0.45):
    """Post-process YOLO model outputs."""
    # YOLO output shape: [1, num_boxes, 5+num_classes] or [1, 5+num_classes, num_boxes]
    predictions = outputs[0]
    
    # Handle different output shapes
    if predictions.shape[1] < predictions.shape[2]:
        predictions = predictions.transpose(0, 2, 1)
    
    predictions = predictions[0]  # Remove batch dimension
    
    detections = []
    scale_x = original_size[0] / input_size[0]
    scale_y = original_size[1] / input_size[1]
    
    for pred in predictions:
        # YOLO format: [x_center, y_center, width, height, conf, class_probs...]
        if len(pred) >= 5:
            x_center, y_center, width, height = pred[:4]
            
            # Get confidence score
            if len(pred) == 5:
                # Single class: objectness score only
                confidence = pred[4]
                class_id = 0
            else:
                # Multiple classes: objectness * class_prob
                objectness = pred[4]
                class_probs = pred[5:]
                class_id = np.argmax(class_probs)
                confidence = objectness * class_probs[class_id]
            
            if confidence > conf_threshold:
                # Convert to corner coordinates
                x1 = (x_center - width / 2) * scale_x
                y1 = (y_center - height / 2) * scale_y
                x2 = (x_center + width / 2) * scale_x
                y2 = (y_center + height / 2) * scale_y
                
                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': float(confidence),
                    'class_id': int(class_id)
                })
    
    # Apply NMS
    if detections:
        detections = apply_nms(detections, iou_threshold)
    
    return detections

def apply_nms(detections, iou_threshold):
    """Apply Non-Maximum Suppression."""
    if not detections:
        return []
    
    # Sort by confidence
    detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
    
    keep = []
    while detections:
        best = detections.pop(0)
        keep.append(best)
        
        detections = [d for d in detections if compute_iou(best['bbox'], d['bbox']) < iou_threshold]
    
    return keep

def compute_iou(box1, box2):
    """Compute IoU between two boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0

def draw_detections(image, detections, class_names=None):
    """Draw detection boxes on the image."""
    draw = ImageDraw.Draw(image)
    
    # Define colors for different classes
    colors = ['#FF0000', '#00FF00', '#0000FF', '#FFFF00', '#FF00FF', '#00FFFF']
    
    if class_names is None:
        class_names = {0: 'smoke', 1: 'fire'}  # Default class names
    
    for det in detections:
        bbox = det['bbox']
        conf = det['confidence']
        class_id = det['class_id']
        
        color = colors[class_id % len(colors)]
        class_name = class_names.get(class_id, f'class_{class_id}')
        
        # Draw bounding box
        x1, y1, x2, y2 = [int(c) for c in bbox]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        
        # Draw label background
        label = f"{class_name}: {conf:.2f}"
        text_bbox = draw.textbbox((x1, y1), label)
        draw.rectangle([text_bbox[0]-2, text_bbox[1]-2, text_bbox[2]+2, text_bbox[3]+2], fill=color)
        draw.text((x1, y1), label, fill='white')
    
    return image

def main():
    # Paths
    model_path = r"c:\Users\admin\Downloads\cyrus\best.onnx"
    image_path = r"c:\Users\admin\Downloads\cyrus\images.jpg"
    output_path = r"c:\Users\admin\Downloads\cyrus\result.jpg"
    
    print("=" * 50)
    print("Smoke Detection ONNX Model Test")
    print("=" * 50)
    
    # Load ONNX model
    print(f"\nLoading model: {model_path}")
    session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    
    # Get model input details
    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape
    print(f"Model input name: {input_name}")
    print(f"Model input shape: {input_shape}")
    
    # Get model output details
    output_names = [o.name for o in session.get_outputs()]
    print(f"Model output names: {output_names}")
    
    # Determine input size from model
    if isinstance(input_shape[2], int) and isinstance(input_shape[3], int):
        input_size = (input_shape[3], input_shape[2])  # (width, height)
    else:
        input_size = (640, 640)  # Default YOLO size
    
    print(f"Using input size: {input_size}")
    
    # Preprocess image
    print(f"\nProcessing image: {image_path}")
    img_array, original_img, original_size = preprocess_image(image_path, input_size)
    print(f"Original image size: {original_size}")
    print(f"Preprocessed shape: {img_array.shape}")
    
    # Run inference
    print("\nRunning inference...")
    outputs = session.run(output_names, {input_name: img_array})
    
    print(f"Output shape: {outputs[0].shape}")
    
    # Post-process detections
    detections = postprocess_detections(outputs, original_size, input_size)
    
    print(f"\nDetections found: {len(detections)}")
    for i, det in enumerate(detections):
        print(f"  Detection {i+1}: class={det['class_id']}, confidence={det['confidence']:.2f}, bbox={[int(c) for c in det['bbox']]}")
    
    # Draw detections on image
    result_img = original_img.copy()
    result_img = draw_detections(result_img, detections)
    
    # Add summary text
    draw = ImageDraw.Draw(result_img)
    summary = f"Smoke Detection | Detections: {len(detections)}"
    draw.rectangle([0, 0, 300, 25], fill='black')
    draw.text((5, 5), summary, fill='white')
    
    # Save result
    result_img.save(output_path, quality=95)
    print(f"\nResult saved to: {output_path}")
    
    print("\n" + "=" * 50)
    print("Test Complete!")
    print("=" * 50)

if __name__ == "__main__":
    main()
