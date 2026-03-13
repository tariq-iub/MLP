#!/usr/bin/env python3
"""
infer_image.py - Image-to-mask inference using trained ONNX model

Usage:
    python infer_image.py --model model.onnx --image path/to/img.png --out output_dir
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as rt
from PIL import Image


def extract_color_features(img_array):
    """Extract color features from RGB image array."""
    from skimage.color import rgb2lab, rgb2hsv
    
    # Convert to double in [0, 1]
    img_double = img_array.astype(np.float64) / 255.0
    
    # RGB to Lab
    lab = rgb2lab(img_double)
    L = lab[:, :, 0]
    a = lab[:, :, 1]
    b = lab[:, :, 2]
    
    # RGB to HSV
    hsv = rgb2hsv(img_double)
    H = hsv[:, :, 0] * 360  # Convert to degrees
    S = hsv[:, :, 1] * 100  # Convert to percentage
    V = hsv[:, :, 2] * 100  # Convert to percentage
    
    # Compute delta (color difference from neutral gray)
    delta = np.sqrt(a**2 + b**2)
    
    # Normalize all features to [0, 1]
    features = np.zeros((img_array.shape[0] * img_array.shape[1], 7), dtype=np.float32)
    features[:, 0] = (L / 100).ravel()                    # L
    features[:, 1] = ((a + 128) / 255).ravel()            # a normalized
    features[:, 2] = ((b + 128) / 255).ravel()            # b normalized
    features[:, 3] = (H / 360).ravel()                    # H
    features[:, 4] = (S / 100).ravel()                    # S
    features[:, 5] = (V / 100).ravel()                    # V
    features[:, 6] = (delta / 100).ravel()                # delta
    
    return features


def run_inference(features, model_path, batch_size=10000):
    """Run batched ONNX inference."""
    session = rt.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    
    num_samples = features.shape[0]
    predictions = np.zeros(num_samples, dtype=np.int32)
    
    for start_idx in range(0, num_samples, batch_size):
        end_idx = min(start_idx + batch_size, num_samples)
        batch = features[start_idx:end_idx]
        
        outputs = session.run(None, {input_name: batch})
        logits = outputs[0]
        
        batch_preds = np.argmax(logits, axis=1) + 1  # 1-indexed
        predictions[start_idx:end_idx] = batch_preds
        
        print(f"  Processed {end_idx}/{num_samples} pixels\r", end='', flush=True)
    
    print()
    return predictions


def create_overlay(img_array, mask, alpha=0.5):
    """Create overlay visualization with color legend."""
    # Color legend: H=Green, C1=Yellow, C2=Orange, C3=Red, C4=Dark Red
    colors = np.array([
        [0, 255, 0],      # H - Green
        [255, 255, 0],    # C1 - Yellow
        [255, 165, 0],    # C2 - Orange
        [255, 0, 0],      # C3 - Red
        [139, 0, 0]       # C4 - Dark Red
    ], dtype=np.float64)
    
    height, width = mask.shape
    overlay = img_array.astype(np.float64).copy()
    
    for c in range(1, 6):
        class_mask = (mask == c)
        for ch in range(3):
            channel = overlay[:, :, ch]
            channel[class_mask] = (
                (1 - alpha) * channel[class_mask] + 
                alpha * colors[c-1, ch]
            )
            overlay[:, :, ch] = channel
    
    return np.clip(overlay, 0, 255).astype(np.uint8)


def compute_stats(mask):
    """Compute pixel statistics per class."""
    class_names = ['H', 'C1', 'C2', 'C3', 'C4']
    total_pixels = mask.size
    
    stats = {}
    for i, name in enumerate(class_names):
        count = np.sum(mask == (i + 1))
        stats[name] = {
            'count': int(count),
            'percentage': float(100 * count / total_pixels)
        }
    
    return stats


def main():
    parser = argparse.ArgumentParser(description='Infer corrosion mask from image')
    parser.add_argument('--model', required=True, help='Path to ONNX model')
    parser.add_argument('--image', required=True, help='Path to input image')
    parser.add_argument('--out', required=True, help='Output directory')
    parser.add_argument('--batch-size', type=int, default=10000, help='Batch size for inference')
    
    args = parser.parse_args()
    
    # Create output directory
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print("=== Corrosion Pixel Classification Inference ===")
    print(f"Image: {args.image}")
    print(f"Model: {args.model}")
    
    # Load image
    print("Loading image...")
    img = Image.open(args.image).convert('RGB')
    img_array = np.array(img)
    height, width = img_array.shape[:2]
    num_pixels = height * width
    print(f"Image size: {width}x{height} ({num_pixels} pixels)")
    
    # Extract features
    print("Converting to color features...")
    features = extract_color_features(img_array)
    
    # Run inference
    print("Running inference...")
    predictions = run_inference(features, args.model, args.batch_size)
    
    # Reshape to mask
    mask = predictions.reshape(height, width)
    
    # Save outputs
    print("Saving outputs...")
    
    # Save mask (0-indexed for storage)
    mask_uint8 = (mask - 1).astype(np.uint8)
    mask_img = Image.fromarray(mask_uint8, mode='L')
    mask_img.save(out_dir / 'mask.png')
    print(f"Mask saved to {out_dir / 'mask.png'}")
    
    # Save overlay
    overlay = create_overlay(img_array, mask)
    overlay_img = Image.fromarray(overlay)
    overlay_img.save(out_dir / 'overlay.png')
    print(f"Overlay saved to {out_dir / 'overlay.png'}")
    
    # Save statistics
    stats = compute_stats(mask)
    with open(out_dir / 'stats.json', 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"Statistics saved to {out_dir / 'stats.json'}")
    
    # Print summary
    print("\n=== Prediction Summary ===")
    for name in ['H', 'C1', 'C2', 'C3', 'C4']:
        print(f"  {name}: {stats[name]['count']} pixels ({stats[name]['percentage']:.2f}%)")


if __name__ == '__main__':
    main()
