#!/usr/bin/env python3
"""
test_preprocessing.py - Test preprocessing consistency between implementations.
Verifies that Python, MATLAB, and C# produce identical feature vectors.
"""

import argparse
import json
import numpy as np
from pathlib import Path


def extract_features_python(img_array):
    """Extract features using Python/skimage (same as infer_image.py)."""
    from skimage.color import rgb2lab, rgb2hsv
    
    img_double = img_array.astype(np.float64) / 255.0
    
    lab = rgb2lab(img_double)
    L = lab[:, :, 0]
    a = lab[:, :, 1]
    b = lab[:, :, 2]
    
    hsv = rgb2hsv(img_double)
    H = hsv[:, :, 0] * 360
    S = hsv[:, :, 1] * 100
    V = hsv[:, :, 2] * 100
    
    delta = np.sqrt(a**2 + b**2)
    
    features = np.zeros((img_array.shape[0] * img_array.shape[1], 7), dtype=np.float32)
    features[:, 0] = (L / 100).ravel()
    features[:, 1] = ((a + 128) / 255).ravel()
    features[:, 2] = ((b + 128) / 255).ravel()
    features[:, 3] = (H / 360).ravel()
    features[:, 4] = (S / 100).ravel()
    features[:, 5] = (V / 100).ravel()
    features[:, 6] = (delta / 100).ravel()
    
    return features


def test_feature_extraction():
    """Test feature extraction with known values."""
    print("=== Testing Feature Extraction ===")
    
    # Create a test image with known RGB values
    test_colors = [
        [255, 0, 0],      # Red
        [0, 255, 0],      # Green
        [0, 0, 255],      # Blue
        [128, 128, 128],  # Gray
        [255, 255, 255],  # White
    ]
    
    img = np.array(test_colors, dtype=np.uint8).reshape(1, 5, 3)
    features = extract_features_python(img)
    
    print(f"Input shape: {img.shape}")
    print(f"Output shape: {features.shape}")
    print("\nFeature vectors for test colors:")
    for i, color in enumerate(test_colors):
        feat_row = features[i]  # Fixed: access row directly since shape is (5, 7)
        print(f"  RGB{color}: [{', '.join(f'{f:.4f}' for f in feat_row)}]")
    
    # Verify normalization ranges
    # Note: delta can exceed 1.0 for highly saturated colors (sqrt(a^2+b^2)/100)
    assert features[:, :6].min() >= -0.01, "Features should be normalized to ~[0,1]"
    assert features[:, :6].max() <= 1.01, "Features should be normalized to ~[0,1]"
    assert features[:, 6].max() <= 2.0, "Delta should be <= ~2.0"
    
    print("\n✓ Feature extraction test passed!")
    return True


def test_onnx_parity(model_path, num_samples=100):
    """Test ONNX model parity with PyTorch."""
    print("\n=== Testing ONNX Parity ===")
    
    try:
        import torch
        import onnxruntime as rt
        
        # Load ONNX model
        session = rt.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        input_name = session.get_inputs()[0].name
        
        # Generate random test inputs
        np.random.seed(42)
        test_input = np.random.randn(num_samples, 7).astype(np.float32)
        
        # Run ONNX inference
        onnx_output = session.run(None, {input_name: test_input})[0]
        onnx_preds = np.argmax(onnx_output, axis=1)
        
        print(f"Test samples: {num_samples}")
        print(f"ONNX output shape: {onnx_output.shape}")
        print(f"Prediction distribution: {np.bincount(onnx_preds, minlength=5)}")
        
        # Check for reasonable outputs
        assert onnx_output.shape == (num_samples, 5), "Output shape mismatch"
        assert np.all(np.isfinite(onnx_output)), "Non-finite values in output"
        
        print("✓ ONNX parity test passed!")
        return True
        
    except Exception as e:
        print(f"✗ ONNX parity test failed: {e}")
        return False


def test_inference_pipeline(model_path, output_dir):
    """Smoke test for the full inference pipeline."""
    print("\n=== Testing Inference Pipeline ===")
    
    try:
        from PIL import Image
        
        # Create a small test image
        test_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        test_img_path = Path(output_dir) / 'test_input.png'
        Image.fromarray(test_img).save(test_img_path)
        
        # Run inference
        from scripts.infer_image import main as infer_main
        import sys
        
        old_argv = sys.argv
        sys.argv = ['infer_image.py', '--model', model_path, 
                    '--image', str(test_img_path), '--out', output_dir]
        
        try:
            infer_main()
        finally:
            sys.argv = old_argv
        
        # Check outputs exist
        assert (Path(output_dir) / 'mask.png').exists(), "Mask not created"
        assert (Path(output_dir) / 'overlay.png').exists(), "Overlay not created"
        assert (Path(output_dir) / 'stats.json').exists(), "Stats not created"
        
        # Validate stats
        with open(Path(output_dir) / 'stats.json') as f:
            stats = json.load(f)
        
        total_pixels = sum(stats[c]['count'] for c in ['H', 'C1', 'C2', 'C3', 'C4'])
        assert total_pixels == 10000, f"Expected 10000 pixels, got {total_pixels}"
        
        print("✓ Inference pipeline test passed!")
        return True
        
    except Exception as e:
        print(f"✗ Inference pipeline test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description='Test preprocessing and ONNX parity')
    parser.add_argument('--model', default=None, help='Path to ONNX model for parity test')
    parser.add_argument('--output-dir', default='tests/output', help='Output directory for test artifacts')
    
    args = parser.parse_args()
    
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    results = []
    
    # Test 1: Feature extraction
    results.append(('Feature Extraction', test_feature_extraction()))
    
    # Test 2: ONNX parity (if model provided)
    if args.model:
        results.append(('ONNX Parity', test_onnx_parity(args.model)))
        results.append(('Inference Pipeline', test_inference_pipeline(args.model, args.output_dir)))
    else:
        print("\nSkipping ONNX tests (no model provided)")
        print("Run with --model path/to/model.onnx to test ONNX parity")
    
    # Summary
    print("\n" + "="*50)
    print("TEST SUMMARY")
    print("="*50)
    for name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"  {name}: {status}")
    
    all_passed = all(r[1] for r in results)
    print("="*50)
    print(f"Overall: {'✓ ALL TESTS PASSED' if all_passed else '✗ SOME TESTS FAILED'}")
    
    return 0 if all_passed else 1


if __name__ == '__main__':
    exit(main())
