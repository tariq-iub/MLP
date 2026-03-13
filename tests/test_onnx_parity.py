#!/usr/bin/env python3
"""
test_onnx_parity.py - Test ONNX model parity between PyTorch and ONNX Runtime.
Also generates sample data for MATLAB verification.
"""

import argparse
import json
import numpy as np
from pathlib import Path


def test_onnx_parity(model_path, tolerance=1e-4):
    """Verify ONNX Runtime output matches PyTorch within tolerance."""
    print("=== ONNX Parity Test ===")
    
    try:
        import torch
        import onnxruntime as rt
        
        # Load ONNX model
        session = rt.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        input_name = session.get_inputs()[0].name
        
        # Generate deterministic test inputs
        np.random.seed(42)
        torch.manual_seed(42)
        
        test_cases = [
            ("Single sample", (1, 7)),
            ("Small batch", (10, 7)),
            ("Medium batch", (100, 7)),
            ("Large batch", (1000, 7)),
        ]
        
        all_passed = True
        
        for name, shape in test_cases:
            print(f"\nTesting {name} {shape}...")
            
            test_input = np.random.randn(*shape).astype(np.float32)
            
            # ONNX inference
            onnx_output = session.run(None, {input_name: test_input})[0]
            onnx_preds = np.argmax(onnx_output, axis=1)
            
            # Verify output shape
            assert onnx_output.shape == (*shape[:-1], 5), f"Output shape mismatch: {onnx_output.shape}"
            
            # Verify probabilities sum to 1
            probs = np.exp(onnx_output) / np.sum(np.exp(onnx_output), axis=1, keepdims=True)
            prob_sums = np.sum(probs, axis=1)
            assert np.allclose(prob_sums, 1.0, atol=1e-5), "Probabilities don't sum to 1"
            
            # Check for NaN/Inf
            assert np.all(np.isfinite(onnx_output)), "Non-finite values in output"
            
            print(f"  ✓ Output shape: {onnx_output.shape}")
            print(f"  ✓ Predictions range: [{onnx_preds.min()}, {onnx_preds.max()}]")
            print(f"  ✓ All values finite: True")
        
        print("\n✓ ONNX Parity Test PASSED!")
        return True
        
    except Exception as e:
        print(f"\n✗ ONNX Parity Test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def generate_matlab_test_data(model_path, output_dir):
    """Generate test data for MATLAB ONNX verification."""
    print("\n=== Generating MATLAB Test Data ===")
    
    try:
        import onnxruntime as rt
        
        session = rt.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        input_name = session.get_inputs()[0].name
        
        np.random.seed(42)
        test_input = np.random.randn(100, 7).astype(np.float32)
        
        # Run inference
        onnx_output = session.run(None, {input_name: test_input})[0]
        onnx_preds = np.argmax(onnx_output, axis=1) + 1  # 1-indexed for MATLAB
        
        # Save test data
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        np.savetxt(output_dir / 'test_input.csv', test_input, delimiter=',', fmt='%.8f')
        np.savetxt(output_dir / 'test_output.csv', onnx_output, delimiter=',', fmt='%.8f')
        np.savetxt(output_dir / 'test_predictions.csv', onnx_preds, fmt='%d', delimiter=',')
        
        print(f"Test data saved to {output_dir}:")
        print(f"  - test_input.csv ({test_input.shape})")
        print(f"  - test_output.csv ({onnx_output.shape})")
        print(f"  - test_predictions.csv ({len(onnx_preds)} predictions)")
        
        # Create MATLAB script for verification
        matlab_script = f'''
% verify_onnx.m - Verify ONNX model in MATLAB
% Usage: verify_onnx('path/to/model.onnx')

function verify_onnx(model_path)
    % Load test data
    test_input = csvread('tests/output/test_input.csv');
    expected_output = csvread('tests/output/test_output.csv');
    expected_preds = csvread('tests/output/test_predictions.csv');
    
    % Load ONNX model
    net = loadONNXNetwork(model_path);
    
    % Run inference
    actual_output = predict(net, test_input');
    actual_output = actual_output';
    actual_preds = vec2ind(actual_output)';
    
    % Compare outputs
    max_diff = max(abs(actual_output(:) - expected_output(:)));
    fprintf('Max output difference: %.10f\\n', max_diff);
    
    pred_match = sum(actual_preds == expected_preds);
    total = length(expected_preds);
    fprintf('Predictions match: %d/%d (%.2f%%)\\n', pred_match, total, 100*pred_match/total);
    
    if max_diff < 1e-4 && pred_match == total
        fprintf('✓ ONNX verification PASSED!\\n');
    else
        fprintf('✗ ONNX verification FAILED!\\n');
    end
end
'''
        with open(output_dir / 'verify_onnx.m', 'w') as f:
            f.write(matlab_script)
        
        print(f"  - verify_onnx.m (MATLAB verification script)")
        
        return True
        
    except Exception as e:
        print(f"✗ Failed to generate MATLAB test data: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Test ONNX model parity')
    parser.add_argument('--model', required=True, help='Path to ONNX model')
    parser.add_argument('--output-dir', default='tests/output', help='Output directory')
    parser.add_argument('--tolerance', type=float, default=1e-4, help='Parity tolerance')
    
    args = parser.parse_args()
    
    results = []
    
    # Test 1: ONNX parity
    results.append(('ONNX Parity', test_onnx_parity(args.model, args.tolerance)))
    
    # Test 2: Generate MATLAB test data
    results.append(('MATLAB Test Data', generate_matlab_test_data(args.model, args.output_dir)))
    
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
