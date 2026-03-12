#!/usr/bin/env python3
"""
onnx_inference.py - ONNX inference helper for MATLAB integration
Used by MATLAB to run ONNX model inference in batches.

Usage:
    python onnx_inference.py <model_path> <input_csv> <output_csv>
"""

import sys
import numpy as np
import onnxruntime as rt


def main():
    if len(sys.argv) != 4:
        print("Usage: python onnx_inference.py <model_path> <input_csv> <output_csv>")
        sys.exit(1)
    
    model_path = sys.argv[1]
    input_csv = sys.argv[2]
    output_csv = sys.argv[3]
    
    # Load input features
    features = np.loadtxt(input_csv, delimiter=',').astype(np.float32)
    
    # Ensure correct shape [batch, 7]
    if len(features.shape) == 1:
        features = features.reshape(1, -1)
    
    # Load ONNX model
    session = rt.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    
    # Get input name
    input_name = session.get_inputs()[0].name
    
    # Run inference
    outputs = session.run(None, {input_name: features})
    logits = outputs[0]
    
    # Get predictions (argmax)
    predictions = np.argmax(logits, axis=1) + 1  # 1-indexed
    
    # Save predictions
    np.savetxt(output_csv, predictions, fmt='%d', delimiter=',')


if __name__ == '__main__':
    main()
