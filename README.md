# Corrosion Pixel Classifier

Production-grade, end-to-end repository for pixel-wise corrosion classification from color-only training data.

## Overview

This project classifies each pixel in an image into 5 corrosion classes based solely on color features:
- **H**: Healthy
- **C1**: Early corrosion
- **C2**: Moderate corrosion  
- **C3**: Severe corrosion
- **C4**: Very severe corrosion

The system uses a fully connected feedforward neural network with the following architecture:
- **Input**: 7-dimensional color vector (L, a, b, H, S, V, delta)
- **Hidden Layers**: 64 → 32 → 16 neurons (pyramid/funnel structure)
- **Output**: 5-class softmax probability distribution

## Repository Structure

```
corrosion-classifier/
├── matlab/                     # MATLAB implementation
│   ├── train_model.m          # Training script
│   ├── predict_image.m        # Image inference
│   └── onnx_inference.py      # ONNX helper for MATLAB
├── scripts/                    # Python implementation
│   ├── train_model.py         # Training with ONNX export
│   └── infer_image.py         # Image inference
├── csharp/                     # .NET C# implementation
│   └── CorrosionMasker/
│       ├── CorrosionMasker.csproj
│       └── Program.cs
├── configs/
│   └── config.yaml            # Hyperparameters and settings
├── tests/                      # Unit and integration tests
│   ├── test_preprocessing.py
│   └── test_onnx_parity.py
├── data/                       # Place training data here
└── README.md
```

## Requirements

### Python (Training & Inference)
```bash
pip install torch numpy pandas scikit-learn matplotlib pillow scikit-image
pip install onnx onnxruntime
# Optional: for quantization
pip install onnxruntime-tools
```

### MATLAB (Alternative Training)
- MATLAB R2021a or later
- Deep Learning Toolbox
- Statistics and Machine Learning Toolbox

### C# (.NET Inference)
- .NET 8.0 SDK or later
- NuGet packages (auto-restored):
  - Microsoft.ML.OnnxRuntime
  - OpenCvSharp4
  - System.CommandLine

## Quick Start

### 1. Install Dependencies

```bash
# Python environment
pip install torch numpy pandas scikit-learn matplotlib pillow scikit-image onnx onnxruntime

# Build C# project
cd csharp/CorrosionMasker
dotnet restore
dotnet build
```

### 2. Prepare Training Data

Create a CSV file with columns: `L, a, b, H, S, V, delta, label`

Example (`data/training_data.csv`):
```csv
L,a,b,H,S,V,delta,label
50.5,10.2,-5.3,120.0,45.0,60.0,11.8,C1
75.0,-2.1,3.5,180.0,20.0,80.0,4.1,H
...
```

Labels can be: `H`, `C1`, `C2`, `C3`, `C4` (or numeric 1-5)

### 3. Train Model

**Python (Recommended):**
```bash
python scripts/train_model.py \
    --data data/training_data.csv \
    --output runs/my_experiment \
    --config configs/config.yaml
```

**MATLAB:**
```matlab
addpath('matlab');
train_model('data/training_data.csv', 'runs/my_experiment');
```

### 4. Export ONNX (Automatic with Python training)

The Python training script automatically exports:
- `model.onnx` - Standard ONNX model
- `model_quantized.onnx` - Quantized for faster CPU inference

For MATLAB, ONNX export is handled within `train_model.m`.

### 5. Run Inference

**Python:**
```bash
python scripts/infer_image.py \
    --model runs/my_experiment/models/model.onnx \
    --image path/to/image.png \
    --out output/results
```

**C#:**
```bash
dotnet run --project csharp/CorrosionMasker -- \
    --model runs/my_experiment/models/model.onnx \
    --image path/to/image.png \
    --out output/results
```

**With benchmark mode:**
```bash
dotnet run --project csharp/CorrosionMasker -- \
    --model model.onnx \
    --image large_image.png \
    --out output \
    --benchmark true
```

**MATLAB:**
```matlab
predict_image('path/to/image.png', ...
    'runs/my_experiment/models/model.onnx', ...
    'output/results');
```

## Output Files

After inference, the following files are generated:

| File | Description |
|------|-------------|
| `mask.png` | Grayscale mask where pixel value = class index (0-4) |
| `overlay.png` | Original image blended with color-coded predictions |
| `stats.json` | JSON with pixel counts and percentages per class |

### Color Legend

| Class | Color | RGB Value |
|-------|-------|-----------|
| H (Healthy) | Green | (0, 255, 0) |
| C1 | Yellow | (255, 255, 0) |
| C2 | Orange | (255, 165, 0) |
| C3 | Red | (255, 0, 0) |
| C4 | Dark Red | (139, 0, 0) |

### Stats JSON Format

```json
{
  "H": {"count": 50000, "percentage": 0.50},
  "C1": {"count": 25000, "percentage": 0.25},
  "C2": {"count": 15000, "percentage": 0.15},
  "C3": {"count": 8000, "percentage": 0.08},
  "C4": {"count": 2000, "percentage": 0.02}
}
```

## Configuration

Edit `configs/config.yaml` to customize:

```yaml
seed: 42                    # Random seed for reproducibility
max_epochs: 100             # Maximum training epochs
batch_size: 64              # Training batch size
learning_rate: 0.001        # Adam learning rate
patience: 10                # Early stopping patience
hidden_layers: [64, 32, 16] # Network architecture
dropout_rate: 0.15          # Dropout probability
```

## Testing

### Preprocessing Consistency Test
```bash
python tests/test_preprocessing.py
```

### ONNX Parity Test
```bash
python tests/test_onnx_parity.py --model runs/my_experiment/models/model.onnx
```

### Full Test Suite
```bash
python -m pytest tests/ -v
```

## Command Reference

| Command | Description |
|---------|-------------|
| `python scripts/train_model.py --data DATA --output OUT` | Train model |
| `python scripts/infer_image.py --model MODEL --image IMG --out OUT` | Python inference |
| `dotnet run --project csharp/CorrosionMasker -- --model M --image I --out O` | C# inference |
| `matlab -batch "train_model('data.csv', 'output')"` | MATLAB training |
| `python tests/test_preprocessing.py` | Run preprocessing tests |
| `python tests/test_onnx_parity.py --model M` | Run ONNX parity tests |

## Model Architecture Details

```
Input (7) → Dense(64) + ReLU + Dropout(0.15) 
         → Dense(32) + ReLU + Dropout(0.15) 
         → Dense(16) + ReLU 
         → Dense(5) + Softmax
```

### Feature Normalization

All features are normalized to [0, 1] using these ranges:

| Feature | Range | Normalization |
|---------|-------|---------------|
| L | 0-100 | L/100 |
| a | -128 to 127 | (a+128)/255 |
| b | -128 to 127 | (b+128)/255 |
| H | 0-360 | H/360 |
| S | 0-100 | S/100 |
| V | 0-100 | V/100 |
| delta | 0-100 | delta/100 |

### Training Features

- **Stratified Split**: 70% train, 15% validation, 15% test
- **Class Weights**: Automatically computed for imbalanced datasets
- **Early Stopping**: Patience of 10 epochs on validation loss
- **Learning Rate Scheduling**: ReduceLROnPlateau with factor 0.5
- **He Initialization**: Kaiming normal for ReLU activations

## Performance Benchmarks

Typical performance on modern CPU (Intel i7):

| Image Size | Inference Time | Throughput |
|------------|----------------|------------|
| 640×480 | ~50ms | ~6 MP/s |
| 1920×1080 | ~200ms | ~10 MP/s |
| 4000×3000 | ~1.5s | ~8 MP/s |

Use `--benchmark true` flag for detailed timing.

## Troubleshooting

### ONNX Export Failed (MATLAB)
If MATLAB ONNX export fails, use the Python training script which has more reliable ONNX support.

### Class Imbalance Warning
The system automatically computes class weights. For severe imbalance, consider oversampling minority classes in your training data.

### Memory Issues During Inference
Reduce batch size with `--batch-size 5000` (default: 10000).

### Color Space Conversion Differences
OpenCV uses BGR order while PIL/skimage use RGB. The C# code handles this correctly using OpenCvSharp's BGR2Lab/HSV conversions.

## License

MIT License
