#!/usr/bin/env python3
"""
train_model.py - Python implementation of corrosion pixel classifier training
Provides identical functionality to MATLAB version with ONNX export.

Usage:
    python train_model.py --data path/to/data.csv --output output_dir [--config configs/config.yaml]
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, 
    confusion_matrix, classification_report
)
from torch.utils.data import DataLoader, TensorDataset
import onnx
import onnxruntime as rt


def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CorrosionMLP(nn.Module):
    """Feedforward neural network for pixel-wise corrosion classification."""
    
    def __init__(self, input_dim=7, hidden_dims=[64, 32, 16], num_classes=5, dropout_rate=0.15):
        super(CorrosionMLP, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        # Remove last dropout before output
        if layers and isinstance(layers[-1], nn.Dropout):
            layers.pop()
        
        layers.append(nn.Linear(prev_dim, num_classes))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights with He initialization
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using He initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x):
        return self.network(x)


def load_config(config_path=None):
    """Load configuration from YAML or use defaults."""
    config = {
        'seed': 42,
        'train_ratio': 0.7,
        'val_ratio': 0.15,
        'test_ratio': 0.15,
        'max_epochs': 100,
        'batch_size': 64,
        'learning_rate': 0.001,
        'patience': 10,
        'hidden_layers': [64, 32, 16],
        'dropout_rate': 0.15,
    }
    
    if config_path and os.path.exists(config_path):
        try:
            import yaml
            with open(config_path, 'r') as f:
                file_config = yaml.safe_load(f)
                if file_config:
                    config.update(file_config)
        except ImportError:
            print("Warning: PyYAML not installed, using default config")
    
    return config


def load_and_preprocess_data(data_path):
    """Load CSV/Parquet data and preprocess features."""
    # Load data
    if data_path.endswith('.parquet'):
        df = pd.read_parquet(data_path)
    else:
        df = pd.read_csv(data_path)
    
    # Validate columns
    required_cols = ['L', 'a', 'b', 'H', 'S', 'V', 'delta', 'label']
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    # Extract features
    feature_cols = ['L', 'a', 'b', 'H', 'S', 'V', 'delta']
    X = df[feature_cols].values.astype(np.float32)
    
    # Normalize features to [0, 1] using dataset min-max
    ranges = {
        'L': (0, 100),
        'a': (-128, 127),
        'b': (-128, 127),
        'H': (0, 360),
        'S': (0, 100),
        'V': (0, 100),
        'delta': (0, 100)
    }
    
    for i, col in enumerate(feature_cols):
        col_min, col_max = X[:, i].min(), X[:, i].max()
        expected_min, expected_max = ranges[col]
        
        if col_min < expected_min - 0.01 or col_max > expected_max + 0.01:
            print(f"Warning: {col} has values outside expected range [{expected_min}, {expected_max}]")
        
        if col_max > col_min:
            X[:, i] = (X[:, i] - col_min) / (col_max - col_min)
        else:
            X[:, i] = 0.5
    
    # Encode labels
    label_map = {'H': 0, 'C1': 1, 'C2': 2, 'C3': 3, 'C4': 4}
    class_names = ['H', 'C1', 'C2', 'C3', 'C4']
    
    if df['label'].dtype == 'object':
        y = df['label'].map(label_map).values
        if y.min() < 0:
            # Custom labels, create mapping
            unique_labels = sorted(df['label'].unique())
            label_map = {l: i for i, l in enumerate(unique_labels)}
            class_names = unique_labels
            y = df['label'].map(label_map).values
    else:
        y = df['label'].values.astype(int) - 1  # Convert to 0-indexed
    
    return X, y, class_names


def compute_class_weights(y, num_classes):
    """Compute class weights for imbalanced datasets."""
    class_counts = np.bincount(y, minlength=num_classes)
    total = len(y)
    weights = total / (num_classes * class_counts + 1e-6)
    weights = weights / weights.mean()
    return torch.FloatTensor(weights)


def stratified_split(X, y, train_ratio, val_ratio, seed):
    """Perform stratified train/val/test split."""
    test_ratio = 1 - train_ratio - val_ratio
    
    # First split: train+val vs test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_ratio, random_state=seed, stratify=y
    )
    
    # Second split: train vs val
    val_ratio_adj = val_ratio / (train_ratio + val_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_ratio_adj, random_state=seed, stratify=y_trainval
    )
    
    return X_train, y_train, X_val, y_val, X_test, y_test


def train_model(X_train, y_train, X_val, y_val, config, device):
    """Train the neural network."""
    model = CorrosionMLP(
        input_dim=7,
        hidden_dims=config['hidden_layers'],
        num_classes=5,
        dropout_rate=config['dropout_rate']
    ).to(device)
    
    # Class weights for loss
    class_weights = compute_class_weights(y_train, 5).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    # Create data loaders
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.LongTensor(y_train)
    )
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    
    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0
    
    for epoch in range(config['max_epochs']):
        # Training
        model.train()
        train_loss = 0.0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(torch.FloatTensor(X_val).to(device))
            val_loss = criterion(val_outputs, torch.LongTensor(y_val).to(device)).item()
            val_preds = val_outputs.argmax(dim=1).cpu().numpy()
            val_acc = accuracy_score(y_val, val_preds)
        
        scheduler.step(val_loss)
        
        print(f"Epoch {epoch+1}/{config['max_epochs']}: "
              f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config['patience']:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model


def evaluate_model(model, X_test, y_test, class_names, device):
    """Evaluate model on test set."""
    model.eval()
    with torch.no_grad():
        outputs = model(torch.FloatTensor(X_test).to(device))
        probabilities = torch.softmax(outputs, dim=1).cpu().numpy()
        predictions = outputs.argmax(dim=1).cpu().numpy()
    
    accuracy = accuracy_score(y_test, predictions)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, predictions, average=None, labels=range(5)
    )
    conf_mat = confusion_matrix(y_test, predictions)
    
    metrics = {
        'accuracy': float(accuracy),
        'macro_f1': float(np.mean(f1)),
        'per_class': {},
        'confusion_matrix': conf_mat.tolist()
    }
    
    for i, name in enumerate(class_names):
        metrics['per_class'][name] = {
            'precision': float(precision[i]),
            'recall': float(recall[i]),
            'f1': float(f1[i]),
            'support': int(support[i])
        }
    
    return predictions, probabilities, metrics


def export_onnx(model, output_path, input_sample):
    """Export model to ONNX format."""
    model.eval()
    
    # Export with dynamic batch axis
    torch.onnx.export(
        model,
        input_sample,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    print(f"ONNX model exported to {output_path}")
    
    # Verify ONNX model
    session = rt.InferenceSession(output_path, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    
    # Test inference
    test_input = np.random.randn(10, 7).astype(np.float32)
    with torch.no_grad():
        torch_output = model(torch.FloatTensor(test_input)).numpy()
    
    onnx_output = session.run(None, {input_name: test_input})[0]
    
    # Check parity
    max_diff = np.max(np.abs(torch_output - onnx_output))
    print(f"ONNX verification - Max difference: {max_diff:.6f}")
    
    if max_diff > 1e-4:
        print("Warning: ONNX output differs from PyTorch!")
    else:
        print("ONNX verification passed!")
    
    return session


def create_quantized_onnx(input_path, output_path):
    """Create quantized ONNX model for faster CPU inference."""
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        
        quantize_dynamic(
            input_path, 
            output_path, 
            weight_type=QuantType.QUInt8
        )
        print(f"Quantized ONNX model saved to {output_path}")
    except ImportError:
        print("Warning: onnxruntime.quantization not available, skipping quantization")


def save_json(path, data):
    """Save data as JSON."""
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description='Train corrosion pixel classifier')
    parser.add_argument('--data', required=True, help='Path to training data (CSV/Parquet)')
    parser.add_argument('--output', required=True, help='Output directory')
    parser.add_argument('--config', default=None, help='Path to config YAML')
    parser.add_argument('--device', default='cpu', help='Device (cpu/cuda)')
    
    args = parser.parse_args()
    
    # Setup
    config = load_config(args.config)
    set_seed(config['seed'])
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = Path(args.output) if args.output else Path('runs') / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'models').mkdir(exist_ok=True)
    (output_dir / 'reports').mkdir(exist_ok=True)
    
    print(f"Output directory: {output_dir}")
    
    # Load data
    print("Loading data...")
    X, y, class_names = load_and_preprocess_data(args.data)
    print(f"Dataset: {len(X)} samples, {len(class_names)} classes")
    
    # Split data
    print("Splitting data...")
    X_train, y_train, X_val, y_val, X_test, y_test = stratified_split(
        X, y, config['train_ratio'], config['val_ratio'], config['seed']
    )
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Train model
    print("Training model...")
    model = train_model(X_train, y_train, X_val, y_val, config, device)
    
    # Evaluate
    print("Evaluating on test set...")
    predictions, probabilities, metrics = evaluate_model(
        model, X_test, y_test, class_names, device
    )
    print(f"Test Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    
    # Save metrics
    metrics['config'] = config
    save_json(output_dir / 'reports' / 'metrics.json', metrics)
    
    # Save confusion matrix
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(metrics['confusion_matrix'], cmap='gray')
    plt.colorbar(im)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('Confusion Matrix')
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    
    # Add text annotations
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(metrics['confusion_matrix'][i][j]),
                   ha='center', va='bottom', color='white')
    
    plt.savefig(output_dir / 'reports' / 'confusion_matrix.png', dpi=150)
    plt.close()
    
    # Export ONNX
    print("Exporting ONNX model...")
    input_sample = torch.randn(1, 7)
    export_onnx(model, output_dir / 'models' / 'model.onnx', input_sample)
    
    # Create quantized version
    create_quantized_onnx(
        output_dir / 'models' / 'model.onnx',
        output_dir / 'models' / 'model_quantized.onnx'
    )
    
    # Save model state dict
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
        'class_names': class_names
    }, output_dir / 'models' / 'model.pth')
    
    print(f"\nTraining complete! All artifacts saved to {output_dir}")


if __name__ == '__main__':
    main()
