# Self-Pruning Neural Network

## Overview
This project implements a neural network that dynamically prunes itself during training using learnable gating parameters.

Each weight is associated with a gate value between 0 and 1. These gates determine whether a connection is active or pruned.

## Key Idea
- Gate ≈ 1 → Active connection  
- Gate ≈ 0 → Pruned connection  

Effective weight:
Weight × Gate

## Loss Function
Total Loss = Classification Loss + λ × Sparsity Loss

Where:
- Classification Loss → CrossEntropy
- Sparsity Loss → L1 norm of gate values

This encourages many gates to move toward zero, effectively pruning the network.

## Implementation
- Custom `PrunableLinear` layer
- Sigmoid-based gating mechanism
- L1 regularization for sparsity
- Dynamic pruning during training

## Results

| Lambda | Accuracy | Sparsity |
|--------|----------|----------|
| 1e-2   | 7.50%    | 50.36%   |

## Output
- Gate distribution plot saved as `gate_distribution.png`

## Note
Due to time and dataset download constraints, synthetic data was used to demonstrate the pruning mechanism.  
The implementation is fully compatible with real datasets such as CIFAR-10.

## How to Run

```bash
pip install -r requirements.txt
python train.py