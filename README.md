# Flow Matching Play

A simple implementation of [Flow Matching](https://arxiv.org/abs/2210.02747) for class-conditional image generation using PyTorch.

The model learns a velocity field that transports samples from Gaussian noise to the data distribution along straight-line paths, then generates images by integrating the learned field with Euler steps. Supports both MNIST and SVHN datasets.

## Installation

Requires Python 3.10+.

```bash
uv venv
source .venv/bin/activate
uv pip install -e .
```

## Usage

```bash
python flow_matching.py
```

This will:
1. Save ground truth digit images from the dataset
2. Train a class-conditional patch-based Transformer velocity network for 200 epochs
3. Save checkpoints and generate sample images every 10 epochs (to `checkpoints/`)
4. Generate a final digit grid with the trained model

To switch between MNIST and SVHN, change the `DATASET` variable at the top of the script.
