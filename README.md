# Flow Matching Play

A simple implementation of [Flow Matching](https://arxiv.org/abs/2210.02747) for MNIST digit generation using PyTorch.

The model learns a velocity field that transports samples from Gaussian noise to the data distribution along straight-line paths, then generates images by integrating the learned field with Euler steps.

## Installation

Requires Python 3.10+.

```bash
uv venv
source .venv/bin/activate
uv pip install -e .
```

## Usage

```bash
python flow_matching_mnist.py
```

This will:
1. Save ground truth digit images from MNIST
2. Generate images with a random (untrained) model
3. Train a patch-based Transformer velocity network for 200 epochs
4. Generate digit images with the trained model

## TODO:

Condition on input to generate images from different categories. 