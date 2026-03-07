# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Setup

```bash
uv venv
source .venv/bin/activate
uv pip install -e .
```

Requires Python 3.10+. Dependencies: `torch>=2.0`, `torchvision>=0.15`, `matplotlib>=3.7`.

## Running

```bash
python flow_matching_mnist.py
```

This trains a model and saves outputs to the current directory:
- `ground_truth_sevens.png` — real MNIST digit 7 samples
- `generated_before_training.png` — samples from random (untrained) model
- `generated_sevens.png` — samples from trained model
- `flow_matching_seven_transformer.pt` — saved model weights

## Architecture

The entire codebase is a single script (`flow_matching_mnist.py`) implementing Flow Matching for unconditional MNIST digit 7 generation.

**Flow Matching core idea**: Learn a velocity field that transports Gaussian noise to the data distribution along straight-line paths:
- Forward path: `x_t = (1 - t) * x_noise + t * x_data`
- Target velocity: `u_t = x_data - x_noise` (constant along path)
- Training loss: MSE between predicted and target velocity
- Generation: Euler integration from `t=0` (noise) to `t=1` (data)

**Two model architectures** are defined (only `TransformerVelocityNet` is used in training):
- `VelocityNet` — simple MLP with time embedding, takes flattened 784-dim image + time scalar
- `TransformerVelocityNet` — patch-based ViT-style encoder; splits 28×28 image into 4×4 patches (49 tokens), adds learnable positional and time embeddings, uses Pre-LN TransformerEncoder, projects tokens back to pixel space

Both models take `(x_t: [B, 784], t: [B, 1])` and return predicted velocity `[B, 784]`.

**Key hyperparameters** (top of file): `EPOCHS=200`, `BATCH_SIZE=256`, `LR=1e-3`, `EULER_STEPS=100`, `d_model=256`, `n_heads=8`, `n_layers=4`.

## TODO (from README)

Add class-conditioning to generate images from specific digit categories.
