"""
Generate MNIST digits from a trained flow matching model.

Usage:
    python generate.py 7
    python generate.py 3 --num 16 --steps 200 --output my_threes.png
"""

import argparse
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


# ─── Model definition (must match training script) ────────────────
class TransformerVelocityNet(nn.Module):
    def __init__(self, img_size=28, patch_size=4, d_model=256, n_heads=8,
                 n_layers=4, num_classes=10):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.patch_dim = patch_size * patch_size

        self.patch_embed = nn.Linear(self.patch_dim, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)

        self.time_embed = nn.Sequential(
            nn.Linear(1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.class_embed = nn.Embedding(num_classes, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=0.0, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, self.patch_dim)

    def forward(self, x_t, t, label):
        B = x_t.size(0)
        x = x_t.view(B, self.num_patches, self.patch_dim)
        x = self.patch_embed(x) + self.pos_embed
        x = x + self.time_embed(t).unsqueeze(1)
        x = x + self.class_embed(label).unsqueeze(1)
        x = self.norm(self.transformer(x))
        return self.out_proj(x).view(B, -1)


# ─── Generation ───────────────────────────────────────────────────
@torch.no_grad()
def generate(model, digit, num_samples, steps, device):
    model.eval()
    dt = 1.0 / steps
    x = torch.randn(num_samples, 28 * 28, device=device)
    label = torch.full((num_samples,), digit, dtype=torch.long, device=device)

    for step in range(steps):
        t = torch.full((num_samples, 1), step * dt, device=device)
        x = x + dt * model(x, t, label)

    return x.clamp(0, 1).view(num_samples, 1, 28, 28).cpu()


def main():
    parser = argparse.ArgumentParser(description="Generate MNIST digits from a trained flow matching model")
    parser.add_argument("digit", type=int, choices=range(10), help="Digit to generate (0-9)")
    parser.add_argument("--checkpoint", default="flow_matching_conditional.pt", help="Path to .pt checkpoint")
    parser.add_argument("--num", type=int, default=64, help="Number of images to generate")
    parser.add_argument("--steps", type=int, default=100, help="Euler integration steps")
    parser.add_argument("--output", default=None, help="Output filename (default: generated_<digit>.png)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device}")

    model = TransformerVelocityNet().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    print(f"Loaded checkpoint: {args.checkpoint}")

    print(f"Generating {args.num} images of digit {args.digit} ({args.steps} Euler steps)...")
    images = generate(model, args.digit, args.num, args.steps, device)

    n = int(args.num ** 0.5)
    fig, axes = plt.subplots(n, n, figsize=(8, 8))
    for i in range(n):
        for j in range(n):
            axes[i, j].imshow(images[i * n + j, 0], cmap="gray")
            axes[i, j].axis("off")
    plt.suptitle(f"Generated digit {args.digit}", fontsize=16)
    plt.tight_layout()

    out = args.output or f"generated_{args.digit}.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
