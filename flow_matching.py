"""
Class-Conditional Flow Matching Model for MNIST / SVHN
=======================================================

Flow Matching is a generative modeling approach where we learn a velocity field
that transports samples from a simple noise distribution to the data distribution.

Key idea:
  - Define a straight-line path from noise (t=0) to data (t=1):
        x_t = (1 - t) * x_noise + t * x_data
  - The velocity along this path is simply:
        u_t = x_data - x_noise
  - Train a neural network v_theta(x_t, t, label) to predict this velocity.
  - At generation time, start from pure noise and integrate the learned
    velocity field from t=0 to t=1 using small Euler steps.
  - Class conditioning is injected via a learned digit embedding added to
    every patch token alongside the time embedding.

Supports MNIST (1-channel, 28×28) and SVHN (3-channel, 32×32). Set DATASET
at the top of the hyperparameter block to switch between them.
"""

import matplotlib
matplotlib.use("Agg")
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import os

# ─── Hyperparameters ───────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(DEVICE)
BATCH_SIZE = 256
EPOCHS = 200
LR = 1e-3
HIDDEN_DIM = 256
EULER_STEPS = 100  # number of steps for ODE integration during generation
NUM_GENERATE = 64  # how many images to generate

DATASET = "svhn"  # "mnist" or "svhn"

if DATASET == "mnist":
    IMG_CHANNELS, IMG_H, IMG_W = 1, 28, 28
elif DATASET == "svhn":
    IMG_CHANNELS, IMG_H, IMG_W = 3, 32, 32
else:
    raise ValueError(f"Unknown DATASET: {DATASET!r}")

IMG_SIZE = IMG_CHANNELS * IMG_H * IMG_W


# ─── 1. Dataset ────────────────────────────────────────────────────
def get_dataloader():
    transform = transforms.Compose([
        transforms.ToTensor(),  # scales pixels to [0, 1]
    ])
    if DATASET == "mnist":
        dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    else:  # svhn
        dataset = datasets.SVHN(root="./data", split="train", download=True, transform=transform)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)


# ─── 2a. Model: MLP that predicts the velocity field ─────────────
class VelocityNet(nn.Module):
    """
    Takes a noisy image x_t (flattened) and a time scalar t,
    and predicts the velocity v(x_t, t).
    """

    def __init__(self, img_dim=IMG_SIZE, hidden_dim=HIDDEN_DIM):
        super().__init__()
        # We concatenate the flattened image with the time embedding
        # Time is embedded into a small vector for richer representation
        self.time_embed = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.net = nn.Sequential(
            nn.Linear(img_dim + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, img_dim),
        )

    def forward(self, x_t, t):
        """
        x_t: (batch, img_dim)  -- the noisy/interpolated image
        t:   (batch, 1)        -- the time step in [0, 1]
        """
        t_emb = self.time_embed(t)            # (batch, hidden_dim)
        inp = torch.cat([x_t, t_emb], dim=1)  # (batch, img_dim + hidden_dim)
        return self.net(inp)                   # (batch, img_dim)


# ─── 2b. Model: Transformer that predicts the velocity field ──────
class TransformerVelocityNet(nn.Module):
    """
    Class-conditional patch-based Transformer velocity network.
    Splits the image into non-overlapping patch_size×patch_size patches,
    processes them with a Transformer encoder, and reconstructs the velocity
    at each patch location.

    Supports arbitrary channel counts (grayscale or RGB).
    Conditioning: a digit label (0–9) is embedded and added to every token
    alongside the time embedding, giving the model class information.
    """

    def __init__(self, img_h=IMG_H, img_w=IMG_W, in_channels=IMG_CHANNELS,
                 patch_size=4, d_model=256, n_heads=8, n_layers=4, num_classes=10):
        super().__init__()
        assert img_h % patch_size == 0, "img_h must be divisible by patch_size"
        assert img_w % patch_size == 0, "img_w must be divisible by patch_size"
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.img_h = img_h
        self.img_w = img_w
        self.num_patches = (img_h // patch_size) * (img_w // patch_size)
        self.patch_dim = patch_size * patch_size * in_channels  # 16×1=16 or 16×3=48

        # Linear projection from raw patch pixels to model dimension
        self.patch_embed = nn.Linear(self.patch_dim, d_model)

        # Learnable positional embeddings, one per patch
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)

        # Time embedding: project scalar t → d_model, added to every token
        self.time_embed = nn.Sequential(
            nn.Linear(1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # Class embedding: one learned vector per digit (0–9)
        self.class_embed = nn.Embedding(num_classes, d_model)

        # Transformer encoder (Pre-LN for stable training)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.0,
            batch_first=True,
            norm_first=True,   # Pre-LN
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

        # Project each token back to its patch pixels
        self.out_proj = nn.Linear(d_model, self.patch_dim)

    def forward(self, x_t, t, label):
        """
        x_t:   (batch, C*H*W)  -- flattened noisy/interpolated image
        t:     (batch, 1)      -- time step in [0, 1]
        label: (batch,)        -- digit class 0–9
        """
        B = x_t.size(0)
        ps = self.patch_size

        # (B, C*H*W) → (B, C, H, W) → spatial patches
        x = x_t.view(B, self.in_channels, self.img_h, self.img_w)
        x = x.unfold(2, ps, ps).unfold(3, ps, ps)
        # x: (B, C, nph, npw, ps, ps) → (B, nph*npw, C*ps*ps)
        x = x.permute(0, 2, 3, 1, 4, 5).contiguous().view(B, self.num_patches, self.patch_dim)

        # Embed patches to d_model
        x = self.patch_embed(x)          # (B, num_patches, d_model)

        # Add positional embeddings
        x = x + self.pos_embed           # (B, num_patches, d_model)

        # Broadcast time embedding across all patches
        t_emb = self.time_embed(t)       # (B, d_model)
        x = x + t_emb.unsqueeze(1)       # (B, num_patches, d_model)

        # Broadcast class embedding across all patches
        c_emb = self.class_embed(label)  # (B, d_model)
        x = x + c_emb.unsqueeze(1)       # (B, num_patches, d_model)

        # Transformer encoder
        x = self.transformer(x)          # (B, num_patches, d_model)
        x = self.norm(x)

        # Project back to patch pixels and reconstruct spatial layout
        nph = self.img_h // ps
        npw = self.img_w // ps
        x = self.out_proj(x)                                        # (B, nph*npw, C*ps*ps)
        x = x.view(B, nph, npw, self.in_channels, ps, ps)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()               # (B, C, H, W)
        return x.view(B, -1)                                         # (B, C*H*W)


# ─── 3. Training ──────────────────────────────────────────────────
def train():
    dataloader = get_dataloader()
    model = TransformerVelocityNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    print(f"Training on {DEVICE} for {EPOCHS} epochs ({DATASET.upper()}, all 10 digits)...")
    model.train()

    for epoch in range(1, EPOCHS + 1):
        total_loss = 0.0
        num_batches = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}/{EPOCHS}", unit="batch", leave=(epoch == EPOCHS))

        for images, labels in pbar:
            # x1 = real data, flattened to (batch, C*H*W)
            x1 = images.view(images.size(0), -1).to(DEVICE)
            labels = labels.to(DEVICE) % 10  # remap SVHN's label-10 (digit 0) → 0
            batch_size = x1.size(0)

            # x0 = random noise from standard normal
            x0 = torch.randn_like(x1)

            # Sample random time t ~ Uniform(0, 1) for each sample
            t = torch.rand(batch_size, 1, device=DEVICE)

            # ── Build the interpolated sample along the straight path ──
            # x_t = (1 - t) * x0 + t * x1
            x_t = (1 - t) * x0 + t * x1

            # ── The target velocity is the direction of the path ──
            # u_t = x1 - x0  (constant along the straight line)
            target_velocity = x1 - x0

            # ── Predict velocity with our network (class-conditioned) ──
            predicted_velocity = model(x_t, t, labels)

            # ── Loss: mean squared error between predicted and true velocity ──
            loss = nn.functional.mse_loss(predicted_velocity, target_velocity)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix(loss=f"{total_loss / num_batches:.6f}")

        avg_loss = total_loss / num_batches
        print(f"  Epoch {epoch:3d}/{EPOCHS} | Loss: {avg_loss:.6f}")

        # Every 10 epochs: save checkpoint and generate sample images
        if epoch % 10 == 0:
            os.makedirs("checkpoints", exist_ok=True)
            ckpt_path = f"checkpoints/flow_matching_{DATASET}_epoch{epoch}.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": avg_loss,
            }, ckpt_path)
            print(f"  Checkpoint saved to {ckpt_path}")

            # Generate a sample grid (one row per digit)
            model.eval()
            fig, axes = plt.subplots(10, 8, figsize=(8, 10))
            for digit in range(10):
                imgs = generate(model, digit=digit, num_samples=8)
                for j in range(8):
                    arr, cmap = to_display(imgs[j])
                    axes[digit, j].imshow(arr, cmap=cmap)
                    axes[digit, j].axis("off")
                axes[digit, 0].set_ylabel(str(digit), fontsize=10, rotation=0, labelpad=12)
            plt.suptitle(f"Epoch {epoch} — {DATASET.upper()} (Flow Matching)", fontsize=14)
            plt.tight_layout()
            sample_path = f"checkpoints/samples_epoch{epoch}.png"
            plt.savefig(sample_path, dpi=150)
            plt.close()
            print(f"  Samples saved to {sample_path}")
            model.train()

    # Save the final model
    ckpt_name = f"flow_matching_{DATASET}_conditional.pt"
    torch.save(model.state_dict(), ckpt_name)
    print(f"Model saved to {ckpt_name}")
    return model


# ─── 4. Generation (ODE integration via Euler method) ─────────────
@torch.no_grad()
def generate(model, digit, num_samples=NUM_GENERATE, steps=EULER_STEPS):
    """
    Generate images of a specific digit by integrating the learned velocity
    field from t=0 (noise) to t=1 (data) using the Euler method.

    digit: int in [0, 9] — the digit class to generate
    Euler update:  x_{t+dt} = x_t + dt * v_theta(x_t, t, label)
    """
    model.eval()
    dt = 1.0 / steps  # step size

    # Start from pure Gaussian noise
    x = torch.randn(num_samples, IMG_SIZE, device=DEVICE)

    # Fixed class label broadcast across all samples
    label = torch.full((num_samples,), digit, dtype=torch.long, device=DEVICE)

    for step in range(steps):
        t = torch.full((num_samples, 1), step * dt, device=DEVICE)
        velocity = model(x, t, label)
        x = x + dt * velocity  # Euler step

    # Clamp to valid pixel range [0, 1]
    x = x.clamp(0, 1)

    images = x.view(num_samples, IMG_CHANNELS, IMG_H, IMG_W).cpu()
    return images


def to_display(img):
    """Convert a (C, H, W) tensor to a matplotlib-displayable (array, cmap) pair."""
    if img.shape[0] == 1:
        return img[0].numpy(), "gray"
    else:
        return img.permute(1, 2, 0).numpy(), None  # RGB → HWC


def save_grid(images, filename="generated.png", title="Generated (Flow Matching)"):
    """Save a grid of generated images."""
    n = int(images.size(0) ** 0.5)
    fig, axes = plt.subplots(n, n, figsize=(8, 8))
    for i in range(n):
        for j in range(n):
            idx = i * n + j
            arr, cmap = to_display(images[idx])
            axes[i, j].imshow(arr, cmap=cmap)
            axes[i, j].axis("off")
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"Saved generated images to {filename}")


# ─── 5. Main ──────────────────────────────────────────────────────
if __name__ == "__main__":
    # Save a grid of ground truth images (one row per digit)
    print("Saving ground truth images from dataset...")
    _gt_loader = get_dataloader()
    _gt_images, _gt_labels = next(iter(_gt_loader))
    _gt_labels = _gt_labels % 10  # normalize SVHN label 10 → 0
    # Collect 8 examples of each digit for a 10×8 ground-truth grid
    _rows = []
    for d in range(10):
        _mask = (_gt_labels == d).nonzero(as_tuple=True)[0][:8]
        _rows.append(_gt_images[_mask])
    _gt_grid = torch.cat(_rows, dim=0)  # (80, C, H, W)

    _gt_fname = f"ground_truth_{DATASET}.png"
    fig, axes = plt.subplots(10, 8, figsize=(8, 10))
    for i in range(10):
        for j in range(8):
            arr, cmap = to_display(_gt_grid[i * 8 + j])
            axes[i, j].imshow(arr, cmap=cmap)
            axes[i, j].axis("off")
        axes[i, 0].set_ylabel(str(i), fontsize=10, rotation=0, labelpad=12)
    plt.suptitle(f"Ground Truth {DATASET.upper()} (digits 0–9)", fontsize=14)
    plt.tight_layout()
    plt.savefig(_gt_fname, dpi=150)
    plt.close()
    print(f"Saved {_gt_fname}")

    # Train on all digits
    model = train()

    # Generate one grid per digit with the trained model
    _gen_fname = f"generated_{DATASET}.png"
    print(f"\nGenerating images for each digit ({EULER_STEPS} Euler steps)...")
    fig, axes = plt.subplots(10, 8, figsize=(8, 10))
    for digit in range(10):
        images = generate(model, digit=digit, num_samples=8)
        for j in range(8):
            arr, cmap = to_display(images[j])
            axes[digit, j].imshow(arr, cmap=cmap)
            axes[digit, j].axis("off")
        axes[digit, 0].set_ylabel(str(digit), fontsize=10, rotation=0, labelpad=12)
    plt.suptitle(f"Generated {DATASET.upper()} digits 0–9 (Flow Matching)", fontsize=14)
    plt.tight_layout()
    plt.savefig(_gen_fname, dpi=150)
    plt.close()
    print(f"Saved {_gen_fname}")
