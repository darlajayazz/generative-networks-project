import os
import torch
import torch.nn as nn
import torchvision.utils as vutils

# ==========================================================
# PATHS
# ==========================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

CHECKPOINT_PATH = os.path.join(
    PROJECT_ROOT, "checkpoints", "gan_ngf96_final.pth"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT, "output", "gan_fid_samples"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================================
# PARAMETERS (must match training)
# ==========================================================

IMAGE_SIZE = 128
NC = 3
NZ = 100
NGF = 96
NUM_IMAGES = 1000 # number of samples for FID computation
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==========================================================
# GENERATOR DEFINITION (same as training)
# ==========================================================

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            nn.ConvTranspose2d(NZ, NGF * 16, 4, 1, 0, bias=False),
            nn.BatchNorm2d(NGF * 16),
            nn.ReLU(True),

            nn.ConvTranspose2d(NGF * 16, NGF * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(NGF * 8),
            nn.ReLU(True),

            nn.ConvTranspose2d(NGF * 8, NGF * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(NGF * 4),
            nn.ReLU(True),

            nn.ConvTranspose2d(NGF * 4, NGF * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(NGF * 2),
            nn.ReLU(True),

            nn.ConvTranspose2d(NGF * 2, NGF, 4, 2, 1, bias=False),
            nn.BatchNorm2d(NGF),
            nn.ReLU(True),

            nn.ConvTranspose2d(NGF, NC, 4, 2, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, x):
        return self.main(x)

# ==========================================================
# LOAD CHECKPOINT
# ==========================================================

checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)

netG = Generator().to(DEVICE)
netG.load_state_dict(checkpoint["generator_state_dict"])
netG.eval()

print("Generator loaded successfully.")

# ==========================================================
# IMAGE GENERATION
# ==========================================================

print(f"Generating {NUM_IMAGES} images...")

with torch.no_grad():
    for i in range(NUM_IMAGES):
        noise = torch.randn(1, NZ, 1, 1, device=DEVICE)
        fake = netG(noise)

        vutils.save_image(
            fake,
            os.path.join(OUTPUT_DIR, f"img_{i:04d}.png"),
            normalize=True
        )

print("Image generation completed.")
