import os
import torch
import torch.nn as nn
import torchvision.utils as vutils

# =========================================================
# PATHS
# =========================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CHECKPOINT_PATH = os.path.join(PROJECT_ROOT, "checkpoints", "cgan_final.pth")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================================
# PARAMETERS
# =========================================================

IMAGE_SIZE = 128
NZ = 100
NUM_CLASSES = 2
NGF = 96
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_SAMPLES = 64  # 8x8 grid

# Class labels: 0 = character, 1 = environment
# =========================================================
# GENERATOR (same as training)
# =========================================================

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.label_emb = nn.Embedding(NUM_CLASSES, NUM_CLASSES)

        self.net = nn.Sequential(
            nn.ConvTranspose2d(NZ + NUM_CLASSES, NGF * 16, 4, 1, 0, bias=False),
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

            nn.ConvTranspose2d(NGF, 3, 4, 2, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, noise, labels):
        label_input = self.label_emb(labels)
        label_input = label_input.unsqueeze(2).unsqueeze(3)
        gen_input = torch.cat((noise, label_input), dim=1)
        return self.net(gen_input)

# =========================================================
# LOAD MODEL
# =========================================================

netG = Generator().to(DEVICE)
checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
netG.load_state_dict(checkpoint["generator"])
netG.eval()

# =========================================================
# GENERATE CHARACTER IMAGES (label = 0)
# =========================================================

with torch.no_grad():
    noise = torch.randn(NUM_SAMPLES, NZ, 1, 1, device=DEVICE)
    labels = torch.zeros(NUM_SAMPLES, dtype=torch.long, device=DEVICE)
    fake_images = netG(noise, labels)

vutils.save_image(
    fake_images,
    os.path.join(OUTPUT_DIR, "cgan_character_samples.png"),
    nrow=8,
    normalize=True
)

# =========================================================
# GENERATE ENVIRONMENT IMAGES (label = 1)
# =========================================================

with torch.no_grad():
    noise = torch.randn(NUM_SAMPLES, NZ, 1, 1, device=DEVICE)
    labels = torch.ones(NUM_SAMPLES, dtype=torch.long, device=DEVICE)
    fake_images = netG(noise, labels)

vutils.save_image(
    fake_images,
    os.path.join(OUTPUT_DIR, "cgan_environment_samples.png"),
    nrow=8,
    normalize=True
)

print("CGAN class-specific image generation completed.")
