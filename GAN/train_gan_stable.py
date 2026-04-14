import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.utils as vutils
from PIL import Image
import matplotlib.pyplot as plt
G_losses = []
D_losses = []

# ==========================================================
# PATHS (ROBUST)
# ==========================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

DATA_DIR = os.path.join(PROJECT_ROOT, "data", "elden_ring_128")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "gan_ngf96")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================================
# HYPERPARAMETERS
# ==========================================================

IMAGE_SIZE = 128
BATCH_SIZE = 16
NUM_WORKERS = 0
NC = 3
NZ = 100
NGF = 96
NDF = 64
NUM_EPOCHS = 150

LR_G = 0.0002          # Generator learning rate
LR_D = 0.0001          # Discriminator learning rate (slower)

BETA1 = 0.5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

REAL_LABEL = 0.9       # one-sided label smoothing
FAKE_LABEL = 0.0

USE_INSTANCE_NOISE = False
NOISE_STD = 0.05       # used only if enabled

random.seed(42)
torch.manual_seed(42)

# ==========================================================
# DATASET
# ==========================================================

class EldenRingDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.image_files = sorted([
            os.path.join(root_dir, f)
            for f in os.listdir(root_dir)
            if f.lower().endswith((".jpg", ".png", ".jpeg"))
        ])
        self.transform = transform

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img = Image.open(self.image_files[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5),
                         (0.5, 0.5, 0.5))
])

dataset = EldenRingDataset(DATA_DIR, transform)
dataloader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    drop_last=True
)

# ==========================================================
# WEIGHT INIT
# ==========================================================

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

# ==========================================================
# MODELS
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

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(NC, NDF, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(NDF, NDF * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(NDF * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(NDF * 2, NDF * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(NDF * 4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(NDF * 4, NDF * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(NDF * 8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(NDF * 8, NDF * 16, 4, 2, 1, bias=False),
            nn.BatchNorm2d(NDF * 16),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(NDF * 16, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.main(x).view(-1)

netG = Generator().to(DEVICE)
netD = Discriminator().to(DEVICE)
netG.apply(weights_init)
netD.apply(weights_init)

criterion = nn.BCELoss()

optimizerG = optim.Adam(netG.parameters(), lr=LR_G, betas=(BETA1, 0.999))
optimizerD = optim.Adam(netD.parameters(), lr=LR_D, betas=(BETA1, 0.999))

fixed_noise = torch.randn(64, NZ, 1, 1, device=DEVICE)

# ==========================================================
# TRAINING
# ==========================================================

print("Starting stabilized GAN training...")

for epoch in range(NUM_EPOCHS):
    for real_images in dataloader:

        real_images = real_images.to(DEVICE)
        b_size = real_images.size(0)

        if USE_INSTANCE_NOISE:
            real_images += torch.randn_like(real_images) * NOISE_STD

        # ---- Train Discriminator ----
        netD.zero_grad()

        real_labels = torch.full((b_size,), REAL_LABEL, device=DEVICE)
        fake_labels = torch.full((b_size,), FAKE_LABEL, device=DEVICE)

        output_real = netD(real_images)
        loss_real = criterion(output_real, real_labels)

        noise = torch.randn(b_size, NZ, 1, 1, device=DEVICE)
        fake_images = netG(noise)

        output_fake = netD(fake_images.detach())
        loss_fake = criterion(output_fake, fake_labels)

        loss_D = loss_real + loss_fake
        loss_D.backward()
        optimizerD.step()
        D_losses.append(loss_D.item())

        # ---- Train Generator ----
        netG.zero_grad()

        output_fake = netD(fake_images)
        loss_G = criterion(output_fake, real_labels)
        loss_G.backward()
        optimizerG.step()
        G_losses.append(loss_G.item())

    print(f"Epoch [{epoch+1}/{NUM_EPOCHS}]  Loss_D: {loss_D.item():.4f}  Loss_G: {loss_G.item():.4f}")

    if (epoch + 1) % 10 == 0:
        with torch.no_grad():
            fake = netG(fixed_noise).detach().cpu()
        vutils.save_image(
            fake,
            f"{OUTPUT_DIR}/epoch_{epoch+1}.png",
            normalize=True,
            nrow=8
        )

print("Stabilized training finished.")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
checkpoint = {
    "generator_state_dict": netG.state_dict(),
    "discriminator_state_dict": netD.state_dict(),
    "ngf": NGF,
    "ndf": NDF,
    "nz": NZ,
    "image_size": IMAGE_SIZE,
    "epochs": NUM_EPOCHS
}

torch.save(
    checkpoint,
    os.path.join(CHECKPOINT_DIR, "gan_ngf96_final.pth")
)

print("GAN checkpoint saved successfully.")
import numpy as np

LOSS_DIR = os.path.join(PROJECT_ROOT, "output")
os.makedirs(LOSS_DIR, exist_ok=True)

np.save(os.path.join(LOSS_DIR, "gan_D_losses.npy"), np.array(D_losses))
np.save(os.path.join(LOSS_DIR, "gan_G_losses.npy"), np.array(G_losses))

print("Loss values saved.")
