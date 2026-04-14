import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as dset
import torchvision.transforms as transforms
import torchvision.utils as vutils
from torch.utils.data import DataLoader
G_losses = []
D_losses = []

# =========================================================
# PATHS
# =========================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# =========================================================
# PARAMETERS
# =========================================================

IMAGE_SIZE = 128
BATCH_SIZE = 16
NZ = 100
NUM_CLASSES = 2
NGF = 64
NDF = 64
NUM_EPOCHS = 150
LR = 0.0002
BETA1 = 0.5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================================================
# DATASET
# =========================================================

transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5),
                         (0.5, 0.5, 0.5))
])

dataset = dset.ImageFolder(root=DATA_DIR, transform=transform)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE,
                        shuffle=True, num_workers=0)

print("Class mapping:", dataset.class_to_idx) # Expected class mapping: {'character': 0, 'environment': 1}

# =========================================================
# GENERATOR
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
# DISCRIMINATOR
# =========================================================

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.label_emb = nn.Embedding(NUM_CLASSES, IMAGE_SIZE * IMAGE_SIZE)

        self.features = nn.Sequential(
            nn.Conv2d(4, NDF, 4, 2, 1, bias=False),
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
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(NDF * 8, 1, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, img, labels):
        label_map = self.label_emb(labels).view(
            labels.size(0), 1, IMAGE_SIZE, IMAGE_SIZE
        )
        d_input = torch.cat((img, label_map), dim=1)
        features = self.features(d_input)
        out = self.classifier(features)
        return out.view(-1)

# =========================================================
# INITIALIZATION
# =========================================================

netG = Generator().to(DEVICE)
netD = Discriminator().to(DEVICE)

criterion = nn.BCELoss()

optimizerG = optim.Adam(netG.parameters(), lr=LR, betas=(BETA1, 0.999))
optimizerD = optim.Adam(netD.parameters(), lr=LR, betas=(BETA1, 0.999))
netG.train()
netD.train()

# =========================================================
# TRAINING LOOP
# =========================================================

print("Starting CGAN training...")

for epoch in range(NUM_EPOCHS):
    for real_imgs, labels in dataloader:
        real_imgs = real_imgs.to(DEVICE)
        labels = labels.to(DEVICE)

        batch_size = real_imgs.size(0)

        real_targets = torch.ones(batch_size, device=DEVICE)
        fake_targets = torch.zeros(batch_size, device=DEVICE)

        # ---------------------
        # Train Discriminator
        # ---------------------
        optimizerD.zero_grad()

        output_real = netD(real_imgs, labels)
        loss_real = criterion(output_real, real_targets)

        noise = torch.randn(batch_size, NZ, 1, 1, device=DEVICE)
        fake_imgs = netG(noise, labels)

        output_fake = netD(fake_imgs.detach(), labels)
        loss_fake = criterion(output_fake, fake_targets)

        loss_D = loss_real + loss_fake
        loss_D.backward()
        optimizerD.step()
        D_losses.append(loss_D.item())

        # ---------------------
        # Train Generator
        # ---------------------
        optimizerG.zero_grad()

        output = netD(fake_imgs, labels)
        loss_G = criterion(output, real_targets)
        loss_G.backward()
        optimizerG.step()
        G_losses.append(loss_G.item())

    print(f"Epoch [{epoch+1}/{NUM_EPOCHS}]  Loss_D: {loss_D.item():.4f}  Loss_G: {loss_G.item():.4f}")

    if (epoch + 1) % 25 == 0:
        with torch.no_grad():
            fixed_noise = torch.randn(8, NZ, 1, 1, device=DEVICE)
            fixed_labels = torch.tensor([0]*4 + [1]*4, device=DEVICE)
            samples = netG(fixed_noise, fixed_labels)
            vutils.save_image(samples,
                              f"{OUTPUT_DIR}/epoch_{epoch+1}.png",
                              normalize=True)
            import numpy as np

np.save(os.path.join(OUTPUT_DIR, "cgan_G_losses.npy"), np.array(G_losses))
np.save(os.path.join(OUTPUT_DIR, "cgan_D_losses.npy"), np.array(D_losses))


# =========================================================
# SAVE CHECKPOINT
# =========================================================

torch.save({
    "generator": netG.state_dict(),
    "discriminator": netD.state_dict()
}, os.path.join(CHECKPOINT_DIR, "cgan_final.pth"))

print("CGAN training finished and checkpoint saved.")
