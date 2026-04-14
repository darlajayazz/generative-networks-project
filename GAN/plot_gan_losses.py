import os
import numpy as np
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

D_losses = np.load(os.path.join(PROJECT_ROOT, "output", "gan_D_losses.npy"))
G_losses = np.load(os.path.join(PROJECT_ROOT, "output", "gan_G_losses.npy"))

plt.figure(figsize=(8, 5))
plt.plot(D_losses, label="Discriminator Loss")
plt.plot(G_losses, label="Generator Loss")
plt.xlabel("Training Iterations")
plt.ylabel("Loss")
plt.title("GAN Training Loss Curves")
plt.legend()
plt.grid(True)

OUTPUT_PATH = os.path.join(PROJECT_ROOT, "output", "gan_loss_plot.png")
plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
plt.close()

print("Loss plot saved to:", OUTPUT_PATH)
