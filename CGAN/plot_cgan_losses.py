import os
import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

G_losses = np.load(os.path.join(OUTPUT_DIR, "cgan_G_losses.npy"))
D_losses = np.load(os.path.join(OUTPUT_DIR, "cgan_D_losses.npy"))

plt.figure(figsize=(8, 5))
plt.plot(G_losses, label="Generator Loss")
plt.plot(D_losses, label="Discriminator Loss")
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.savefig(os.path.join(OUTPUT_DIR, "cgan_loss_plot.png"))
plt.close()

print("CGAN loss plot saved.")
