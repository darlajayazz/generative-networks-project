import os
import subprocess

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REAL_IMAGES = os.path.join(PROJECT_ROOT, "data", "elden_ring_128")
FAKE_IMAGES = os.path.join(PROJECT_ROOT, "output", "cgan_fid_samples")

def compute_fid():
    cmd = [
        "python",
        "-m",
        "pytorch_fid",
        REAL_IMAGES,
        FAKE_IMAGES,
        "--device",
        "cpu"
    ]
    subprocess.run(cmd)

if __name__ == "__main__":
    compute_fid()
