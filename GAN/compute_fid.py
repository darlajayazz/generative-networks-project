import os
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

REAL_DIR = os.path.join(PROJECT_ROOT, "data", "elden_ring_128")
FAKE_DIR = os.path.join(PROJECT_ROOT, "output", "gan_fid_samples")

def compute_fid():
    cmd = [
        "python",
        "-m",
        "pytorch_fid",
        REAL_DIR,
        FAKE_DIR,
        "--device",
        "cpu"
    ]
    subprocess.run(cmd)

if __name__ == "__main__":
    compute_fid()
