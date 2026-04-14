# Generative Networks Project

This repository contains implementations of:

- Unconditional GAN (DCGAN-style)
- Conditional GAN (CGAN)

## Dataset
The models were trained on a curated Elden Ring dataset (128×128 resolution).

Dataset is not included due to size constraints.
Please place dataset in:
data/elden_ring_128/

## Structure
- GAN/ → Unconditional GAN
- CGAN/ → Conditional GAN

## Training

cd GAN/scripts
python train_gan.py

cd CGAN/scripts
python train_cgan.py

## Evaluation

python compute_fid.py

## Notes
- Uses DCGAN architecture
- Includes label smoothing and TTUR
- Outputs include generated samples and loss plots
