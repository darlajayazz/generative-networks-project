\# Generative Networks Project



This repository contains implementations of:



\- Unconditional GAN (DCGAN-style)

\- Conditional GAN (CGAN)



\## Description

This project investigates generative modeling on a high-variance dataset derived from Elden Ring. The objective is to compare unconditional and conditional generative models in terms of training stability, controllability, and output quality.



\## Dataset

The dataset is not included due to size constraints.



Place dataset in:

data/elden\_ring\_128/



\## Training



cd GAN

python train\_gan.py



cd CGAN

python train\_cgan.py



\## Evaluation



python compute\_fid.py



\## Notes

\- Based on DCGAN architecture (Radford et al., 2015)

\- Includes label smoothing and TTUR

\- Designed for reproducibility (no absolute paths)



\## References

\- Goodfellow et al., 2014

\- Radford et al., 2015

\- Mirza \& Osindero, 2014



All experiments were conducted using PyTorch.

