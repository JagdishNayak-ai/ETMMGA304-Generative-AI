# ETMMGA304 — Generative AI and Its Applications

Complete laboratory notebooks, generated visual outputs, documentation, and the capstone project for **ETMMGA304 — Generative AI and Its Applications**, implemented in PyTorch on Google Colab (`cuda`) and maintained in `JagdishNayak-ai/ETMMGA304-Generative-AI`.

## Overview & Course Progression

This repository documents a hands-on progression through core generative deep learning architectures—moving from probabilistic latent-variable models to unconditional adversarial networks, class-conditioned generation, and latent-space interpolation:

1. **Probabilistic Latent Modeling (Lab 1 — VAE):** Uses an encoder–decoder bottleneck with a Kullback–Leibler (KL) divergence regularizer and the reparameterization trick so the latent space is continuous and sampleable, balancing smooth latent structure against softer pixel reconstructions.
2. **Unconditional Dense Adversarial Generation (Lab 2 — MLP GAN):** Frames image synthesis as a min–max game between a **Generator** and a **Discriminator** built from fully connected (`Linear`) layers, tracking discriminator and generator losses across epochs.
3. **Spatial Adversarial Generation (Lab 3 — DCGAN):** Replaces dense upsampling in the generator with strided transposed convolutions (`ConvTranspose2d`) and `BatchNorm2d`, paired with strided `Conv2d` and `LeakyReLU` layers in the discriminator to improve 2D spatial structure.
4. **Class-Conditioned Generation (Lab 4 — cGAN):** Adds label embeddings (`nn.Embedding`) to condition both the generator and discriminator on target categories (`0`–`9`), allowing controlled generation per class.
5. **Latent Space Interpolation & Creative Capstone (Module 5 — Capstone):** Extends conditional generation with linear latent-space interpolation ($\alpha \in [0, 1]$) between two noise vectors within a target class to observe smooth visual transitions.

## Tech Stack, Environment & Workflow

- **Programming & Deep Learning Stack:** Python, PyTorch (`torch`, `torch.nn`, `torch.optim`), Torchvision (`datasets`, `transforms`, `make_grid`), NumPy, Matplotlib
- **Compute & Runtime:** Google Colab with GPU (`cuda`) acceleration, fixed random seeds for reproducibility, and `Adam` optimization (`lr=2e-4`, `betas=(0.5, 0.999)` for GAN runs; `BCEWithLogitsLoss` for adversarial training)
- **Output & Artifact Management:** Notebooks and artifacts are generated inside `lab_outputs` (for Labs 1–4) or `capstone_outputs` (for the Capstone), downloaded locally, and organized into dedicated folders
- **GitHub Push Workflow:** All folders, notebooks, visual outputs, and `README.md` are kept locally during development and pushed in a single batch commit to `JagdishNayak-ai/ETMMGA304-Generative-AI` once the capstone is verified

## Complete Repository Structure

```text
ETMMGA304-Generative-AI/
├── README.md
├── 01-lab-vae-mnist/
│   ├── lab_01_vae_mnist.ipynb
│   ├── vae_reconstructed.png
│   ├── vae_generated.png
│   └── vae_latent.png
├── 02-lab-gen-fashion-mnist/
│   ├── lab_02_gan_fashionmnist.ipynb
│   ├── lab2_gan_training_output.png
│   └── gan_fashion_generated.png
├── 03-lab-dcgan-fashionmnist/
│   ├── lab_03_dcgan_fashionmnist.ipynb
│   └── dcgan_fashion_generated.png
├── 04-lab-cgan-fashionmnist/
│   ├── lab_04_cgan_fashionmnist.ipynb
│   └── cgan_fashion_generated.png
└── 05-capstone-creative-solution/
    ├── capstone_creative_solution.ipynb
    └── capstone_interpolation.png
```
