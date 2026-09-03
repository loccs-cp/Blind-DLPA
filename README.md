# Blind-DLPA: An End-to-End Profiled Framework for Blind Side-Channel Analysis

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Tested-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the public implementation accompanying the manuscript **"Blind-DLPA: An End-to-End Profiled Framework for Blind Side-Channel Analysis."**

## 📖 Overview

Blind-DLPA considers a **profiled blind side-channel analysis** setting. The attacker uses labeled measurements acquired from a profiling device with known inputs and keys to train the leakage model, but observes only leakage traces from the target device during key recovery. The plaintexts, ciphertexts, and other input-dependent metadata associated with the target traces are unavailable.

The framework processes complete trace inputs with a multi-task neural network and estimates soft Hamming-weight posteriors for an input variable and a key-dependent intermediate variable. These posteriors are combined with candidate-specific theoretical joint distributions to rank the key hypotheses. This design avoids explicit Point-of-Interest (PoI) selection and the parameterized Gaussian label-error model used by several earlier BSCA methods.

The public scripts reproduce the successful-key-recovery evaluations on unprotected AES, 16-bit Kyber, desynchronized AES, and masked AES. The manuscript also uses Ascon as a diagnostic boundary case. It shows that distinct key hypotheses can induce identical theoretical Hamming-weight joint distributions, which prevents unique key recovery under that representation.


### ✨ Key Contributions

- **End-to-end profiled BSCA without explicit PoI selection.** We cast profiled BSCA as a multi-task learning problem and solve it with a single network that pairs a shared feature extractor with two classification heads, trained directly on raw traces so that the samples relevant to each variable are located by the network rather than selected beforehand. The learned representation can therefore absorb time shifts and recombine the shares of protected implementations internally.
- **Neural-driven maximum-likelihood criterion.** We combine the two neural posterior distributions with candidate-specific theoretical joint distributions. This scoring procedure preserves the maximum-likelihood principle while avoiding a manually tuned Gaussian model for Hamming-weight estimation errors.
- **Blind key recovery on desynchronized and masked AES.** We evaluate the framework on a desynchronized AES implementation and the masked ASCAD dataset. To the best of our knowledge, the ASCAD experiment provides the first reported profiled blind key recovery on this dataset and reaches a guessing entropy of zero with 39 attack traces without manual PoI selection or mask-value supervision.
- **Identifiability limitation of the Ascon Hamming-weight joint-distribution model.** By revisiting the Hamming-weight joint-distribution model adopted in prior Ascon work, we identify previously overlooked candidate-key collisions in which distinct hypotheses induce identical theoretical distributions. This result establishes that no distinguisher relying solely on this model can uniquely recover the key, irrespective of how accurately the empirical distribution is estimated.

## 📁 Project Structure

The codebase is highly modular and entirely self-contained:
```text
.
├── core/
│   ├── __init__.py
│   ├── utils.py          # Cryptographic components, data loaders, and MLE engines
│   ├── models.py         # MTL-MLP, MTL-CNN, and Kyber-MLP architectures
│   └── trainer.py        # Shared training engine with joint CCE loss
├── attack_aes.py         # Unprotected AES evaluation
├── attack_desync.py      # Desynchronized AES evaluation
├── attack_kyber.py       # 16-bit Kyber evaluation
├── attack_masked.py      # Masked AES evaluation on ASCAD
└── data/                 # Local datasets; not included in this repository
```
## 📊 Datasets
The datasets are not included in this repository because of their size. They can be obtained from the following sources.

- **Unprotected AES, Kyber, and Ascon:** Download the datasets from this [Zenodo record](https://zenodo.org/records/15614359). 
- **ASCAD:** Download the ASCAD v1 dataset using the instructions in the official [ANSSI-FR/ASCAD repository](https://github.com/ANSSI-FR/ASCAD/tree/master/ATMEGA_AES_v1). 
## ⚙️ Usage
You can execute the evaluation scripts directly from the root directory. 
```bash
# Unprotected AES
python attack_aes.py

# Desynchronized AES using the CNN model
python attack_desync.py

# 16-bit Kyber
python attack_kyber.py

# Masked AES on ASCAD
python attack_masked.py
```
