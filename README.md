# Blind-DLPA: Unleashing the Power of Deep Learning for Blind Side-Channel Analysis

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Tested-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the implementation of the paper: **"Blind-DLPA: Unleashing the Power of Deep Learning for Blind Side-Channel Analysis"**. 

## 📖 Overview

Profiled Side-Channel Analysis (SCA) traditionally relies on a restrictive assumption: the attacker must know the plaintexts or ciphertexts during the attack phase. While Blind Side-Channel Analysis (BSCA) eliminates this data dependency, current methodologies remain severely bottlenecked by their strict reliance on manual Point-of-Interest (PoI) extraction and parameter-sensitive Gaussian error assumptions. Consequently, traditional BSCA largely fails against modern hiding (desynchronization) and random Boolean masking countermeasures.

In this repository, we introduce **Blind-DLPA**, the first end-to-end multi-task deep learning framework for profiled BSCA. By directly ingesting raw, unaligned traces, Blind-DLPA autonomously localizes and models the joint probability distributions of unmasked intermediate variables. This framework not only eliminates the need for manual PoI selection but also natively defeats desynchronized and masked implementations. Furthermore, we introduce an optimized neural-driven maximum likelihood criterion that leverages direct neural probability outputs, bypassing fragile Gaussian assumptions.

### ✨ Key Contributions

* **First Profiled DL-BSCA without PoI Extraction:** Operates directly on full trace sequences, implicitly extracting relevant features and removing the strong assumption of manual PoI selection.
* **Optimized Neural MLE:** Replaces traditional variance-sensitive Gaussian assumptions with a robust, neural-driven maximum likelihood criterion, ensuring highly effective key recovery in noisy environments.
* **End-to-End Attack on Protected Implementations:** Defeats both desynchronization and independent masking countermeasures natively. By exploiting implicit high-order neural unmasking, Blind-DLPA is the **first methodology to achieve successful blind key recovery against the protected ASCAD dataset** (requiring fewer than 100 traces), outperforming state-of-the-art approaches.
* **Comprehensive Evaluation:** Demonstrated strong robustness across diverse cryptographic algorithms, including standard symmetric ciphers (AES), lightweight cryptography (Ascon), and Post-Quantum Cryptography (16-bit Kyber).

## 📁 Project Structure

The codebase is highly modular and entirely self-contained:
```text
.
├── core/
│   ├── __init__.py
│   ├── utils.py          # Cryptographic components, data loaders, and MLE engines
│   ├── models.py         # Architectures for MTL-MLP, MTL-CNN, and Kyber-MLP
│   └── trainer.py        # Shared training engine with Joint CCE loss
│
├── attack_aes.py         # Standard AES evaluation script
├── attack_desync.py      # Desynchronized traces evaluation script
├── attack_kyber.py       # PQC Kyber evaluation script
├── attack_masked.py      # Masked AES (ASCAD) evaluation script
│
└── data/                 # Directory for datasets (.npy, .h5)
```
## 📊 Datasets
Note: Due to file size limits, datasets are not included in this repository. Please download them from their respective official sources or Zenodo links.
## ⚙️ Usage
You can execute the evaluation scripts directly from the root directory. 
```
# Run standard AES evaluation
python attack_aes.py

# Run desynchronized trace evaluation using CNN
python attack_desync.py

# Run Kyber PQC evaluation
python attack_kyber.py

# Run Masked ASCAD evaluation (Includes High-Order Soft-Label MLE)
python attack_masked.py
```
