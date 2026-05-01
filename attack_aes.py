import os
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

from core.utils import load_chipwhisperer_blind, AES_Hypothetical_Distribution_Model, attack_soft_label_mle_gpu, NTGE_fn
from core.models import MultiTask_SCA_MLP
from core.trainer import train_mtl_model

if __name__ == '__main__':
    # Configuration
    dataset = 'Chipwhisperer'
    byte, noise_std = 0, 0
    nb_traces_training, val_size, nb_traces_attack = 8000, 500, 1700
    nb_attacks = 100
    epochs, batch_size, learning_rate = 80, 256, 1e-4
    temperature = 1.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing computations on: {device}")

    # root_data = f"./data/{dataset}/"
    root_data = f"../data/{dataset}/"
    root_results = f"./results/{dataset}/"
    os.makedirs(root_results, exist_ok=True)

    # 1. Data Processing
    print("\n[Step 1] Loading and preprocessing data...")
    X, Y, P, correct_key = load_chipwhisperer_blind(root_data, byte, True, noise_std)
    X = (X - np.mean(X[:nb_traces_training], axis=0)) / (np.std(X[:nb_traces_training], axis=0) + 1e-8)

    X_train_full, Y_train_full, P_train_full = X[:nb_traces_training], Y[:nb_traces_training], P[:nb_traces_training]
    X_test, Y_test, P_test = X[nb_traces_training:], Y[nb_traces_training:], P[nb_traces_training:]

    train_data = TensorDataset(torch.tensor(X_train_full[:-val_size], dtype=torch.float32),
                               torch.tensor(P_train_full[:-val_size], dtype=torch.long),
                               torch.tensor(Y_train_full[:-val_size], dtype=torch.long))
    val_data = TensorDataset(torch.tensor(X_train_full[-val_size:], dtype=torch.float32),
                             torch.tensor(P_train_full[-val_size:], dtype=torch.long),
                             torch.tensor(Y_train_full[-val_size:], dtype=torch.long))
    
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

    # 2. Theoretical Model
    print("\n[Step 2] Computing theoretical histogram...")
    theoretical_histogram = AES_Hypothetical_Distribution_Model(root_results)

    # 3. Model Training
    print("\n[Step 3] Training Multi-Task Network (MLP)...")
    model = MultiTask_SCA_MLP(trace_length=X.shape[1], num_classes=9).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    model = train_mtl_model(model, train_loader, val_loader, optimizer, epochs, device)

    # 4. Soft Label Extraction
    print("\n[Step 4] Extracting Soft Labels...")
    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
        logits_m, logits_y = model(X_test_tensor)
        prob_m = torch.softmax(logits_m / temperature, dim=1)
        prob_y = torch.softmax(logits_y / temperature, dim=1)

    # 5. MLE Attack execution
    print("\n[Step 5] Running MLE Assessment...")
    ge_soft = np.zeros(nb_traces_attack)

    for i in range(nb_attacks):
        idx = np.random.permutation(prob_m.shape[0])[:nb_traces_attack]
        res_soft = attack_soft_label_mle_gpu(prob_m[idx], prob_y[idx], theoretical_histogram)

        for j in range(nb_traces_attack):
            ge_soft[j] += np.where(np.argsort(res_soft[:, j])[::-1] == correct_key)[0][0]

    ge_soft /= nb_attacks
    ntge_soft = NTGE_fn(ge_soft)

    print(f"\nResults Summary (at {nb_traces_attack} traces):")
    print(f"Soft-Label GE: {ge_soft[-1]:.2f} | NTGE: {ntge_soft}")

    # Persistence
    np.save(os.path.join(root_results, "AES_Soft_GE.npy"), ge_soft)