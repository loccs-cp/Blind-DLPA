import os
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from core.utils import load_chipwhisperer_blind, AES_Hypothetical_Distribution_Model, attack_soft_label_mle_gpu, NTGE_fn
from core.models import MultiTask_SCA_CNN
from core.trainer import train_mtl_model

if __name__ == '__main__':
    dataset = 'Chipwhisperer'
    desync_level = 50 
    
    nb_traces_training, val_size, nb_traces_attack = 8000, 500, 1700
    nb_attacks = 100
    epochs, batch_size, learning_rate = 80, 256, 1e-3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    root_data = f"./data/{dataset}/"
    root_results = f"./results/{dataset}/MTL_AES_Desync_Attack/"
    os.makedirs(root_results, exist_ok=True)

    print("\n[Step 1] Loading DESYNCHRONIZED data...")
    X_full, Y_full, P_full, correct_key = load_chipwhisperer_blind(
        root_data, byte=0, sync=False, desync_level=desync_level
    )

    X_full = (X_full - np.mean(X_full[:nb_traces_training], axis=0)) / (np.std(X_full[:nb_traces_training], axis=0) + 1e-8)

    X_train = X_full[:nb_traces_training]
    Y_train = Y_full[:nb_traces_training]
    P_train = P_full[:nb_traces_training]

    X_test = X_full[nb_traces_training:nb_traces_training+nb_traces_attack]

    # CNN requires dimension injection
    train_ds = TensorDataset(torch.tensor(X_train[:-val_size], dtype=torch.float32).unsqueeze(1),
                             torch.tensor(P_train[:-val_size], dtype=torch.long),
                             torch.tensor(Y_train[:-val_size], dtype=torch.long))
    val_ds = TensorDataset(torch.tensor(X_train[-val_size:], dtype=torch.float32).unsqueeze(1),
                           torch.tensor(P_train[-val_size:], dtype=torch.long),
                           torch.tensor(Y_train[-val_size:], dtype=torch.long))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    theoretical_histogram = AES_Hypothetical_Distribution_Model(root_results)

    print("\n[Step 3] Training Translation-Invariant CNN Network...")
    model = MultiTask_SCA_CNN(trace_length=X_full.shape[1], num_classes=9).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    model = train_mtl_model(model, train_loader, val_loader, optimizer, epochs, device)

    print("\n[Step 4] Running GPU MLE Attack...")
    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1).to(device)
        logits_m, logits_y = model(X_test_tensor)
        prob_m = torch.softmax(logits_m, dim=1)
        prob_y = torch.softmax(logits_y, dim=1)

    ge_soft = np.zeros(nb_traces_attack)
    for i in range(nb_attacks):
        idx = np.random.permutation(prob_m.shape[0])[:nb_traces_attack]
        res_soft = attack_soft_label_mle_gpu(prob_m[idx], prob_y[idx], theoretical_histogram)

        for j in range(nb_traces_attack):
            ge_soft[j] += np.where(np.argsort(res_soft[:, j])[::-1] == correct_key)[0][0]

    ge_soft /= nb_attacks
    
    print(f"\nCNN Desync Attack Summary (Key: {correct_key})")
    print(f"Soft-Label NTGE: {NTGE_fn(ge_soft)}")