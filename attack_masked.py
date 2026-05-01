import os
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from core.utils import load_and_resample_ascad, compute_unmasked_theoretical_model, attack_soft_label_mle_gpu, NTGE_fn
from core.models import MultiTask_SCA_MLP
from core.trainer import train_mtl_model

if __name__ == '__main__':
    dataset = 'ASCAD_Masked_Resampled'
    target_byte, mask_byte = 2, 0 
    
    train_size, val_size, nb_traces_attack = 35000, 5000, 20000
    total_traces = train_size + val_size + nb_traces_attack

    epochs, batch_size, learning_rate = 80, 256, 5e-4
    window_size, overlap = 80, 0.5

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    raw_trace_path = r'./data/ASCAD/ATMega8515_raw_traces.h5'
    cache_trace_path = f"./data/ASCAD/ASCAD_Resampled_w{window_size}_traces.h5"
    root_results = f"./results/{dataset}/MTL_Implicit_High_Order/"
    os.makedirs(root_results, exist_ok=True)

    print("\n[Step 1] Loading and preprocessing Masked Dataset...")
    traces, p, k, r3 = load_and_resample_ascad(
        raw_trace_path, cache_trace_path, total_traces, target_byte, mask_byte, window=window_size, overlap=overlap
    )

    # Forcing network to perform high-order combination using pure Unmasked Labels
    from core.utils import AES_Sbox, HW_LUT
    y = AES_Sbox[p ^ k]
    P_hw = HW_LUT[p]
    Y_hw = HW_LUT[y]
    correct_key = k[-1]

    train_traces = traces[:train_size]
    traces = (traces - np.mean(train_traces, axis=0)) / (np.std(train_traces, axis=0) + 1e-8)

    X_train, Y_train, P_train = traces[:train_size], Y_hw[:train_size], P_hw[:train_size]
    X_val, Y_val, P_val = traces[train_size:train_size+val_size], Y_hw[train_size:train_size+val_size], P_hw[train_size:train_size+val_size]
    X_test = traces[train_size+val_size:train_size+val_size+nb_traces_attack]

    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(P_train, dtype=torch.long), torch.tensor(Y_train, dtype=torch.long))
    val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(P_val, dtype=torch.long), torch.tensor(Y_val, dtype=torch.long))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    theoretical_histogram = compute_unmasked_theoretical_model()

    print("\n[Step 3] Training High-Order Multi-Task MLP on Full Resampled Waveforms...")
    mtl_model = MultiTask_SCA_MLP(trace_length=X_train.shape[1], num_classes=9).to(device)
    optimizer = optim.Adam(mtl_model.parameters(), lr=learning_rate, weight_decay=1e-5)
    mtl_model = train_mtl_model(mtl_model, train_loader, val_loader, optimizer, epochs, device)

    print("\n[Step 4] Extracting Soft Label Predictions...")
    mtl_model.eval()
    
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    test_loader = DataLoader(X_test_t, batch_size=512, shuffle=False)

    all_probs_p, all_probs_y = [], []
    with torch.no_grad():
        for batch in test_loader:
            out_m, out_y = mtl_model(batch.to(device))
            all_probs_p.append(torch.softmax(out_m, dim=1).cpu())
            all_probs_y.append(torch.softmax(out_y, dim=1).cpu())

    probs_p = torch.cat(all_probs_p, dim=0).to(device)
    probs_y = torch.cat(all_probs_y, dim=0).to(device)

    print("\n[Step 5] Executing Unmasked MLE...")
    ge_soft = np.zeros(nb_traces_attack)

    for i in range(100):
        idx_trace = np.arange(nb_traces_attack)
        np.random.shuffle(idx_trace)
        
        batch_prob_p = probs_p[idx_trace, :]
        batch_prob_y = probs_y[idx_trace, :]
        
        mle_soft = attack_soft_label_mle_gpu(batch_prob_p, batch_prob_y, theoretical_histogram)
        
        for j in range(nb_traces_attack):
            ge_soft[j] += np.where(np.argsort(mle_soft[:, j])[::-1] == correct_key)[0][0]

    ge_soft /= 100
    
    print(f"\nMTL-MLP High-Order Attack (Key={hex(correct_key)})")
    print(f"Soft Label NTGE: {NTGE_fn(ge_soft)}")