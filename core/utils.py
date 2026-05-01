import os
import math
import copy
import numpy as np
import scipy.io as spio
import torch
import h5py
from tqdm import tqdm

# Suppress scientific notation to keep output clean
np.set_printoptions(suppress=True)

# ==========================================
# 1. Base Constants and Cryptographic Components
# ==========================================
AES_Sbox = np.array([
    0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5, 0x30, 0x01, 0x67, 0x2B, 0xFE, 0xD7, 0xAB, 0x76,
    0xCA, 0x82, 0xC9, 0x7D, 0xFA, 0x59, 0x47, 0xF0, 0xAD, 0xD4, 0xA2, 0xAF, 0x9C, 0xA4, 0x72, 0xC0,
    0xB7, 0xFD, 0x93, 0x26, 0x36, 0x3F, 0xF7, 0xCC, 0x34, 0xA5, 0xE5, 0xF1, 0x71, 0xD8, 0x31, 0x15,
    0x04, 0xC7, 0x23, 0xC3, 0x18, 0x96, 0x05, 0x9A, 0x07, 0x12, 0x80, 0xE2, 0xEB, 0x27, 0xB2, 0x75,
    0x09, 0x83, 0x2C, 0x1A, 0x1B, 0x6E, 0x5A, 0xA0, 0x52, 0x3B, 0xD6, 0xB3, 0x29, 0xE3, 0x2F, 0x84,
    0x53, 0xD1, 0x00, 0xED, 0x20, 0xFC, 0xB1, 0x5B, 0x6A, 0xCB, 0xBE, 0x39, 0x4A, 0x4C, 0x58, 0xCF,
    0xD0, 0xEF, 0xAA, 0xFB, 0x43, 0x4D, 0x33, 0x85, 0x45, 0xF9, 0x02, 0x7F, 0x50, 0x3C, 0x9F, 0xA8,
    0x51, 0xA3, 0x40, 0x8F, 0x92, 0x9D, 0x38, 0xF5, 0xBC, 0xB6, 0xDA, 0x21, 0x10, 0xFF, 0xF3, 0xD2,
    0xCD, 0x0C, 0x13, 0xEC, 0x5F, 0x97, 0x44, 0x17, 0xC4, 0xA7, 0x7E, 0x3D, 0x64, 0x5D, 0x19, 0x73,
    0x60, 0x81, 0x4F, 0xDC, 0x22, 0x2A, 0x90, 0x88, 0x46, 0xEE, 0xB8, 0x14, 0xDE, 0x5E, 0x0B, 0xDB,
    0xE0, 0x32, 0x3A, 0x0A, 0x49, 0x06, 0x24, 0x5C, 0xC2, 0xD3, 0xAC, 0x62, 0x91, 0x95, 0xE4, 0x79,
    0xE7, 0xC8, 0x37, 0x6D, 0x8D, 0xD5, 0x4E, 0xA9, 0x6C, 0x56, 0xF4, 0xEA, 0x65, 0x7A, 0xAE, 0x08,
    0xBA, 0x78, 0x25, 0x2E, 0x1C, 0xA6, 0xB4, 0xC6, 0xE8, 0xDD, 0x74, 0x1F, 0x4B, 0xBD, 0x8B, 0x8A,
    0x70, 0x3E, 0xB5, 0x66, 0x48, 0x03, 0xF6, 0x0E, 0x61, 0x35, 0x57, 0xB9, 0x86, 0xC1, 0x1D, 0x9E,
    0xE1, 0xF8, 0x98, 0x11, 0x69, 0xD9, 0x8E, 0x94, 0x9B, 0x1E, 0x87, 0xE9, 0xCE, 0x55, 0x28, 0xDF,
    0x8C, 0xA1, 0x89, 0x0D, 0xBF, 0xE6, 0x42, 0x68, 0x41, 0x99, 0x2D, 0x0F, 0xB0, 0x54, 0xBB, 0x16
], dtype=np.uint8)

HW_LUT = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)

def HW(s):
    return bin(int(s)).count("1")

def calculate_HW(data):
    hw = [bin(x).count("1") for x in range(256)]
    return [hw[int(s)] for s in data]

# Kyber related constants and components
Q_REF = 0xD01
QINV_REF = -3327

def hamming_weight(n):
    return bin(n).count('1')

def sign_extend(value, num_bits):
    sign_bit = 1 << (num_bits - 1)
    mask = (1 << num_bits) - 1
    sign_extended = value & mask
    if value & sign_bit:
        sign_extended |= ~mask
    return sign_extended

def montgomery_reduce(a):
    t = sign_extend((sign_extend(a, 16) * QINV_REF), 16)
    t = (sign_extend(a, 32) - sign_extend(t * Q_REF, 32)) >> 16
    return t

def winres(trace, window=20, overlap=0.5):
    trace_winres = []
    step = int(window * overlap)
    max_len = len(trace)
    for i in range(0, max_len, step):
        trace_winres.append(np.mean(trace[i:i + window]))
    return np.array(trace_winres)

def NTGE_fn(GE):
    NTGE = float('inf')
    for i in range(GE.shape[0] - 1, -1, -1):
        if GE[i] > 0:
            break
        elif GE[i] == 0:
            NTGE = i
    return NTGE


# ==========================================
# 2. Data Loaders
# ==========================================
def load_chipwhisperer_blind(chipwhisper_folder, byte=0, sync=True, noise_std=0.0, desync_level=10):
    if sync:
        X = np.load(chipwhisper_folder + 'traces.npy')[:10000]
        print("Synchronized dataset is loaded!")
    else:
        file_name = f'Desync_traces_{desync_level}.npy'
        X = np.load(chipwhisper_folder + file_name)[:10000]
        print(f"Desynchronized data (level {desync_level}) is loaded from {file_name}!")

    if noise_std > 0.0:
        noise = np.random.normal(0, noise_std, X.shape)
        X += noise
        print(f"Gaussian noise is added with standard deviation {noise_std}")

    P = np.load(chipwhisper_folder + 'plain.npy')[:10000, byte]
    HW_P = np.asarray(calculate_HW(P))
    
    labels = np.load(chipwhisper_folder + 'labels.npy')[:10000]
    HW_Y = np.asarray(calculate_HW(labels))
    
    keys = np.load(chipwhisper_folder + 'key.npy')
    return X, HW_Y, HW_P, keys[0][byte]

def load_kyber_blind(saving_dataset_root, dataset_name, traces_no, window, load_reduced):
    overlap = 0.5
    file_name = f'reduced_dataset_{window}.npy'
    file_path = f"{saving_dataset_root}{file_name}"
    print("Dataset file path:", file_path)

    traces_per_file = 100
    file_no = int(traces_no / traces_per_file)
    set_size = copy.deepcopy(traces_per_file)

    if not load_reduced:
        n_feats = 50000
        trace_kyber = np.zeros((file_no * set_size, n_feats), dtype="uint8")
        print("Loading original trace set...")
        for ii in range(0, file_no):
            path = saving_dataset_root + dataset_name + "/tracesA%d.mat" % ((ii + 1) * set_size - 1)
            mat = spio.loadmat(path, squeeze_me=True)
            traces = mat["tracesA"]
            idx = np.arange((ii) * set_size, (ii + 1) * set_size)
            trace_kyber[idx, :] = np.array(traces, dtype="uint8")

    elif load_reduced and not os.path.exists(file_path):
        n_feats = 50000
        trace_kyber = np.zeros((file_no * set_size, n_feats), dtype="uint8")
        print("Loading original trace set...")
        for ii in range(0, file_no):
            path = saving_dataset_root + dataset_name + "/tracesA%d.mat" % ((ii + 1) * set_size - 1)
            mat = spio.loadmat(path, squeeze_me=True)
            traces = mat["tracesA"]
            idx = np.arange((ii) * set_size, (ii + 1) * set_size)
            trace_kyber[idx, :] = np.array(traces, dtype="uint8")

        ns = int(len(traces[0]) / window) * 2
        new_trace_kyper = np.zeros((trace_kyber.shape[0], ns))
        print("Applying window average to the traces...")
        for j in range(trace_kyber.shape[0]):
            new_trace_kyper[j, :] = winres(trace_kyber[j, :], window=window, overlap=overlap)
        print("trace_kyber shape after window average: ", trace_kyber.shape, window, overlap)

        print("Saving the reduced traces for future use...")
        np.save(saving_dataset_root + f"reduced_dataset_{window}.npy", new_trace_kyper)
        trace_kyber = new_trace_kyper

    elif os.path.exists(file_path) and load_reduced:
        print("Loading reduced trace set...")
        data = np.load(file_path)
        trace_kyber = data.astype("uint8")
        print("Loaded dataset size: ", trace_kyber.shape)
        print("Finished loading trace set.")

    vals = np.zeros((file_no * set_size, 12), dtype="uint8")

    print("Loading the secret key and messages...")
    hw_val_inp_path = f"{saving_dataset_root}hw_val_inp.npy"
    if os.path.exists(hw_val_inp_path):
        data = np.load(hw_val_inp_path)
        hw_val_inp = data.astype("uint8")
        data_out = np.load(f"{saving_dataset_root}hw_val_out.npy")
        hw_val_out = data_out.astype("uint8")
        key = np.load(f"{saving_dataset_root}key.npy")
    else:
        for ii in range(0, file_no):
            idx = np.arange((ii) * set_size, (ii + 1) * set_size)
            path = saving_dataset_root + dataset_name + "/noncesA%d.mat" % ((ii + 1) * set_size - 1)
            mat = spio.loadmat(path, squeeze_me=True)
            val = mat["noncesA"]
            val = val.astype(np.uint8)
            vals[idx, :] = np.array(val, dtype="uint8")

        hw_val_inp = np.zeros(traces_no, dtype="uint8")
        for j in range(traces_no):
            hw_val_inp[j] = bin(int(vals[j, 2])).count("1") + bin(int(vals[j, 3])).count("1")

        hw_val_out = np.zeros(traces_no, dtype="uint8")
        for j in range(traces_no):
            hw_val_out[j] = bin(int(vals[j, 4])).count("1") + bin(int(vals[j, 5])).count("1")
        key = vals[0][1] * 256 + vals[0][0]

        np.save(saving_dataset_root + f"hw_val_out.npy", hw_val_out)
        np.save(saving_dataset_root + f"hw_val_inp.npy", hw_val_inp)
        np.save(saving_dataset_root + f"key.npy", key)

    print("Finished loading all data.")
    print(trace_kyber.shape)
    return trace_kyber, hw_val_out, hw_val_inp, key


# ==========================================
# 3. Hypothetical Distribution Models
# ==========================================
def AES_Hypothetical_Distribution_Model(saving_path):
    histogram_path = os.path.join(saving_path, "histogram_AES.npy")
    if os.path.exists(histogram_path):
        H = np.load(histogram_path)
    else:
        H = np.zeros((256, 9, 9))
        print(H.shape)
        total_sample = 0
        for k in range(256):
            for m in range(256):
                H[k, HW(m), HW(AES_Sbox[m^k])] += 1
                total_sample += 1
        H = H/total_sample
        np.save(histogram_path, H)
    return H

def Kyber_Hypothetical_Distribution_Model(saving_path):
    histogram_path = os.path.join(saving_path, "histogram_kyber.npy")
    if os.path.exists(histogram_path):
        histogram = np.load(histogram_path)
    else:
        data_range = np.arange(-(Q_REF - 1) / 2, (Q_REF - 1) / 2 + 1)
        data_range2 = np.arange(Q_REF)
        HW_list = []
        n_bits = 16
        for a in data_range2:
            HW_array = np.zeros((n_bits + 1, n_bits + 1))
            for b in data_range:
                p = montgomery_reduce(sign_extend(int(b), 16) * sign_extend(int(a), 16))
                b_hw = hamming_weight(int(b) & 0xFFFF)
                p_hw = hamming_weight(int(p) & 0xFFFF)
                HW_array[b_hw, p_hw] += 1
            HW_list.append(HW_array / np.sum(HW_array))
        histogram = np.asarray(HW_list)
        np.save(histogram_path, histogram)
    return histogram


# ==========================================
# 4. Core Side-Channel Evaluation Methods
# ==========================================
def attack_soft_label_mle_gpu(prob_m, prob_y, theoretical_histogram):
    """
    Soft-label Maximum Likelihood Estimation (MLE) 
    Uses PyTorch Tensors to process network probability matrices and perform Bayesian correction.
    (Retained from our MTL evaluation scripts for compatibility with higher-level API calls)
    """
    epsilon = 1e-12
    device = prob_m.device
    
    # Joint prediction probabilities P(m, y|X)
    joint_prob = prob_m.unsqueeze(2) * prob_y.unsqueeze(1) 
    
    if isinstance(theoretical_histogram, np.ndarray):
        hist_tensor = torch.tensor(theoretical_histogram, dtype=torch.float32, device=device)
    else:
        hist_tensor = theoretical_histogram.to(device)
        
    # True 2D marginal prior to remove global bias (Bayesian Correction)
    true_prior_2d = hist_tensor.mean(dim=0)
    hist_ratio = hist_tensor / (true_prior_2d + epsilon)
    
    # Full probability expectation fusion
    likelihood = torch.einsum('kmy,nmy->nk', hist_ratio, joint_prob)
    log_likelihood = torch.log10(torch.clamp(likelihood, min=epsilon))
    
    # Cumulative sum over traces
    mle_scores = torch.cumsum(log_likelihood.t(), dim=1)
    return mle_scores.cpu().numpy()

# ==========================================
# 5. Masked AES (ASCAD) & High-Order Models
# ==========================================

def compute_unmasked_theoretical_model():
    """ 
    Deriving the theoretical joint distribution across the key space (Unmasked Model).
    Used as the mathematical prior for implicit high-order attacks.
    """
    print("\n[Step] Deriving the theoretical joint distribution across the key space (Unmasked Model)...")
    P_theory = np.zeros((256, 9, 9), dtype=np.float32)
    HW_LUT = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)
    
    for k_guess in range(256):
        count = np.zeros((9, 9))
        for p in range(256):
            y = AES_Sbox[p ^ k_guess]
            hm = HW_LUT[p]
            hy = HW_LUT[y]
            count[hm, hy] += 1
        P_theory[k_guess] = count / 256.0
    return P_theory

def winres_matrix(traces, window=20, overlap=0.5):
    """ Fast, vectorized window resampling for 2D trace matrices """
    step = max(1, int(window * (1 - overlap)))
    num_windows = (traces.shape[1] - window) // step + 1
    res = np.zeros((traces.shape[0], num_windows), dtype=np.float32)
    for i in range(num_windows):
        start = i * step
        res[:, i] = np.mean(traces[:, start:start+window], axis=1)
    return res

def load_and_resample_ascad(raw_file_path, cache_file_path, total_traces, target_byte, mask_byte, window=20, overlap=0.5):
    """
    Memory-safe ASCAD loader. Preserves the 'metadata' compound structure 
    and chunks the resampling process to prevent RAM overflow.
    """
    if os.path.exists(cache_file_path):
        print(f"\n[Step] Loading RESAMPLED dataset from cache: {cache_file_path}")
        with h5py.File(cache_file_path, 'r') as f:
            traces = f['traces'][:total_traces].astype(np.float32)
            # Correctly reading from the 'metadata' compound array
            p = f['metadata']['plaintext'][:total_traces, target_byte]
            k = f['metadata']['key'][:total_traces, target_byte]
            r3 = f['metadata']['masks'][:total_traces, mask_byte]
        return traces, p, k, r3
        
    print(f"\n[Step] Cache not found. Executing Window Resampling on RAW traces from: {raw_file_path}")
    
    with h5py.File(raw_file_path, 'r') as in_f, h5py.File(cache_file_path, 'w') as out_f:
        # Standard ASCAD structure usually puts these under 'Profiling_traces/traces' 
        # or just 'traces' depending on the exact database version.
        trace_key = 'Profiling_traces/traces' if 'Profiling_traces' in in_f else 'traces'
        meta_key = 'Profiling_traces/metadata' if 'Profiling_traces' in in_f else 'metadata'
        
        raw_traces = in_f[trace_key]
        metadata = in_f[meta_key]
        
        step = max(1, int(window * (1 - overlap)))
        num_windows = (raw_traces.shape[1] - window) // step + 1
        
        out_traces = out_f.create_dataset('traces', shape=(len(raw_traces), num_windows), dtype=np.float32)
        out_f.create_dataset('metadata', data=metadata)
        
        chunk_size = 2000 # Memory-safe chunking
        for i in tqdm(range(0, len(raw_traces), chunk_size), desc="Resampling full dataset"):
            end_idx = min(i + chunk_size, len(raw_traces))
            chunk = raw_traces[i:end_idx]
            out_traces[i:end_idx] = winres_matrix(chunk, window, overlap)
            
        traces = out_traces[:total_traces]
        p = metadata['plaintext'][:total_traces, target_byte]
        k = metadata['key'][:total_traces, target_byte]
        r3 = metadata['masks'][:total_traces, mask_byte]
        
    return traces, p, k, r3