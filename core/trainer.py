import torch
import torch.nn as nn
import copy

def train_mtl_model(model, train_loader, val_loader, optimizer, num_epochs, device, print_freq=5):
    """
    Unified training engine for Multi-Task Learning (MTL) Models.
    Calculates Joint Categorical Cross Entropy Loss.
    """
    criterion = nn.CrossEntropyLoss()
    best_val_loss = float('inf')
    best_model_wts = copy.deepcopy(model.state_dict())
    
    for epoch in range(num_epochs):
        # --- Training Phase ---
        model.train()
        running_loss = 0.0
        correct_m, correct_y, correct_joint, total = 0, 0, 0, 0
        
        for traces, labels_m, labels_y in train_loader:
            traces = traces.to(device)
            labels_m = labels_m.to(device)
            labels_y = labels_y.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            logits_m, logits_y = model(traces)
            
            # Joint CCE Loss
            loss = criterion(logits_m, labels_m) + criterion(logits_y, labels_y)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * traces.size(0)
            total += traces.size(0)
            
            _, preds_m = torch.max(logits_m, 1)
            _, preds_y = torch.max(logits_y, 1)
            
            correct_m += (preds_m == labels_m).sum().item()
            correct_y += (preds_y == labels_y).sum().item()
            correct_joint += ((preds_m == labels_m) & (preds_y == labels_y)).sum().item()
            
        train_loss = running_loss / total
        acc_joint_train = 100 * correct_joint / total
        
        # --- Validation Phase ---
        model.eval()
        val_loss = 0.0
        val_correct_m, val_correct_y, val_correct_joint, val_total = 0, 0, 0, 0
        
        with torch.no_grad():
            for traces, labels_m, labels_y in val_loader:
                traces = traces.to(device)
                labels_m = labels_m.to(device)
                labels_y = labels_y.to(device)
                
                logits_m, logits_y = model(traces)
                loss = criterion(logits_m, labels_m) + criterion(logits_y, labels_y)
                
                val_loss += loss.item() * traces.size(0)
                val_total += traces.size(0)
                
                _, preds_m = torch.max(logits_m, 1)
                _, preds_y = torch.max(logits_y, 1)
                
                val_correct_m += (preds_m == labels_m).sum().item()
                val_correct_y += (preds_y == labels_y).sum().item()
                val_correct_joint += ((preds_m == labels_m) & (preds_y == labels_y)).sum().item()
                
        epoch_val_loss = val_loss / val_total
        acc_m_val = 100 * val_correct_m / val_total
        acc_y_val = 100 * val_correct_y / val_total
        acc_joint_val = 100 * val_correct_joint / val_total
        
        # Early stopping logic based on joint loss
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            
        if (epoch + 1) % print_freq == 0 or epoch == 0:
            print(f"Epoch [{epoch+1:03d}/{num_epochs}] Loss (Train/Val): {train_loss:.4f} / {epoch_val_loss:.4f}")
            print(f"  -> Val Acc | Branch M: {acc_m_val:>5.2f}% | Branch Y: {acc_y_val:>5.2f}% | Joint: {acc_joint_val:>5.2f}%")
            
    print(f"\n--- Training complete! Restoring best validation weights (Loss: {best_val_loss:.4f}) ---")
    model.load_state_dict(best_model_wts)
    return model