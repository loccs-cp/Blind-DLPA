import torch
import torch.nn as nn

class MultiTask_SCA_MLP(nn.Module):
    """
    Multi-Task MLP for standard and masked AES (8-bit architectures).
    Depth: 4 layers. Regularization: Dropout & BatchNorm.
    """
    def __init__(self, trace_length, num_classes=9):
        super(MultiTask_SCA_MLP, self).__init__()
        
        # Shared Backbone
        self.shared_features = nn.Sequential(
            nn.Linear(trace_length, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(p=0.4),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(p=0.4)
        )
        
        # Task Branch M: Predict HW(m)
        self.head_m = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(64, num_classes)
        )
        
        # Task Branch Y: Predict HW(y)
        self.head_y = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = x.view(x.size(0), -1) 
        shared_out = self.shared_features(x)
        logits_m = self.head_m(shared_out)
        logits_y = self.head_y(shared_out)
        return logits_m, logits_y


class MultiTask_SCA_CNN(nn.Module):
    """
    Translation-Invariant Multi-Task CNN for Desynchronized traces.
    """
    def __init__(self, trace_length, num_classes=9):
        super(MultiTask_SCA_CNN, self).__init__()
        
        # Shared 1D Convolutional feature extractor
        self.conv_block = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=15, padding=7),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.AvgPool1d(kernel_size=4),
            
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=11, padding=5),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AvgPool1d(kernel_size=4),
            
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AvgPool1d(kernel_size=2)
        )
        
        conv_out_size = self._get_conv_output_size(trace_length)
        
        self.shared_features = nn.Sequential(
            nn.Linear(conv_out_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(p=0.4),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(p=0.4)
        )
        
        self.head_m = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(64, num_classes)
        )
        
        self.head_y = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(64, num_classes)
        )

    def _get_conv_output_size(self, trace_length):
        with torch.no_grad():
            dummy_input = torch.zeros(1, 1, trace_length)
            dummy_output = self.conv_block(dummy_input)
            return dummy_output.view(1, -1).size(1)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.conv_block(x)
        x = x.view(x.size(0), -1)
        shared_out = self.shared_features(x)
        logits_m = self.head_m(shared_out)
        logits_y = self.head_y(shared_out)
        return logits_m, logits_y


class MultiTask_SCA_MLP_Kyber(nn.Module):
    """
    Multi-Task MLP for 16-bit Kyber traces (17 classes).
    Width expanded up to 512 nodes per paper specifications.
    """
    def __init__(self, trace_length, num_classes=17): 
        super(MultiTask_SCA_MLP_Kyber, self).__init__()
        
        self.shared_features = nn.Sequential(
            nn.Linear(trace_length, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p=0.4),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(p=0.4)
        )
        
        self.head_m = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_classes)
        )
        
        self.head_y = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        shared_out = self.shared_features(x)
        logits_m = self.head_m(shared_out)
        logits_y = self.head_y(shared_out)
        return logits_m, logits_y