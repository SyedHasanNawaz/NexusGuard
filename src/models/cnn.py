import torch
import torch.nn as nn
import torch.nn.functional as F

class NexusGuardCNN(nn.Module):
    """
    Lightweight, robust convolutional neural network designed for high-throughput
    adversarial monitoring and defense evaluation.
    Architecture:
      Conv1 (1 -> 16, 3x3) -> BatchNorm -> ReLU -> MaxPool (2x2)
      Conv2 (16 -> 32, 3x3) -> BatchNorm -> ReLU -> MaxPool (2x2)
      FC1 (32 * 7 * 7 -> 64) -> ReLU -> Dropout (0.25)
      FC2 (64 -> 10)
    """
    def __init__(self, in_channels: int = 1, conv1_filters: int = 16, conv2_filters: int = 32,
                 fc_units: int = 64, dropout: float = 0.25, num_classes: int = 10):
        super(NexusGuardCNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, conv1_filters, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(conv1_filters)
        self.conv2 = nn.Conv2d(conv1_filters, conv2_filters, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(conv2_filters)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(dropout)
        
        # 28x28 -> after pool1: 14x14 -> after pool2: 7x7
        self.fc1 = nn.Linear(conv2_filters * 7 * 7, fc_units)
        self.fc2 = nn.Linear(fc_units, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Block 1
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        # Block 2
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        # Classifier
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            logits = self.forward(x)
            return F.softmax(logits, dim=1)
