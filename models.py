import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, in_dim=28*28, hidden=128, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )
    def forward(self, x): return self.net(x)
