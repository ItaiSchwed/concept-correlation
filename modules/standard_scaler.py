import torch
from torch import nn


class StandardScaler(nn.Module):
    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        super(StandardScaler, self).__init__()
        self.register_buffer('mean', mean)
        self.register_buffer('std', std)

    def forward(self, x):
        return (x - self.mean) / (self.std + 1e-5)  # Epsilon for numerical stability
