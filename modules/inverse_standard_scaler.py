import torch
from torch import nn


class InverseStandardScaler(nn.Module):
    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        super(InverseStandardScaler, self).__init__()
        self.register_buffer('mean', mean)
        self.register_buffer('std', std)

    def forward(self, x):
        return x * (self.std + 1e-5) + self.mean  # Epsilon for numerical stability
