"""Small CNN for two-channel (residual, coverage) time series."""

import torch
from torch import nn


def encoder():
    return nn.Sequential(
        nn.Conv1d(2, 8, 5, padding=2),
        nn.ReLU(),
        nn.MaxPool1d(2),
        nn.Conv1d(8, 16, 5, padding=2),
        nn.ReLU(),
        nn.MaxPool1d(2),
        nn.Conv1d(16, 16, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(6),
        nn.Flatten(),
    )


class TransitNet(nn.Module):
    def __init__(self, mode="dual"):
        super().__init__()
        assert mode in ("global", "local", "dual")
        self.mode = mode
        if mode != "local":
            self.global_branch = encoder()
        if mode != "global":
            self.local_branch = encoder()
        self.head = nn.Sequential(
            nn.Linear(192 if mode == "dual" else 96, 24),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(24, 1),
        )

    def forward(self, g, l):
        parts = []
        if self.mode != "local":
            parts.append(self.global_branch(g))
        if self.mode != "global":
            parts.append(self.local_branch(l))
        return self.head(torch.cat(parts, dim=1)).squeeze(1)


def restore(path, mode="dual", device="cpu"):
    net = TransitNet(mode)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.to(device).eval()
