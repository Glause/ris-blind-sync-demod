"""Compact 1-D CNN for residual delay correction."""
import torch
from torch import nn
CONTEXT_RADIUS = 160
OFFSET_RADIUS = 8
NUM_OFFSETS = 2 * OFFSET_RADIUS + 1
class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2, 32, 9, padding=4), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2), nn.ReLU(),
            nn.AdaptiveMaxPool1d(16))
        self.fc = nn.Sequential(nn.Linear(128 * 16, 128), nn.ReLU(),
                                nn.Dropout(0.2), nn.Linear(128, NUM_OFFSETS))
    def forward(self, x):
        return self.fc(self.conv(x).flatten(1))
