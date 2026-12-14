"""Sequence classifier for lifting techniques."""
import torch
from torch import nn


class LSTM(nn.Module):
    def __init__(self, input_size=24, num_classes=3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, 64, num_layers=1, batch_first=True)
        self.classifier = nn.Sequential(
            nn.LayerNorm(64),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return self.classifier(h_n[-1])


if __name__ == '__main__':
    model = LSTM()
    x = torch.randn(16, 60, 24)
    print('Input:', x.shape, 'Output:', model(x).shape)
    print('Parameters:', sum(p.numel() for p in model.parameters()))
