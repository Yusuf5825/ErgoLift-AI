import torch.nn as nn


class MLPV2(nn.Module):
    def __init__(self, input_size=1440, num_classes=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(input_size, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.40),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.network(x)
