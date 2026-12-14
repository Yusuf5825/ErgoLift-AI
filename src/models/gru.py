"""GRU classifier with last, mean and max temporal pooling."""
import torch
from torch import nn


class GRU(nn.Module):
    def __init__(self, input_size=24, num_classes=3):
        super().__init__()
        self.gru = nn.GRU(input_size=input_size, hidden_size=64,
                          num_layers=1, batch_first=True)
        self.classifier = nn.Sequential(
            nn.LayerNorm(192),
            nn.Linear(192, 32),
            nn.ReLU(),
            nn.Dropout(0.40),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        output, h_n = self.gru(x)
        combined = torch.cat([h_n[-1], output.mean(dim=1),
                              output.max(dim=1).values], dim=1)
        return self.classifier(combined)


if __name__ == "__main__":
    model = GRU()
    x = torch.randn(16, 60, 24)
    y = model(x)
    print("Input:", x.shape)
    print("Output:", y.shape)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    assert y.shape == (16, 3)
    nn.CrossEntropyLoss()(y, torch.randint(0, 3, (16,))).backward()
