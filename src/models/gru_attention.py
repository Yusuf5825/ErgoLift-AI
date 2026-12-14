"""GRU with temporal pooling and learned additive attention."""
import torch
from torch import nn


class GRUAttention(nn.Module):
    def __init__(self, input_size=24, num_classes=3):
        super().__init__()
        self.gru = nn.GRU(input_size, 64, batch_first=True)
        self.attention = nn.Sequential(nn.Linear(64, 32), nn.Tanh(),
                                       nn.Linear(32, 1, bias=False))
        self.classifier = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 32),
                                        nn.ReLU(), nn.Dropout(0.40),
                                        nn.Linear(32, num_classes))

    def forward(self, x, return_attention=False):
        output, h_n = self.gru(x)
        weights = torch.softmax(self.attention(output).squeeze(-1), dim=1)
        context = (output * weights.unsqueeze(-1)).sum(dim=1)
        combined = torch.cat([h_n[-1], output.mean(dim=1),
                              output.max(dim=1).values, context], dim=1)
        logits = self.classifier(combined)
        return (logits, weights) if return_attention else logits


if __name__ == '__main__':
    model = GRUAttention()
    x = torch.randn(16, 60, 24)
    logits, weights = model(x, return_attention=True)
    assert logits.shape == (16, 3) and weights.shape == (16, 60)
    assert torch.allclose(weights.sum(1), torch.ones(16))
    nn.CrossEntropyLoss()(logits, torch.randint(0, 3, (16,))).backward()
    print('Logits:', logits.shape, 'Attention:', weights.shape)
    print('Parameters:', sum(p.numel() for p in model.parameters()))
