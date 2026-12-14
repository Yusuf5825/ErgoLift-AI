import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, input_size=1440, num_classes=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(input_size,128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(.30),
            nn.Linear(128,64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(.25),
            nn.Linear(64,32), nn.ReLU(), nn.Dropout(.20), nn.Linear(32,num_classes))
    def forward(self,x):
        return self.network(x)
