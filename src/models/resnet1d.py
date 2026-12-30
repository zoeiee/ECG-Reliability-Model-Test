from torch import nn

from src.models.cnn1d import conv


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.body = nn.Sequential(
            conv(a, b, 9, 2),
            nn.Conv1d(b, b, 5, padding=2, bias=False),
            nn.BatchNorm1d(b),
        )
        self.skip = nn.Sequential(nn.Conv1d(a, b, 1, 2, bias=False), nn.BatchNorm1d(b))

    def forward(self, x):
        return (self.body(x) + self.skip(x)).relu()


class Residual(nn.Sequential):
    def __init__(self, width=32, depth=3, dropout=0.3):
        layers = [conv(12, width, 15, 2)]
        a = width
        for i in range(depth):
            b = width * (2 + i)
            layers.append(Block(a, b))
            a = b
        super().__init__(
            *layers,
            conv(a, a, 5),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(a, 5),
        )
