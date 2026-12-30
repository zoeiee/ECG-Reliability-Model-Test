from torch import nn


def conv(a, b, k=7, stride=1):
    return nn.Sequential(
        nn.Conv1d(a, b, k, stride, padding=k // 2, bias=False),
        nn.BatchNorm1d(b),
        nn.ReLU(),
    )


class CNN(nn.Sequential):
    def __init__(self, width=32, depth=3, dropout=0.25):
        layers = [conv(12, width, 15, 2)]
        a = width
        for i in range(depth):
            b = width * (i + 2)
            layers.extend([conv(a, b), nn.MaxPool1d(3, 2, 1)])
            a = b
        super().__init__(
            *layers,
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(a, 5),
        )
