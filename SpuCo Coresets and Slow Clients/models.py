"""LeNet backbone identical to spuco.models.LeNet, plus a linear head (as in SpuCoModel)."""
import torch.nn as nn
import torch.nn.functional as F


class LeNet(nn.Module):
    def __init__(self, num_classes=5, channel=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(channel, 6, kernel_size=5, padding=2), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(6, 16, kernel_size=5), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.fc_1 = nn.Linear(16 * 5 * 5, 120)
        self.fc_2 = nn.Linear(120, 84)
        self.classifier = nn.Linear(84, num_classes)
        self.representation_dim = 84

    def embed(self, x):
        x = self.features(x).flatten(1)
        return F.relu(self.fc_2(F.relu(self.fc_1(x))))

    def forward(self, x):
        return self.classifier(self.embed(x))


class TinyNet(nn.Module):
    """S2L-style small proxy (~1.2k params vs LeNet's ~62k): one strided conv + linear head."""

    def __init__(self, num_classes=5, channel=3, width=4):
        super().__init__()
        self.conv = nn.Conv2d(channel, width, kernel_size=5, stride=2, padding=2)  # 28 -> 14
        self.pool = nn.AvgPool2d(2)  # 14 -> 7
        self.classifier = nn.Linear(width * 7 * 7, num_classes)
        self.representation_dim = width * 7 * 7

    def embed(self, x):
        return self.pool(F.relu(self.conv(x))).flatten(1)

    def forward(self, x):
        return self.classifier(self.embed(x))
