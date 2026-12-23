"""A small residual CNN for code images (binary head)."""
import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        r = x if self.short is None else self.short(x)
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(y + r)


class CodeImageNet(nn.Module):
    """Three-stage residual CNN. Input [B, 3, H, W] float in [0, 1]."""

    def __init__(self, in_ch=3, widths=(32, 64, 128), blocks=(2, 2, 2), drop=0.2):
        super().__init__()
        w0, w1, w2 = widths
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, w0, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(w0), nn.ReLU(inplace=True))
        self.stage1 = self._make(w0, w0, 1, blocks[0])
        self.stage2 = self._make(w0, w1, 2, blocks[1])
        self.stage3 = self._make(w1, w2, 2, blocks[2])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(w2, 1)

    @staticmethod
    def _make(cin, cout, stride, n):
        layers = [BasicBlock(cin, cout, stride)]
        for _ in range(n - 1):
            layers.append(BasicBlock(cout, cout, 1))
        return nn.Sequential(*layers)

    def features(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.pool(x).flatten(1)

    def forward(self, x):
        return self.head(self.drop(self.features(x))).squeeze(1)
