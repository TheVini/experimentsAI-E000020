import math
import numpy as np
import torch
import torch.nn as nn

# arm -> (initialization of the four conv kernels, BatchNorm after convs and head linears?)
ARMS = {
    "kaiming": ("kaiming", True),
    "orthogonal": ("orthogonal", True),
    "hadamard": ("hadamard", True),
    "kaiming_nobn": ("kaiming", False),
    "orthogonal_nobn": ("orthogonal", False),
    "hadamard_nobn": ("hadamard", False),
}


def hadamard_matrix(m):
    """Sylvester Hadamard matrix of order m (power of two), entries +-1, rows mutually orthogonal."""
    H = np.ones((1, 1))
    while H.shape[0] < m:
        H = np.block([[H, H], [H, -H]])
    return H


def hadamard_init_(weight, gen):
    """Randomized Hadamard initialization of a conv kernel (out, in, k, k): the (out, fan_in) matrix gets rows from a Sylvester
    Hadamard matrix of order m = next power of two >= fan_in (columns permuted at random, truncated to fan_in), each row multiplied
    by a random sign; if out > m the rows are reused with fresh random column permutations and signs. Entries are scaled by
    sqrt(2 / fan_in), i.e. the He standard deviation (row norm^2 = 2)."""
    out, fan_in = weight.shape[0], weight[0].numel()
    m = 1 << (fan_in - 1).bit_length()
    H = hadamard_matrix(m)
    rows = []
    while len(rows) < out:
        perm = torch.randperm(m, generator=gen).numpy()
        order = torch.randperm(m, generator=gen).numpy()
        for r in order:
            if len(rows) == out:
                break
            sign = 1.0 if torch.rand(1, generator=gen).item() < 0.5 else -1.0
            rows.append(sign * H[r, perm][:fan_in])
    w = torch.tensor(np.stack(rows), dtype=weight.dtype) * math.sqrt(2.0 / fan_in)
    with torch.no_grad():
        weight.copy_(w.view_as(weight))


def init_conv(conv, kind, gen):
    if kind == "kaiming":
        nn.init.kaiming_normal_(conv.weight, mode="fan_in", nonlinearity="relu")
    elif kind == "orthogonal":
        nn.init.orthogonal_(conv.weight, gain=math.sqrt(2.0))
    else:
        hadamard_init_(conv.weight, gen)


def block(cin, cout, pool, bn):
    L = [nn.Conv2d(cin, cout, 3, padding=1, bias=not bn)]
    if bn:
        L.append(nn.BatchNorm2d(cout))
    L.append(nn.ReLU(inplace=True))
    if pool:
        L.append(nn.MaxPool2d(2))
    return L


class Net(nn.Module):
    """E000007's CNN (conv 64-64-128-128, 2-layer head of width 256, classifier), full precision. Only the initialization of the four conv
    kernels differs between initialization arms; head linears and classifier use the E000007 initialization (normal, std = init_mult / sqrt(fan_in)).
    The *_nobn arms remove every BatchNorm (convs get biases)."""

    def __init__(self, arm, init_mult=1.0, seed=0):
        super().__init__()
        kind, bn = ARMS[arm]
        self.trunk = nn.Sequential(*block(3, 64, False, bn), *block(64, 64, True, bn), *block(64, 128, True, bn), *block(128, 128, True, bn),
                                   nn.AdaptiveAvgPool2d(1), nn.Flatten())
        head = [nn.Linear(128, 256)] + ([nn.BatchNorm1d(256)] if bn else []) + [nn.ReLU(inplace=True), nn.Linear(256, 256)] + \
               ([nn.BatchNorm1d(256)] if bn else []) + [nn.ReLU(inplace=True)]
        self.head = nn.Sequential(*head)
        self.classifier = nn.Linear(256, 10)
        gen = torch.Generator().manual_seed(10_000 + seed)
        for m in self.trunk:
            if isinstance(m, nn.Conv2d):
                init_conv(m, kind, gen)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in self.head:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=init_mult / math.sqrt(m.in_features)); nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.classifier(self.head(self.trunk(x)))
