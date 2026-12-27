"""The small CNN and the one training loop that all three approaches share."""

from collections.abc import Callable

import numpy as np
import torch
from torch import nn

BATCH = 64
LEARNING_RATE = 1e-3


class CrackNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for i, (inputs, outputs) in enumerate([(1, 16), (16, 32), (32, 64), (64, 128)]):
            kernel = 5 if i == 0 else 3
            layers += [
                nn.Conv2d(inputs, outputs, kernel, stride=2, padding=kernel // 2),
                nn.GroupNorm(8, outputs),
                nn.ReLU(),
            ]
        self.layers = nn.Sequential(*layers, nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(128, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).squeeze(1)


def new_model(seed: int) -> CrackNet:
    torch.manual_seed(seed)
    return CrackNet()


def to_input(images: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(images).float().unsqueeze(1)
    std, mean = torch.std_mean(x, dim=(1, 2, 3), keepdim=True)
    return (x - mean) / (std + 1.0)


def train_epoch(model: CrackNet, x: np.ndarray, y: np.ndarray, seed: int, epoch: int) -> None:
    """One pass over the data with a fresh optimizer (see docs/design.md for why)."""
    rng = np.random.default_rng([seed, epoch])
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    model.train()
    for batch in np.array_split(rng.permutation(len(x)), max(1, round(len(x) / BATCH))):
        images = to_input(x[batch])
        flips = [axis for axis in (2, 3) if rng.random() < 0.5]
        logits = model(torch.flip(images, flips))
        loss = nn.functional.binary_cross_entropy_with_logits(logits, torch.from_numpy(y[batch]).float())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


@torch.no_grad()
def predict(model: CrackNet, x: np.ndarray) -> np.ndarray:
    model.eval()
    return np.concatenate([model(to_input(x[i : i + 256])).numpy() for i in range(0, len(x), 256)])


def fit(x: np.ndarray, y: np.ndarray, validate: Callable[[CrackNet], float], seed: int, epochs: int) -> CrackNet:
    """Train from the seed's starting weights and return the epoch with the best validation score."""
    model = new_model(seed)
    best_score, best_state = -1.0, model.state_dict()
    for epoch in range(epochs):
        train_epoch(model, x, y, seed, epoch)
        score = validate(model)
        if score > best_score:
            best_score = score
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model
