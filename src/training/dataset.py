"""PyTorch dataset and DataLoader construction for encoded URLs.

AI attribution: this module was generated with assistance from OpenAI Codex.
The project author remains responsible for reviewing, testing, and explaining it.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch import Tensor
from torch.utils.data import DataLoader, Dataset


class URLBatch(TypedDict, total=False):
    tokens: Tensor
    features: Tensor
    label: Tensor


class URLDataset(Dataset[URLBatch]):
    """Store train-fitted token IDs, optional lexical features, and labels.

    Tokenization and feature scaling deliberately happen before construction so
    the same fitted preprocessors can be reused by training and inference.
    """

    def __init__(
        self,
        tokens: ArrayLike,
        labels: ArrayLike,
        lexical_features: ArrayLike | None = None,
    ) -> None:
        self.tokens = torch.as_tensor(np.asarray(tokens), dtype=torch.long)
        self.labels = torch.as_tensor(np.asarray(labels), dtype=torch.float32).reshape(-1)
        if self.tokens.ndim != 2:
            raise ValueError("tokens must have shape [samples, sequence_length]")
        if self.tokens.shape[0] != self.labels.shape[0]:
            raise ValueError("tokens and labels must have the same sample count")
        if self.labels.numel() == 0:
            raise ValueError("dataset must contain at least one sample")
        if not torch.all((self.labels == 0) | (self.labels == 1)):
            raise ValueError("labels must be binary values 0 or 1")

        if lexical_features is None:
            self.lexical_features: Tensor | None = None
        else:
            self.lexical_features = torch.as_tensor(
                np.asarray(lexical_features), dtype=torch.float32
            )
            if self.lexical_features.ndim != 2:
                raise ValueError("lexical_features must have shape [samples, features]")
            if self.lexical_features.shape[0] != self.labels.shape[0]:
                raise ValueError("lexical features and labels must have the same sample count")
            if not torch.isfinite(self.lexical_features).all():
                raise ValueError("lexical_features must contain only finite values")

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> URLBatch:
        item: URLBatch = {
            "tokens": self.tokens[index],
            "label": self.labels[index],
        }
        if self.lexical_features is not None:
            item["features"] = self.lexical_features[index]
        return item


def create_data_loader(
    dataset: Dataset[URLBatch],
    *,
    batch_size: int,
    shuffle: bool,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader[URLBatch]:
    """Create a deterministic DataLoader with explicit shuffling behavior."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
    )
