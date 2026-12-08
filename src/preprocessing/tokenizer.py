"""Train-only character vocabulary and fixed-length URL encoding.

AI attribution: This file was generated with OpenAI Codex and is disclosed in
``ATTRIBUTION.md``.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np


class CharacterTokenizer:
    """Map URL characters to deterministic integer ids with padding/truncation."""

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"

    def __init__(
        self,
        max_length: int = 200,
        *,
        min_frequency: int = 1,
        max_vocab_size: int | None = None,
    ) -> None:
        if max_length <= 0:
            raise ValueError("max_length must be positive")
        if min_frequency <= 0:
            raise ValueError("min_frequency must be positive")
        if max_vocab_size is not None and max_vocab_size < 2:
            raise ValueError("max_vocab_size must include PAD and UNK")
        self.max_length = max_length
        self.min_frequency = min_frequency
        self.max_vocab_size = max_vocab_size
        self._vocabulary: dict[str, int] | None = None

    @property
    def is_fitted(self) -> bool:
        return self._vocabulary is not None

    @property
    def vocabulary(self) -> Mapping[str, int]:
        if self._vocabulary is None:
            raise RuntimeError("CharacterTokenizer must be fitted before use")
        return dict(self._vocabulary)

    @property
    def vocab_size(self) -> int:
        return len(self.vocabulary)

    @property
    def padding_index(self) -> int:
        return 0

    def fit(self, urls: Iterable[str]) -> CharacterTokenizer:
        """Learn character ids; callers must pass training URLs only."""

        counts: Counter[str] = Counter()
        for url in urls:
            if not isinstance(url, str):
                raise ValueError("all tokenizer inputs must be strings")
            counts.update(url)
        characters = [
            character for character, frequency in counts.items() if frequency >= self.min_frequency
        ]
        characters.sort(key=lambda character: (-counts[character], character))
        if self.max_vocab_size is not None:
            characters = characters[: self.max_vocab_size - 2]
        self._vocabulary = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        self._vocabulary.update(
            {character: index + 2 for index, character in enumerate(characters)}
        )
        return self

    def encode(self, url: str) -> list[int]:
        """Encode one URL, truncating on the right and padding on the right."""

        if not isinstance(url, str):
            raise ValueError("URL must be a string")
        if self._vocabulary is None:
            raise RuntimeError("CharacterTokenizer must be fitted before use")
        vocabulary = self._vocabulary
        encoded = [vocabulary.get(character, 1) for character in url[: self.max_length]]
        return encoded + [0] * (self.max_length - len(encoded))

    def transform(self, urls: Iterable[str]) -> np.ndarray:
        """Encode URLs as an ``int64`` matrix of shape ``(n, max_length)``."""

        rows = [self.encode(url) for url in urls]
        if not rows:
            return np.empty((0, self.max_length), dtype=np.int64)
        return np.asarray(rows, dtype=np.int64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_length": self.max_length,
            "min_frequency": self.min_frequency,
            "max_vocab_size": self.max_vocab_size,
            "vocabulary": dict(self.vocabulary),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CharacterTokenizer:
        tokenizer = cls(
            max_length=int(payload["max_length"]),
            min_frequency=int(payload.get("min_frequency", 1)),
            max_vocab_size=payload.get("max_vocab_size"),
        )
        vocabulary = {str(key): int(value) for key, value in payload["vocabulary"].items()}
        if vocabulary.get(cls.PAD_TOKEN) != 0 or vocabulary.get(cls.UNK_TOKEN) != 1:
            raise ValueError("serialized vocabulary has invalid special-token ids")
        if sorted(vocabulary.values()) != list(range(len(vocabulary))):
            raise ValueError("serialized vocabulary ids must be contiguous")
        tokenizer._vocabulary = vocabulary
        return tokenizer

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> CharacterTokenizer:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)
