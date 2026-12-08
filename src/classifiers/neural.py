"""Custom character CNN and hybrid neural classifiers for LinkLens.

AI attribution: this module was generated with assistance from OpenAI Codex.
The project author remains responsible for reviewing, testing, and explaining it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

EncoderType = Literal["cnn", "mean_pool"]


@dataclass(frozen=True, slots=True)
class CharacterEncoderConfig:
    """Configuration shared by character-representation branches."""

    vocab_size: int
    embedding_dim: int = 32
    num_filters: int = 64
    kernel_sizes: tuple[int, ...] = (3, 5, 7)
    padding_idx: int = 0
    encoder_type: EncoderType = "cnn"

    def __post_init__(self) -> None:
        if self.vocab_size <= 1:
            raise ValueError("vocab_size must include padding and at least one token")
        if self.embedding_dim <= 0 or self.num_filters <= 0:
            raise ValueError("embedding_dim and num_filters must be positive")
        if not self.kernel_sizes or min(self.kernel_sizes) <= 0:
            raise ValueError("kernel_sizes must contain positive values")
        if self.encoder_type not in ("cnn", "mean_pool"):
            raise ValueError("encoder_type must be 'cnn' or 'mean_pool'")


class CharacterEncoder(nn.Module):
    """Encode padded character IDs using a CNN or order-insensitive mean pool."""

    def __init__(self, config: CharacterEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(
            config.vocab_size,
            config.embedding_dim,
            padding_idx=config.padding_idx,
        )
        if config.encoder_type == "cnn":
            self.convolutions = nn.ModuleList(
                nn.Conv1d(
                    in_channels=config.embedding_dim,
                    out_channels=config.num_filters,
                    kernel_size=kernel_size,
                )
                for kernel_size in config.kernel_sizes
            )
            self.output_dim = config.num_filters * len(config.kernel_sizes)
        else:
            self.convolutions = nn.ModuleList()
            self.output_dim = config.embedding_dim
        self.normalization = nn.LayerNorm(self.output_dim)

    def forward(self, tokens: Tensor) -> Tensor:
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape [batch, sequence_length]")
        embedded = self.embedding(tokens)
        if self.config.encoder_type == "mean_pool":
            mask = tokens.ne(self.config.padding_idx).unsqueeze(-1)
            denominator = mask.sum(dim=1).clamp_min(1)
            encoded = (embedded * mask).sum(dim=1) / denominator
            return self.normalization(encoded)

        maximum_kernel = max(self.config.kernel_sizes)
        if embedded.shape[1] < maximum_kernel:
            embedded = F.pad(embedded, (0, 0, 0, maximum_kernel - embedded.shape[1]))
        channels_first = embedded.transpose(1, 2)
        pooled = [
            torch.amax(F.relu(convolution(channels_first)), dim=2)
            for convolution in self.convolutions
        ]
        return self.normalization(torch.cat(pooled, dim=1))


@dataclass(frozen=True, slots=True)
class CharacterCNNConfig:
    """Configuration for the character-only neural baseline."""

    encoder: CharacterEncoderConfig
    hidden_dim: int = 128
    dropout: float = 0.3

    def __post_init__(self) -> None:
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


class CharacterCNN(nn.Module):
    """Character-level neural baseline producing one phishing logit per URL."""

    def __init__(self, config: CharacterCNNConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = CharacterEncoder(config.encoder)
        self.classifier = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(self.encoder.output_dim, config.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(config.hidden_dim),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, 1),
        )

    def forward(self, tokens: Tensor, lexical_features: Tensor | None = None) -> Tensor:
        del lexical_features
        return self.classifier(self.encoder(tokens)).squeeze(-1)


@dataclass(frozen=True, slots=True)
class HybridConfig:
    """Configuration for configurable character/lexical feature fusion."""

    encoder: CharacterEncoderConfig
    lexical_feature_dim: int
    lexical_hidden_dim: int = 64
    fusion_hidden_dim: int = 128
    dropout: float = 0.3
    use_character_branch: bool = True
    use_lexical_branch: bool = True

    def __post_init__(self) -> None:
        if not self.use_character_branch and not self.use_lexical_branch:
            raise ValueError("at least one hybrid branch must be enabled")
        if self.use_lexical_branch and self.lexical_feature_dim <= 0:
            raise ValueError("lexical_feature_dim must be positive when branch is enabled")
        if self.lexical_hidden_dim <= 0 or self.fusion_hidden_dim <= 0:
            raise ValueError("hidden dimensions must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


class HybridClassifier(nn.Module):
    """Fuse learned character patterns with normalized engineered features."""

    def __init__(self, config: HybridConfig) -> None:
        super().__init__()
        self.config = config
        if config.use_character_branch:
            self.character_encoder: CharacterEncoder | None = CharacterEncoder(config.encoder)
            character_dim = self.character_encoder.output_dim
        else:
            self.character_encoder = None
            character_dim = 0

        if config.use_lexical_branch:
            self.lexical_encoder: nn.Module | None = nn.Sequential(
                nn.LayerNorm(config.lexical_feature_dim),
                nn.Linear(config.lexical_feature_dim, config.lexical_hidden_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout),
            )
            lexical_dim = config.lexical_hidden_dim
        else:
            self.lexical_encoder = None
            lexical_dim = 0

        self.prediction_head = nn.Sequential(
            nn.Linear(character_dim + lexical_dim, config.fusion_hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(config.fusion_hidden_dim),
            nn.Dropout(config.dropout),
            nn.Linear(config.fusion_hidden_dim, 1),
        )

    def forward(
        self,
        tokens: Tensor | None,
        lexical_features: Tensor | None = None,
    ) -> Tensor:
        representations: list[Tensor] = []
        if self.character_encoder is not None:
            if tokens is None:
                raise ValueError("tokens are required when character branch is enabled")
            representations.append(self.character_encoder(tokens))
        if self.lexical_encoder is not None:
            if lexical_features is None:
                raise ValueError("lexical features are required when branch is enabled")
            if lexical_features.ndim != 2:
                raise ValueError("lexical features must have shape [batch, features]")
            if lexical_features.shape[1] != self.config.lexical_feature_dim:
                raise ValueError("lexical feature count does not match HybridConfig")
            representations.append(self.lexical_encoder(lexical_features))
        fused = torch.cat(representations, dim=1)
        return self.prediction_head(fused).squeeze(-1)
