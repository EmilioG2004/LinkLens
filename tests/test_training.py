"""AI-assisted tests for reproducible batching, training, and checkpoints."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.classifiers.neural import CharacterCNN, CharacterCNNConfig, CharacterEncoderConfig
from src.training.config import TrainingConfig
from src.training.dataset import URLDataset, create_data_loader
from src.training.reproducibility import detect_device
from src.training.trainer import (
    ModelTrainer,
    load_checkpoint,
    restore_model_from_checkpoint,
)


def _tiny_dataset() -> URLDataset:
    tokens = np.array(
        [
            [1, 1, 1, 0, 0],
            [1, 2, 1, 0, 0],
            [2, 1, 2, 0, 0],
            [8, 8, 8, 0, 0],
            [8, 7, 8, 0, 0],
            [7, 8, 7, 0, 0],
        ]
    )
    return URLDataset(tokens, [0, 0, 0, 1, 1, 1])


def _tiny_model() -> CharacterCNN:
    return CharacterCNN(
        CharacterCNNConfig(
            encoder=CharacterEncoderConfig(
                vocab_size=12,
                embedding_dim=6,
                num_filters=4,
                kernel_sizes=(2, 3),
            ),
            hidden_dim=8,
            dropout=0.1,
        )
    )


def test_url_dataset_validates_shapes_and_finite_features() -> None:
    with pytest.raises(ValueError, match="same sample count"):
        URLDataset([[1], [2]], [0])
    with pytest.raises(ValueError, match="finite"):
        URLDataset([[1], [2]], [0, 1], [[0.0], [np.nan]])


def test_seeded_shuffling_is_reproducible() -> None:
    dataset = _tiny_dataset()
    first = create_data_loader(dataset, batch_size=2, shuffle=True, seed=17)
    second = create_data_loader(dataset, batch_size=2, shuffle=True, seed=17)
    first_labels = torch.cat([batch["tokens"][:, 0] for batch in first])
    second_labels = torch.cat([batch["tokens"][:, 0] for batch in second])
    torch.testing.assert_close(first_labels, second_labels)


def test_trainer_saves_metadata_and_loads_best_checkpoint(tmp_path) -> None:
    dataset = _tiny_dataset()
    train_loader = create_data_loader(dataset, batch_size=3, shuffle=True, seed=42)
    validation_loader = create_data_loader(dataset, batch_size=3, shuffle=False, seed=42)
    checkpoint_path = tmp_path / "tiny.pt"
    model = _tiny_model()
    trainer = ModelTrainer(
        model,
        TrainingConfig(
            epochs=3,
            batch_size=3,
            learning_rate=0.01,
            early_stopping_patience=2,
            scheduler_patience=1,
            checkpoint_path=checkpoint_path,
        ),
        device="cpu",
    )
    result = trainer.fit(train_loader, validation_loader)
    assert result.best_epoch >= 1
    assert len(result.history.train_loss) >= 1
    assert checkpoint_path.exists()

    restored = _tiny_model()
    metadata = load_checkpoint(restored, checkpoint_path, device="cpu")
    assert metadata["checkpoint_schema_version"] == 1
    assert metadata["model_class"] == "CharacterCNN"
    assert metadata["model_config"]["encoder"]["vocab_size"] == 12
    with torch.inference_mode():
        torch.testing.assert_close(model(dataset.tokens), restored(dataset.tokens), rtol=0, atol=0)

    reconstructed, reconstructed_metadata = restore_model_from_checkpoint(
        checkpoint_path, device="cpu"
    )
    assert isinstance(reconstructed, CharacterCNN)
    assert reconstructed_metadata["epoch"] == result.best_epoch
    with torch.inference_mode():
        torch.testing.assert_close(
            model(dataset.tokens), reconstructed(dataset.tokens), rtol=0, atol=0
        )


def test_device_detection_honors_cpu() -> None:
    assert detect_device("cpu").type == "cpu"
    with pytest.raises(ValueError, match="preferred device"):
        detect_device("quantum")
