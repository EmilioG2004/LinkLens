"""AI-assisted tests for traditional adapters and custom neural architectures."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.classifiers.factory import ModelFactory
from src.classifiers.neural import (
    CharacterCNN,
    CharacterCNNConfig,
    CharacterEncoder,
    CharacterEncoderConfig,
    HybridClassifier,
    HybridConfig,
)
from src.classifiers.traditional import (
    LexicalLogisticClassifier,
    MajorityClassifier,
    TfidfClassifier,
)


def test_majority_baseline_uses_training_prevalence() -> None:
    model = MajorityClassifier().fit(None, [0, 1, 1, 1])
    np.testing.assert_allclose(model.predict_scores(["a", "b"]), [0.75, 0.75])
    np.testing.assert_array_equal(model.predict(["a", "b"]), [1, 1])


def test_majority_rejects_nonbinary_labels() -> None:
    with pytest.raises(ValueError, match="binary"):
        MajorityClassifier().fit(None, [0, 2])


def test_lexical_logistic_fit_explain_and_round_trip(tmp_path) -> None:
    features = np.array([[0.0, 0.0], [0.2, 0.1], [2.0, 3.0], [3.0, 2.0]], dtype=float)
    labels = np.array([0, 0, 1, 1])
    model = LexicalLogisticClassifier(class_weight=None).fit(features, labels)
    scores = model.predict_scores(features)
    assert scores.shape == (4,)
    assert scores[3] > scores[0]
    assert model.feature_contributions(features).shape == features.shape

    artifact = model.save(tmp_path / "lexical.joblib")
    loaded = LexicalLogisticClassifier.load(artifact)
    np.testing.assert_allclose(loaded.predict_scores(features), scores)


def test_tfidf_classifier_fit_and_round_trip(tmp_path) -> None:
    urls = [
        "https://safe.example/path",
        "https://docs.example/guide",
        "http://verify-account.test/login",
        "http://secure-update.test/auth",
    ]
    labels = [0, 0, 1, 1]
    model = TfidfClassifier(ngram_range=(2, 3), min_df=1, max_features=500, class_weight=None).fit(
        urls, labels
    )
    scores = model.predict_scores(urls)
    assert scores.shape == (4,)
    loaded = TfidfClassifier.load(model.save(tmp_path / "tfidf.joblib"))
    np.testing.assert_allclose(loaded.predict_scores(urls), scores)


def test_character_cnn_output_shape_and_gradient_with_short_sequences() -> None:
    config = CharacterCNNConfig(
        encoder=CharacterEncoderConfig(
            vocab_size=32,
            embedding_dim=8,
            num_filters=4,
            kernel_sizes=(3, 5),
        ),
        hidden_dim=10,
        dropout=0.1,
    )
    model = CharacterCNN(config)
    tokens = torch.randint(1, 32, (5, 3))
    logits = model(tokens)
    assert logits.shape == (5,)
    logits.sum().backward()
    assert model.encoder.embedding.weight.grad is not None


def test_mean_pool_ablation_is_order_insensitive() -> None:
    encoder = CharacterEncoder(
        CharacterEncoderConfig(
            vocab_size=16,
            embedding_dim=6,
            encoder_type="mean_pool",
        )
    )
    first = torch.tensor([[1, 2, 3, 0]])
    permuted = torch.tensor([[3, 1, 2, 0]])
    torch.testing.assert_close(encoder(first), encoder(permuted))


@pytest.mark.parametrize(
    ("use_character", "use_lexical"), [(True, True), (True, False), (False, True)]
)
def test_hybrid_supports_branch_ablations(use_character: bool, use_lexical: bool) -> None:
    config = HybridConfig(
        encoder=CharacterEncoderConfig(
            vocab_size=24,
            embedding_dim=8,
            num_filters=4,
            kernel_sizes=(3, 4),
        ),
        lexical_feature_dim=3,
        lexical_hidden_dim=5,
        fusion_hidden_dim=7,
        use_character_branch=use_character,
        use_lexical_branch=use_lexical,
    )
    model = HybridClassifier(config)
    tokens = torch.randint(1, 24, (4, 8)) if use_character else None
    features = torch.randn(4, 3) if use_lexical else None
    assert model(tokens, features).shape == (4,)


def test_factory_constructs_neural_model_from_nested_mapping() -> None:
    model = ModelFactory.create(
        "character_cnn",
        {
            "encoder": {
                "vocab_size": 20,
                "embedding_dim": 4,
                "num_filters": 3,
                "kernel_sizes": (2, 3),
            },
            "hidden_dim": 6,
        },
    )
    assert isinstance(model, CharacterCNN)
