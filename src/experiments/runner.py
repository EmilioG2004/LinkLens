"""End-to-end controlled experiment runner for LinkLens.

AI assistance attribution: this module was generated with OpenAI Codex
assistance and must be reviewed, tested, and understood by the submitting
student. It never contacts URLs contained in the dataset.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch import nn

from src.classifiers import (
    CharacterCNN,
    CharacterCNNConfig,
    CharacterEncoderConfig,
    HybridClassifier,
    HybridConfig,
    LexicalLogisticClassifier,
    MajorityClassifier,
    TfidfClassifier,
)
from src.config import PROJECT_ROOT
from src.evaluation import EvaluationResult, ModelEvaluator, save_json, select_f1_threshold
from src.preprocessing import CharacterTokenizer, URLFeatureExtractor
from src.services.adapters import LexicalURLPredictor, NeuralURLPredictor
from src.training import (
    ModelTrainer,
    TrainingConfig,
    URLDataset,
    create_data_loader,
    detect_device,
    set_reproducible_seed,
)

from .analysis import (
    distribution_shift_summary,
    error_examples,
    metric_row,
    performance_by_url_length,
    reserved_edge_case_scores,
)
from .config import ExperimentConfig
from .data import load_experiment_frames
from .plotting import (
    plot_class_distribution,
    plot_confusion_matrices,
    plot_curves,
    plot_experiment_table,
    plot_latency,
    plot_length_analysis,
    plot_model_comparison,
    plot_training_curves,
)
from .release import ReleaseLayout, experiment_provenance


@dataclass(frozen=True, slots=True)
class ExperimentRunResult:
    """Small handoff object pointing to the evidence created by a run."""

    generation_id: str
    recommended_model: str
    result_directory: Path
    checkpoint_directory: Path
    model_comparison_path: Path
    metrics_path: Path
    manifest_path: Path
    metadata_path: Path
    pointer_path: Path
    model_count: int


@dataclass(slots=True)
class _NeuralRun:
    name: str
    model: nn.Module
    validation: EvaluationResult
    threshold: float
    history: dict[str, list[float]]
    checkpoint: Path
    uses_lexical_features: bool


class ExperimentRunner:
    """Coordinate training, validation selection, final testing, and evidence output."""

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.output_root = config.output_directory
        self.checkpoint_root = config.checkpoint_directory
        self.output = self.output_root
        self.figures = self.output / "figures"
        self.checkpoints = self.checkpoint_root
        self.device = detect_device(config.device)
        self.extractor = URLFeatureExtractor()

    def run(self) -> ExperimentRunResult:
        """Stage, validate, and atomically publish one immutable generation."""

        layout = ReleaseLayout.from_config(self.config)
        layout.prepare()
        self.output = layout.staged_results
        self.figures = self.output / "figures"
        self.checkpoints = layout.staged_checkpoints
        try:
            staged = self._run_staged(layout)
            self._validate_staged_release(layout, expected_models=staged.model_count)
            layout.publish()
        except BaseException as exc:
            layout.record_failure(exc)
            raise

        def published_result(path: Path) -> Path:
            return layout.final_results / path.relative_to(layout.staged_results)

        return ExperimentRunResult(
            generation_id=layout.generation_id,
            recommended_model=staged.recommended_model,
            result_directory=layout.final_results,
            checkpoint_directory=layout.final_checkpoints,
            model_comparison_path=published_result(staged.model_comparison_path),
            metrics_path=published_result(staged.metrics_path),
            manifest_path=layout.final_checkpoints / "manifest.json",
            metadata_path=published_result(staged.metadata_path),
            pointer_path=layout.pointer_path,
            model_count=staged.model_count,
        )

    def _run_staged(self, layout: ReleaseLayout) -> ExperimentRunResult:
        """Execute into private staging paths without changing the active release."""

        set_reproducible_seed(self.config.seed)
        self.figures.mkdir(parents=True, exist_ok=True)
        frames = load_experiment_frames(
            self.config.data_directory,
            train_limit=self.config.train_limit,
            validation_limit=self.config.validation_limit,
            test_limit=self.config.test_limit,
            seed=self.config.seed,
        )
        provenance = experiment_provenance(self.config, frames)
        resolved_config = self.config.to_dict()
        resolved_config["generation_id"] = layout.generation_id
        save_json(resolved_config, self.output / "run_config.json")
        train_urls = frames.train["url"].astype(str).tolist()
        validation_urls = frames.validation["url"].astype(str).tolist()
        train_labels = frames.train["label"].to_numpy(dtype=np.int64)
        validation_labels = frames.validation["label"].to_numpy(dtype=np.int64)

        train_features = self.extractor.transform(train_urls)
        validation_features = self.extractor.transform(validation_urls)
        scaler = StandardScaler().fit(train_features)
        scaled_train_features = scaler.transform(train_features).astype(np.float32)
        scaled_validation_features = scaler.transform(validation_features).astype(np.float32)

        tokenizer = CharacterTokenizer(max_length=self.config.max_url_length).fit(train_urls)
        train_tokens = tokenizer.transform(train_urls)
        validation_tokens = tokenizer.transform(validation_urls)

        validation_results: dict[str, EvaluationResult] = {}
        traditional_models: dict[str, Any] = {}
        application_predictors: dict[str, Any] = {}
        thresholds: dict[str, float] = {}
        manifest_entries: list[dict[str, Any]] = []

        majority = MajorityClassifier().fit(train_urls, train_labels)
        majority_validation = ModelEvaluator.evaluate_traditional(
            majority, validation_urls, validation_labels, threshold=0.5, split="validation"
        )
        majority_name = majority_validation.model_name
        validation_results[majority_name] = majority_validation
        traditional_models[majority_name] = (majority, "urls")
        application_predictors[majority_name] = majority
        thresholds[majority_name] = 0.5

        lexical = LexicalLogisticClassifier(random_state=self.config.seed).fit(
            train_features, train_labels
        )
        lexical_validation_initial = ModelEvaluator.evaluate_traditional(
            lexical,
            validation_features,
            validation_labels,
            threshold=0.5,
            split="validation",
        )
        lexical_threshold = select_f1_threshold(
            validation_labels, lexical_validation_initial.scores
        ).threshold
        lexical_validation = ModelEvaluator.evaluate_traditional(
            lexical,
            validation_features,
            validation_labels,
            threshold=lexical_threshold,
            split="validation",
        )
        lexical_name = lexical_validation.model_name
        validation_results[lexical_name] = lexical_validation
        traditional_models[lexical_name] = (lexical, "features")
        application_predictors[lexical_name] = LexicalURLPredictor(lexical, self.extractor)
        thresholds[lexical_name] = lexical_threshold
        self._save_lexical_importance(lexical)

        tfidf = TfidfClassifier(
            min_df=self.config.tfidf_min_df,
            max_features=self.config.tfidf_max_features,
            random_state=self.config.seed,
        ).fit(train_urls, train_labels)
        tfidf_validation_initial = ModelEvaluator.evaluate_traditional(
            tfidf, validation_urls, validation_labels, threshold=0.5, split="validation"
        )
        tfidf_threshold = select_f1_threshold(
            validation_labels, tfidf_validation_initial.scores
        ).threshold
        tfidf_validation = ModelEvaluator.evaluate_traditional(
            tfidf,
            validation_urls,
            validation_labels,
            threshold=tfidf_threshold,
            split="validation",
        )
        tfidf_name = tfidf_validation.model_name
        validation_results[tfidf_name] = tfidf_validation
        traditional_models[tfidf_name] = (tfidf, "urls")
        application_predictors[tfidf_name] = tfidf
        thresholds[tfidf_name] = tfidf_threshold

        histories: dict[str, dict[str, list[float]]] = {}
        neural_runs: dict[str, _NeuralRun] = {}
        tuning_table = pd.DataFrame()
        ablation_table = pd.DataFrame()
        if self.config.run_neural:
            datasets = self._neural_datasets(
                train_tokens,
                validation_tokens,
                train_labels,
                validation_labels,
                scaled_train_features,
                scaled_validation_features,
            )
            character_model = CharacterCNN(
                CharacterCNNConfig(
                    encoder=CharacterEncoderConfig(
                        vocab_size=tokenizer.vocab_size,
                        embedding_dim=self.config.embedding_dim,
                        num_filters=self.config.num_filters,
                        kernel_sizes=(3, 5, 7),
                        padding_idx=tokenizer.padding_index,
                        encoder_type="cnn",
                    ),
                    hidden_dim=self.config.hidden_dim,
                    dropout=self.config.dropout,
                )
            )
            character_run = self._train_neural(
                "character_cnn", character_model, datasets, uses_lexical_features=False
            )
            neural_runs[character_run.name] = character_run
            validation_results[character_run.name] = character_run.validation
            thresholds[character_run.name] = character_run.threshold
            histories[character_run.name] = character_run.history

            if self.config.run_tuning:
                _, tuning_table, tuning_histories = self._run_tuning(tokenizer, datasets)
                histories.update(tuning_histories)
                selected_configuration = tuning_table.loc[tuning_table["selected"]].iloc[0]
                # Refit the selected configuration from a fresh initialization
                # using the common final-training epoch budget. Tuning trials do
                # not receive an unfair test comparison after shorter budgets.
                selected_hybrid = self._train_neural(
                    "hybrid",
                    self._hybrid_model(
                        tokenizer,
                        encoder_type="cnn",
                        use_lexical=True,
                        embedding_dim=int(selected_configuration["embedding_dim"]),
                        num_filters=int(selected_configuration["num_filters"]),
                        dropout=float(selected_configuration["dropout"]),
                    ),
                    datasets,
                    uses_lexical_features=True,
                    epochs=self.config.epochs,
                    learning_rate=float(selected_configuration["learning_rate"]),
                    weight_decay=float(selected_configuration["weight_decay"]),
                )
                histories[selected_hybrid.name] = selected_hybrid.history
            else:
                selected_hybrid = self._train_neural(
                    "hybrid",
                    self._hybrid_model(tokenizer, encoder_type="cnn", use_lexical=True),
                    datasets,
                    uses_lexical_features=True,
                )
                histories[selected_hybrid.name] = selected_hybrid.history
            selected_hybrid.name = "hybrid"
            selected_hybrid.validation = self._rename_evaluation(
                selected_hybrid.validation, "hybrid"
            )
            neural_runs[selected_hybrid.name] = selected_hybrid
            validation_results[selected_hybrid.name] = selected_hybrid.validation
            thresholds[selected_hybrid.name] = selected_hybrid.threshold

            if self.config.run_ablation:
                ablation_table = self._run_ablation(tokenizer, datasets)

        # Freeze the application recommendation from validation before any test
        # labels, scores, metrics, or figures are computed.
        recommended = self._select_recommended(validation_results)

        # All selection is now frozen. Test labels were previously checked only for
        # column presence; test-derived counts, metrics, and plots begin here.
        frames.assert_valid(check_test_labels=True)
        plot_class_distribution(dict(frames.items()), self.figures)
        test_results: dict[str, EvaluationResult] = {}
        test_urls = frames.test["url"].astype(str).tolist()
        test_labels = frames.test["label"].to_numpy(dtype=np.int64)
        test_features = self.extractor.transform(test_urls)
        for name, (model, input_type) in traditional_models.items():
            inputs = test_features if input_type == "features" else test_urls
            test_results[name] = ModelEvaluator.evaluate_traditional(
                model,
                inputs,
                test_labels,
                threshold=thresholds[name],
                split="test",
            )

        if neural_runs:
            test_tokens = tokenizer.transform(test_urls)
            scaled_test_features = scaler.transform(test_features).astype(np.float32)
            test_dataset = URLDataset(test_tokens, test_labels, scaled_test_features)
            test_loader = create_data_loader(
                test_dataset,
                batch_size=self.config.batch_size,
                shuffle=False,
                seed=self.config.seed + 300,
            )
            for name, neural_run in neural_runs.items():
                test_results[name] = ModelEvaluator.evaluate_neural(
                    neural_run.model,
                    test_loader,
                    model_name=name,
                    threshold=neural_run.threshold,
                    split="test",
                    device=self.device,
                )
                application_predictors[name] = NeuralURLPredictor(
                    neural_run.model,
                    tokenizer,
                    feature_scaler=scaler if neural_run.uses_lexical_features else None,
                    feature_extractor=self.extractor,
                    model_name=name,
                )

        tokenizer.save(self.checkpoints / "character_tokenizer.json")
        joblib.dump(scaler, self.checkpoints / "lexical_scaler.joblib")
        for name in application_predictors:
            if name in neural_runs:
                entry: dict[str, Any] = {
                    "name": name,
                    "artifact": neural_runs[name].checkpoint.name,
                    "format": "neural_checkpoint",
                    "threshold": thresholds[name],
                    "tokenizer": "character_tokenizer.json",
                    "validation_pr_auc": validation_results[name].metrics.pr_auc,
                }
                if neural_runs[name].uses_lexical_features:
                    entry["scaler"] = "lexical_scaler.joblib"
                manifest_entries.append(entry)
            else:
                artifact = f"{name}.joblib"
                # Persist the portable classifier itself. Shared service adapters
                # reconstruct raw-URL inference without pickling runner internals.
                joblib.dump(traditional_models[name][0], self.checkpoints / artifact)
                manifest_entries.append(
                    {
                        "name": name,
                        "artifact": artifact,
                        "format": "joblib",
                        "threshold": thresholds[name],
                        "validation_pr_auc": validation_results[name].metrics.pr_auc,
                    }
                )

        comparison = pd.DataFrame([metric_row(result) for result in test_results.values()])
        comparison = comparison.sort_values(["pr_auc", "f1"], ascending=False).reset_index(
            drop=True
        )
        comparison_path = self.output / "model_comparison.csv"
        comparison.to_csv(comparison_path, index=False)

        validation_table = pd.DataFrame(
            [metric_row(result) for result in validation_results.values()]
        ).sort_values(["pr_auc", "f1"], ascending=False)
        validation_table.to_csv(self.output / "model_selection_validation.csv", index=False)
        if not tuning_table.empty:
            tuning_table.to_csv(self.output / "hyperparameter_tuning.csv", index=False)
        else:
            self._empty_tuning_table().to_csv(
                self.output / "hyperparameter_tuning.csv", index=False
            )
        if not ablation_table.empty:
            ablation_table.to_csv(self.output / "ablation_results.csv", index=False)
        else:
            self._empty_ablation_table().to_csv(self.output / "ablation_results.csv", index=False)

        recommended_result = test_results[recommended]
        errors = error_examples(
            frames.test,
            recommended_result,
            limit_per_type=self.config.error_examples_per_class,
        )
        errors.to_csv(self.output / "error_analysis.csv", index=False)
        length_table = performance_by_url_length(frames.test, recommended_result)
        length_table.to_csv(self.output / "performance_by_url_length.csv", index=False)
        edge_cases = reserved_edge_case_scores(application_predictors[recommended])
        edge_cases.insert(0, "model", recommended)
        edge_cases.to_csv(self.output / "edge_case_analysis.csv", index=False)

        metrics_payload = {
            "generation_id": layout.generation_id,
            "recommended_model": recommended,
            "selection_split": "validation",
            "models": {
                name: {
                    **result.metrics.to_dict(),
                    "threshold": result.threshold,
                    "mean_latency_ms": result.mean_latency_ms,
                    "sample_count": result.sample_count,
                }
                for name, result in test_results.items()
            },
        }
        metrics_path = save_json(metrics_payload, self.output / "metrics.json")
        save_json(
            {
                "validation": {
                    name: result.to_dict(include_predictions=False)
                    for name, result in validation_results.items()
                },
                "test": {
                    name: result.to_dict(include_predictions=False)
                    for name, result in test_results.items()
                },
            },
            self.output / "evaluation_details.json",
        )
        save_json(histories, self.output / "training_history.json")
        save_json(
            distribution_shift_summary(frames.train, frames.test),
            self.output / "distribution_shift.json",
        )
        metadata_path = save_json(
            {
                "generation_id": layout.generation_id,
                "config": resolved_config,
                "device": str(self.device),
                "provenance": provenance,
                "sample_membership": frames.summary(),
                "feature_names": list(self.extractor.feature_names),
                "feature_count": len(self.extractor.feature_names),
                "tokenizer": {
                    "fit_split": "train",
                    "vocab_size": tokenizer.vocab_size,
                    "max_length": tokenizer.max_length,
                },
                "selection_protocol": {
                    "thresholds_and_hyperparameters": "validation only",
                    "ranking": "validation PR-AUC, then F1, then stable model name",
                    "test_use": (
                        "membership sampled without labels; metrics computed once "
                        "after choices were frozen"
                    ),
                    "positive_class": "phishing (1)",
                },
            },
            self.output / "experiment_metadata.json",
        )

        manifest_path = save_json(
            {
                "schema_version": 1,
                "generation_id": layout.generation_id,
                "created_at_utc": layout.created_at_utc,
                "recommended_model": recommended,
                "models": manifest_entries,
            },
            self.checkpoints / "manifest.json",
        )

        plot_model_comparison(comparison, self.figures)
        plot_latency(comparison, self.figures)
        plot_confusion_matrices(list(test_results.values()), self.figures)
        plot_curves(list(test_results.values()), self.figures)
        plot_length_analysis(length_table, self.figures)
        if histories:
            plot_training_curves(histories, self.figures)
        if not tuning_table.empty:
            plot_experiment_table(
                tuning_table,
                category="configuration",
                title="Validation-only hyperparameter tuning",
                filename="hyperparameter_tuning.png",
                directory=self.figures,
            )
        if not ablation_table.empty:
            plot_experiment_table(
                ablation_table,
                category="variant",
                title="Controlled 2×2 architecture ablation (validation)",
                filename="ablation_study.png",
                directory=self.figures,
            )

        return ExperimentRunResult(
            generation_id=layout.generation_id,
            recommended_model=recommended,
            result_directory=layout.staged_results,
            checkpoint_directory=layout.staged_checkpoints,
            model_comparison_path=comparison_path,
            metrics_path=metrics_path,
            manifest_path=manifest_path,
            metadata_path=metadata_path,
            pointer_path=layout.pointer_path,
            model_count=len(test_results),
        )

    def _validate_staged_release(
        self,
        layout: ReleaseLayout,
        *,
        expected_models: int,
    ) -> None:
        """Load and score every staged artifact before advancing current.json."""

        # Imported lazily so importing experiment configuration never loads model
        # artifacts or inspects prepared data.
        from src.services.bootstrap import load_url_predictors

        manifest_path = layout.staged_checkpoints / "manifest.json"
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        loaded = load_url_predictors(PROJECT_ROOT, layout.staged_checkpoints)
        if loaded.warnings:
            raise RuntimeError(
                "staged model bundle failed validation: " + "; ".join(loaded.warnings)
            )
        if len(loaded.models) != expected_models:
            raise RuntimeError(
                "staged model bundle count mismatch: "
                f"expected {expected_models}, loaded {len(loaded.models)}"
            )
        expected_names = {
            str(entry.get("name")) for entry in payload.get("models", []) if isinstance(entry, dict)
        }
        if set(loaded.models) != expected_names:
            raise RuntimeError("staged model bundle names do not match its manifest")
        if loaded.recommended_model != payload.get("recommended_model"):
            raise RuntimeError("staged model bundle changed the recommended model")
        validation_url = "https://www.example.com/"
        for name, predictor in loaded.models.items():
            score = float(predictor.predict_score(validation_url))
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise RuntimeError(f"staged model {name!r} returned an invalid score")

    def _neural_datasets(
        self,
        train_tokens: np.ndarray,
        validation_tokens: np.ndarray,
        train_labels: np.ndarray,
        validation_labels: np.ndarray,
        train_features: np.ndarray,
        validation_features: np.ndarray,
    ) -> tuple[URLDataset, URLDataset]:
        return (
            URLDataset(train_tokens, train_labels, train_features),
            URLDataset(validation_tokens, validation_labels, validation_features),
        )

    def _loaders(
        self, datasets: tuple[URLDataset, URLDataset], *, batch_size: int
    ) -> tuple[Any, Any]:
        train_dataset, validation_dataset = datasets
        return (
            create_data_loader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                seed=self.config.seed,
            ),
            create_data_loader(
                validation_dataset,
                batch_size=batch_size,
                shuffle=False,
                seed=self.config.seed + 1,
            ),
        )

    def _train_neural(
        self,
        name: str,
        model: nn.Module,
        datasets: tuple[URLDataset, URLDataset],
        *,
        uses_lexical_features: bool,
        epochs: int | None = None,
        learning_rate: float | None = None,
        batch_size: int | None = None,
        weight_decay: float | None = None,
    ) -> _NeuralRun:
        checkpoint = self.checkpoints / f"{name}.pt"
        effective_batch = batch_size or self.config.batch_size
        train_loader, validation_loader = self._loaders(datasets, batch_size=effective_batch)
        trainer = ModelTrainer(
            model,
            TrainingConfig(
                epochs=epochs or self.config.epochs,
                batch_size=effective_batch,
                learning_rate=learning_rate or self.config.learning_rate,
                weight_decay=(self.config.weight_decay if weight_decay is None else weight_decay),
                early_stopping_patience=self.config.early_stopping_patience,
                early_stopping_min_delta=1e-4,
                gradient_clip_norm=5.0,
                scheduler_factor=0.5,
                scheduler_patience=1,
                num_workers=0,
                seed=self.config.seed,
                checkpoint_path=checkpoint,
            ),
            device=self.device,
        )
        training = trainer.fit(train_loader, validation_loader)
        initial = ModelEvaluator.evaluate_neural(
            model,
            validation_loader,
            model_name=name,
            threshold=0.5,
            split="validation",
            device=self.device,
        )
        threshold = select_f1_threshold(initial.labels, initial.scores).threshold
        selected = ModelEvaluator.evaluate_neural(
            model,
            validation_loader,
            model_name=name,
            threshold=threshold,
            split="validation",
            device=self.device,
        )
        return _NeuralRun(
            name=name,
            model=model,
            validation=selected,
            threshold=threshold,
            history=training.history.to_dict(),
            checkpoint=checkpoint,
            uses_lexical_features=uses_lexical_features,
        )

    def _hybrid_model(
        self,
        tokenizer: CharacterTokenizer,
        *,
        encoder_type: str,
        use_lexical: bool,
        embedding_dim: int | None = None,
        num_filters: int | None = None,
        dropout: float | None = None,
    ) -> HybridClassifier:
        # Seed before construction so controlled variants do not inherit RNG
        # state from whichever model happened to run immediately before them.
        set_reproducible_seed(self.config.seed)
        return HybridClassifier(
            HybridConfig(
                encoder=CharacterEncoderConfig(
                    vocab_size=tokenizer.vocab_size,
                    embedding_dim=embedding_dim or self.config.embedding_dim,
                    num_filters=num_filters or self.config.num_filters,
                    kernel_sizes=(3, 5, 7),
                    padding_idx=tokenizer.padding_index,
                    encoder_type=encoder_type,  # type: ignore[arg-type]
                ),
                lexical_feature_dim=len(self.extractor.feature_names),
                lexical_hidden_dim=self.config.lexical_hidden_dim,
                fusion_hidden_dim=self.config.hidden_dim,
                dropout=self.config.dropout if dropout is None else dropout,
                use_character_branch=True,
                use_lexical_branch=use_lexical,
            )
        )

    def _run_tuning(
        self,
        tokenizer: CharacterTokenizer,
        datasets: tuple[URLDataset, URLDataset],
    ) -> tuple[_NeuralRun, pd.DataFrame, dict[str, dict[str, list[float]]]]:
        trials = (
            {
                "configuration": "compact_high_lr",
                "embedding_dim": max(12, self.config.embedding_dim // 2),
                "num_filters": max(16, self.config.num_filters // 2),
                "dropout": 0.20,
                "learning_rate": 1e-3,
                "weight_decay": 1e-4,
            },
            {
                "configuration": "balanced",
                "embedding_dim": self.config.embedding_dim,
                "num_filters": self.config.num_filters,
                "dropout": self.config.dropout,
                "learning_rate": self.config.learning_rate,
                "weight_decay": self.config.weight_decay,
            },
            {
                "configuration": "regularized_low_lr",
                "embedding_dim": max(24, self.config.embedding_dim),
                "num_filters": self.config.num_filters,
                "dropout": 0.50,
                "learning_rate": 3e-4,
                "weight_decay": 5e-4,
            },
        )
        runs: list[_NeuralRun] = []
        rows: list[dict[str, Any]] = []
        histories: dict[str, dict[str, list[float]]] = {}
        for trial in trials:
            name = f"tuning_{trial['configuration']}"
            model = self._hybrid_model(
                tokenizer,
                encoder_type="cnn",
                use_lexical=True,
                embedding_dim=int(trial["embedding_dim"]),
                num_filters=int(trial["num_filters"]),
                dropout=float(trial["dropout"]),
            )
            run = self._train_neural(
                name,
                model,
                datasets,
                uses_lexical_features=True,
                epochs=self.config.tuning_epochs,
                learning_rate=float(trial["learning_rate"]),
                weight_decay=float(trial["weight_decay"]),
            )
            runs.append(run)
            histories[name] = run.history
            rows.append(
                {
                    **trial,
                    "epochs_budget": self.config.tuning_epochs,
                    "validation_f1": run.validation.metrics.f1,
                    "validation_pr_auc": run.validation.metrics.pr_auc,
                    "validation_roc_auc": run.validation.metrics.roc_auc,
                    "validation_loss": min(run.history["validation_loss"]),
                    "selected_threshold": run.threshold,
                }
            )
        selected = max(
            runs,
            key=lambda run: (
                run.validation.metrics.pr_auc,
                run.validation.metrics.f1,
                run.name,
            ),
        )
        table = pd.DataFrame(rows)
        table["selected"] = table["configuration"].eq(selected.name.removeprefix("tuning_"))
        return selected, table, histories

    def _run_ablation(
        self,
        tokenizer: CharacterTokenizer,
        datasets: tuple[URLDataset, URLDataset],
    ) -> pd.DataFrame:
        variants = (
            ("cnn_character_only", "cnn", False),
            ("cnn_hybrid", "cnn", True),
            ("mean_pool_character_only", "mean_pool", False),
            ("mean_pool_hybrid", "mean_pool", True),
        )
        rows: list[dict[str, Any]] = []
        for variant, encoder_type, lexical_branch in variants:
            run = self._train_neural(
                f"ablation_{variant}",
                self._hybrid_model(
                    tokenizer,
                    encoder_type=encoder_type,
                    use_lexical=lexical_branch,
                ),
                datasets,
                uses_lexical_features=lexical_branch,
                epochs=self.config.ablation_epochs,
            )
            rows.append(
                {
                    "variant": variant,
                    "encoder_type": encoder_type,
                    "lexical_branch": lexical_branch,
                    "character_branch": True,
                    "controlled_seed": self.config.seed,
                    "epochs_budget": self.config.ablation_epochs,
                    "validation_f1": run.validation.metrics.f1,
                    "validation_pr_auc": run.validation.metrics.pr_auc,
                    "validation_roc_auc": run.validation.metrics.roc_auc,
                    "validation_loss": min(run.history["validation_loss"]),
                    "selected_threshold": run.threshold,
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def _select_recommended(results: dict[str, EvaluationResult]) -> str:
        return max(
            results,
            key=lambda name: (
                results[name].metrics.pr_auc,
                results[name].metrics.f1,
                name,
            ),
        )

    @staticmethod
    def _rename_evaluation(result: EvaluationResult, name: str) -> EvaluationResult:
        """Preserve measured values while assigning the selected production role."""

        return EvaluationResult(
            model_name=name,
            split=result.split,
            threshold=result.threshold,
            sample_count=result.sample_count,
            mean_latency_ms=result.mean_latency_ms,
            metrics=result.metrics,
            labels=result.labels,
            scores=result.scores,
        )

    def _save_lexical_importance(self, model: LexicalLogisticClassifier) -> None:
        table = pd.DataFrame(
            {
                "feature": self.extractor.feature_names,
                "standardized_logit_coefficient": model.coefficients_,
            }
        )
        table["absolute_coefficient"] = table["standardized_logit_coefficient"].abs()
        table.sort_values("absolute_coefficient", ascending=False).to_csv(
            self.output / "lexical_feature_importance.csv", index=False
        )

    @staticmethod
    def _empty_tuning_table() -> pd.DataFrame:
        return pd.DataFrame(
            columns=[
                "configuration",
                "embedding_dim",
                "num_filters",
                "dropout",
                "learning_rate",
                "weight_decay",
                "epochs_budget",
                "validation_f1",
                "validation_pr_auc",
                "validation_roc_auc",
                "validation_loss",
                "selected_threshold",
                "selected",
            ]
        )

    @staticmethod
    def _empty_ablation_table() -> pd.DataFrame:
        return pd.DataFrame(
            columns=[
                "variant",
                "encoder_type",
                "lexical_branch",
                "character_branch",
                "controlled_seed",
                "epochs_budget",
                "validation_f1",
                "validation_pr_auc",
                "validation_roc_auc",
                "validation_loss",
                "selected_threshold",
            ]
        )
