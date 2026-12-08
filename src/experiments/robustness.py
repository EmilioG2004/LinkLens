"""Aggregate-only robustness audit for frozen LinkLens predictors.

The audit recreates published membership, never retrains or contacts a URL, and
persists no raw URL strings. Data preparation, statistics, and explanation helpers
live in adjacent modules so this file remains focused on orchestration and CLI use.

AI assistance attribution: this module was generated with OpenAI Codex assistance
and must be reviewed and understood by the submitting student.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation import save_json

from .robustness_data import (
    load_external_holdout,
    load_external_provenance,
    load_published_membership,
    matched_format_cohort,
    prepared_domain_groups,
    resolve_project_input,
    shortcut_baseline_aggregate,
    url_format_shortcut_scores,
)
from .robustness_evidence import (
    RESERVED_CASES,
    LoadedPredictorSetProtocol,
    lexical_explanation_rows,
    neural_occlusion_rows,
    relative_artifact,
    score_models,
    write_csv_atomic,
)
from .robustness_statistics import (
    operating_metrics,
    paired_domain_bootstrap_ap_delta,
    select_threshold_at_fpr,
)

_CORE_REFERENCE_MODEL = "character_tfidf_logistic_regression"
_CORE_CHALLENGER_MODEL = "hybrid"


def _output_path(project_root: Path, value: str | Path) -> Path:
    """Resolve a caller-authorized output, including explicit paths outside the repo."""

    path = Path(value)
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def _matched_cohort_evidence(
    frames: Any,
    test_scores: dict[str, np.ndarray],
    predictor_set: LoadedPredictorSetProtocol,
    *,
    seed: int,
) -> dict[str, Any]:
    positions, summary = matched_format_cohort(frames.test, seed=seed)
    if positions.size == 0:
        return {**summary, "models": {}, "status": "no_cross_class_format_strata"}
    labels = frames.test["label"].to_numpy(dtype=np.int64)[positions]
    test_urls = frames.test["url"].astype(str).tolist()
    scores = {
        "url_format_shortcut": url_format_shortcut_scores(test_urls)[positions],
        **{name: values[positions] for name, values in test_scores.items()},
    }
    summary["models"] = {
        name: (
            operating_metrics(labels, values, 0.5)
            if name == "url_format_shortcut"
            else {
                **operating_metrics(
                    labels,
                    values,
                    float(predictor_set.thresholds.get(name, 0.5)),
                ),
                "threshold_source": "published_manifest",
            }
        )
        for name, values in scores.items()
    }
    summary["status"] = "evaluated"
    return summary


def _common_fpr_evidence(
    validation_labels: np.ndarray,
    test_labels: np.ndarray,
    validation_scores: dict[str, np.ndarray],
    test_scores: dict[str, np.ndarray],
    *,
    fpr_budget: float,
) -> tuple[dict[str, Any], dict[str, float]]:
    models: dict[str, Any] = {}
    thresholds: dict[str, float] = {}
    for name in validation_scores:
        selection = select_threshold_at_fpr(
            validation_labels,
            validation_scores[name],
            fpr_budget=fpr_budget,
        )
        threshold = selection["threshold"]
        thresholds[name] = threshold
        models[name] = {
            "selection": selection,
            "validation": operating_metrics(validation_labels, validation_scores[name], threshold),
            "test": operating_metrics(test_labels, test_scores[name], threshold),
        }
    return models, thresholds


def _bootstrap_evidence(
    frames: Any,
    test_scores: dict[str, np.ndarray],
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    if _CORE_REFERENCE_MODEL not in test_scores or _CORE_CHALLENGER_MODEL not in test_scores:
        return {
            "status": "unavailable",
            "reason": "required frozen reference/challenger model was not loaded",
        }
    return {
        "status": "evaluated",
        "reference_model": _CORE_REFERENCE_MODEL,
        "challenger_model": _CORE_CHALLENGER_MODEL,
        "split": "test",
        **paired_domain_bootstrap_ap_delta(
            frames.test["label"].to_numpy(dtype=np.int64),
            test_scores[_CORE_REFERENCE_MODEL],
            test_scores[_CORE_CHALLENGER_MODEL],
            frames.test["domain_group"].astype(str).tolist(),
            replicates=replicates,
            seed=seed,
        ),
    }


def _external_evidence(
    external_csv: str | Path | None,
    external_provenance: str | Path | None,
    *,
    data_directory: Path,
    models: Any,
    thresholds: dict[str, float],
    url_column: str,
    label_column: str,
    batch_size: int,
) -> dict[str, Any]:
    if external_csv is None:
        if external_provenance is not None:
            raise ValueError("external_provenance requires external_csv")
        return {"status": "not_provided"}
    frame, summary = load_external_holdout(
        external_csv,
        excluded_domain_groups=prepared_domain_groups(data_directory),
        url_column=url_column,
        label_column=label_column,
    )
    source = (
        load_external_provenance(external_provenance, external_csv=external_csv)
        if external_provenance is not None
        else {"status": "not_provided"}
    )
    if "sample_rows" in source and int(source["sample_rows"]) != int(summary["input_rows"]):
        raise ValueError("external provenance sample count does not match the CSV")
    evidence: dict[str, Any] = {
        "status": "evaluated",
        "provenance": source,
        "cohort": summary,
        "models": {},
    }
    if frame.empty:
        evidence["status"] = "no_eligible_rows_after_overlap_filter"
        return evidence
    labels = frame["label"].to_numpy(dtype=np.int64)
    scores = score_models(
        models,
        frame["url"].astype(str).tolist(),
        batch_size=batch_size,
    )
    evidence["models"] = {
        name: {
            "threshold": thresholds[name],
            "threshold_source": "published_PhiUSIIL_validation_common_fpr_budget",
            **operating_metrics(labels, values, thresholds[name]),
        }
        for name, values in scores.items()
    }
    return evidence


def _interpretability_evidence(
    root: Path,
    output: Path,
    models: Any,
    reserved_scores: dict[str, dict[str, float]],
    *,
    batch_size: int,
) -> dict[str, Any]:
    lexical_path = output.with_name(f"{output.stem}_lexical_explanations.csv")
    occlusion_path = output.with_name(f"{output.stem}_neural_occlusion.csv")
    lexical_rows = lexical_explanation_rows(models, reserved_scores)
    occlusion_rows = neural_occlusion_rows(models, batch_size=batch_size)
    write_csv_atomic(
        lexical_path,
        lexical_rows,
        (
            "case",
            "model",
            "model_score",
            "absolute_rank",
            "feature",
            "feature_value",
            "signed_logit_contribution",
            "direction",
        ),
    )
    write_csv_atomic(
        occlusion_path,
        occlusion_rows,
        (
            "case",
            "model",
            "baseline_score",
            "start",
            "end",
            "score_delta_when_masked",
            "absolute_rank",
        ),
    )
    return {
        "lexical_explanations": relative_artifact(lexical_path, root),
        "lexical_rows": len(lexical_rows),
        "lexical_semantics": (
            "signed contributions are standardized-feature logit contributions; "
            "positive values increase the phishing logit and are not causal"
        ),
        "neural_occlusion": relative_artifact(occlusion_path, root),
        "neural_occlusion_rows": len(occlusion_rows),
        "neural_occlusion_semantics": (
            "score change after masking a bounded character span; sensitivity, not causality"
        ),
    }


def run_robustness_audit(
    project_root: str | Path,
    *,
    external_csv: str | Path | None = None,
    external_provenance: str | Path | None = None,
    external_url_column: str = "url",
    external_label_column: str = "label",
    output_path: str | Path = "results/robustness_audit.json",
    fpr_budget: float = 0.001,
    bootstrap_replicates: int = 2_000,
    seed: int | None = None,
    batch_size: int = 1_024,
    predictor_set: LoadedPredictorSetProtocol | None = None,
) -> dict[str, Any]:
    """Run the aggregate-only audit against historical bundled artifacts."""

    root = Path(project_root).resolve()
    frames, metadata = load_published_membership(root)
    config = metadata["config"]
    audit_seed = int(config["seed"]) if seed is None else int(seed)
    data_directory = resolve_project_input(root, str(config["data_directory"]))
    if predictor_set is None:
        from src.services.bootstrap import load_url_predictors

        predictor_set = load_url_predictors(root, use_pointer=False)
    models = dict(predictor_set.models)
    if not models:
        raise RuntimeError("no frozen URL predictors were loaded")

    validation_urls = frames.validation["url"].astype(str).tolist()
    test_urls = frames.test["url"].astype(str).tolist()
    validation_labels = frames.validation["label"].to_numpy(dtype=np.int64)
    test_labels = frames.test["label"].to_numpy(dtype=np.int64)
    validation_scores = score_models(models, validation_urls, batch_size=batch_size)
    test_scores = score_models(models, test_urls, batch_size=batch_size)
    common_fpr, selected_thresholds = _common_fpr_evidence(
        validation_labels,
        test_labels,
        validation_scores,
        test_scores,
        fpr_budget=fpr_budget,
    )

    case_names = list(RESERVED_CASES)
    case_scores = score_models(models, list(RESERVED_CASES.values()), batch_size=batch_size)
    reserved_scores = {
        case: {name: float(scores[index]) for name, scores in case_scores.items()}
        for index, case in enumerate(case_names)
    }
    output = _output_path(root, output_path)
    interpretation = _interpretability_evidence(
        root,
        output,
        models,
        reserved_scores,
        batch_size=batch_size,
    )
    payload: dict[str, Any] = {
        "schema_version": 1,
        "safety": {
            "raw_urls_persisted": False,
            "network_requests": False,
            "models_retrained": False,
            "external_thresholds_refit": False,
        },
        "published_membership": {
            "matches_metadata": True,
            "seed": int(config["seed"]),
            "limits": {
                "train": config.get("train_limit"),
                "validation": config.get("validation_limit"),
                "test": config.get("test_limit"),
            },
            "observed": frames.summary(),
        },
        "frozen_models": {
            "names": list(models),
            "recommended_model": predictor_set.recommended_model,
            "loader_warning_count": len(getattr(predictor_set, "warnings", ())),
            "artifact_source": "historical_bundle_not_production_pointer",
        },
        "url_format_shortcut_baseline": {
            name: shortcut_baseline_aggregate(frame) for name, frame in frames.items()
        },
        "matched_test_cohort": _matched_cohort_evidence(
            frames,
            test_scores,
            predictor_set,
            seed=audit_seed,
        ),
        "paired_domain_bootstrap": _bootstrap_evidence(
            frames,
            test_scores,
            replicates=bootstrap_replicates,
            seed=audit_seed,
        ),
        "common_validation_fpr_budget": {
            "budget": fpr_budget,
            "selection_rule": "maximize validation recall subject to FPR <= budget",
            "models": common_fpr,
        },
        "reserved_counterfactual_scores": reserved_scores,
        "external_holdout": _external_evidence(
            external_csv,
            external_provenance,
            data_directory=data_directory,
            models=models,
            thresholds=selected_thresholds,
            url_column=external_url_column,
            label_column=external_label_column,
            batch_size=batch_size,
        ),
        "interpretability_artifacts": interpretation,
    }
    save_json(payload, output)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit frozen LinkLens models for URL-format shortcuts and optional external transfer."
        )
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    parser.add_argument("--external-csv", type=Path)
    parser.add_argument("--external-provenance", type=Path)
    parser.add_argument("--external-url-column", default="url")
    parser.add_argument("--external-label-column", default="label")
    parser.add_argument("--output", type=Path, default=Path("results/robustness_audit.json"))
    parser.add_argument("--fpr-budget", type=float, default=0.001)
    parser.add_argument("--bootstrap-replicates", type=int, default=2_000)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch-size", type=int, default=1_024)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = run_robustness_audit(
        args.project_root,
        external_csv=args.external_csv,
        external_provenance=args.external_provenance,
        external_url_column=args.external_url_column,
        external_label_column=args.external_label_column,
        output_path=args.output,
        fpr_budget=args.fpr_budget,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
        batch_size=args.batch_size,
    )
    print(f"Robustness audit saved: {args.output}")
    print(f"Published membership verified: {payload['published_membership']['matches_metadata']}")
    print(f"External holdout: {payload['external_holdout']['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
