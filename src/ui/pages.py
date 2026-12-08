"""Four presentation-only Streamlit pages for LinkLens.

AI attribution: this module was generated with OpenAI Codex assistance and must
be reviewed and understood by the submitting student before submission.
"""

from __future__ import annotations

from typing import Any

from src.services import (
    AppContext,
    BatchInputError,
    BatchProcessor,
    LinkLensServiceError,
)

from .artifacts import ResultCatalog, flatten_metric_payload, score_histogram
from .theme import render_header


def _non_clickable_url_columns(st: Any, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Force URL-like fields to render as inert text instead of clickable links."""

    if not rows:
        return {}
    return {
        column: st.column_config.TextColumn(column)
        for column in rows[0]
        if any(token in column.casefold() for token in ("url", "uri", "link"))
    }


def _service_or_notice(st: Any, context: AppContext) -> Any | None:
    if context.service is not None:
        return context.service
    st.warning(
        "No trained model artifacts are available. Complete training and place the "
        "generated manifest/checkpoints in `models/checkpoints/`; this page will not "
        "substitute mock predictions."
    )
    for warning in context.warnings:
        st.caption(warning)
    return None


def _show_prediction(st: Any, result: Any) -> None:
    columns = st.columns(4)
    columns[0].metric("Classification", result.predicted_label.title())
    columns[1].metric("Model phishing score", f"{result.phishing_score:.3f}")
    columns[2].metric("Risk band", result.risk_category)
    columns[3].metric("Inference latency", f"{result.latency_ms:.2f} ms")
    st.caption(
        f"Model: {result.model_name} · decision threshold: {result.threshold:.3f}. "
        + result.disclaimer
    )
    if result.lexical_indicators:
        st.subheader("Observed lexical indicators")
        for indicator in result.lexical_indicators:
            st.markdown(f"- {indicator}")
        st.caption("Indicators are descriptive observations, not proof or causal explanations.")
    else:
        st.info("No configured lexical warning rules were triggered for this input.")


def render_scanner(st: Any, context: AppContext) -> None:
    """Render validated single-URL inference and cross-model comparison."""

    render_header(
        st,
        "LIVE TRIAGE",
        "URL Scanner",
        "Compare trained phishing detectors without opening, resolving, or contacting the submitted URL.",
    )
    service = _service_or_notice(st, context)
    if service is None:
        return
    st.markdown("#### Safe demonstration input")
    st.code("https://signin.example/account/verify?session=demo", language=None)
    models = service.available_models
    default_index = (
        models.index(service.recommended_model) if service.recommended_model in models else 0
    )
    with st.form("scanner_form"):
        url = st.text_input(
            "URL to analyze",
            placeholder="https://portal.example/path",
            help="Only the URL string is inspected. LinkLens never visits it.",
        )
        model_name = st.selectbox("Model", models, index=default_index)
        submitted = st.form_submit_button("Analyze URL", type="primary")
    if submitted:
        try:
            with st.spinner("Running offline inference…"):
                result = service.scan(url, model_name)
            st.session_state["latest_scan"] = (url, model_name, result)
            _show_prediction(st, result)
        except LinkLensServiceError as exc:
            st.error(str(exc))

    latest = st.session_state.get("latest_scan")
    if latest and latest[0] == url and st.button("Compare all trained models"):
        try:
            comparison = service.compare(url)
        except LinkLensServiceError as exc:
            st.error(str(exc))
        else:
            st.dataframe(
                [
                    {
                        "model": item.model_name,
                        "classification": item.predicted_label,
                        "score": round(item.phishing_score, 5),
                        "threshold": round(item.threshold, 5),
                        "latency_ms": round(item.latency_ms, 3),
                    }
                    for item in comparison.predictions
                ],
                use_container_width=True,
                hide_index=True,
            )
            for name, message in comparison.errors.items():
                st.warning(f"{name}: {message}")


def render_batch(st: Any, context: AppContext) -> None:
    """Render bounded CSV analysis and formula-safe result download."""

    render_header(
        st,
        "BOUNDED ANALYSIS",
        "Batch Analysis",
        "Analyze a UTF-8 CSV with a `url` column. Uploads are limited to 2 MB and 10,000 rows.",
    )
    service = _service_or_notice(st, context)
    if service is None:
        return
    processor = BatchProcessor(service)
    model_name = st.selectbox("Model for this batch", service.available_models, key="batch_model")
    uploaded = st.file_uploader("Upload CSV", type=("csv",), accept_multiple_files=False)
    if uploaded is not None and st.button("Analyze batch", type="primary"):
        try:
            with st.spinner("Validating and analyzing rows…"):
                result = processor.analyze_csv(uploaded.getvalue(), model_name=model_name)
            st.session_state["batch_result"] = result
        except (BatchInputError, LinkLensServiceError) as exc:
            st.error(str(exc))

    result = st.session_state.get("batch_result")
    if result is None:
        st.info("No batch has been analyzed in this session.")
        return
    summary = result.summary
    metrics = st.columns(4)
    metrics[0].metric("Analyzed", summary.analyzed_rows)
    metrics[1].metric("Flagged phishing", summary.phishing_rows)
    metrics[2].metric("Classified legitimate", summary.legitimate_rows)
    metrics[3].metric("Invalid rows", summary.invalid_rows)
    scores = [float(row.phishing_score) for row in result.rows if row.phishing_score is not None]
    if scores:
        st.subheader("Phishing score distribution")
        st.bar_chart(score_histogram(scores), x="score_range", y="count")
    st.subheader("Predictions")
    batch_rows = [row.as_dict() for row in result.rows]
    st.dataframe(
        batch_rows,
        use_container_width=True,
        hide_index=True,
        column_config=_non_clickable_url_columns(st, batch_rows),
    )
    st.download_button(
        "Download spreadsheet-safe results",
        data=processor.to_safe_csv(result),
        file_name="linklens_batch_results.csv",
        mime="text/csv",
    )
    st.caption(
        "Formula-like text is prefixed with an apostrophe in the export to reduce "
        "spreadsheet formula-injection risk."
    )


def render_performance(st: Any, catalog: ResultCatalog) -> None:
    """Render only measured experiment tables and saved figures."""

    render_header(
        st,
        "HELD-OUT EVIDENCE",
        "Model Performance",
        "Every value below is loaded from saved experiment artifacts; unavailable evidence is never replaced with sample metrics.",
    )
    found = False
    comparison = catalog.load_csv("model_comparison.csv")
    if not comparison:
        comparison = flatten_metric_payload(catalog.load_json("metrics.json"))
    if comparison:
        found = True
        st.subheader("Held-out model comparison")
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        st.caption(
            "F1 balances phishing precision and recall; ROC-AUC and PR-AUC summarize "
            "ranking across thresholds. False negatives can leave users exposed, while "
            "false positives create alert fatigue and block legitimate work."
        )
    for filename, title in (
        ("hyperparameter_tuning.csv", "Validation-only hyperparameter tuning"),
        ("ablation_results.csv", "Controlled ablation study"),
        ("latency_comparison.csv", "Inference latency"),
    ):
        rows = catalog.load_csv(filename)
        if rows:
            found = True
            st.subheader(title)
            st.dataframe(rows, use_container_width=True, hide_index=True)
    figures = catalog.figures()
    if figures:
        found = True
        st.subheader("Saved evaluation figures")
        for path in figures:
            caption = path.stem.replace("_", " ").title()
            st.image(str(path), caption=caption, use_container_width=True)
    if not found:
        st.info(
            "No completed evaluation artifacts were found in `results/`. Run the "
            "experiment pipeline before presenting this page."
        )


def render_explainability(st: Any, context: AppContext, catalog: ResultCatalog) -> None:
    """Render lexical, interpretable-model, and perturbation evidence."""

    render_header(
        st,
        "MODEL INTERPRETATION",
        "Explainability",
        "Inspect lexical measurements, model-specific contributions, and sensitivity—without treating any cue as definitive proof.",
    )
    service = _service_or_notice(st, context)
    if service is not None:
        url = st.text_input(
            "URL to explain", "https://security.example/account/confirm", key="explain_url"
        )
        model_name = st.selectbox("Model to explain", service.available_models, key="explain_model")
        if st.button("Inspect prediction", type="primary"):
            try:
                result = service.scan(url, model_name)
            except LinkLensServiceError as exc:
                st.error(str(exc))
            else:
                _show_prediction(st, result)
                if result.lexical_features:
                    st.subheader("Engineered lexical features")
                    st.dataframe(
                        [
                            {"feature": key, "value": value}
                            for key, value in sorted(result.lexical_features.items())
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )
                if result.feature_contributions:
                    st.subheader("Interpretable model contributions")
                    st.dataframe(
                        [
                            {"feature": key, "signed_contribution": value}
                            for key, value in sorted(
                                result.feature_contributions.items(),
                                key=lambda item: abs(item[1]),
                                reverse=True,
                            )
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.caption("This model artifact does not expose signed feature contributions.")
        if st.button("Run character occlusion sensitivity"):
            try:
                with st.spinner("Masking character spans…"):
                    spans = service.character_occlusion(url, model_name)
            except LinkLensServiceError as exc:
                st.error(str(exc))
            else:
                st.dataframe(
                    [
                        {
                            "span": span.text,
                            "start": span.start,
                            "end": span.end,
                            "score_drop_when_masked": round(span.score_delta, 6),
                        }
                        for span in spans[:15]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption(
                    "Occlusion is a perturbation sensitivity check, not a causal explanation. "
                    "Masking can create inputs outside the training distribution."
                )

    st.subheader("How the neural detector works")
    st.markdown(
        "The character branch maps each URL character to a learned embedding, applies "
        "one-dimensional convolution filters to detect local patterns, and globally "
        "pools those activations. The hybrid model concatenates that representation "
        "with normalized lexical features before its classification head."
    )
    st.subheader("Representative held-out errors")
    errors = catalog.load_csv("error_analysis.csv")
    if errors:
        st.dataframe(
            errors,
            use_container_width=True,
            hide_index=True,
            column_config=_non_clickable_url_columns(st, errors),
        )
    else:
        st.info("No saved held-out error-analysis table is available yet.")
    st.subheader("Limitations")
    st.markdown(
        "- LinkLens analyzes URL strings only; it does not inspect page content or reputation.\n"
        "- Attackers can change naming patterns, creating distribution shift.\n"
        "- A high score should trigger careful review, not automatic accusation.\n"
        "- A low score cannot guarantee safety, especially for novel or compromised domains."
    )
