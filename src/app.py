"""LinkLens Streamlit entry point.

AI attribution: this application module was generated with OpenAI Codex
assistance and must be reviewed and understood by the submitting student before
submission.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.services import AppContext, build_app_context
from src.ui import (
    ResultCatalog,
    apply_theme,
    render_batch,
    render_explainability,
    render_performance,
    render_scanner,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@st.cache_resource(show_spinner="Loading trained LinkLens models…")
def load_context() -> AppContext:
    """Cache trusted model resources, never user-submitted URL values."""

    return build_app_context(PROJECT_ROOT)


def main() -> None:
    """Render the selected dashboard page."""

    st.set_page_config(
        page_title="LinkLens · Phishing URL Intelligence",
        page_icon="🔎",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_theme(st)
    context = load_context()
    catalog = ResultCatalog(PROJECT_ROOT / "results")

    with st.sidebar:
        st.markdown("## 🔎 LinkLens")
        st.caption("Explainable phishing URL intelligence")
        page = st.radio(
            "Workspace",
            ("URL Scanner", "Batch Analysis", "Model Performance", "Explainability"),
            label_visibility="collapsed",
        )
        if context.service is not None:
            st.success(f"{len(context.service.available_models)} trained model(s) loaded")
            st.caption(f"Recommended: {context.service.recommended_model}")
        else:
            st.warning("Inference artifacts unavailable")
        for warning in context.warnings:
            st.caption(warning)
        st.markdown("---")
        st.caption("Local, offline URL-string analysis · URLs are never visited")

    if page == "URL Scanner":
        render_scanner(st, context)
    elif page == "Batch Analysis":
        render_batch(st, context)
    elif page == "Model Performance":
        render_performance(st, catalog)
    else:
        render_explainability(st, context, catalog)

    st.markdown(
        '<div class="lens-footer">Research prototype · Scores require human interpretation · '
        "Never treat one model output as proof of malicious intent.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
