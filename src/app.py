"""LinkLens Streamlit entry point.

AI attribution: this application module was generated with OpenAI Codex
assistance and must be reviewed and understood by the submitting student before
submission.
"""

from __future__ import annotations

import sys
from pathlib import Path

# ``streamlit run src/app.py`` places ``src/`` rather than the repository root
# first on sys.path. Add the project root before package imports so the exact
# grader-facing command documented in README/SETUP works from a clean shell.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.services import AppContext, ModelRepository, build_app_context
from src.ui import (
    ResultCatalog,
    apply_theme,
    render_batch,
    render_explainability,
    render_performance,
    render_scanner,
)


@st.cache_resource(show_spinner="Loading trained LinkLens models…")
def load_context(checkpoint_directory: Path) -> AppContext:
    """Cache trusted model resources, never user-submitted URL values."""

    return build_app_context(PROJECT_ROOT, checkpoint_directory)


def main() -> None:
    """Render the selected dashboard page."""

    st.set_page_config(
        page_title="LinkLens · Phishing URL Intelligence",
        page_icon="🔎",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_theme(st)
    results_root = PROJECT_ROOT / "results"
    try:
        release = ModelRepository(PROJECT_ROOT / "models" / "checkpoints").resolve_release(
            results_root
        )
    except (OSError, ValueError):
        st.error("LinkLens could not open the published experiment release.")
        return
    context = load_context(release.manifest_path.parent)
    catalog = ResultCatalog(release.results_directory or results_root)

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
