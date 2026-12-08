"""Static visual system for the Streamlit security dashboard.

AI attribution: this module was generated with OpenAI Codex assistance and must
be reviewed and understood by the submitting student before submission.
"""

from __future__ import annotations

from html import escape
from typing import Any

_CSS = """
<style>
  :root { --lens-navy: #091420; --lens-panel: #101f2f; --lens-cyan: #36d6d0; }
  .stApp { background: linear-gradient(145deg, #07111b 0%, #0b1b2b 58%, #0c2330 100%); }
  [data-testid="stSidebar"] { background: #07131f; border-right: 1px solid #16364b; }
  [data-testid="stMetric"] { background: rgba(16,31,47,.88); border: 1px solid #1f455b;
    border-radius: 12px; padding: 14px; }
  .lens-kicker { color: #36d6d0; letter-spacing: .14em; font-weight: 700; font-size: .78rem; }
  .lens-hero { font-size: 2.35rem; line-height: 1.1; font-weight: 760; margin: .25rem 0 .5rem; }
  .lens-subtitle { color: #a9bfcc; max-width: 760px; font-size: 1.02rem; }
  .lens-footer { color: #7893a4; font-size: .82rem; margin-top: 2.2rem; }
  div[data-testid="stForm"] { border-color: #1f455b; background: rgba(8,24,37,.52); }
</style>
"""


def apply_theme(st: Any) -> None:
    """Apply trusted static CSS; no user input is interpolated into HTML."""

    st.markdown(_CSS, unsafe_allow_html=True)


def render_header(st: Any, kicker: str, title: str, subtitle: str) -> None:
    """Render a consistent dashboard page heading."""

    st.markdown(f'<div class="lens-kicker">{escape(kicker)}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="lens-hero">{escape(title)}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="lens-subtitle">{escape(subtitle)}</div>', unsafe_allow_html=True)
