"""Lead desk. Run: streamlit run app.py"""

import os

import streamlit as st
from anthropic import AnthropicError

from agent.evaluate import load, run
from agent.extract import with_claude, with_patterns
from agent.graph import build

COLORS = {"HOT": "red", "WARM": "orange", "COLD": "blue", "REVIEW": "violet"}

st.set_page_config(page_title="Lead desk", page_icon="📥", layout="wide")
st.title("Lead desk")

with st.sidebar:
    st.header("Settings")
    has_key = bool(os.getenv("ANTHROPIC_API_KEY"))
    use_claude = st.toggle("Read messages with Claude", value=False, disabled=not has_key)
    if not has_key:
        st.caption("Set ANTHROPIC_API_KEY to turn this on. Without it, text patterns are used.")
    st.caption("All companies and messages are made up.")


@st.cache_data(show_spinner="Reading the messages")
def results(claude: bool) -> list[dict]:
    agent = build(with_claude if claude else with_patterns)
    out = run(load("data/sales_leads.csv"), agent)
    keys = ("lead_id", "company", "city", "message", "label", "score", "reasons", "next_step")
    return sorted(({k: r[k] for k in (*keys, "draft")} for r in out), key=lambda r: -r["score"])


try:
    leads = results(use_claude)
except (RuntimeError, AnthropicError):
    st.error("The messages could not be read. Try again, or turn Claude off.")
    st.stop()

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("Leads, best first")
    table = [{k: r[k] for k in ("lead_id", "company", "city", "label", "score")} for r in leads]
    picked = st.dataframe(
        table, hide_index=True, on_select="rerun", selection_mode="single-row", height=560
    )
with right:
    rows = picked.selection.rows
    lead = leads[rows[0] if rows else 0]
    st.subheader(lead["company"])
    st.badge(f"{lead['label']}, {lead['score']} points", color=COLORS[lead["label"]])
    st.write(f"“{lead['message']}”")
    st.markdown("\n".join(f"- {r}" for r in lead["reasons"]))
    st.write(f"**Next step:** {lead['next_step']}")
    if lead["draft"]:
        st.text_area("Reply draft, a person checks and sends it", lead["draft"], height=170)
