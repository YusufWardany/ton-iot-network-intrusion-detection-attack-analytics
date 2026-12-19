"""AI assistant: grounded answers (English & Arabic) with evidence, follow-up suggestions, a mini chart and chat export."""
from __future__ import annotations

import datetime as dt
import os

import pandas as pd
import plotly.express as px
import streamlit as st

from src import ui
from src.assistant import SUGGESTED_QUESTIONS, ProjectAssistant, llm_rephrase
from views.common import top_bar

FOLLOW_UPS = {
    "describe_data": ["How many records and attack types are in the dataset?", "Describe a typical ddos connection."],
    "counts": ["Describe a typical scanning connection.", "What is the recall for mitm attacks?"],
    "profile": ["What are the most important features?", "Which attack types are most often confused with each other?"],
    "models": ["How many false alarms does the detector produce?", "Which model versions are deployed?"],
    "class_perf": ["Which attack types are most often confused with each other?", "How well does Isolation Forest detect attacks without labels?"],
    "recall": ["How many false alarms does the detector produce?", "Which attack types are most often confused with each other?"],
    "precision": ["How many false alarms does the detector produce?", "What is the recall for mitm attacks?"],
    "confusions": ["What is the recall for mitm attacks?", "What are the most important features?"],
    "importance": ["Did PCA help compared to the original features?", "Which features were selected by feature selection?"],
    "false_alarms": ["What happens if the threshold is 0.3?", "How well does Isolation Forest detect attacks without labels?"],
    "threshold": ["How many false alarms does the detector produce?", "What is the recall for mitm attacks?"],
    "isolation_forest": ["What did DBSCAN find?", "How many false alarms does the detector produce?"],
    "pca": ["What are the most important features?", "Is there data leakage?"],
    "leakage": ["Which model versions are deployed?", "Did PCA help compared to the original features?"],
    "uploaded": ["Which attack types are most often confused with each other?", "What are the key insights?"],
    "versions": ["Is there data leakage?", "Which model is best for binary detection and what are its precision and recall?"],
}
DEFAULT_FOLLOW = ["What are the key insights?", "Describe the data"]


@st.cache_resource(show_spinner=False)
def _assistant(_c_id, R, _data, _tp, V):
    return ProjectAssistant(R, _data, _tp, V)


def _llm_cfg():
    try:
        sec = st.secrets
        key = sec.get("LLM_API_KEY", "") or os.getenv("LLM_API_KEY", "")
        base = sec.get("LLM_BASE_URL", "") or os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
        model = sec.get("LLM_MODEL", "") or os.getenv("LLM_MODEL", "llama-3.1-8b-instant")
    except Exception:  # noqa: BLE001 - no secrets file
        key = os.getenv("LLM_API_KEY", "")
        base = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
        model = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")
    return key, base, model


def ask(c, q: str, use_llm: bool = False):
    """Answer `q` and append it to the chat (used by this page and the dashboard mini-assistant)."""
    a = _assistant("v1", c.R, c.data, c.tp, c.V)
    ans = a.answer(q, st.session_state.get("scored"))
    text = ans.text
    key, base, model = _llm_cfg()
    if use_llm and key and ans.intent != "unknown":
        try:
            text = llm_rephrase(q, ans, key, base, model) + f"\n\n> Grounded answer: {ans.text}"
        except Exception as e:  # noqa: BLE001
            text = ans.text + f"\n\n_(LLM unavailable: {type(e).__name__}; showing grounded answer.)_"
    chat = st.session_state.setdefault("chat", [])
    chat.append({"role": "user", "content": q})
    chat.append({"role": "assistant", "content": text, "intent": ans.intent, "evidence": ans.evidence})
    return ans


def _mini_chart(ev: pd.DataFrame, key: str):
    if ev is None or ev.empty or len(ev) > 30:
        return
    e = ev.reset_index() if not isinstance(ev.index, pd.RangeIndex) else ev
    num = [k for k in e.columns if pd.api.types.is_numeric_dtype(e[k])]
    cat = [k for k in e.columns if not pd.api.types.is_numeric_dtype(e[k])]
    if not num or not cat or len(e) < 2:
        return
    y, x = num[0], cat[0]
    fig = px.bar(e, x=x, y=y, title=f"{y} by {x}", color_discrete_sequence=[ui.BLUE])
    st.plotly_chart(ui.style(fig, 260), width="stretch", key=key)


def _export_md(chat) -> bytes:
    out = [f"# AI assistant chat — {dt.datetime.now():%Y-%m-%d %H:%M}\n"]
    for m in chat:
        out.append(f"**{'You' if m['role'] == 'user' else 'Assistant'}:** {m['content']}\n")
        if m.get("evidence") is not None and not m["evidence"].empty:
            out.append("```\n" + m["evidence"].head(30).to_csv() + "```\n")
    return "\n".join(out).encode()


def render(c):
    top_bar(c, "AI assistant", "Grounded answers from the project data and results · English & Arabic")
    st.caption("Answers come only from this project's data, saved model results and your scored upload. Every answer shows its evidence.")
    key, _, _ = _llm_cfg()
    use_llm = st.toggle("Natural-language phrasing with an LLM", value=bool(key), disabled=not key,
                        help="Optional. Set LLM_API_KEY (OpenAI-compatible, e.g. Groq) in Streamlit secrets. The LLM only rephrases the evidence.")
    chat = st.session_state.setdefault("chat", [])
    clicked = None
    cols = st.columns(3)
    for j, qq in enumerate(SUGGESTED_QUESTIONS[:9]):
        if cols[j % 3].button(qq, key=f"sq{j}", width="stretch"):
            clicked = qq
    a, b = st.columns([1, 1])
    if a.button("Clear chat", icon=":material/delete:"):
        st.session_state.chat = []
        st.rerun()
    if chat:
        b.download_button("Export chat (Markdown)", _export_md(chat), "assistant_chat.md", "text/markdown", icon=":material/download:")
    for i, msg in enumerate(chat):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                st.caption(f"intent: `{msg.get('intent', '')}`")
                ev = msg.get("evidence")
                if ev is not None and not ev.empty:
                    _mini_chart(ev, f"mc{i}")
                    with st.expander("Evidence used"):
                        st.dataframe(ev, width="stretch")
    if chat and chat[-1]["role"] == "assistant":
        st.markdown("**Follow-up questions**")
        fu = FOLLOW_UPS.get(chat[-1].get("intent"), DEFAULT_FOLLOW)
        fc = st.columns(len(fu))
        for j, qq in enumerate(fu):
            if fc[j].button(qq, key=f"fu{len(chat)}_{j}", icon=":material/subdirectory_arrow_right:", width="stretch"):
                clicked = qq
    q = st.chat_input("Ask about the data, models, attacks or your uploaded file… (English or Arabic)") or clicked
    if q:
        ask(c, q, use_llm)
        st.rerun()
