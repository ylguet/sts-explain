"""Streamlit demo: score two sentences (0-5) and see which words drive the score.

    streamlit run app.py

Checkpoints are read from ``models/checkpoints`` (or ``$STS_CHECKPOINTS``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import plotly.graph_objects as go
import streamlit as st

from src.demo import (EXAMPLES, METHOD_INFO, METHOD_QUALITY, alignment_table, available_models,
                      checkpoint_dir, describe_score, explanation_scale, highlight_html, top_words)
from src.explain import SIGNED, explain_pair
from src.inference import InvalidInputError, load_model, predict_pair, validate_pair

if TYPE_CHECKING:
    from models.advanced import NeuralSTSModel
    from src.demo import DemoModel

st.set_page_config(page_title="Explainable STS", layout="wide")


@st.cache_resource(show_spinner="Loading model…")
def get_model(checkpoint: str) -> NeuralSTSModel:
    """Load a checkpoint once per server process (cached across reruns)."""
    return load_model(checkpoint)


def ckpt(model: DemoModel) -> str:
    """Full checkpoint path of a demo model."""
    return str(checkpoint_dir() / model.checkpoint)


def set_example() -> None:
    """Copy the chosen example pair into the two text boxes."""
    name = st.session_state.example
    for ex_name, s1, s2 in EXAMPLES:
        if ex_name == name:
            st.session_state.s1, st.session_state.s2 = s1, s2


# ---------------------------------------------------------------- sidebar
models = available_models()
st.sidebar.title("Explainable STS")
if not models:
    st.error(f"No checkpoint found in `{checkpoint_dir()}`. Train the final models "
             "(`python -m src.training --config configs/final.yaml`) or set `STS_CHECKPOINTS`.")
    st.stop()

choice = st.sidebar.radio("Model", [m.label for m in models])
model_spec = next(m for m in models if m.label == choice)
st.sidebar.caption(model_spec.description)
method = st.sidebar.selectbox("Explanation method", model_spec.methods,
                              format_func=lambda m: METHOD_INFO[m][0])
st.sidebar.caption(f"{METHOD_INFO[method][1]}  \n*Evaluation:* {METHOD_QUALITY[method]}.")
st.sidebar.selectbox("Example pair", [e[0] for e in EXAMPLES], key="example", on_change=set_example,
                     index=None, placeholder="Choose an example…")
st.sidebar.markdown("---")
st.sidebar.caption("Seed-42 checkpoints of the final models. Scores follow the STS-B scale: "
                   "0 = unrelated, 5 = equivalent.")

# ---------------------------------------------------------------- inputs
st.title("How similar are these two sentences?")
st.session_state.setdefault("s1", EXAMPLES[0][1])
st.session_state.setdefault("s2", EXAMPLES[0][2])
c1, c2 = st.columns(2)
c1.text_area("Sentence 1", key="s1", height=90, max_chars=1000)
c2.text_area("Sentence 2", key="s2", height=90, max_chars=1000)

tab_explain, tab_compare, tab_about = st.tabs(["Score and explanation", "Compare models", "About"])

# ---------------------------------------------------------------- about
with tab_about:
    st.markdown("""
**Project:** semantic textual similarity with explanations (CentraleSupélec NLP).

| Model | STS-B test (Pearson) | SICK | PAWS (ROC-AUC) |
|---|---|---|---|
| Bi-encoder, MiniLM | 0.860 | 0.839 | 0.603 |
| Cross-encoder, DistilRoBERTa | 0.859 | 0.787 | 0.521 |
| M3 alignment, MiniLM | 0.859 | 0.827 | 0.651 |

Means over 3 seeds; the three models are statistically tied on STS-B test.

**What to try:** the *Negation*, *Numbers* and *Lexical trap* examples. M3 marks the differing
word in red but still gives a high score: its score is an average of word matches, so one
decisive word is diluted (error analysis, day 7). *Word order* fools every model.

Scores above 5 or below 0 are clipped. Inputs are limited to 1,000 characters.
""")

# ---------------------------------------------------------------- input check
# The About tab is filled above, so it still shows when the input is invalid.
try:
    s1, s2 = validate_pair(st.session_state.s1, st.session_state.s2)
except InvalidInputError as e:
    tab_explain.warning(str(e))
    tab_compare.warning(str(e))
    st.stop()

# ---------------------------------------------------------------- score + explanation
with tab_explain:
    model = get_model(ckpt(model_spec))
    pred = predict_pair(s1, s2, ckpt(model_spec))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Similarity", f"{pred.score:.2f} / 5")
    m2.metric("Inference time", f"{pred.latency_ms:.0f} ms")
    m3.metric("Parameters", f"{pred.n_parameters / 1e6:.1f} M")
    m4.metric("Model size", f"{pred.size_mb:.0f} MB")
    st.progress(min(pred.score / 5, 1.0), text=describe_score(pred.score))
    if pred.truncated:
        st.info(f"A sentence is longer than {model.max_length} subword tokens and was truncated.")

    with st.spinner(f"Computing {METHOD_INFO[method][0]}…"):
        exp = explain_pair(model, s1, s2, method)
    st.subheader(f"Why? {METHOD_INFO[method][0]}")
    signed = SIGNED[method]
    st.caption(("**Blue** words raise the similarity, **red** words lower it" if signed else
                "Darker = more attention (no direction)")
               + f". Hover a word for its value. Computed in {1000 * exp.seconds:.0f} ms.")
    scale = explanation_scale(exp)
    st.markdown("**Sentence 1** &nbsp; " + highlight_html(exp.words_a, exp.attr_a, scale, signed),
                unsafe_allow_html=True)
    st.markdown("**Sentence 2** &nbsp; " + highlight_html(exp.words_b, exp.attr_b, scale, signed),
                unsafe_allow_html=True)
    if method == "attention":
        st.caption("Attention rollout was worse than a random ranking in our faithfulness test; "
                   "prefer occlusion or the M3 explanation.")

    left, right = st.columns([1, 1])
    with left:
        st.markdown("**Most influential words**")
        st.dataframe(top_words(exp).round(3), hide_index=True, width="stretch")
    if model.kind == "alignment":
        al = model.explain(s1, s2)
        with right:
            st.markdown(f"**M3 alignment**: precision {al['precision']:.2f} (how well S1 is covered by S2), "
                        f"recall {al['recall']:.2f} (S2 by S1)")
            st.dataframe(alignment_table(al), hide_index=True, width="stretch")
        fig = go.Figure(go.Heatmap(z=al["sim_matrix"], x=al["tokens_b"], y=al["tokens_a"], zmin=0, zmax=1,
                                   colorscale="Viridis", colorbar={"title": "cosine"},
                                   hovertemplate="%{y} ↔ %{x}: %{z:.2f}<extra></extra>"))
        fig.update_layout(title="Token similarity matrix (rows: sentence 1, columns: sentence 2)",
                          yaxis={"autorange": "reversed"}, height=150 + 28 * len(al["tokens_a"]),
                          margin={"l": 10, "r": 10, "t": 40, "b": 10})
        fig.update_xaxes(type="category")
        fig.update_yaxes(type="category")
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- comparison
with tab_compare:
    st.caption("The same pair scored by every available model.")
    rows = []
    for m in models:
        p = predict_pair(s1, s2, ckpt(m))
        rows.append({"model": m.label, "score": round(p.score, 2), "ms": round(p.latency_ms, 1),
                     "params (M)": round(p.n_parameters / 1e6, 1), "size (MB)": round(p.size_mb)})
    fig = go.Figure(go.Bar(x=[r["score"] for r in rows], y=[r["model"] for r in rows], orientation="h",
                           text=[f"{r['score']:.2f}" for r in rows], textposition="outside",
                           marker_color="#2166ac"))
    fig.update_layout(xaxis={"range": [0, 5.4], "title": "similarity (0-5)"}, height=60 + 60 * len(rows),
                      margin={"l": 10, "r": 10, "t": 10, "b": 40})
    st.plotly_chart(fig, width="stretch")
    st.dataframe(rows, hide_index=True, width="stretch")
