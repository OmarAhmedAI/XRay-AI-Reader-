"""Streamlit front-end. Calls the LangGraph orchestrator in-process:  streamlit run app/streamlit_app.py"""
import io
import os
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # works without `pip install -e .`

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402

from xray_agent import Orchestrator, Settings  # noqa: E402
from xray_agent.viz import overlay  # noqa: E402

st.set_page_config(page_title="X-ray Multi-Agent Assistant", page_icon="🩻", layout="wide")


@st.cache_resource(show_spinner=False)
def get_orchestrator(threshold: float, use_llm: bool) -> Orchestrator:
    return Orchestrator(replace(Settings.from_env(), positive_threshold=threshold), use_llm=use_llm)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    modality_label = st.radio("Image type", ["Auto-detect", "Chest X-ray", "Fracture X-ray"])
    modality = {"Auto-detect": "auto", "Chest X-ray": "chest", "Fracture X-ray": "fracture"}[modality_label]
    language = {"English": "en", "العربية": "ar"}[st.radio("Explanation language", ["English", "العربية"])]
    threshold = st.slider("Decision threshold", 0.05, 0.95, Settings.from_env().positive_threshold, 0.05)
    has_key = bool(os.getenv("ANTHROPIC_API_KEY"))
    use_llm = st.checkbox("Use LLM explainer", value=has_key, disabled=not has_key,
                          help="Needs ANTHROPIC_API_KEY. Otherwise a deterministic template is used.")
    orch = get_orchestrator(threshold, use_llm)
    st.caption(f"Backend: `{orch.backend.name}` · Explainer: `{'LLM' if orch.llm_enabled else 'template'}`")
    if orch.backend.name == "mock":
        st.warning("Mock backend: results are NOT real predictions.")

st.title("🩻 X-ray Multi-Agent Decision-Support")
st.warning("Research/education demo. Not a diagnosis and not a substitute for a radiologist or physician. "
           "Do not upload identifiable patient data.")

upload = st.file_uploader("Upload an X-ray (PNG / JPEG)", type=["png", "jpg", "jpeg"])

if upload is not None:
    raw = upload.getvalue()
    st.image(Image.open(io.BytesIO(raw)), caption="Uploaded image", width=320)
    if st.button("Analyze", type="primary"):
        with st.spinner("Running agents…"):
            st.session_state["report"] = orch.run(raw, upload.name, modality, language)
            st.session_state["raw"] = raw

report = st.session_state.get("report")
if report is not None:
    if report.status == "error":
        st.error(f"Analysis failed — {report.error}")
    else:
        img = Image.open(io.BytesIO(st.session_state["raw"]))
        left, right = st.columns([1, 1])
        with left:
            st.subheader("Where the model looked (SHAP)")
            if report.findings:
                tabs = st.tabs([f"{f.label.replace('_', ' ')} · {f.probability:.0%}" for f in report.findings])
                for tab, f in zip(tabs, report.findings, strict=True):
                    with tab:
                        st.image(overlay(img, f.shap), use_container_width=True)
                        st.caption("Red = supports the finding · Blue = argues against · boxes = salient regions"
                                   if f.shap else "No localisation available for this finding.")
            else:
                st.info("No finding above the threshold.")
                st.image(img, use_container_width=True)
        with right:
            st.subheader("Model scores")
            st.bar_chart(pd.DataFrame([s.model_dump() for s in report.top_scores]).set_index("label"))
            if report.uncertain:
                st.warning("Score close to the decision threshold — treat as uncertain.")
            st.subheader("Explanation")
            body = report.explanation
            if report.language == "ar":
                st.markdown(f'<div dir="rtl" style="text-align:right">{body}</div>', unsafe_allow_html=True)
            else:
                st.write(body)
            st.caption(f"Source: {report.explanation_source}" + (" (guard fallback)" if report.fallback_used else ""))
    st.info(report.disclaimer)

    with st.expander("Agent trace"):
        st.dataframe(pd.DataFrame([t.model_dump() for t in report.trace]), use_container_width=True, hide_index=True)
    c1, c2 = st.columns(2)
    c1.download_button("Download report (Markdown)", report.to_markdown(), "report.md")
    c2.download_button("Download report (JSON)", report.model_dump_json(indent=2), "report.json")
