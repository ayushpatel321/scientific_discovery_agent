"""Streamlit dashboard for the Scientific Discovery Agent."""

import os
import re
import tempfile
import pandas as pd
import streamlit as st

# Page config sabse pehle set karte hain
st.set_page_config(
    page_title="Scientific Discovery Agent",
    layout="wide",
)

# Agent aur PDF pipeline import karte hain (error aaye to app crash na ho)
try:
    from main import app as agent_app
except Exception as import_err:
    agent_app = None
    _AGENT_IMPORT_ERROR = str(import_err)
else:
    _AGENT_IMPORT_ERROR = ""

try:
    from akanksha_module.main import run_pipeline
except Exception as pdf_import_err:
    run_pipeline = None
    _PDF_IMPORT_ERROR = str(pdf_import_err)
else:
    _PDF_IMPORT_ERROR = ""


# Session state initialize karte hain taaki rerun par result gayab na ho
if "research_result" not in st.session_state:
    st.session_state["research_result"] = None
if "research_topic" not in st.session_state:
    st.session_state["research_topic"] = ""
if "research_want_code" not in st.session_state:
    st.session_state["research_want_code"] = False
if "pdf_result" not in st.session_state:
    st.session_state["pdf_result"] = None
if "pdf_name" not in st.session_state:
    st.session_state["pdf_name"] = ""


def _safe_filename(text: str) -> str:
    """Download file ke liye clean naam banata hai."""
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40]
    return f"{slug or 'research_report'}.md"


# ---------- Title aur Sidebar ----------
st.title("Scientific Discovery Agent")

with st.sidebar:
    st.header("About Project")
    st.markdown(
        """
        **Scientific Discovery Agent** ek multi-agent research assistant hai:
        - **Research Tab:** Literature review (RAG + arXiv/OpenAlex), novel hypothesis generation, aur optional Python experiment code.
        - **PDF Analysis Tab:** Research PDF se text, statistical findings (p-values, CIs), charts/figures extraction, aur statistical critic review.
        """
    )


# ---------- Tabs ----------
tab_research, tab_pdf = st.tabs(["Research", "PDF Analysis"])


# ========== TAB 1: RESEARCH ==========
with tab_research:
    st.subheader("Research & Hypothesis Generator")

    if _AGENT_IMPORT_ERROR:
        st.error(f"Agent load karne me error aaya: {_AGENT_IMPORT_ERROR}")

    topic_input = st.text_input(
        "Topic ya sawaal likhein",
        placeholder="Jaise: machine learning in cancer detection",
    )
    col1, col2 = st.columns(2)
    with col1:
        force_research = st.checkbox("Force research mode")
    with col2:
        want_code = st.checkbox("Generate experiment code")

    if st.button("Run", type="primary"):
        if not topic_input.strip():
            st.warning("Pehle koi topic ya sawaal likhein.")
        elif agent_app is None:
            st.error("Agent available nahi hai. Kripya setup check karein.")
        else:
            try:
                with st.spinner("Agent research aur analysis kar raha hai..."):
                    result = agent_app.invoke({
                        "topic": topic_input.strip(),
                        "want_code": want_code,
                        "force_research": force_research,
                    })
                # Result session_state me save karte hain
                st.session_state["research_result"] = result
                st.session_state["research_topic"] = topic_input.strip()
                st.session_state["research_want_code"] = want_code
            except Exception as exc:
                st.error(f"Research chalane me error aaya: {exc}")

    # Saved result dikhate hain
    saved_result = st.session_state.get("research_result")
    if saved_result:
        try:
            mode = saved_result.get("mode", "general")
            saved_topic = st.session_state.get("research_topic", "Research")
            saved_want_code = st.session_state.get("research_want_code", False)

            if mode == "research":
                summary_text = saved_result.get("summary") or "Summary available nahi hai."
                hypothesis_text = saved_result.get("hypothesis") or "Hypothesis available nahi hai."

                with st.expander("Literature Summary", expanded=True):
                    st.markdown(summary_text)

                with st.expander("Hypothesis", expanded=True):
                    st.markdown(hypothesis_text)

                if saved_want_code and saved_result.get("code"):
                    with st.expander("Experiment Code", expanded=True):
                        st.code(saved_result["code"], language="python")

                # Summary + Hypothesis ko .md file me download karne ka button
                report_md = (
                    f"# Research Report: {saved_topic}\n\n"
                    f"## Literature Summary\n\n{summary_text}\n\n"
                    f"## Hypothesis\n\n{hypothesis_text}\n"
                )
                st.download_button(
                    label="Download report",
                    data=report_md,
                    file_name=_safe_filename(saved_topic),
                    mime="text/markdown",
                )
            else:
                answer_text = saved_result.get("answer") or "Koi jawab generate nahi hua."
                with st.expander("Answer", expanded=True):
                    st.markdown(answer_text)
        except Exception as exc:
            st.error(f"Result dikhane me error aaya: {exc}")


# ========== TAB 2: PDF ANALYSIS ==========
with tab_pdf:
    st.subheader("Research PDF Analyzer & Statistical Critic")

    if _PDF_IMPORT_ERROR:
        st.error(f"PDF pipeline load karne me error aaya: {_PDF_IMPORT_ERROR}")

    uploaded_pdf = st.file_uploader(
        "Research PDF upload karein",
        type=["pdf"],
    )

    if uploaded_pdf is not None and st.button("Analyze PDF", type="primary"):
        if run_pipeline is None:
            st.error("PDF analysis module available nahi hai.")
        else:
            temp_pdf_path = ""
            try:
                with st.spinner("PDF parse aur validate ho rahi hai..."):
                    # Uploaded PDF ko temporary file me save karte hain
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                        tmp_file.write(uploaded_pdf.getvalue())
                        temp_pdf_path = tmp_file.name

                    # Charts aur report ke liye temp folder banate hain
                    work_dir = tempfile.mkdtemp(prefix="sda_pdf_")
                    charts_dir = os.path.join(work_dir, "charts")
                    report_json_path = os.path.join(work_dir, "research_output.json")

                    pdf_report = run_pipeline(
                        temp_pdf_path,
                        output_path=report_json_path,
                        charts_dir=charts_dir,
                    )

                st.session_state["pdf_result"] = pdf_report
                st.session_state["pdf_name"] = uploaded_pdf.name
            except Exception as exc:
                st.error(f"PDF analyze karne me error aaya: {exc}")
            finally:
                # Temporary uploaded PDF file clean up karte hain
                if temp_pdf_path and os.path.exists(temp_pdf_path):
                    try:
                        os.remove(temp_pdf_path)
                    except OSError:
                        pass

    # Saved PDF result dikhate hain
    saved_pdf = st.session_state.get("pdf_result")
    if saved_pdf:
        try:
            pdf_name = st.session_state.get("pdf_name", "Uploaded PDF")
            st.caption(f"File: {pdf_name} | Status: {saved_pdf.get('status', 'unknown')}")

            if saved_pdf.get("status") == "error":
                st.error(f"PDF processing fail hui: {saved_pdf.get('error', 'Unknown error')}")

            # 1. Statistical findings ka table
            pdf_data = saved_pdf.get("pdf", {})
            findings = pdf_data.get("statistical_findings", [])
            st.markdown("### Statistical Findings")
            if findings:
                findings_df = pd.DataFrame(findings)
                st.dataframe(findings_df, use_container_width=True)
            else:
                st.info("Is PDF me koi explicit statistical findings (p-value ya CI) nahi mile.")

            # 2. Statistical Critic ke results (severity ke hisaab se)
            critic_data = saved_pdf.get("statistical_critic", {})
            critic_results = critic_data.get("results", [])
            st.markdown("### Statistical Critic Results")
            if critic_results:
                for item in critic_results:
                    severity = str(item.get("severity", "info")).lower()
                    finding_val = item.get("finding", "")
                    explanation = item.get("explanation", "")
                    action = item.get("suggested_action", "")
                    msg = f"**{finding_val}** — {explanation}"
                    if action:
                        msg += f" *(Action: {action})*"

                    if severity in ("error", "critical"):
                        st.error(msg)
                    elif severity == "warning":
                        st.warning(msg)
                    else:
                        st.success(msg)
            else:
                st.info("Statistical critic ka koi result available nahi hai.")

            # 3. Extracted charts / figures ki images
            figures_data = saved_pdf.get("figures", {})
            figures = figures_data.get("figures", [])
            st.markdown("### Extracted Charts & Figures")
            if figures:
                cols = st.columns(2)
                shown = 0
                for fig in figures:
                    img_path = fig.get("path", "")
                    if img_path and os.path.isfile(img_path):
                        with cols[shown % 2]:
                            st.image(
                                img_path,
                                caption=f"Page {fig.get('page', '?')} — {fig.get('filename', '')}",
                                use_container_width=True,
                            )
                        shown += 1
                if shown == 0:
                    st.info("Extracted figure files disk par nahi mili.")
            else:
                st.info("Is PDF me koi embedded image ya vector chart nahi mila.")
        except Exception as exc:
            st.error(f"PDF results dikhane me error aaya: {exc}")
