"""Streamlit chat dashboard for the Scientific Discovery Agent."""

import os
import re
import tempfile
from datetime import datetime
import pandas as pd
import streamlit as st

# Set page configuration first
st.set_page_config(
    page_title="Scientific Discovery Agent",
    layout="wide",
)

# Import the compiled agent, LLM, and PDF pipeline safely
try:
    from main import app as agent_app, llm
except Exception as import_err:
    agent_app = None
    llm = None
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


# Initialize session state for chat history and active chat
if "chats" not in st.session_state:
    st.session_state["chats"] = []
if "active_chat_idx" not in st.session_state:
    st.session_state["active_chat_idx"] = None


def _safe_filename(text: str) -> str:
    """Create a clean markdown filename from the topic text."""
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40]
    return f"{slug or 'research_report'}.md"


def _lang_instruction(user_text: str) -> str:
    """Match the reply language to the user's question."""
    if any("\u0900" <= ch <= "\u097f" for ch in user_text):
        return "Reply in Hindi using Devanagari script."
    return (
        "Match the user's language strictly: if the question is in English, reply in English; "
        "if it is in Hinglish (Hindi words in Roman letters), reply in Roman Hinglish."
    )


def _build_followup_prompt(last_research: dict, followups: list, question: str) -> str:
    """Build a grounded follow-up prompt using the last result and up to 5 prior Q&As."""
    context_parts = [f"Topic: {last_research.get('topic', '')}"]
    if last_research.get("mode") == "research":
        if last_research.get("summary"):
            context_parts.append(f"Literature Summary:\n{last_research['summary']}")
        if last_research.get("hypothesis"):
            context_parts.append(f"Hypothesis:\n{last_research['hypothesis']}")
    else:
        if last_research.get("answer"):
            context_parts.append(f"Answer:\n{last_research['answer']}")

    recent_turns = followups[-5:]
    if recent_turns:
        history_lines = [
            f"User: {turn['q']}\nAssistant: {turn['a']}"
            for turn in recent_turns
        ]
        context_parts.append("Previous Follow-ups:\n" + "\n\n".join(history_lines))

    context_text = "\n\n".join(context_parts)
    return (
        "Answer using ONLY the context below. "
        "If the context does not contain the answer, say so clearly.\n"
        f"{_lang_instruction(question)}\n\n"
        f"CONTEXT:\n{context_text}\n\n"
        f"FOLLOW-UP QUESTION:\n{question}"
    )


def _render_pdf_message(msg: dict) -> None:
    """Render statistical findings, critic results, and extracted figures."""
    report = msg.get("pdf_report", {})
    pdf_name = msg.get("pdf_name", "Uploaded PDF")
    st.caption(f"File: {pdf_name} | Status: {report.get('status', 'unknown')}")

    if report.get("status") == "error":
        st.error(f"PDF processing failed: {report.get('error', 'Unknown error')}")
        return

    # Statistical findings table
    findings = report.get("pdf", {}).get("statistical_findings", [])
    st.markdown("**Statistical Findings**")
    if findings:
        st.dataframe(pd.DataFrame(findings), use_container_width=True)
    else:
        st.info("No explicit statistical findings (p-values or confidence intervals) were found.")

    # Critic results by severity
    critic_results = report.get("statistical_critic", {}).get("results", [])
    st.markdown("**Statistical Critic Results**")
    if critic_results:
        for item in critic_results:
            severity = str(item.get("severity", "info")).lower()
            finding_val = item.get("finding", "")
            explanation = item.get("explanation", "")
            action = item.get("suggested_action", "")
            text = f"**{finding_val}** — {explanation}"
            if action:
                text += f" *(Action: {action})*"

            if severity in ("error", "critical"):
                st.error(text)
            elif severity == "warning":
                st.warning(text)
            else:
                st.success(text)
    else:
        st.info("No statistical critic results available.")

    # Extracted charts and figures
    figures = report.get("figures", {}).get("figures", [])
    st.markdown("**Extracted Charts & Figures**")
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
            st.info("Extracted figure files were not found on disk.")
    else:
        st.info("No embedded images or vector charts were found in this PDF.")


def _render_assistant_message(msg: dict, msg_idx: int) -> None:
    """Render an assistant message based on its type."""
    kind = msg.get("kind", "text")

    if kind == "research":
        summary_text = msg.get("summary") or "No summary available."
        hypothesis_text = msg.get("hypothesis") or "No hypothesis available."

        with st.expander("Literature Summary", expanded=True):
            st.markdown(summary_text)

        with st.expander("Hypothesis", expanded=True):
            st.markdown(hypothesis_text)

        if msg.get("want_code") and msg.get("code"):
            with st.expander("Experiment Code", expanded=True):
                st.code(msg["code"], language="python")

        report_md = (
            f"# Research Report: {msg.get('topic', 'Research')}\n\n"
            f"## Literature Summary\n\n{summary_text}\n\n"
            f"## Hypothesis\n\n{hypothesis_text}\n"
        )
        st.download_button(
            label="Download report",
            data=report_md,
            file_name=_safe_filename(msg.get("topic", "research_report")),
            mime="text/markdown",
            key=f"download_report_{msg_idx}",
        )
    elif kind == "pdf":
        _render_pdf_message(msg)
    else:
        st.markdown(msg.get("content", ""))


# ---------- Sidebar Controls ----------
with st.sidebar:
    st.title("Scientific Discovery Agent")
    mode_choice = st.radio(
        "Mode",
        ["New research", "Follow-up on last result"],
    )
    force_research = st.checkbox("Force research mode")
    want_code = st.checkbox("Generate experiment code")

    if st.button("New chat", use_container_width=True):
        st.session_state["active_chat_idx"] = None
        st.rerun()

    st.divider()
    st.subheader("History")
    chats = st.session_state["chats"]
    if chats:
        for idx, chat in enumerate(chats):
            label = f"{chat['title'][:28]} ({chat['time']})"
            if st.button(label, key=f"history_btn_{idx}", use_container_width=True):
                st.session_state["active_chat_idx"] = idx
                st.rerun()
    else:
        st.caption("No chat history yet.")


# ---------- Main Chat Area ----------
st.title("Scientific Discovery Agent")

if _AGENT_IMPORT_ERROR:
    st.error(f"Failed to load research agent: {_AGENT_IMPORT_ERROR}")
if _PDF_IMPORT_ERROR:
    st.error(f"Failed to load PDF analysis module: {_PDF_IMPORT_ERROR}")

active_idx = st.session_state.get("active_chat_idx")
chats = st.session_state.get("chats", [])

# Render existing messages in chronological order (newest at bottom)
if active_idx is not None and 0 <= active_idx < len(chats):
    active_chat = chats[active_idx]
    for idx, msg in enumerate(active_chat.get("messages", [])):
        with st.chat_message(msg["role"]):
            try:
                if msg["role"] == "user":
                    st.markdown(msg.get("content", ""))
                else:
                    _render_assistant_message(msg, idx)
            except Exception as exc:
                st.error(f"Failed to render message: {exc}")
else:
    st.info("Ask a question, enter a research topic, or attach a PDF below to start.")


# ---------- Single Bottom Chat Input ----------
try:
    prompt_input = st.chat_input(
        "Ask a question, enter a topic, or attach a PDF...",
        accept_file=True,
        file_type=["pdf"],
    )
except TypeError:
    st.error(
        "Your Streamlit version does not support file attachments in chat_input. "
        "Please upgrade with: pip install --upgrade streamlit"
    )
    prompt_input = st.chat_input("Ask a question or enter a topic...")

if prompt_input:
    # Extract text and attached files from ChatInputValue or plain string
    if isinstance(prompt_input, str):
        user_text = prompt_input.strip()
        attached_files = []
    else:
        user_text = (getattr(prompt_input, "text", "") or "").strip()
        attached_files = list(getattr(prompt_input, "files", []) or [])

    if not user_text and not attached_files:
        st.warning("Please enter a message or attach a PDF.")
    else:
        # Create a new chat session if none is active
        if active_idx is None or not (0 <= active_idx < len(chats)):
            title_source = user_text or attached_files[0].name
            new_chat = {
                "title": title_source,
                "time": datetime.now().strftime("%H:%M:%S"),
                "messages": [],
                "last_research": None,
                "followups": [],
            }
            st.session_state["chats"].insert(0, new_chat)
            st.session_state["active_chat_idx"] = 0
            active_idx = 0

        chat = st.session_state["chats"][active_idx]

        # 1. PDF attached -> run PDF analysis pipeline
        if attached_files:
            uploaded_pdf = attached_files[0]
            user_display = f"Attached PDF: `{uploaded_pdf.name}`"
            if user_text:
                user_display += f"\n\n{user_text}"
            chat["messages"].append({"role": "user", "content": user_display})

            if run_pipeline is None:
                chat["messages"].append({
                    "role": "assistant",
                    "kind": "text",
                    "content": "PDF analysis module is unavailable. Please check your installation.",
                })
                st.rerun()
            else:
                temp_pdf_path = ""
                try:
                    with st.spinner("Analyzing PDF..."):
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                            tmp_file.write(uploaded_pdf.getvalue())
                            temp_pdf_path = tmp_file.name

                        work_dir = tempfile.mkdtemp(prefix="sda_pdf_")
                        charts_dir = os.path.join(work_dir, "charts")
                        report_json_path = os.path.join(work_dir, "research_output.json")

                        pdf_report = run_pipeline(
                            temp_pdf_path,
                            output_path=report_json_path,
                            charts_dir=charts_dir,
                        )

                    chat["messages"].append({
                        "role": "assistant",
                        "kind": "pdf",
                        "pdf_name": uploaded_pdf.name,
                        "pdf_report": pdf_report,
                    })
                    st.rerun()
                except Exception as exc:
                    st.error(f"PDF analysis failed: {exc}")
                finally:
                    if temp_pdf_path and os.path.exists(temp_pdf_path):
                        try:
                            os.remove(temp_pdf_path)
                        except OSError:
                            pass

        # 2. Text-only in "Follow-up on last result" mode
        elif mode_choice == "Follow-up on last result":
            last_res = chat.get("last_research")
            if not last_res:
                st.error("No previous research result in this chat. Switch to 'New research' first.")
            elif llm is None:
                st.error("LLM is unavailable. Please check your configuration.")
            else:
                chat["messages"].append({"role": "user", "content": user_text})
                try:
                    with st.spinner("Generating follow-up answer..."):
                        prompt = _build_followup_prompt(
                            last_res,
                            chat.get("followups", []),
                            user_text,
                        )
                        reply = llm.invoke(prompt).content

                    chat["followups"].append({"q": user_text, "a": reply})
                    chat["messages"].append({
                        "role": "assistant",
                        "kind": "followup",
                        "content": reply,
                    })
                    st.rerun()
                except Exception as exc:
                    st.error(f"Follow-up failed: {exc}")

        # 3. Text-only in "New research" mode
        else:
            if agent_app is None:
                st.error("Research agent is unavailable. Please check your configuration.")
            else:
                chat["messages"].append({"role": "user", "content": user_text})
                try:
                    with st.spinner("Running research agent..."):
                        result = agent_app.invoke({
                            "topic": user_text,
                            "want_code": want_code,
                            "force_research": force_research,
                        })

                    mode = result.get("mode", "general")
                    chat["last_research"] = {
                        "topic": user_text,
                        "mode": mode,
                        "summary": result.get("summary", ""),
                        "hypothesis": result.get("hypothesis", ""),
                        "code": result.get("code", ""),
                        "answer": result.get("answer", ""),
                    }
                    chat["followups"] = []

                    if mode == "research":
                        chat["messages"].append({
                            "role": "assistant",
                            "kind": "research",
                            "topic": user_text,
                            "summary": result.get("summary", ""),
                            "hypothesis": result.get("hypothesis", ""),
                            "code": result.get("code", ""),
                            "want_code": want_code,
                        })
                    else:
                        chat["messages"].append({
                            "role": "assistant",
                            "kind": "general",
                            "content": result.get("answer") or "No answer was generated.",
                        })
                    st.rerun()
                except Exception as exc:
                    st.error(f"Research failed: {exc}")
