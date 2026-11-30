import ast
import os
import re
import sys
import json
import hashlib
from typing import TypedDict
from rag.literature_service import research_literature as _research_literature_fn
from rag.literature_service import LiteratureService as _LiteratureService
import arxiv
import requests
from langgraph.graph import StateGraph, END

# Akanksha Module — PDF parsing, figure extraction, statistical critic
try:
    from akanksha_module.main import run_pipeline as _run_pdf_pipeline
    from akanksha_module.critic_agent import validate_findings as _validate_findings
    _AKANKSHA_AVAILABLE = True
except ImportError as _e:
    print(f"[WARNING] akanksha_module import fail: {_e}. PDF analysis disabled.")
    _AKANKSHA_AVAILABLE = False

USE_OLLAMA = False  # True karo agar Ollama use kar rahe ho
USE_CACHE = True    # naya topic/fix test karte waqt False kar do
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_OUT_DIR = os.path.join(_BASE_DIR, "outputs")
_CACHE_DIR = os.path.join(_BASE_DIR, "cache")
os.makedirs(_CACHE_DIR, exist_ok=True)
MIN_PAPERS = 3      # isse kam on-topic papers mile to research mode nahi chalega


def _load_env():
    env_path = os.path.join(_BASE_DIR, ".env")
    if os.path.exists(env_path):
        with open(env_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()


# ---------- LLM ----------
def get_llm():
    if USE_OLLAMA:
        from langchain_ollama import ChatOllama
        return ChatOllama(model="llama3.2")
    from langchain_groq import ChatGroq
    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        temperature=0.3,
        max_tokens=8000,
    )


llm = get_llm()

# Singleton LiteratureService — ek baar init hoga, har query pe naya connection nahi banega
_lit_service = None

def _get_lit_service():
    global _lit_service
    if _lit_service is None:
        try:
            _lit_service = _LiteratureService()
        except Exception as e:
            print(f"  (LiteratureService init fail: {e})")
    return _lit_service


# ---------- Shared State (agents ke beech data yahin se guzarta hai) ----------
class State(TypedDict, total=False):
    topic: str              # user ne jo likha (kisi bhi bhasha mein)
    query: str              # English search keywords
    want_code: bool         # experiment code chahiye ya nahi
    force_research: bool    # "research:" likhne par zabardasti research mode
    mode: str               # "research" (papers mile) ya "general" (papers nahi mile)
    papers: str             # raw papers (title + abstract + id)
    summary: str            # Reviewer ka output
    hypothesis: str         # Hypothesis Generator ka output
    code: str               # Code Executor ka output
    answer: str             # General answer (jab papers na mile)
    # --- Akanksha Module fields ---
    pdf_path: str           # PDF file path (agar user ne diya)
    pdf_report: dict        # akanksha_module ka full pipeline report
    pdf_summary: str        # PDF findings ka human-readable summary


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40] or "topic"


def _topic_dir(topic: str) -> str:
    path = os.path.join(_OUT_DIR, _slugify(topic))
    os.makedirs(path, exist_ok=True)
    return path


# ---------- Paper fetching ----------
def _reconstruct_abstract(inv_index: dict | None) -> str:
    if not inv_index:
        return "Abstract not available."
    words = {}
    for word, positions in inv_index.items():
        for pos in positions:
            words[pos] = word
    return " ".join(words[i] for i in sorted(words))


def _fetch_from_openalex(topic: str, n: int) -> list[str]:
    resp = requests.get(
        "https://api.openalex.org/works",
        params={
            "search": topic,
            "per-page": n,
            "filter": "from_publication_date:2025-01-01,has_abstract:true",
            "sort": "relevance_score:desc",
        },
        timeout=20,
    )
    resp.raise_for_status()
    papers = []
    for w in resp.json().get("results", []):
        abstract = _reconstruct_abstract(w.get("abstract_inverted_index"))
        papers.append(f"ID: {w.get('id', 'N/A')}\nTitle: {w.get('title', 'Untitled')}\nAbstract: {abstract}\n")
    return papers


def _on_topic(papers, topic):
    """Sirf wahi papers rakho jinme topic ke saare shabd (pehle 6 akshar) aate hon."""
    stems = [w.lower()[:6] for w in topic.split()]
    return [p for p in papers if all(s in p.lower() for s in stems)]


def fetch_papers(topic: str, n: int = 5):
    cache_file = os.path.join(_CACHE_DIR, f"cache_{hashlib.md5(topic.encode()).hexdigest()[:8]}.json")
    if USE_CACHE and os.path.exists(cache_file):
        with open(cache_file, encoding="utf-8") as f:
            papers = json.load(f)
    else:
        papers = []
        try:
            client = arxiv.Client(page_size=25, delay_seconds=3, num_retries=2)
            query = " AND ".join(f"all:{w}" for w in topic.split())
            search = arxiv.Search(query=query, max_results=25,
                                  sort_by=arxiv.SortCriterion.Relevance)
            raw = [f"ID: {r.entry_id}\nTitle: {r.title}\nAbstract: {r.summary}\n"
                   for r in client.results(search)]
            papers = _on_topic(raw, topic)[:n]
        except Exception:
            pass

        if len(papers) < MIN_PAPERS:
            try:
                papers = _on_topic(_fetch_from_openalex(topic, 25), topic)[:n]
            except Exception:
                pass

        if papers:  # khali list kabhi cache nahi hoti
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(papers, f)

    return papers


def _make_query(user_text: str) -> str:
    """User ke sawaal (Hindi/Hinglish/English) ko 2-3 English search keywords mein badlo."""
    prompt = (
        "Convert the user's request into 2 or 3 English keywords for an academic "
        "paper search. Reply with ONLY the keywords separated by spaces. No punctuation.\n\n"
        f"Request: {user_text}"
    )
    raw = llm.invoke(prompt).content.strip()
    words = re.sub(r"[^A-Za-z0-9 ]+", " ", raw).split()
    return " ".join(words[:3]) or user_text


def _is_research_topic(user_text: str) -> bool:
    """Kya is sawaal ka jawab research papers se milega? (ML, AI, science, engineering, medicine...)"""
    prompt = (
        "Decide if the request is an academic/technical topic that research papers "
        "(ML, AI, science, engineering, medicine, maths...) can answer. "
        "Casual chat, daily-life questions, opinions about shows/movies/games, "
        "story or fact questions about entertainment, news and personal questions are NOT research topics. "
        "Reply with ONLY one word: YES or NO.\n\n"
        f"Request: {user_text}"
    )
    return llm.invoke(prompt).content.strip().upper().startswith("YES")


def _lang_instruction(user_text: str) -> str:
    if any("\u0900" <= ch <= "\u097f" for ch in user_text):
        return "LANGUAGE: The user asked in Hindi (Devanagari). Reply in Hindi using Devanagari script."
    return (
        "LANGUAGE: Match the user's language strictly: "
        "if the request is pure English, reply in English; "
        "if the request is Hinglish (Hindi words written in Roman/English letters, e.g. kya, hai, kaise, batao, samjhao), "
        "reply in Roman Hinglish (do NOT use Devanagari script)."
    )


# ---------- Agent 1: Literature Reviewer ----------
def literature_reviewer(state: State) -> dict:
    if not state.get("force_research") and not _is_research_topic(state["topic"]):
        return {"query": "", "mode": "general", "papers": ""}

    query = _make_query(state["topic"])

    try:
        svc = _get_lit_service()
        result = svc.research_literature(query, top_k=5) if svc else None
        if result and result["status"] != "no_evidence":
            summary = result["literature_summary"]
            papers_text = "\n---\n".join(str(s) for s in result["sources"])
            return {"query": query, "mode": "research",
                    "papers": papers_text, "summary": summary}
    except Exception:
        pass

    papers = fetch_papers(query)
    if len(papers) < MIN_PAPERS:
        return {"query": query, "mode": "general", "papers": ""}

    papers_text = "\n---\n".join(papers)
    prompt = (
        "You are a literature reviewer. Summarize these papers as 5 short bullets "
        "(one per paper, max 2 lines each, include the paper ID or title). "
        "Then add 3 short bullets titled 'Open problems'. "
        "No introduction, no closing paragraph. "
        + _lang_instruction(state["topic"]) + "\n\n" + papers_text
    )
    summary = llm.invoke(prompt).content
    return {"query": query, "mode": "research", "papers": papers_text, "summary": summary}

# ---------- Agent 2: Hypothesis Generator ----------
def hypothesis_generator(state: State) -> dict:
    prompt = (
        "You are a research scientist. Based ONLY on this literature summary, "
        "propose ONE novel, testable hypothesis that can be checked with a small "
        "Python experiment on synthetic or small public data. "
        "The experiment must be doable with scikit-learn on small data. "
        "Format: 'Hypothesis:' (1-2 lines), 'Why:' (2 bullets citing paper IDs or titles). "
        "Do NOT include code or a 'How to test' section. "
        + _lang_instruction(state["topic"])
        + "\n\n" + state["summary"]
    )
    return {"hypothesis": llm.invoke(prompt).content}


# ---------- Agent 3: Code Executor (abhi sirf code likhta hai) ----------
def code_executor(state: State) -> dict:
    prompt = (
        "Write a single self-contained Python script (numpy/pandas/scikit-learn/scipy only) "
        "that tests the hypothesis below on synthetic data and prints the results. "
        "Keep the script under 80 lines and simple. "
        "Return ONLY code, no explanation.\n\n" + state["hypothesis"]
    )
    raw = llm.invoke(prompt).content
    code = re.sub(r"^```(?:python)?\s*|```\s*$", "", raw.strip(), flags=re.MULTILINE)
    try:
        ast.parse(code)
    except SyntaxError as e:
        print(f"   WARNING: Generated code incomplete/galat hai: {e}")
    with open(os.path.join(_topic_dir(state["topic"]), "experiment.py"), "w", encoding="utf-8") as f:
        f.write(code)
    return {"code": code}


# ---------- Agent 4 (Akanksha): PDF Analyzer ----------
def pdf_analyzer(state: State) -> dict:
    """Parse a local PDF, extract figures and validate statistical findings."""
    pdf_path = state.get("pdf_path", "").strip()
    if not pdf_path or not os.path.isfile(pdf_path):
        print("[PDF] pdf_path missing ya file nahi mili — PDF analysis skip.")
        return {"pdf_report": {}, "pdf_summary": ""}

    if not _AKANKSHA_AVAILABLE:
        print("[PDF] akanksha_module install nahi hai — pip install pymupdf pdfplumber pillow")
        return {"pdf_report": {}, "pdf_summary": ""}

    print(f"[PDF] Akanksha module chal raha hai: {pdf_path}")
    folder = _topic_dir(state.get("topic", "pdf_analysis"))
    charts_dir = os.path.join(folder, "charts")
    report_path = os.path.join(folder, "pdf_report.json")

    try:
        report = _run_pdf_pipeline(
            pdf_path=pdf_path,
            output_path=report_path,
            charts_dir=charts_dir,
        )
    except FileNotFoundError as exc:
        print(f"[PDF] File nahi mili: {exc}")
        return {"pdf_report": {"status": "error", "error": str(exc)}, "pdf_summary": ""}
    except Exception as exc:
        print(f"[PDF] Pipeline fail: {exc}")
        return {"pdf_report": {"status": "error", "error": str(exc)}, "pdf_summary": ""}

    # Human-readable summary banao
    pdf_info = report.get("pdf", {})
    critic_info = report.get("statistical_critic", {})
    figures_info = report.get("figures", {})

    total_pages = pdf_info.get("total_pages", 0)
    p_values = pdf_info.get("p_values", [])
    cis = pdf_info.get("confidence_intervals", [])
    n_figures = len(figures_info.get("figures", []))
    critic_status = critic_info.get("status", "unknown")
    critic_warnings = [
        r for r in critic_info.get("results", [])
        if r.get("status") in ("warning", "invalid")
    ]

    lines = [
        f"PDF: {os.path.basename(pdf_path)} ({total_pages} pages)",
        f"Figures extracted: {n_figures}",
        f"P-values found: {len(p_values)} — {', '.join(p_values[:5])}",
        f"Confidence intervals: {len(cis)} — {', '.join(cis[:3])}",
        f"Statistical critic: {critic_status} ({len(critic_warnings)} warnings)",
    ]
    if critic_warnings:
        for w in critic_warnings[:3]:
            lines.append(f"  ⚠ {w.get('explanation', '')}")
    summary = "\n".join(lines)
    print("[PDF] " + summary.replace("\n", "\n[PDF] "))
    return {"pdf_report": report, "pdf_summary": summary}


# ---------- Fallback: research mode nahi to seedha jawab ----------
def _wiki_context(search_text: str) -> tuple[str, str]:
    """Wikipedia se ek page ka intro laata hai (title, text). Fail ho to ("", "")."""
    api = "https://en.wikipedia.org/w/api.php"
    headers = {"User-Agent": "research-agent-student-project/1.0"}
    try:
        r = requests.get(api, headers=headers, timeout=15, params={
            "action": "query", "list": "search", "srsearch": search_text,
            "srlimit": 1, "format": "json"})
        hits = r.json()["query"]["search"]
        if not hits:
            return "", ""
        title = hits[0]["title"]
        r2 = requests.get(api, headers=headers, timeout=15, params={
            "action": "query", "prop": "extracts", "explaintext": 1, "exintro": 1,
            "titles": title, "format": "json"})
        page = next(iter(r2.json()["query"]["pages"].values()))
        return title, page.get("extract", "")[:3000]
    except Exception:
        return "", ""


def general_answer(state: State) -> dict:
    query = state.get("query") or _make_query(state["topic"])
    title, context = _wiki_context(query)

    prompt = (
        "Answer the user's request clearly, with short sections or bullets. "
        + _lang_instruction(state["topic"]) + " "
        "You have NO real-time information (today's date, weather, news, live scores); "
        "if the request needs that, say so honestly. "
        "If you are not sure about a fact, say so instead of guessing. "
        "Do not contradict yourself.\n\n"
        f"Request: {state['topic']}\n\n"
    )
    if context:
        prompt += (
            f"Reference (Wikipedia: {title}). Use it only if it is relevant to the request, "
            f"otherwise ignore it:\n{context}\n"
        )
    return {"answer": llm.invoke(prompt).content}


# ---------- Graph jodo ----------
def _after_reviewer(state: State) -> str:
    return "hypothesis" if state.get("mode") == "research" else "general"


def _after_hypothesis(state: State) -> str:
    return "executor" if state.get("want_code") else "end"


graph = StateGraph(State)
graph.add_node("reviewer", literature_reviewer)
graph.add_node("hypothesis", hypothesis_generator)
graph.add_node("executor", code_executor)
graph.add_node("general", general_answer)
graph.add_node("pdf_analyzer", pdf_analyzer)   # Akanksha module

graph.set_entry_point("reviewer")
graph.add_conditional_edges("reviewer", _after_reviewer,
                            {"hypothesis": "hypothesis", "general": "general"})
graph.add_conditional_edges("hypothesis", _after_hypothesis,
                            {"executor": "executor", "end": END})
graph.add_edge("executor", END)
graph.add_edge("general", END)
# PDF analyzer runs independently (called separately via run_with_pdf)
graph.add_edge("pdf_analyzer", END)

app = graph.compile()


# ---------- Interactive chat loop ----------
EXIT_WORDS = {"exit", "quit", "q", "band", "bye"}


def _save(path: str, text: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def handle(user_text: str, pdf_path: str = ""):
    force = user_text.lower().startswith("research:")
    if force:
        user_text = user_text[len("research:"):].strip()
    want_code = user_text.lower().startswith("code:")
    if want_code:
        user_text = user_text[len("code:"):].strip()
        force = True

    initial_state = {
        "topic": user_text,
        "want_code": want_code,
        "force_research": force,
    }
    if pdf_path:
        initial_state["pdf_path"] = pdf_path

    result = app.invoke(initial_state)
    folder = _topic_dir(user_text)

    # --- PDF analysis result print + save ---
    if pdf_path and result.get("pdf_summary"):
        print("\n" + result["pdf_summary"])
        if result.get("pdf_report"):
            _save(
                os.path.join(folder, "pdf_report.json"),
                json.dumps(result["pdf_report"], indent=2, ensure_ascii=False),
            )

    # --- Research pipeline output ---
    if result.get("mode") == "research":
        _save(os.path.join(folder, "summary.md"), result["summary"])
        _save(os.path.join(folder, "hypothesis.md"), result["hypothesis"])
        print("\n" + result["summary"])
        print("\n" + result["hypothesis"])
    else:
        _save(os.path.join(folder, "answer.md"), result["answer"])
        print("\n" + result["answer"])


def main():
    print("=== Research Agent ===")
    print("PDF analyse: 'pdf: <path>' | Research mode: 'research: <topic>' | Band karne ke liye: 'exit'")
    pending = " ".join(sys.argv[1:]).strip()
    while True:
        try:
            text = pending or input("\nTopic / sawaal: ").strip()
            pending = ""
            if not text:
                continue
            if text.lower() in EXIT_WORDS:
                print("Bye!")
                break

            # PDF mode: "pdf: path/to/paper.pdf" (supports quotes and spaces in path)
            pdf_path = ""
            if text.lower().startswith("pdf:"):
                raw_arg = text[4:].strip()
                m_quoted = re.match(r'^["\'](.+?)["\'](?:\s+(.*))?$', raw_arg)
                m_pdf = re.match(r'^(.+?\.pdf)(?:\s+(.*))?$', raw_arg, re.IGNORECASE)
                if m_quoted:
                    pdf_path = m_quoted.group(1).strip()
                    topic_part = (m_quoted.group(2) or "").strip()
                elif m_pdf:
                    pdf_path = m_pdf.group(1).strip()
                    topic_part = (m_pdf.group(2) or "").strip()
                else:
                    parts = raw_arg.split(None, 1)
                    pdf_path = parts[0].strip("\"'") if parts else ""
                    topic_part = parts[1].strip() if len(parts) > 1 else ""

                text = topic_part or os.path.splitext(os.path.basename(pdf_path))[0] or "pdf_analysis"
                if not _AKANKSHA_AVAILABLE:
                    print("[PDF] akanksha_module available nahi hai (Global Python 3.14 use karein ya requirements.txt install karein).")
                    continue
                if pdf_path:
                    pdf_result = pdf_analyzer({"topic": text, "pdf_path": pdf_path})
                    folder = _topic_dir(text)
                    if pdf_result.get("pdf_summary"):
                        print("\n===== PDF ANALYSIS (Akanksha Module) =====")
                        print(pdf_result["pdf_summary"])
                        _save(
                            os.path.join(folder, "pdf_report.json"),
                            json.dumps(pdf_result["pdf_report"], indent=2, ensure_ascii=False),
                        )
                    continue

            handle(text, pdf_path=pdf_path)
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break
        except Exception as e:
            print(f"\nError aaya: {e}\nDusra topic try karo.")


if __name__ == "__main__":
    main()