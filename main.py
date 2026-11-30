import ast
import os
import re
import sys
import json
import hashlib
from typing import TypedDict
from rag.literature_service import research_literature
import arxiv
import requests
from langgraph.graph import StateGraph, END

USE_OLLAMA = False  # True karo agar Ollama use kar rahe ho
USE_CACHE = True    # naya topic/fix test karte waqt False kar do
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_OUT_DIR = os.path.join(_BASE_DIR, "outputs")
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
        model="openai/gpt-oss-120b",
        temperature=0.3,
        max_tokens=8000,
        reasoning_effort="low",
    )


llm = get_llm()


# ---------- Shared State (agents ke beech data yahin se guzarta hai) ----------
class State(TypedDict, total=False):
    topic: str         # user ne jo likha (kisi bhi bhasha mein)
    query: str         # English search keywords
    want_code: bool    # experiment code chahiye ya nahi
    force_research: bool  # "research:" likhne par zabardasti research mode
    mode: str          # "research" (papers mile) ya "general" (papers nahi mile)
    papers: str        # raw papers (title + abstract + id)
    summary: str       # Reviewer ka output
    hypothesis: str    # Hypothesis Generator ka output
    code: str          # Code Executor ka output
    answer: str        # General answer (jab papers na mile)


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
    cache_file = os.path.join(_BASE_DIR, f"cache_{hashlib.md5(topic.encode()).hexdigest()[:8]}.json")
    if USE_CACHE and os.path.exists(cache_file):
        print("   (cache se papers load kiye)")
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
        except Exception as e:
            print(f"   (arXiv failed: {e})")

        if len(papers) < MIN_PAPERS:
            print("   (arXiv se kaam ke papers nahi mile -> OpenAlex fallback)")
            try:
                papers = _on_topic(_fetch_from_openalex(topic, 25), topic)[:n]
            except Exception as e:
                print(f"   (OpenAlex bhi fail: {e})")

        if papers:  # khali list kabhi cache nahi hoti
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(papers, f)

    print(f"   {len(papers)} on-topic papers mile:")
    for p in papers:
        print("   -", p.split("\n")[1])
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
    print("[1/3] Literature Reviewer chal raha hai...")
    if not state.get("force_research") and not _is_research_topic(state["topic"]):
        print("  (ye research topic nahi lagta -> seedha jawab)")
        return {"query": "", "mode": "general", "papers": ""}

    query = _make_query(state["topic"])
    print(f"  Search keywords: {query}")

    
    try:
        result = research_literature(query, top_k=5)
        if result["status"] != "no_evidence":
            summary = result["literature_summary"]
            papers_text = "\n---\n".join(str(s) for s in result["sources"])
            print(f"  RAG se evidence mila (citations valid: {result['citations_valid']})")
            return {"query": query, "mode": "research",
                    "papers": papers_text, "summary": summary}
        print("  (RAG me evidence nahi mila -> purane tarike pe fallback)")
    except Exception as e:
        print(f"  (RAG fail: {e} -> purane tarike pe fallback)")

   
    papers = fetch_papers(query)
    if len(papers) < MIN_PAPERS:
        print(f"  (sirf {len(papers)} paper mile, kam se kam {MIN_PAPERS} chahiye)")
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
    print("[2/3] Hypothesis Generator chal raha hai...")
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
    print("[3/3] Code Executor chal raha hai...")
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
    except Exception as e:
        print(f"   (Wikipedia fail: {e})")
        return "", ""


def general_answer(state: State) -> dict:
    print("[info] Seedha jawab de raha hoon (research papers use nahi hue)")
    query = state.get("query") or _make_query(state["topic"])
    title, context = _wiki_context(query)
    if title:
        print(f"   Wikipedia page mila: {title} (agar sawaal se unrelated lage to ignore karo)")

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

graph.set_entry_point("reviewer")
graph.add_conditional_edges("reviewer", _after_reviewer,
                            {"hypothesis": "hypothesis", "general": "general"})
graph.add_conditional_edges("hypothesis", _after_hypothesis,
                            {"executor": "executor", "end": END})
graph.add_edge("executor", END)
graph.add_edge("general", END)

app = graph.compile()


# ---------- Interactive chat loop ----------
EXIT_WORDS = {"exit", "quit", "q", "band", "bye"}


def _save(path: str, text: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def handle(user_text: str):
    force = user_text.lower().startswith("research:")
    if force:
        user_text = user_text[len("research:"):].strip()
    want_code = input("Experiment code bhi chahiye? (y/n, default n): ").strip().lower() == "y"
    result = app.invoke({"topic": user_text, "want_code": want_code, "force_research": force})
    folder = _topic_dir(user_text)

    if result.get("mode") == "research":
        _save(os.path.join(folder, "summary.md"), result["summary"])
        _save(os.path.join(folder, "hypothesis.md"), result["hypothesis"])
        print("\n===== RESEARCH SUMMARY =====\n" + result["summary"])
        print("\n===== HYPOTHESIS =====\n" + result["hypothesis"])
        saved = "summary.md, hypothesis.md" + (", experiment.py" if want_code else "")
    else:
        _save(os.path.join(folder, "answer.md"), result["answer"])
        print("\n===== ANSWER =====\n" + result["answer"])
        saved = "answer.md"
    print(f"\n(Saved in: outputs/{_slugify(user_text)}/ -> {saved})")


def main():
    print("=== Research Agent ===")
    print("Kuch bhi poochho . Band karne ke liye 'exit' likho.")
    print("Tip: research mode zabardasti chalane ke liye sawaal ke aage 'research:' likho.")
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
            handle(text)
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break
        except Exception as e:
            print(f"\nError aaya: {e}\nDusra topic try karo.")


if __name__ == "__main__":
    main()