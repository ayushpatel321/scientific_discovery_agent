# scientific_discovery_agent
Autonomous multimodal AI researcher: scrapes ArXiv/PubMed, generates hypotheses with RAG, runs code in a Docker sandbox, and writes LaTeX research drafts.

# Autonomous Multimodal Scientific Discovery Agent

A multi-agent AI researcher that reads recent papers, proposes a testable hypothesis, and (optionally) writes an experiment to test it. Built as part of the Zaalima Development Enterprise-Level Data Science & Machine Learning project (Project 1).

> **Status:** Week 1 in progress. The core 3-agent pipeline works end to end; RAG, the Docker sandbox, the critic agent and the dashboard are planned for the coming weeks.

## How it works

```
User topic -> Literature Reviewer -> Hypothesis Generator -> Code Executor
                    |
                    +-- no relevant papers found -> General Answer (fallback)
```

| Agent | What it does |
|---|---|
| **Literature Reviewer** | Turns the user's question into search keywords, fetches papers from arXiv (OpenAlex as fallback), keeps only on-topic ones, and summarizes them |
| **Hypothesis Generator** | Proposes one novel, testable hypothesis grounded in the paper summary |
| **Code Executor** | Writes a small Python experiment for the hypothesis (execution in a sandbox comes in Week 2) |
| **General Answer** | If the topic is not a research topic, or too few papers are found, answers directly (using Wikipedia as context where available) |

## Current features

- Multi-agent orchestration with LangGraph
- Paper ingestion from arXiv with OpenAlex fallback, on-topic filtering and local caching
- Interactive chat loop: ask about any topic, one after another
- Automatic routing between research mode and general mode
- Outputs saved per topic in `outputs/<topic>/` (`summary.md`, `hypothesis.md`, `experiment.py`)

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/ayushpatel321/scientific_discovery_agent.git
cd scientific_discovery_agent
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
```

Create a `.env` file in the project root (never commit it):

```
GROQ_API_KEY=your_key_here
```

You can get a free key at https://console.groq.com. To use a local model instead, install Ollama, run `ollama pull llama3.2` and set `USE_OLLAMA = True` in `main.py`.

## Usage

```bash
python main.py
```

Then type a topic or question, for example:

```
Topic / sawaal: anime recommendation system
Experiment code bhi chahiye? (y/n): n
```

- Type `research: <topic>` to force research mode.
- Type `exit` to quit.

## Project structure

```
.
├── main.py             # agents, graph and chat loop
├── requirements.txt
├── .gitignore
└── outputs/            # generated per topic (git-ignored)
```

More modules (ingestion, vector store, sandbox, critic, dashboard) will be added as the team's feature branches are merged.

## Roadmap

| Week | Goals |
|---|---|
| **1** | Multi-agent orchestration, arXiv/PubMed ingestion into a vector database, GitHub workflow |
| **2** | RAG-grounded hypotheses, secure Docker execution sandbox, self-debugging loop |
| **3** | Multimodal (chart/graph) parsing, statistical critic agent, long-context memory |
| **4** | LaTeX abstract generation, Streamlit monitoring dashboard, evaluation report |

## Team

| Member | Responsibility |
|---|---|
| Ayush Patel (Team Lead) | Multi-agent flow, GitHub, final integration |
| Samrat | arXiv/PubMed ingestion, vector DB, RAG |
| Naresh | Docker sandbox, self-debugging loop |
| Akansha | PDF/chart parsing, Critic Agent (p-value, confidence intervals) |
| Mohitha | LaTeX abstract, Streamlit dashboard, reports |

## Contributing workflow

- Work on your own feature branch (`feature/ingestion`, `feature/sandbox`, `feature/critic`, `feature/dashboard-report`).
- Commit at least once every day with a clear message, e.g. `feat: add pubmed loader`.
- Open a pull request into `main`; the team lead reviews and merges.
- Never commit `.env` or API keys.

## Note on results

Generated hypotheses and experiment code are drafts produced by an LLM and can contain mistakes. Research-mode answers cite the retrieved papers; general-mode answers come from the model and Wikipedia context and should be verified.
