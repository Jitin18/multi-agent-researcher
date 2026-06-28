# Multi-Agent Researcher

[![LangGraph](https://img.shields.io/badge/LangGraph-1.2.6-1C3C3C?style=flat&logo=langchain)](https://github.com/langchain-ai/langgraph)
[![LangChain](https://img.shields.io/badge/LangChain-1.3.11-1C3C3C?style=flat&logo=langchain)](https://github.com/langchain-ai/langchain)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o-412991?style=flat&logo=openai)](https://openai.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.52-FF4B4B?style=flat&logo=streamlit)](https://streamlit.io/)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)

A production-style **multi-agent research pipeline** that collaborates to investigate topics, validate findings, and produce structured summary reports. Built for Data & AI Engineering portfolios — demonstrates real LangGraph patterns including shared state, conditional routing, and iterative agent loops.

## Overview

Given a research question, four specialized agents orchestrated by LangGraph work together:

1. **Planner** — decomposes the query into searchable sub-tasks
2. **Researcher** — gathers live web data via Tavily search
3. **Critic** — reviews findings for gaps and inconsistencies
4. **Writer** — synthesizes a polished Markdown report

The **Critic → Researcher feedback loop** runs up to 3 times when gaps are found, then always proceeds to the Writer.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         User Query (Streamlit / CLI)                    │
└─────────────────────────────────┬───────────────────────────────────────┘
                                  │
                                  ▼
                        ┌─────────────────┐
                        │  Planner Agent  │
                        │  (sub-task plan)│
                        └────────┬────────┘
                                 │
                                 ▼
                        ┌─────────────────┐
              ┌────────│ Research Agent  │◄────────┐
              │        │ (Tavily search) │         │
              │        └────────┬────────┘         │
              │                 │                  │
              │                 ▼                  │
              │        ┌─────────────────┐         │
              │        │  Critic Agent   │         │
              │        │ (validate gaps) │         │
              │        └────────┬────────┘         │
              │                 │                  │
              │         should_continue()            │
              │          /            \              │
              │    REVISE &          APPROVE         │
              │    iter < 3          or max iter     │
              │        │                  │          │
              └────────┘                  ▼          │
                                 ┌─────────────────┐ │
                                 │  Writer Agent   │ │
                                 │ (final report)  │ │
                                 └────────┬────────┘ │
                                          │          │
                                          ▼          │
                                        [END]────────┘
```

### LangGraph State Machine Flow

| Step | Node | State Fields Updated |
|------|------|----------------------|
| 1 | `planner` | `plan`, `current_step` |
| 2 | `researcher` | `research`, `iteration_count`, `current_step` |
| 3 | `critic` | `critique`, `current_step` |
| 4a | `should_continue` → `researcher` | Loop if `VERDICT: REVISE` and `iteration_count < 3` |
| 4b | `should_continue` → `writer` | `final_report`, `current_step` |
| 5 | `END` | Pipeline complete |

Shared state is defined as a `TypedDict` (`GraphState`) and validated with Pydantic (`GraphStateModel`) before execution.

## Tech Stack

| Layer | Technology |
|-------|------------|
| Orchestration | LangGraph StateGraph |
| LLM & Tools | LangChain, langchain-openai |
| Model | OpenAI GPT-4o |
| Web Search | Tavily API |
| Validation | Pydantic v2 |
| Frontend | Streamlit |
| Runtime | Python 3.11+ |

## Project Structure

```
multi-agent-researcher/
├── agents/
│   ├── planner.py      # Query decomposition
│   ├── researcher.py   # Tavily-powered research
│   ├── critic.py       # Quality validation
│   └── writer.py       # Report synthesis
├── graph/
│   ├── state.py        # GraphState schema + Pydantic validation
│   └── workflow.py     # StateGraph, routing, compile
├── tools/
│   └── search.py       # Tavily LangChain tool wrapper
├── app.py              # Streamlit UI
├── main.py             # CLI entry point
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Setup

### Prerequisites

- Python 3.11 or higher
- [OpenAI API key](https://platform.openai.com/api-keys)
- [Tavily API key](https://tavily.com/) (free tier available)

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/multi-agent-researcher.git
cd multi-agent-researcher

python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# Requires Python 3.11+ (e.g. python3.12 -m venv venv)

pip install -r requirements.txt

cp .env.example .env
# Edit .env and add your API keys
```

## Usage

### Streamlit UI

```bash
streamlit run app.py
```

Open `http://localhost:8501`, enter a research question, and click **Run Research**. Expandable sections show each agent's output as the pipeline progresses.

### CLI

```bash
python main.py "What are the latest breakthroughs in solid-state battery technology?"
```

Verbose logging:

```bash
python main.py -v "How is AI being used in drug discovery?"
```

## Example Queries

- *What are the environmental impacts of large-scale offshore wind farms?*
- *How do retrieval-augmented generation (RAG) systems compare to fine-tuning for enterprise knowledge bases?*
- *What is the current state of EU AI regulation and its impact on startups?*
- *Summarize recent advances in CRISPR-based gene therapy for sickle cell disease.*
- *What are the main challenges in scaling hydrogen production for industrial use?*

## Key Engineering Decisions

### Why LangGraph over simple LLM chaining?

A naive approach — prompt → search → summarize — works for demos but breaks down in production research workflows:

| Concern | Simple Chain | LangGraph |
|---------|-------------|-----------|
| **State management** | Manual dict passing between functions | First-class `GraphState` with typed fields |
| **Conditional logic** | Hard-coded if/else in scripts | Declarative `add_conditional_edges` router |
| **Revision loops** | Fragile while-loops with counters | `should_continue` function + `iteration_count` in state |
| **Observability** | Opaque execution | `stream()` emits per-node updates for UI/logging |
| **Extensibility** | Rewriting the pipeline | Add nodes/edges without touching existing agents |
| **Testability** | Monolithic functions | Each agent is an isolated `(state) → state` function |

LangGraph treats the pipeline as an explicit **state machine** — the same mental model used in workflow engines, event-driven systems, and distributed job orchestrators. This makes the system easier to reason about, debug, and extend (e.g., adding a fact-checking agent or human-in-the-loop approval step).

### Other decisions

- **Pydantic validation** on state prevents malformed data from propagating between agents.
- **Tavily** provides search optimized for LLM consumption with summarized answers.
- **Structured critic verdicts** (`VERDICT: APPROVE` / `VERDICT: REVISE`) enable reliable routing without fragile JSON parsing.
- **Logging over print** supports production observability; Streamlit uses `graph.stream()` for real-time step visibility.

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `OPENAI_API_KEY` | Yes | OpenAI API key |
| `TAVILY_API_KEY` | Yes | Tavily search API key |
| `OPENAI_MODEL` | No | Model name (default: `gpt-4o`) |

## License

MIT
