"""Writer agent — synthesizes research into a structured summary report."""

import logging
import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from graph.state import GraphState
from graph.utils import (
  MAX_LLM_INPUT_CRITIQUE_CHARS,
  MAX_LLM_INPUT_RESEARCH_CHARS,
  truncate_text,
)

logger = logging.getLogger(__name__)

_WRITER_PROMPT = ChatPromptTemplate.from_messages(
  [
    (
      "system",
      "You are an expert technical writer. Synthesize the research into a clear, "
      "well-structured report in Markdown format.\n\n"
      "Include these sections:\n"
      "1. **Executive Summary** (2-3 sentences)\n"
      "2. **Key Findings** (bullet points with source references where possible)\n"
      "3. **Detailed Analysis** (organized by theme)\n"
      "4. **Limitations & Open Questions**\n"
      "5. **Conclusion**\n\n"
      "Be factual, cite sources from the research when available, and avoid speculation.",
    ),
    (
      "human",
      "Research question:\n{query}\n\nPlan:\n{plan}\n\nResearch:\n{research}\n\n"
      "Critic notes (for context):\n{critique}",
    ),
  ]
)


def _get_llm() -> ChatOpenAI:
  """Create the OpenAI chat model used by agents.

  Returns:
      Configured ChatOpenAI instance.

  Raises:
      ValueError: If OPENAI_API_KEY is not set.
  """
  api_key = os.getenv("OPENAI_API_KEY")
  if not api_key:
    raise ValueError("OPENAI_API_KEY environment variable is not set")

  model = os.getenv("OPENAI_MODEL", "gpt-4o")
  return ChatOpenAI(model=model, api_key=api_key, temperature=0.3)


def writer_agent(state: GraphState) -> GraphState:
  """Produce the final structured research report.

  Args:
      state: Current graph state with all prior agent outputs.

  Returns:
      Updated state with final_report and current_step.
  """
  query = state.get("query", "")
  plan = state.get("plan", "")
  research = state.get("research", "")
  critique = state.get("critique", "")

  if not research.strip():
    logger.warning("Writer received empty research")
    return {
      **state,
      "final_report": "# Research Report\n\nInsufficient research data was collected to produce a report.",
      "current_step": "writer",
    }

  try:
    llm = _get_llm()
    chain = _WRITER_PROMPT | llm
    research_for_llm = truncate_text(
      research, MAX_LLM_INPUT_RESEARCH_CHARS, "research for writer"
    )
    critique_for_llm = truncate_text(
      critique, MAX_LLM_INPUT_CRITIQUE_CHARS, "critique for writer"
    )
    response = chain.invoke(
      {
        "query": query,
        "plan": plan,
        "research": research_for_llm,
        "critique": critique_for_llm,
      }
    )
    report = str(response.content).strip()
    logger.info("Writer produced report (%d chars)", len(report))
    return {**state, "final_report": report, "current_step": "writer"}
  except ValueError:
    raise
  except Exception as exc:
    logger.exception("Writer agent failed")
    return {
      **state,
      "final_report": f"# Research Report\n\nReport generation failed: {exc}",
      "current_step": "writer",
    }
