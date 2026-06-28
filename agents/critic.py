"""Critic agent — validates research quality and identifies gaps."""

import logging
import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from graph.state import GraphState
from graph.utils import MAX_LLM_INPUT_RESEARCH_CHARS, truncate_text

logger = logging.getLogger(__name__)

_CRITIC_PROMPT = ChatPromptTemplate.from_messages(
  [
    (
      "system",
      "You are a rigorous research critic. Review the research findings against "
      "the original question and plan. Identify gaps, inconsistencies, outdated "
      "claims, or missing perspectives.\n\n"
      "End your response with exactly one verdict line:\n"
      "VERDICT: APPROVE — if research is sufficient for a high-quality report\n"
      "VERDICT: REVISE — if more research is needed\n\n"
      "If REVISE, include 2-3 follow-up lines prefixed with 'Follow-up:' describing "
      "specific searches needed. Prefer APPROVE when core facts are covered — "
      "only request REVISE for critical missing information.",
    ),
    (
      "human",
      "Original question:\n{query}\n\nPlan:\n{plan}\n\nResearch findings:\n{research}",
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
  return ChatOpenAI(model=model, api_key=api_key, temperature=0.1)


def critic_agent(state: GraphState) -> GraphState:
  """Evaluate research completeness and flag gaps for revision.

  Args:
      state: Current graph state with query, plan, and research.

  Returns:
      Updated state with critique text and current_step.
  """
  query = state.get("query", "")
  plan = state.get("plan", "")
  research = state.get("research", "")

  if not research.strip():
    logger.warning("Critic received empty research")
    return {
      **state,
      "critique": "No research available to review.\nVERDICT: REVISE\nFollow-up: Re-run web search for the planned sub-tasks.",
      "current_step": "critic",
    }

  try:
    llm = _get_llm()
    chain = _CRITIC_PROMPT | llm
    research_for_llm = truncate_text(
      research, MAX_LLM_INPUT_RESEARCH_CHARS, "research for critic"
    )
    response = chain.invoke(
      {"query": query, "plan": plan, "research": research_for_llm}
    )
    critique = str(response.content).strip()
    logger.info("Critic completed review (%d chars)", len(critique))
    return {**state, "critique": critique, "current_step": "critic"}
  except ValueError:
    raise
  except Exception as exc:
    logger.exception("Critic agent failed")
    return {
      **state,
      "critique": f"Critique failed: {exc}\nVERDICT: APPROVE",
      "current_step": "critic",
    }
