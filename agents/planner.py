"""Planner agent — decomposes a user query into actionable research sub-tasks."""

import logging
import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from graph.state import GraphState

logger = logging.getLogger(__name__)

_PLANNER_PROMPT = ChatPromptTemplate.from_messages(
  [
    (
      "system",
      "You are a research planning specialist. Break the user's question into "
      "3 concrete, searchable sub-tasks. Each sub-task should be specific enough "
      "for a web search. Output a numbered list only — no preamble.",
    ),
    ("human", "Research question:\n{query}"),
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
  return ChatOpenAI(model=model, api_key=api_key, temperature=0.2)


def planner_agent(state: GraphState) -> GraphState:
  """Decompose the user query into a structured research plan.

  Args:
      state: Current graph state containing the user query.

  Returns:
      Updated state with plan and current_step fields.
  """
  query = state.get("query", "").strip()
  if not query:
    logger.warning("Planner received an empty query")
    return {
      **state,
      "plan": "No query provided — unable to create a plan.",
      "current_step": "planner",
    }

  try:
    llm = _get_llm()
    chain = _PLANNER_PROMPT | llm
    response = chain.invoke({"query": query})
    plan = str(response.content).strip()
    logger.info("Planner created plan with %d characters", len(plan))
    return {**state, "plan": plan, "current_step": "planner"}
  except ValueError:
    raise
  except Exception as exc:
    logger.exception("Planner agent failed")
    return {
      **state,
      "plan": f"Planning failed: {exc}",
      "current_step": "planner",
    }
