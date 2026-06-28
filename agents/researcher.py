"""Research agent — gathers information via Tavily web search."""

import logging
import re

from graph.state import GraphState
from graph.utils import MAX_RESEARCH_STATE_CHARS, truncate_text
from tools.search import run_searches_for_tasks

logger = logging.getLogger(__name__)


def _extract_tasks_from_plan(plan: str) -> list[str]:
  """Parse numbered sub-tasks from the planner output.

  Args:
      plan: Raw planner text with numbered list items.

  Returns:
      List of individual sub-task strings.
  """
  lines = plan.strip().splitlines()
  tasks: list[str] = []

  for line in lines:
    cleaned = re.sub(r"^\s*[\d]+[\.\)\-]\s*", "", line).strip()
    if cleaned and not cleaned.startswith("#"):
      tasks.append(cleaned)

  if not tasks and plan.strip():
    tasks = [plan.strip()]

  return tasks[:3]


def researcher_agent(state: GraphState) -> GraphState:
  """Execute web searches for each planned sub-task and compile findings.

  Args:
      state: Current graph state with plan and optional critique feedback.

  Returns:
      Updated state with research notes and incremented iteration context.
  """
  plan = state.get("plan", "")
  critique = state.get("critique", "")
  query = state.get("query", "")
  current_step = state.get("current_step", "")
  iteration_count = state.get("iteration_count", 0)
  existing_research = state.get("research", "")

  is_revision = current_step == "critic" and "VERDICT: REVISE" in critique
  if is_revision:
    iteration_count += 1

  tasks = _extract_tasks_from_plan(plan)

  if is_revision:
    gap_lines = [
      line.strip()
      for line in critique.splitlines()
      if line.strip().lower().startswith(("gap:", "follow-up:", "missing:"))
    ]
    if gap_lines:
      tasks = [line.split(":", 1)[-1].strip() for line in gap_lines if ":" in line]
    elif query:
      tasks = [f"{query} — additional research based on critic feedback"]

  if not tasks and query:
    tasks = [query]

  try:
    new_research = run_searches_for_tasks(tasks)
    if existing_research and is_revision:
      prior = truncate_text(existing_research, 4_000, "prior research")
      combined = (
        f"{prior}\n\n--- Revision {iteration_count} ---\n{new_research}"
      )
    else:
      combined = new_research

    combined = truncate_text(combined, MAX_RESEARCH_STATE_CHARS, "research")

    logger.info("Researcher completed %d sub-task searches", len(tasks))
    return {
      **state,
      "research": combined,
      "current_step": "researcher",
      "iteration_count": iteration_count,
    }
  except Exception as exc:
    logger.exception("Researcher agent failed")
    return {
      **state,
      "research": f"{existing_research}\n\n[Research error: {exc}]".strip(),
      "current_step": "researcher",
    }
