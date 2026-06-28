"""LangGraph workflow — multi-agent orchestration with conditional routing."""

import logging
from typing import Literal

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agents.critic import critic_agent
from agents.planner import planner_agent
from agents.researcher import researcher_agent
from agents.writer import writer_agent
from graph.state import GraphState

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 3

RouteDecision = Literal["researcher", "writer"]


def should_continue(state: GraphState) -> RouteDecision:
  """Route to researcher for revision or to writer when research is sufficient.

  The critic's verdict line determines routing. Research loops are capped at
  ``MAX_ITERATIONS`` to prevent runaway API usage.

  Args:
      state: Current graph state after the critic node.

  Returns:
      ``"researcher"`` to gather more data, or ``"writer"`` to finalize.
  """
  critique = state.get("critique", "")
  iteration_count = state.get("iteration_count", 0)

  needs_revision = "VERDICT: REVISE" in critique
  can_iterate = iteration_count < MAX_ITERATIONS

  if needs_revision and can_iterate:
    logger.info(
      "Routing back to researcher (iteration %d/%d)",
      iteration_count + 1,
      MAX_ITERATIONS,
    )
    return "researcher"

  if needs_revision and not can_iterate:
    logger.warning(
      "Max iterations (%d) reached — proceeding to writer despite REVISE verdict",
      MAX_ITERATIONS,
    )

  logger.info("Routing to writer for final report synthesis")
  return "writer"


def build_workflow() -> CompiledStateGraph:
  """Construct and compile the multi-agent LangGraph state machine.

  Returns:
      Compiled LangGraph application ready for ``invoke`` or ``stream``.
  """
  workflow = StateGraph(GraphState)

  workflow.add_node("planner", planner_agent)
  workflow.add_node("researcher", researcher_agent)
  workflow.add_node("critic", critic_agent)
  workflow.add_node("writer", writer_agent)

  workflow.add_edge(START, "planner")
  workflow.add_edge("planner", "researcher")
  workflow.add_edge("researcher", "critic")
  workflow.add_conditional_edges(
    "critic",
    should_continue,
    {
      "researcher": "researcher",
      "writer": "writer",
    },
  )
  workflow.add_edge("writer", END)

  return workflow.compile()


def run_research(query: str) -> GraphState:
  """Execute the full research pipeline for a query.

  Args:
      query: User research question.

  Returns:
      Final graph state including the synthesized report.
  """
  from graph.state import create_initial_state

  app = build_workflow()
  initial_state = create_initial_state(query)
  logger.info("Starting research pipeline for query: %s", query[:80])
  result: GraphState = app.invoke(initial_state)
  logger.info("Pipeline completed at step: %s", result.get("current_step"))
  return result
