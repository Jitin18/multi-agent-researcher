"""Graph state schema and validation for the multi-agent research pipeline."""

from typing import TypedDict

from pydantic import BaseModel, Field, ValidationError


class GraphState(TypedDict, total=False):
  """Shared state passed between LangGraph nodes.

  Attributes:
      query: Original user research question.
      plan: Structured sub-task plan from the Planner agent.
      research: Accumulated findings from the Research agent.
      critique: Validation feedback from the Critic agent.
      final_report: Polished report from the Writer agent.
      current_step: Name of the most recently completed agent step.
      iteration_count: Number of research-critic revision loops completed.
  """

  query: str
  plan: str
  research: str
  critique: str
  final_report: str
  current_step: str
  iteration_count: int


class GraphStateModel(BaseModel):
  """Pydantic model for validating GraphState payloads."""

  query: str = Field(default="", description="User research query")
  plan: str = Field(default="", description="Planner output")
  research: str = Field(default="", description="Research findings")
  critique: str = Field(default="", description="Critic feedback")
  final_report: str = Field(default="", description="Final synthesized report")
  current_step: str = Field(default="init", description="Current pipeline step")
  iteration_count: int = Field(default=0, ge=0, description="Revision loop counter")


def validate_state(state: GraphState) -> GraphStateModel:
  """Validate a GraphState dictionary using Pydantic.

  Args:
      state: Raw state dictionary from LangGraph.

  Returns:
      Validated GraphStateModel instance.

  Raises:
      ValidationError: If state fields fail validation.
  """
  try:
    return GraphStateModel.model_validate(state)
  except ValidationError:
    raise


def create_initial_state(query: str) -> GraphState:
  """Create a validated initial state for a new research run.

  Args:
      query: User research question.

  Returns:
      Initial GraphState ready for the workflow.
  """
  model = GraphStateModel(query=query.strip(), current_step="init", iteration_count=0)
  return model.model_dump()  # type: ignore[return-value]
