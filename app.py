"""Streamlit UI for the multi-agent research and summarization system."""

import logging
import os

import streamlit as st
from dotenv import load_dotenv

from graph.state import create_initial_state
from graph.workflow import build_workflow

logging.basicConfig(
  level=logging.INFO,
  format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
  datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

STEP_LABELS = {
  "planner": "Planner Agent",
  "researcher": "Research Agent",
  "critic": "Critic Agent",
  "writer": "Writer Agent",
}

STEP_FIELDS = {
  "planner": "plan",
  "researcher": "research",
  "critic": "critique",
  "writer": "final_report",
}


def _validate_api_keys() -> list[str]:
  """Check that required API keys are present in the environment.

  Returns:
      List of missing environment variable names.
  """
  missing: list[str] = []
  if not os.getenv("OPENAI_API_KEY"):
    missing.append("OPENAI_API_KEY")
  if not os.getenv("TAVILY_API_KEY"):
    missing.append("TAVILY_API_KEY")
  return missing


def _render_step_output(step: str, content: str) -> None:
  """Render a single agent step inside an expander.

  Args:
      step: Agent step identifier.
      content: Text content to display.
  """
  label = STEP_LABELS.get(step, step.title())
  with st.expander(f"{label}", expanded=(step == "writer")):
    if step == "writer":
      st.markdown(content)
    else:
      st.text(content)


def main() -> None:
  """Render the Streamlit application."""
  load_dotenv()
  st.set_page_config(
    page_title="Multi-Agent Researcher",
    page_icon="🔬",
    layout="wide",
  )

  st.title("Multi-Agent Research & Summarization System")
  st.markdown(
    "A LangGraph-powered pipeline where specialized agents collaborate to "
    "research, validate, and summarize any topic."
  )

  missing_keys = _validate_api_keys()
  if missing_keys:
    st.error(
      f"Missing required environment variables: {', '.join(missing_keys)}. "
      "Copy `.env.example` to `.env` and add your API keys."
    )

  with st.sidebar:
    st.header("About")
    st.markdown(
      "**Agents:** Planner → Researcher → Critic → Writer  \n"
      "**Loop:** Critic can send work back to Researcher (max 3 iterations)"
    )
    st.markdown("---")
    st.caption("Built with LangGraph, LangChain, OpenAI GPT-4o, and Tavily")

  query = st.text_area(
    "Research Question",
    placeholder="e.g. What are the environmental impacts of large-scale solar deployment?",
    height=100,
  )

  col1, col2 = st.columns([1, 5])
  with col1:
    run_clicked = st.button("Run Research", type="primary", use_container_width=True)
  with col2:
    st.caption("Pipeline typically takes 30–90 seconds depending on query complexity.")

  if run_clicked:
    if missing_keys:
      st.stop()

    if not query.strip():
      st.warning("Please enter a research question.")
      st.stop()

    st.markdown("---")
    st.subheader("Agent Pipeline Progress")

    progress = st.progress(0, text="Initializing pipeline...")
    status = st.status("Running multi-agent pipeline...", expanded=True)

    step_order = ["planner", "researcher", "critic", "writer"]
    completed_steps: dict[str, str] = {}

    try:
      with status:
        app = build_workflow()
        initial_state = create_initial_state(query.strip())
        step_index = 0

        for event in app.stream(initial_state, stream_mode="updates"):
          for node_name, node_update in event.items():
            field = STEP_FIELDS.get(node_name)
            if field and field in node_update:
              completed_steps[node_name] = str(node_update[field])
              label = STEP_LABELS.get(node_name, node_name)
              st.write(f"**{label}** — complete")
              if node_name in step_order:
                step_index = step_order.index(node_name) + 1
                progress.progress(
                  min(step_index / len(step_order), 1.0),
                  text=f"Completed: {label}",
                )

      status.update(label="Pipeline complete!", state="complete", expanded=False)
      progress.progress(1.0, text="Done")

    except ValueError as exc:
      status.update(label="Configuration error", state="error")
      st.error(str(exc))
      st.stop()
    except Exception as exc:
      logger.exception("Streamlit pipeline failed")
      status.update(label="Pipeline failed", state="error")
      st.error(f"An error occurred: {exc}")
      st.stop()

    st.markdown("---")
    st.subheader("Step-by-Step Agent Outputs")

    for step in step_order:
      if step in completed_steps:
        _render_step_output(step, completed_steps[step])

    if "writer" in completed_steps:
      st.markdown("---")
      st.subheader("Final Report")
      st.markdown(completed_steps["writer"])


if __name__ == "__main__":
  main()
