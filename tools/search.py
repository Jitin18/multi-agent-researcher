"""Tavily web search tool integration for the Research agent."""

import logging
import os
from typing import Any

from langchain_core.tools import tool
from tavily import TavilyClient

logger = logging.getLogger(__name__)

_MAX_RESULTS = 3
_SNIPPET_CHARS = 400


def _get_tavily_client() -> TavilyClient:
  """Create a Tavily client using the API key from the environment.

  Returns:
      Configured TavilyClient instance.

  Raises:
      ValueError: If TAVILY_API_KEY is not set.
  """
  api_key = os.getenv("TAVILY_API_KEY")
  if not api_key:
    raise ValueError("TAVILY_API_KEY environment variable is not set")
  return TavilyClient(api_key=api_key)


def search_web(query: str, max_results: int = _MAX_RESULTS) -> str:
  """Execute a Tavily web search and return formatted results.

  Args:
      query: Search query string.
      max_results: Maximum number of results to return.

  Returns:
      Formatted string of search results with titles, URLs, and snippets.

  Raises:
      ValueError: If the query is empty or the API key is missing.
      RuntimeError: If the Tavily API call fails.
  """
  if not query.strip():
    raise ValueError("Search query cannot be empty")

  try:
    client = _get_tavily_client()
    response: dict[str, Any] = client.search(
      query=query.strip(),
      max_results=max_results,
      search_depth="basic",
      include_answer=True,
    )
  except ValueError:
    raise
  except Exception as exc:
    logger.exception("Tavily search failed for query: %s", query)
    raise RuntimeError(f"Tavily search failed: {exc}") from exc

  sections: list[str] = []

  answer = response.get("answer")
  if answer:
    sections.append(f"Summary: {answer}")

  results = response.get("results", [])
  if not results:
    sections.append("No web results found for this query.")
    return "\n\n".join(sections)

  for index, result in enumerate(results, start=1):
    title = result.get("title", "Untitled")
    url = result.get("url", "N/A")
    content = result.get("content", "").strip()
    if len(content) > _SNIPPET_CHARS:
      content = content[:_SNIPPET_CHARS] + "..."
    sections.append(f"[{index}] {title}\nURL: {url}\n{content}")

  return "\n\n".join(sections)


@tool
def tavily_search_tool(query: str) -> str:
  """Search the web for current information on a topic using Tavily.

  Args:
      query: The search query.

  Returns:
      Formatted search results.
  """
  return search_web(query)


def run_searches_for_tasks(tasks: list[str]) -> str:
  """Run Tavily searches for multiple sub-tasks and aggregate results.

  Args:
      tasks: List of research sub-task queries.

  Returns:
      Combined formatted research notes from all searches.
  """
  if not tasks:
    return "No research tasks were provided."

  aggregated: list[str] = []
  for task_index, task in enumerate(tasks, start=1):
    try:
      results = search_web(task)
      aggregated.append(f"### Sub-task {task_index}: {task}\n{results}")
    except (ValueError, RuntimeError) as exc:
      logger.error("Search failed for sub-task '%s': %s", task, exc)
      aggregated.append(f"### Sub-task {task_index}: {task}\n[Search error: {exc}]")

  return "\n\n".join(aggregated)
