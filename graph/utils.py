"""Shared utilities for token-aware state management."""

import logging

logger = logging.getLogger(__name__)

# Keep payloads under typical gpt-4o TPM limits (~30k tokens/min on free tiers).
MAX_RESEARCH_STATE_CHARS = 14_000
MAX_LLM_INPUT_RESEARCH_CHARS = 8_000
MAX_LLM_INPUT_CRITIQUE_CHARS = 2_000
MAX_SNIPPET_CHARS = 400


def truncate_text(text: str, max_chars: int, label: str = "text") -> str:
  """Truncate text to a maximum length with an explicit notice.

  Args:
      text: Input string to truncate.
      max_chars: Maximum allowed character count.
      label: Human-readable label for log messages.

  Returns:
      Original text if within limit, otherwise truncated text with a suffix.
  """
  if len(text) <= max_chars:
    return text

  trimmed = max_chars - 120
  if trimmed < 0:
    trimmed = max_chars

  suffix = (
    f"\n\n[... truncated {len(text) - trimmed} characters of {label} "
    "to stay within API token limits ...]"
  )
  logger.info("Truncated %s from %d to ~%d chars", label, len(text), max_chars)
  return text[:trimmed] + suffix
