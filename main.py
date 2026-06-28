"""CLI entry point for the multi-agent research system."""

import argparse
import logging
import sys

from dotenv import load_dotenv

from graph.workflow import run_research

logging.basicConfig(
  level=logging.INFO,
  format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
  datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
  """Parse command-line arguments.

  Returns:
      Parsed argument namespace.
  """
  parser = argparse.ArgumentParser(
    description="Multi-Agent Research & Summarization System — CLI",
    epilog="Example: python main.py \"What are the latest advances in quantum computing?\"",
  )
  parser.add_argument(
    "query",
    type=str,
    help="Research question to investigate",
  )
  parser.add_argument(
    "-v",
    "--verbose",
    action="store_true",
    help="Enable debug logging",
  )
  return parser.parse_args()


def main() -> int:
  """Run the research pipeline from the command line.

  Returns:
      Exit code (0 for success, 1 for failure).
  """
  load_dotenv()
  args = parse_args()

  if args.verbose:
    logging.getLogger().setLevel(logging.DEBUG)

  query = args.query.strip()
  if not query:
    logger.error("Query cannot be empty")
    return 1

  try:
    result = run_research(query)
  except ValueError as exc:
    logger.error("Configuration error: %s", exc)
    return 1
  except Exception as exc:
    logger.exception("Pipeline failed: %s", exc)
    return 1

  report = result.get("final_report", "")
  if not report:
    logger.error("No final report was generated")
    return 1

  print("\n" + "=" * 72)
  print("FINAL RESEARCH REPORT")
  print("=" * 72 + "\n")
  print(report)
  print("\n" + "=" * 72)
  return 0


if __name__ == "__main__":
  sys.exit(main())
