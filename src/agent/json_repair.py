"""Lightweight JSON extraction and repair for open-model structured output.

No heavy dependencies — safe to import in tests without triggering LLM/Chroma init.
"""

import json
import logging
import re

logger = logging.getLogger(__name__)


def extract_json(raw: str, fallback_question: str) -> dict:
    """Extract a JSON object from LLM output, repairing common open-model quirks.

    Handles:
    - JSON wrapped in ```json ... ``` markdown blocks
    - Python-style True/False instead of true/false
    - Trailing commas
    - Single quotes instead of double quotes
    - Surrounding prose around the JSON object
    """
    cleaned = raw.strip()

    md_match = re.search(r"```(?:json)?\s*\n?(.*?)```", cleaned, re.DOTALL)
    if md_match:
        cleaned = md_match.group(1).strip()

    try:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            candidate = cleaned[start : end + 1]
            candidate = candidate.replace("'", '"')
            candidate = re.sub(r",\s*}", "}", candidate)
            candidate = re.sub(r",\s*]", "]", candidate)
            candidate = candidate.replace("True", "true").replace("False", "false")
            return json.loads(candidate)
    except json.JSONDecodeError:
        logger.debug("JSON repair failed for output: %s", raw[:200])

    return {
        "needs_search": True,
        "search_query": fallback_question,
        "reasoning": "Could not parse planner output.",
    }
