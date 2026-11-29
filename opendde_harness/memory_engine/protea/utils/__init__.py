"""General-purpose tools any EverAlgo package may use, one kind per module.

Prompt strings are not tools: they live next to their algorithm, at ``<subpkg>/prompts/{en,zh}/<name>.py``
(AGENTS.md §5).
"""

from __future__ import annotations

__all__ = [
    "InvalidInputError",
    "append_custom_instructions",
    "ascii_width",
    "constants",
    "count_tokens",
    "encode",
    "format_utc_date",
    "format_utc_time",
    "json_default",
    "paragraphs",
    "parse_utc_date",
    "render_chat_line",
    "render_prompt",
    "speaker",
    "tagged",
    "truncate_text",
]

import logging

from opendde_harness.memory_engine.protea.errors import InvalidInputError

# System-wide constants (API limits, storage sizes, LLM budgets)
from opendde_harness.memory_engine.protea.utils import constants
from opendde_harness.memory_engine.protea.utils.chat_lines import render_chat_line, speaker
from opendde_harness.memory_engine.protea.utils.json import json_default
from opendde_harness.memory_engine.protea.utils.markup import append_custom_instructions, paragraphs, tagged
from opendde_harness.memory_engine.protea.utils.templates import render_prompt
from opendde_harness.memory_engine.protea.utils.text import ascii_width
from opendde_harness.memory_engine.protea.utils.timestamps import format_utc_date, format_utc_time, parse_utc_date
from opendde_harness.memory_engine.protea.utils.tokens import count_tokens, encode, truncate_text

# Library logging setup (ADR-013): NullHandler on each subpackage logger.
logging.getLogger(__name__).addHandler(logging.NullHandler())
