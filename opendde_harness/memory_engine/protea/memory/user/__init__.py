"""User-side memory extractors — 4 Extractors + EpisodeReflector + EpisodeSummarizer + boundary re-exports.

:class:`BoundaryDetector` and :class:`DetectionResult` are ``everalgo.boundary``'s own, re-exported unchanged;
``everalgo.agent_memory`` re-exports the same class.
"""

import logging

from opendde_harness.memory_engine.protea.memory.boundary import DetectionResult
from opendde_harness.memory_engine.protea.memory.user._language import OutputLanguage
from opendde_harness.memory_engine.protea.memory.user.atomic_fact import AtomicFactExtractor
from opendde_harness.memory_engine.protea.memory.user.boundary import BoundaryDetector
from opendde_harness.memory_engine.protea.memory.user.episode import EpisodeExtractor, EpisodeSummarizer
from opendde_harness.memory_engine.protea.memory.user.foresight import ForesightExtractor
from opendde_harness.memory_engine.protea.memory.user.profile import ProfileExtractor

__all__ = [
    "AtomicFactExtractor",
    "BoundaryDetector",
    "DetectionResult",
    "EpisodeExtractor",
    "EpisodeSummarizer",
    "ForesightExtractor",
    "OutputLanguage",
    "ProfileExtractor",
]

# Library logging setup (ADR-013): NullHandler on each subpackage logger.
logging.getLogger(__name__).addHandler(logging.NullHandler())
