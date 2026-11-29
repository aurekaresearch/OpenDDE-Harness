"""Agent-side memory extractors — 3 Extractors + the re-exported ``everalgo.boundary.BoundaryDetector``."""

import logging

from opendde_harness.memory_engine.protea.memory.agent.boundary import BoundaryDetector
from opendde_harness.memory_engine.protea.memory.agent.case import AgentCaseExtractor
from opendde_harness.memory_engine.protea.memory.agent.gate import (
    AgentCaseGate,
    CaseGateConfig,
    CaseGateDecision,
    CaseGateQuestion,
    CaseJudge,
    should_extract_skill,
)
from opendde_harness.memory_engine.protea.memory.agent.profile import AgentProfileExtractor
from opendde_harness.memory_engine.protea.memory.agent.reasons import (
    CaseExtractionResult,
    CaseSkipReason,
    OpOutcome,
    SkillExtractionResult,
    SkillSkipReason,
)
from opendde_harness.memory_engine.protea.memory.agent.skill import AgentSkillExtractor

__all__ = [
    "AgentCaseExtractor",
    "AgentCaseGate",
    "AgentProfileExtractor",
    "AgentSkillExtractor",
    "BoundaryDetector",
    "CaseExtractionResult",
    "CaseGateConfig",
    "CaseGateDecision",
    "CaseGateQuestion",
    "CaseJudge",
    "CaseSkipReason",
    "OpOutcome",
    "SkillExtractionResult",
    "SkillSkipReason",
    "should_extract_skill",
]

# Library logging setup (ADR-013): NullHandler on each subpackage logger.
logging.getLogger(__name__).addHandler(logging.NullHandler())
