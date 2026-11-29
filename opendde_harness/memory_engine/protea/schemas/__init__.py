"""Public data contracts for EverAlgo.

This module re-exports the stable cross-distribution contracts. Adding another public type is a SemVer minor bump for
users that import from this module.
"""

from __future__ import annotations

__all__ = [
    "EXTENSION_TO_MODALITY",
    "MIME_TO_EXTENSION",
    "MIME_TO_MODALITY",
    "SUPPORTED_EXTENSIONS",
    "SUPPORTED_MIMES",
    "AgentCase",
    "AgentProfilePatch",
    "AgentProfileSignal",
    "AgentProfileUpdate",
    "AgentSkill",
    "AtomicFact",
    "Candidate",
    "CategorySpec",
    "ChatMessage",
    "ConversationItem",
    "Episode",
    "ExplicitInfoItem",
    "Foresight",
    "ImplicitTraitItem",
    "KnowledgeMemory",
    "MemCell",
    "Modality",
    "ParsedContent",
    "Profile",
    "RankInput",
    "RankOutput",
    "RawData",
    "RawFile",
    "ScoredItem",
    "ToolCall",
    "ToolCallFunction",
    "ToolCallRequest",
    "ToolCallResult",
    "get_extension_from_mime",
    "get_modality",
    "get_modality_from_mime",
]

import logging

from opendde_harness.memory_engine.protea.schemas.agent import (
    AgentCase,
    AgentProfilePatch,
    AgentProfileSignal,
    AgentProfileUpdate,
    AgentSkill,
    ToolCall,
    ToolCallFunction,
    ToolCallRequest,
    ToolCallResult,
)
from opendde_harness.memory_engine.protea.schemas.chat import ChatMessage
from opendde_harness.memory_engine.protea.schemas.conversation import ConversationItem, MemCell
from opendde_harness.memory_engine.protea.schemas.knowledge import CategorySpec, KnowledgeMemory
from opendde_harness.memory_engine.protea.schemas.memories import (
    AtomicFact,
    Episode,
    ExplicitInfoItem,
    Foresight,
    ImplicitTraitItem,
    Profile,
)
from opendde_harness.memory_engine.protea.schemas.modality import (
    EXTENSION_TO_MODALITY,
    MIME_TO_EXTENSION,
    MIME_TO_MODALITY,
    SUPPORTED_EXTENSIONS,
    SUPPORTED_MIMES,
    Modality,
    get_extension_from_mime,
    get_modality,
    get_modality_from_mime,
)
from opendde_harness.memory_engine.protea.schemas.parsed import ParsedContent
from opendde_harness.memory_engine.protea.schemas.rank import (
    Candidate,
    RankInput,
    RankOutput,
    ScoredItem,
)
from opendde_harness.memory_engine.protea.schemas.raw import RawData, RawFile

# Library logging setup (ADR-013): NullHandler on each subpackage logger.
logging.getLogger(__name__).addHandler(logging.NullHandler())
