"""Web/serialization DTOs for the HTTP layer.

The core value objects (Goal, Summary, Persona, ...) live in
:mod:`lida.domain.models`; they are re-exported here for backward compatibility
so existing ``from lida.datamodel import Goal`` style imports keep working.
Only the request DTOs — which are concerns of the web layer, not the domain —
are defined here.
"""

import os
from dataclasses import field
from typing import Optional

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from .llm_types import TextGenerationConfig
from .domain.models import (
    ChartExecutorResponse,
    CompletionResult,
    Goal,
    Persona,
    Summary,
    UploadUrl,
    VizGeneratorConfig,
)

__all__ = [
    "TextGenerationConfig",
    "ChartExecutorResponse",
    "CompletionResult",
    "Goal",
    "Persona",
    "Summary",
    "UploadUrl",
    "VizGeneratorConfig",
    "GoalWebRequest",
    "VisualizeWebRequest",
    "SummaryUrlRequest",
]


@dataclass(config=ConfigDict(arbitrary_types_allowed=True))
class GoalWebRequest:
    """A Goal Web Request"""

    summary: Summary
    textgen_config: Optional[TextGenerationConfig] = field(default_factory=TextGenerationConfig)
    n: int = 5
    method: str = "default"


@dataclass(config=ConfigDict(arbitrary_types_allowed=True))
class VisualizeWebRequest:
    """A Visualize Web Request"""

    summary: Summary
    goal: Goal
    library: str = "seaborn"
    textgen_config: Optional[TextGenerationConfig] = field(default_factory=TextGenerationConfig)


@dataclass(config=ConfigDict(arbitrary_types_allowed=True))
class SummaryUrlRequest:
    """A request for generating a summary with file url"""

    url: str
    visualize: bool = os.environ.get("LIDA_MO_INSTANT_ANALYSIS", "true").lower() == "true"
    textgen_config: Optional[TextGenerationConfig] = field(default_factory=TextGenerationConfig)
