import logging
from typing import Any, List, Optional, Sequence, Union

import pandas as pd

from lida.llm_types import TextGenerator, TextGenerationConfig
from lida.domain.models import Goal, Summary, Persona, ChartExecutorResponse
from lida.components.litellm_generator import LiteLLMTextGenerator
from lida.components.heuristic_goal import HeuristicGoalExplorer
from lida.components.heuristic_viz import HeuristicVizGenerator
from lida.infrastructure.adapters.summarizer import SummarizerAdapter
from lida.infrastructure.adapters.goal import GoalGeneratorAdapter
from lida.infrastructure.adapters.viz import VizGeneratorAdapter
from lida.infrastructure.adapters.executor import ChartExecutorAdapter
from lida.infrastructure.adapters.persona import PersonaGeneratorAdapter

logger = logging.getLogger("lida")


class Manager:
    """Composition root and orchestrator for the LIDA pipeline.

    Wires the concrete adapters (each implementing a domain port) and drives the
    ``summarize -> goals -> visualize`` flow, selecting between the LLM-backed
    and heuristic strategies per call. The adapters are exposed as attributes
    (``summarizer``, ``goal``, ``vizgen``, ``executor``) so callers can reach an
    individual pipeline stage directly.
    """

    def __init__(self, text_gen: Optional[TextGenerator] = None) -> None:
        self.text_gen = text_gen or LiteLLMTextGenerator()

        self.summarizer = SummarizerAdapter(text_gen=self.text_gen)
        self.goal = GoalGeneratorAdapter(text_gen=self.text_gen)
        self.vizgen = VizGeneratorAdapter(text_gen=self.text_gen)
        self.executor = ChartExecutorAdapter()
        self.persona_generator = PersonaGeneratorAdapter(text_gen=self.text_gen)

        self.heuristic_goal_explorer = HeuristicGoalExplorer()
        self.heuristic_viz_generator = HeuristicVizGenerator()

    def summarize(
        self,
        data: Union[pd.DataFrame, str],
        file_name="",
        n_samples: int = 3,
        summary_method: str = "default",
        textgen_config: TextGenerationConfig = TextGenerationConfig(n=1, temperature=0),
        relationships: Optional[List[Any]] = None,
    ) -> Summary:
        """Summarize data given a DataFrame or file path.

        ``relationships`` (optional) carries foreign-key context, surfaced when
        the dataset originates from a SQLite DB. Each item:
        ``{"direction": "out"|"in", "local_column": str,
        "other_dataset": str, "other_column": str}``.
        """
        return self.summarizer.summarize(data, summary_method, textgen_config, relationships=relationships)

    def goals(
        self,
        summary: Summary,
        textgen_config: TextGenerationConfig = TextGenerationConfig(),
        n: int = 5,
        persona: Optional[Persona] = None,
        method: str = "default",
    ) -> List[Goal]:
        """Generate goals from a summary (``method="heuristic"`` skips the LLM)."""
        if method == "heuristic":
            return self.heuristic_goal_explorer.generate(summary, n=n, persona=persona)
        return self.goal.generate(summary, textgen_config, n, persona)

    def personas(
        self,
        summary: Summary,
        textgen_config: TextGenerationConfig = TextGenerationConfig(),
        n: int = 5,
    ) -> List[Persona]:
        return self.persona_generator.generate(summary, textgen_config, n)

    def visualize(
        self,
        summary: Summary,
        goal: Goal,
        textgen_config: TextGenerationConfig = TextGenerationConfig(),
        library: str = "altair",
        return_error: bool = False,
        data: Optional[Union[pd.DataFrame, str]] = None,
        method: str = "default",
    ) -> Sequence[Union[str, ChartExecutorResponse]]:
        """Generate visualization code for a goal and execute it into charts.

        The default (LLM) path returns executed ``ChartExecutorResponse`` charts.
        ``method="heuristic"`` skips both the LLM and execution, returning the
        raw visualization code strings (callers then run :meth:`execute`).
        """
        if method == "heuristic":
            return self.heuristic_viz_generator.generate(summary, goal, library=library)
        code_specs = self.vizgen.generate(summary, goal, textgen_config, library)
        return self.executor.execute(code_specs, data, summary, library)

    def execute(
        self,
        code_specs: List[str],
        data: Any,
        summary: Summary,
        library: str = "altair",
        return_error: bool = False,
    ) -> List[ChartExecutorResponse]:
        return self.executor.execute(code_specs, data, summary, library)
