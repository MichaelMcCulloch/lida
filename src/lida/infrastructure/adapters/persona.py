import logging
from typing import List, Optional

from lida.llm_types import TextGenerator, TextGenerationConfig

from lida.domain.models import Persona, Summary
from lida.domain.ports import IPersonaGenerator
from lida.utils import parse_llm_json

logger = logging.getLogger("lida")

SYSTEM_PROMPT = """You are an experienced data analyst who can take a dataset summary and generate a list of n personas (e.g., ceo or accountant for finance related data, economist for population or gdp related data, doctors for health data, or just users) that might be critical stakeholders in exploring some data and describe rationale for why they are critical. The personas should be prioritized based on their relevance to the data. Think step by step.

Your response should be perfect JSON in the following format:
```[{"persona": "persona1", "rationale": "..."},{"persona": "persona1", "rationale": "..."}]```
"""


class PersonaGeneratorAdapter(IPersonaGenerator):
    """Generate personas given a summary of data"""

    def __init__(self, text_gen: TextGenerator) -> None:
        self.text_gen = text_gen

    def generate(
        self,
        summary: Summary,
        textgen_config: Optional[TextGenerationConfig] = None,
        n: int = 5,
    ) -> List[Persona]:
        """Generate personas given a summary of data"""

        if textgen_config is None:
            textgen_config = TextGenerationConfig(n=1)

        user_prompt = (
            f"The number of PERSONAs to generate is {n}. Generate {n} personas in the right format given the data summary below,\n .\n{summary.to_prompt_dict()} \n"
            + "\n\n.\n"
        )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "assistant", "content": user_prompt},
        ]

        result = self.text_gen.generate(messages=messages, config=textgen_config)

        result_json = parse_llm_json(result.text[0]["content"], "personas")
        return [Persona(**x) for x in result_json]
