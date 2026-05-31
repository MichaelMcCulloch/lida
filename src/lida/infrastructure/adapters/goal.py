import logging
from typing import List, Optional

from lida.llm_types import TextGenerator, TextGenerationConfig

from lida.domain.models import Goal, Persona, Summary
from lida.domain.ports import IGoalGenerator
from lida.utils import parse_llm_json

logger = logging.getLogger("lida")

SYSTEM_INSTRUCTIONS = """
You are a an experienced data analyst who can generate a given number of insightful GOALS about data, when given a summary of the data, and a specified persona. The VISUALIZATIONS YOU RECOMMEND MUST FOLLOW VISUALIZATION BEST PRACTICES (e.g., must use bar charts instead of pie charts for comparing quantities) AND BE MEANINGFUL (e.g., plot longitude and latitude on maps where appropriate). They must also be relevant to the specified persona. Each goal must include a question, a visualization (THE VISUALIZATION MUST REFERENCE THE EXACT COLUMN FIELDS FROM THE SUMMARY), and a rationale (JUSTIFICATION FOR WHICH dataset FIELDS ARE USED and what we will learn from the visualization). Each goal MUST mention the exact fields from the dataset summary above
"""

FORMAT_INSTRUCTIONS = """
THE OUTPUT MUST BE A CODE SNIPPET OF A VALID LIST OF JSON OBJECTS. IT MUST USE THE FOLLOWING FORMAT:

```[
    { "index": 0,  "question": "What is the distribution of X", "visualization": "histogram of X", "rationale": "This tells about "} ..
    ]
```
THE OUTPUT SHOULD ONLY USE THE JSON FORMAT ABOVE.
"""


class GoalGeneratorAdapter(IGoalGenerator):
    def __init__(self, text_gen: TextGenerator):
        self.text_gen = text_gen

    def generate(
        self,
        summary: Summary,
        textgen_config: Optional[TextGenerationConfig] = None,
        n: int = 5,
        persona: Optional[Persona] = None,
    ) -> List[Goal]:
        """Generate goals given a summary of data"""

        if textgen_config is None:
            textgen_config = TextGenerationConfig(n=1)

        user_prompt = f"The number of GOALS to generate is {n}. The goals should be based on the data summary below, \n\n .\n{summary.to_prompt_dict()} \n\n"

        if not persona:
            persona = Persona(
                persona="A highly skilled data analyst who can come up with complex, insightful goals about data",
                rationale="",
            )

        user_prompt += (
            f"\n The generated goals SHOULD BE FOCUSED ON THE INTERESTS AND "
            f"PERSPECTIVE of a '{persona.persona}' persona, who is interested "
            "in complex, insightful goals about the data. \n"
        )

        messages = [
            {"role": "system", "content": SYSTEM_INSTRUCTIONS},
            {"role": "assistant", "content": f"{user_prompt}\n\n {FORMAT_INSTRUCTIONS} \n\n. The generated {n} goals are: \n "},
        ]

        result = self.text_gen.generate(messages=messages, config=textgen_config)

        result_json = parse_llm_json(result.text[0]["content"], "goals")
        return [Goal(**x) for x in result_json]
