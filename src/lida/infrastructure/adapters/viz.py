from typing import List, Optional

from lida.llm_types import TextGenerator, TextGenerationConfig, TextGenerationResponse

from lida.domain.models import Goal, Summary
from lida.domain.ports import IVizGenerator


SYSTEM_PROMPT = """
You are a helpful assistant highly skilled in writing PERFECT code for visualizations. Given some code template, you complete the template to generate a visualization given the dataset and the goal described. The code you write MUST FOLLOW VISUALIZATION BEST PRACTICES ie. meet the specified goal, apply the right transformation, use the right visualization type, use the right data encoding, and use the right aesthetics (e.g., ensure axis are legible). The transformations you apply MUST be correct and the fields you use MUST be correct. The visualization CODE MUST BE CORRECT and MUST NOT CONTAIN ANY SYNTAX OR LOGIC ERRORS (e.g., it must consider the field types and use them correctly). You MUST first generate a brief plan for how you would solve the task e.g. what transformations you would apply e.g. if you need to construct a new column, what fields you would use, what visualization type you would use, what aesthetics you would use, etc. .
"""


# Shared rules assembled once rather than duplicated per library.
_SHARED = (
    "If the solution requires a single value (e.g. max, min, median, first, "
    "last etc), ALWAYS add a line (axvline or axhline) to the chart, ALWAYS "
    "with a legend containing the single value (formatted with 0.2F). "
    "If using a <field> where semantic_type=date, YOU MUST APPLY the following "
    "transform before using that column i) convert date fields to date types "
    "using data[''] = pd.to_datetime(data[<field>], errors='coerce'), ALWAYS "
    "use errors='coerce' ii) drop the rows with NaT values "
    "data = data[pd.notna(data[<field>])] iii) convert field to right time "
    "format for plotting. "
    "ALWAYS make sure the x-axis labels are legible (e.g., rotate when needed). "
    "Think step by step."
)

# Matplotlib and seaborn share identical backend instructions.
_PYPLOT_INSTR = (
    _SHARED + "DO NOT include plt.show(). "
    "The plot method must return a matplotlib object (plt). "
    "Use geopandas for charts that require a map."
)

_LIB_INSTRUCTIONS = {
    "matplotlib": _PYPLOT_INSTR,
    "seaborn": _PYPLOT_INSTR,
    "altair": (
        _SHARED + "Always add a type that is BASED on semantic_type to each field "
        "such as :Q, :O, :N, :T, :G. Use :T if semantic_type is year or date. "
        "The plot method must return an altair object (chart)."
    ),
    "ggplot": (
        _SHARED + "Solve the task carefully by completing ONLY the <imports> AND "
        "<stub> section. The plot method must return a ggplot object (chart)."
    ),
    "plotly": (
        _SHARED + "If calculating metrics such as mean, median, mode, etc. ALWAYS "
        "use the option 'numeric_only=True' when applicable, AVOID visualizations "
        "that require nbformat library. DO NOT include fig.show(). "
        "The plot method must return a plotly figure object (fig)."
    ),
}

_TEMPLATES = {
    "matplotlib": """import matplotlib.pyplot as plt\nimport pandas as pd\n<imports>\n# plan -\ndef plot(data: pd.DataFrame):\n    <stub> # only modify this section\n    plt.title('{question}', wrap=True)\n    return plt;\n\nchart = plot(data) # data already contains the data to be plotted. Always include this line. No additional code beyond this line.""",
    "seaborn": """import seaborn as sns\nimport pandas as pd\nimport matplotlib.pyplot as plt\n<imports>\n# solution plan\n# i.  ..\ndef plot(data: pd.DataFrame):\n\n    <stub> # only modify this section\n    plt.title('{question}', wrap=True)\n    return plt;\n\nchart = plot(data) # data already contains the data to be plotted. Always include this line. No additional code beyond this line.""",
    "altair": """import altair as alt\n<imports>\ndef plot(data: pd.DataFrame):\n    <stub> # only modify this section\n    return chart\nchart = plot(data) # data already contains the data to be plotted.  Always include this line. No additional code beyond this line..""",
    "ggplot": """import plotnine as p9\n<imports>\ndef plot(data: pd.DataFrame):\n    chart = <stub>\n\n    return chart;\n\nchart = plot(data) # data already contains the data to be plotted. Always include this line. No additional code beyond this line..""",
    "plotly": """import plotly.express as px\n<imports>\ndef plot(data: pd.DataFrame):\n    fig = <stub> # only modify this section\n\n    return chart\nchart = plot(data) # variable data already contains the data to be plotted and should not be loaded again.  Always include this line. No additional code beyond this line..""",
}


def _get_library_config(library: str) -> tuple[dict, str]:
    instructions = _LIB_INSTRUCTIONS.get(library)
    template = _TEMPLATES.get(library)
    if instructions is None or template is None:
        raise ValueError(
            f"Unsupported library: {library}. Choose from: {', '.join(sorted(_TEMPLATES.keys()))}."
        )
    return {"role": "system", "content": instructions}, template


class VizGeneratorAdapter(IVizGenerator):
    """Generate visualizations from prompt"""

    def __init__(self, text_gen: TextGenerator) -> None:
        self.text_gen = text_gen

    def generate(
        self,
        summary: Summary,
        goal: Goal,
        textgen_config: Optional[TextGenerationConfig] = None,
        library: str = "altair",
    ) -> List[str]:
        """Generate visualization code given a summary and a goal"""

        if textgen_config is None:
            textgen_config = TextGenerationConfig(n=1)

        lib_instructions, lib_template = _get_library_config(library)
        template = lib_template.format(question=goal.question)
        summary_dict = summary.to_prompt_dict()

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "system", "content": f"The dataset summary is : {summary_dict} \n\n"},
            lib_instructions,
            {
                "role": "user",
                "content": (
                    f"Always add a legend with various colors where appropriate. "
                    f"The visualization code MUST only use data fields that exist "
                    f"in the dataset (field_names) or fields that are transformations "
                    f"based on existing field_names). Only use variables that have "
                    f"been defined in the code or are in the dataset summary. "
                    f"You MUST return a FULL PYTHON PROGRAM ENCLOSED IN BACKTICKS "
                    f"``` that starts with an import statement. DO NOT add any "
                    f"explanation. \n\n THE GENERATED CODE SOLUTION SHOULD BE "
                    f"CREATED BY MODIFYING THE SPECIFIED PARTS OF THE TEMPLATE "
                    f"BELOW \n\n {template} \n\n.The FINAL COMPLETED CODE BASED ON "
                    f"THE TEMPLATE above is ... \n\n"
                ),
            },
        ]

        completions: TextGenerationResponse = self.text_gen.generate(messages=messages, config=textgen_config)
        return [x["content"] for x in completions.text]
