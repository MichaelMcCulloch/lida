import os
import json
from unittest.mock import MagicMock, patch
import pandas as pd
from lida.components import Manager
from lida import TextGenerationConfig

# Mock DataFrame to avoid hitting GitHub or local disk
MOCK_DF = pd.DataFrame({
    "Miles_per_Gallon": [18.0, 15.0, 18.0],
    "Cylinders": [8, 8, 8],
    "Origin": ["US", "US", "US"]
})

# Mock generator responses
def generate_side_effect(messages, config=None):
    system_content = messages[0]["content"] if messages else ""
    prompt_str = str(messages)

    if "Annotation" in system_content or "Annotate" in prompt_str or "updated JSON dictionary" in system_content:
        content_data = {
            "name": "cars.csv",
            "file_name": "cars.csv",
            "dataset_description": "Mocked cars dataset",
            "fields": [
                {"column": "Miles_per_Gallon", "properties": {"semantic_type": "number", "description": "Miles per Gallon"}},
                {"column": "Cylinders", "properties": {"semantic_type": "number", "description": "Number of Cylinders"}},
                {"column": "Origin", "properties": {"semantic_type": "string", "description": "Country of Origin"}}
            ],
            "field_names": ["Miles_per_Gallon", "Cylinders", "Origin"],
        }
        mock_resp = MagicMock()
        mock_resp.text = [{"content": json.dumps(content_data), "role": "assistant"}]
        return mock_resp
    elif "PERFECT code" in system_content:
        content = """
import matplotlib.pyplot as plt
def plot(data):
    fig, ax = plt.subplots()
    ax.scatter(data['Miles_per_Gallon'], data['Cylinders'])
    return plt

chart = plot(data)
"""
        mock_resp = MagicMock()
        mock_resp.text = [{"content": content, "role": "assistant"}]
        return mock_resp
    else:
        # Default to Goals List
        content_data = [
            {
                "index": 0,
                "question": "What is the relationship between Miles_per_Gallon and Cylinders?",
                "visualization": "scatter plot of Miles_per_Gallon vs Cylinders",
                "rationale": "Investigate correlation",
            },
            {
                "index": 1,
                "question": "What is the distribution of Origin?",
                "visualization": "bar chart of Origin",
                "rationale": "Investigate distribution",
            }
        ]
        mock_resp = MagicMock()
        mock_resp.text = [{"content": json.dumps(content_data), "role": "assistant"}]
        return mock_resp

mock_text_gen = MagicMock()
mock_text_gen.generate.side_effect = generate_side_effect

lida = Manager(text_gen=mock_text_gen)
cars_data_url = "https://raw.githubusercontent.com/uwdata/draco/master/data/cars.csv"


@patch("lida.infrastructure.adapters.summarizer.read_dataframe", return_value=MOCK_DF)
@patch("lida.utils.read_dataframe", return_value=MOCK_DF)
def test_summarizer(mock_read1, mock_read2):
    textgen_config = TextGenerationConfig(n=1, temperature=0, use_cache=False, max_tokens=None)
    summary_no_enrich = lida.summarize(cars_data_url, textgen_config=textgen_config, summary_method="default")
    summary_enrich = lida.summarize(cars_data_url, textgen_config=textgen_config, summary_method="llm")

    assert summary_no_enrich != summary_enrich
    assert summary_enrich.dataset_description and len(summary_enrich.dataset_description) > 0


@patch("lida.infrastructure.adapters.summarizer.read_dataframe", return_value=MOCK_DF)
@patch("lida.utils.read_dataframe", return_value=MOCK_DF)
def test_goals(mock_read1, mock_read2):
    textgen_config = TextGenerationConfig(n=1, temperature=0.1, use_cache=False, max_tokens=None)
    summary = lida.summarize(cars_data_url, textgen_config=textgen_config, summary_method="default")

    goals = lida.goals(summary, n=2, textgen_config=textgen_config)
    assert len(goals) == 2
    assert len(goals[0].question) > 0


@patch("lida.infrastructure.adapters.summarizer.read_dataframe", return_value=MOCK_DF)
@patch("lida.utils.read_dataframe", return_value=MOCK_DF)
def test_vizgen(mock_read1, mock_read2):
    textgen_config = TextGenerationConfig(n=1, temperature=0.1, use_cache=True, max_tokens=None)
    summary = lida.summarize(cars_data_url, textgen_config=textgen_config, summary_method="default")

    goals = lida.goals(summary, n=2, textgen_config=textgen_config)
    charts = lida.visualize(summary=summary, goal=goals[0], textgen_config=textgen_config, library="seaborn", data=MOCK_DF)

    assert len(charts) > 0
    first_chart = charts[0]

    # Ensure the first chart has a status of True
    assert first_chart.status is True

    # Ensure no errors in the first chart
    assert first_chart.error is None

    # Ensure the raster image of the first chart exists
    assert first_chart.raster is not None and len(first_chart.raster) > 0

    # Test saving the raster image of the first chart
    temp_file_path = "temp_image.png"
    first_chart.savefig(temp_file_path)
    # Ensure the image is saved correctly
    assert os.path.exists(temp_file_path)
    # Clean up
    os.remove(temp_file_path)
