import logging
import warnings
from typing import Dict, List, Optional, Union
import pandas as pd
from lida.llm_types import TextGenerator, TextGenerationConfig

from lida.domain.models import Summary
from lida.domain.ports import ISummarizer
from lida.utils import parse_llm_json, read_dataframe


logger = logging.getLogger("lida")

SYSTEM_PROMPT = """
You are an experienced data analyst that can annotate datasets. Your instructions are as follows:
i) ALWAYS generate the name of the dataset and the dataset_description
ii) ALWAYS generate a field description.
iii.) ALWAYS generate a semantic_type (a single word) for each field given its values e.g. company, city, number, supplier, location, gender, longitude, latitude, url, ip address, zip code, email, etc
iv) If the input includes a ``relationships`` block, treat those columns as identifiers linking to another dataset: reflect that in the field's description (e.g. "foreign key referencing <other_dataset>.<other_column>") and choose a semantic_type that conveys it is an identifier (e.g. ``foreign_key``, ``id_reference``). Do NOT invent relationships that aren't listed.
You must return an updated JSON dictionary without any preamble or explanation.
"""


def _blob_len(v) -> int:
    """Length of a bytes-like value in bytes; 0 if it isn't sized."""
    if v is None:
        return 0
    try:
        return len(v)
    except TypeError:
        return 0


def _scrub_value(v):
    """Convert any non-LLM-safe value to a placeholder string.

    Belt-and-suspenders for stragglers (mixed-type object columns, weird
    extension dtypes) that slipped past the binary detection in
    get_column_properties. Anything bytes-like is summarized by size; the
    raw payload never reaches the prompt.
    """
    if isinstance(v, (bytes, bytearray, memoryview)):
        return f"<binary blob: {_blob_len(v)} bytes>"
    return v


def _scrub_samples(samples: List) -> List:
    return [_scrub_value(s) for s in samples]


def _scrub_summary(obj):
    """Recursively scrub a summary dict before it is rendered into a prompt.

    Catches any bytes that escaped the column-level pass — e.g. embedded in
    nested structures or numpy bytes_ scalars."""
    if isinstance(obj, dict):
        return {k: _scrub_summary(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub_summary(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_scrub_summary(v) for v in obj)
    return _scrub_value(obj)


class SummarizerAdapter(ISummarizer):
    def __init__(self, text_gen: TextGenerator):
        self.text_gen = text_gen

    def _detect_dtype(self, col: pd.Series) -> str:
        """Return a canonical dtype label for a DataFrame column."""
        dtype = col.dtype
        if dtype in (int, float, complex):
            return "number"
        if pd.api.types.is_bool_dtype(col):
            return "boolean"
        if pd.api.types.is_categorical_dtype(col):
            return "category"
        if pd.api.types.is_datetime64_any_dtype(col):
            return "date"
        if pd.api.types.is_object_dtype(col):
            # SQLite BLOBs arrive as bytes; detect before attempting date parse.
            if isinstance(col.dropna().iloc[0] if len(col.dropna()) else None, (bytes, bytearray, memoryview)):
                return "binary"
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pd.to_datetime(col, errors="raise")
                    return "date"
            except (ValueError, TypeError):
                try:
                    return "category" if col.nunique() / max(1, len(col)) < 0.5 else "string"
                except (TypeError, ValueError):
                    return "string"
        return str(dtype)

    def get_column_properties(self, df: pd.DataFrame, n_samples: int = 3) -> List[Dict]:
        """Get properties of each column in a pandas DataFrame"""
        properties_list = []
        for column in df.columns:
            col = df[column]
            dtype_label = self._detect_dtype(col)
            properties: Dict = {"dtype": dtype_label}

            if dtype_label == "number":
                properties.update(std=float(col.std()), min=float(col.min()), max=float(col.max()))
            elif dtype_label == "date":
                try:
                    properties.update(min=col.min(), max=col.max())
                except TypeError:
                    cast = pd.to_datetime(col, errors="coerce")
                    properties.update(min=cast.min(), max=cast.max())
            elif dtype_label == "binary":
                sizes = col.dropna().apply(_blob_len)
                if len(sizes) > 0:
                    properties.update(
                        min_size_bytes=int(sizes.min()),
                        max_size_bytes=int(sizes.max()),
                        mean_size_bytes=float(round(sizes.mean(), 2)),
                    )
                properties["samples"] = [f"<binary blob: {int(s)} bytes>" for s in sizes.head(min(n_samples, 3)).tolist()]
                properties.update(num_unique_values=int(len(sizes)), semantic_type="", description="")
                properties_list.append({"column": column, "properties": properties})
                continue

            try:
                nunique = col.nunique()
            except (TypeError, ValueError):
                nunique = 0
            if "samples" not in properties:
                non_null = col[col.notnull()].unique()
                n_samp = min(n_samples, len(non_null))
                samples = pd.Series(non_null).sample(n_samp, random_state=42).tolist() if n_samp > 0 else []
                properties["samples"] = _scrub_samples(samples)
            properties.update(num_unique_values=nunique, semantic_type="", description="")
            properties_list.append({"column": column, "properties": properties})
        return properties_list

    def enrich(
        self,
        base_summary: dict,
        textgen_config: TextGenerationConfig,
    ) -> dict:
        """Enrich the data summary with descriptions"""
        logger.info("Enriching the data summary with descriptions")

        prompt_summary = _scrub_summary(base_summary)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "assistant",
                "content": f"""
        Annotate the dictionary below. Only return a JSON object.
        {prompt_summary}
        """,
            },
        ]

        response = self.text_gen.generate(messages=messages, config=textgen_config)

        try:
            parsed = parse_llm_json(response.text[0]["content"], "enriched data summary")
            return parsed[0]  # enrich expects a single dict
        except (ValueError, IndexError) as e:
            error_content = response.text[0]["content"]
            error_msg = (
                f"The model did not return a valid JSON object while attempting "
                f"to generate an enriched data summary. Consider using a default "
                f"summary or a larger model with higher max token length. | {error_content}"
            )
            logger.error(error_msg)
            logger.debug("LLM Usage: %s", response.usage)
            raise ValueError(error_msg) from e

    def summarize(
        self,
        data: Union[pd.DataFrame, str],
        summary_method: str = "default",
        textgen_config: Optional[TextGenerationConfig] = None,
        relationships: Optional[List[Dict]] = None,
    ) -> Summary:
        if isinstance(data, str):
            file_name = data.split("/")[-1]
            data = read_dataframe(data, encoding="utf-8")
        else:
            file_name = ""

        if textgen_config is None:
            textgen_config = TextGenerationConfig(n=1)

        data_properties = self.get_column_properties(data)

        base_summary: Dict = {
            "name": file_name,
            "file_name": file_name,
            "dataset_description": "",
            "fields": data_properties,
        }
        if relationships:
            # Surfaced into the enrichment prompt so the LLM annotates FK
            # columns as identifiers; also kept on the returned Summary so
            # downstream cross-dataset goal generation can see the edges.
            base_summary["relationships"] = relationships

        data_summary = base_summary

        if summary_method == "llm":
            data_summary = self.enrich(base_summary, textgen_config=textgen_config)
        elif summary_method == "columns":
            data_summary = {
                "name": file_name,
                "file_name": file_name,
                "dataset_description": "",
                "fields": data_properties,
            }
            if relationships:
                data_summary["relationships"] = relationships

        data_summary["field_names"] = data.columns.tolist()
        data_summary["file_name"] = file_name

        # Map to Domain Model
        return Summary(
            name=data_summary.get("name", ""),
            file_name=data_summary.get("file_name", ""),
            dataset_description=data_summary.get("dataset_description", ""),
            field_names=data_summary.get("field_names", []),
            fields=data_summary.get("fields", []),
            relationships=data_summary.get("relationships"),
        )
