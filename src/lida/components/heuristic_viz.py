import re
import logging
from typing import Callable, List, Match

from lida.datamodel import Goal, Summary

logger = logging.getLogger("lida")

# Shared code wrapper. Every template injects a ``_BODY`` variable that is
# substituted into the plot function below.
_CODE_WRAPPER = """
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def plot(data: pd.DataFrame):
{_BODY}
    plt.title({question!r})
    return plt

chart = plot(data)
"""


def _body(indent: int, *lines: str) -> List[str]:
    """Indent each line by 4*indent spaces; returns a list of lines."""
    prefix = " " * (4 * indent)
    return [prefix + ln for ln in lines]


# Each rule: (regex, callable(match)→list of body lines)
Rule = tuple[str, Callable[[Match], List[str]]]


def _histogram(m: Match) -> List[str]:
    return _body(2, f"sns.histplot(data=data, x='{m.group(1)}', kde=True)")


def _bar_chart_univariate(m: Match) -> List[str]:
    col = m.group(1)
    return _body(
        2,
        f"order = data['{col}'].value_counts().index[:20]",
        f"sns.countplot(data=data, x='{col}', order=order)",
        "plt.xticks(rotation=45)",
    )


def _line_chart(m: Match) -> List[str]:
    y_col, x_col = m.group(1), m.group(2)
    return _body(
        2,
        f"data['{x_col}'] = pd.to_datetime(data['{x_col}'], errors='coerce')",
        f"data = data.dropna(subset=['{x_col}'])",
        f"sns.lineplot(data=data, x='{x_col}', y='{y_col}')",
        "plt.xticks(rotation=45)",
    )


def _scatter_hue(m: Match) -> List[str]:
    c1, c2, cat = m.group(1), m.group(2), m.group(3)
    return _body(2, f"sns.scatterplot(data=data, x='{c1}', y='{c2}', hue='{cat}')")


def _bubble(m: Match) -> List[str]:
    c1, c2, c3 = m.group(1), m.group(2), m.group(3)
    return _body(2, f"sns.scatterplot(data=data, x='{c1}', y='{c2}', size='{c3}', sizes=(20, 200), legend=True)")


def _scatter(m: Match) -> List[str]:
    c1, c2 = m.group(1), m.group(2)
    return _body(2, f"sns.scatterplot(data=data, x='{c1}', y='{c2}')")


def _bar_chart_bivariate(m: Match) -> List[str]:
    val_c, cat_c = m.group(1), m.group(2)
    return _body(2, f"sns.barplot(data=data, x='{cat_c}', y='{val_c}')", "plt.xticks(rotation=45)")


def _correlation_heatmap(_m: Match) -> List[str]:
    return _body(
        2,
        "numeric_data = data.select_dtypes(include=[np.number])",
        "corr = numeric_data.corr()",
        "sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')",
    )


def _box_grouped(m: Match) -> List[str]:
    num_c, cat1, cat2 = m.group(1), m.group(2), m.group(3)
    return _body(2, f"sns.boxplot(data=data, x='{cat1}', y='{num_c}', hue='{cat2}')", "plt.xticks(rotation=45)")


def _stacked_bar(m: Match) -> List[str]:
    cat1, cat2 = m.group(1), m.group(2)
    return _body(
        2,
        f"ct = pd.crosstab(data['{cat1}'], data['{cat2}'])",
        "ct.plot(kind='bar', stacked=True)",
        f"plt.xlabel('{cat1}')",
        "plt.xticks(rotation=45)",
        "plt.tight_layout()",
    )


_RULES: list[tuple[str, Callable[[Match], List[str]]]] = [
    (r"histogram of (.+)", _histogram),
    (r"scatter plot of (.+) vs (.+) colored by (.+)", _scatter_hue),
    (r"bubble chart of (.+) vs (.+) sized by (.+)", _bubble),
    (r"box plot of (.+) by (.+) grouped by (.+)", _box_grouped),
    (r"stacked bar chart of (.+) stack by (.+)", _stacked_bar),
    (r"line chart of (.+) by (.+)", _line_chart),
    (r"bar chart of (.+) by (.+)", _bar_chart_bivariate),
    (r"scatter plot of (.+) vs (.+)", _scatter),
    (r"bar chart of (.+)", _bar_chart_univariate),
    ("correlation heatmap", _correlation_heatmap),
]


def _make_code(question: str, body: str) -> str:
    return _CODE_WRAPPER.format(_BODY=body, question=question)


class HeuristicVizGenerator:
    """Generate visualization code based on heuristic rules without an LLM."""

    def generate(self, summary: Summary, goal: Goal, library: str = "seaborn") -> List[str]:
        """Generate visualization code given a summary and a goal."""
        if library != "seaborn":
            logger.warning(
                "Heuristic mode works best with seaborn, but %s was requested. "
                "Proceeding with seaborn-style structure.",
                library,
            )

        viz_type = goal.visualization.lower()
        body = None

        for pattern, fn in _RULES:
            m = re.search(pattern, viz_type, re.IGNORECASE)
            if m:
                body = "\n".join(fn(m))
                break

        if body is None:
            logger.warning("Could not parse visualization type: %s", goal.visualization)
            body = "\n".join(_body(
                2,
                f'plt.text(0.5, 0.5, "Could not generate chart for: {goal.visualization}", ha="center")',
            ))

        return [_make_code(goal.question, body)]
