from typing import List, Optional
import itertools
import logging
from lida.datamodel import Goal, Summary, Persona

logger = logging.getLogger("lida")


class HeuristicGoalExplorer:
    """Generate goals based on heuristic rules (Grammar of Graphics) without an LLM."""

    def __init__(self) -> None:
        pass

    def generate(self, summary: Summary, n: int = 5, persona: Optional[Persona] = None) -> List[Goal]:
        """Generate goals from a data summary using Grammar-of-Graphics rules (no LLM)."""

        fields = summary.fields or []

        def name(f):
            return f["column"]

        def nunique(f):
            return f["properties"].get("num_unique_values", 100)

        def dtype(f):
            return f["properties"].get("dtype")

        nums = [f for f in fields if dtype(f) == "number"]
        cats = [f for f in fields if dtype(f) in ("category", "string", "boolean")]
        dates = [f for f in fields if dtype(f) == "date"]

        specs: List[tuple] = []

        def add(question, visualization, rationale):
            specs.append((question, visualization, rationale))

        # Rule 1: Univariate numeric distribution (histogram)
        for f in nums:
            c = name(f)
            add(f"What is the distribution of {c}?",
                f"histogram of {c}",
                f"Visualize the distribution of {c} to see the spread and skew of values.")

        # Rule 2: Univariate categorical count (bar chart), only if readable
        for f in cats:
            if nunique(f) < 20:
                c = name(f)
                add(f"What is the frequency of each category in {c}?",
                    f"bar chart of {c}",
                    f"Determine which categories in {c} are most frequent.")

        # Rule 3: Time series (line chart), first 2 numerics to avoid explosion
        if dates and nums:
            d = name(dates[0])
            for f in nums[:2]:
                c = name(f)
                add(f"How does {c} change over time?",
                    f"line chart of {c} by {d}",
                    f"Observe trends in {c} over {d}.")

        # Rule 4: Bivariate correlation (scatter) for every numeric pair
        for a, b in itertools.combinations(nums, 2):
            c1, c2 = name(a), name(b)
            add(f"What is the relationship between {c1} and {c2}?",
                f"scatter plot of {c1} vs {c2}",
                f"Investigate if there is a correlation between {c1} and {c2}.")

        # Rule 5: Categorical vs numeric (bar chart)
        if cats and nums and nunique(cats[0]) < 20:
            cc, nc = name(cats[0]), name(nums[0])
            add(f"How does {nc} vary by {cc}?",
                f"bar chart of {nc} by {cc}",
                f"Compare the average {nc} across different {cc} groups.")

        # Rule 6: Multivariate scatter with hue (2 numeric + 1 categorical)
        if len(nums) >= 2 and cats and nunique(cats[0]) < 10:
            c1, c2, cc = name(nums[0]), name(nums[1]), name(cats[0])
            add(f"What is the relationship between {c1} and {c2}, colored by {cc}?",
                f"scatter plot of {c1} vs {c2} colored by {cc}",
                f"Visualize correlation between {c1} and {c2} with {cc} context.")

        # Rule 7: Bubble chart (3 numeric)
        if len(nums) >= 3:
            c1, c2, c3 = name(nums[0]), name(nums[1]), name(nums[2])
            add(f"What is the relationship between {c1}, {c2} (size: {c3})?",
                f"bubble chart of {c1} vs {c2} sized by {c3}",
                f"Explore the interaction of {c1}, {c2} and {c3}.")

        # Rule 8: Global correlation heatmap (3+ numeric)
        if len(nums) >= 3:
            add("What are the correlations between all numeric variables?",
                "correlation heatmap of numeric variables",
                "Overview of all pairwise correlations.")

        # Rule 9: Nested box plot (1 numeric + 2 categorical)
        if nums and len(cats) >= 2 and nunique(cats[1]) < 10:
            nc, cc1, cc2 = name(nums[0]), name(cats[0]), name(cats[1])
            add(f"Distribution of {nc} by {cc1} grouped by {cc2}?",
                f"box plot of {nc} by {cc1} grouped by {cc2}",
                "Detailed distribution analysis across subgroups.")

        # Rule 10: Stacked bar chart (2 categorical)
        if len(cats) >= 2 and nunique(cats[0]) < 20 and nunique(cats[1]) < 10:
            cc1, cc2 = name(cats[0]), name(cats[1])
            add(f"Count of {cc1} stacked by {cc2}?",
                f"stacked bar chart of {cc1} stack by {cc2}",
                f"Compare proportions of {cc2} within {cc1}.")

        goals = [Goal(question=q, visualization=v, rationale=r, index=i) for i, (q, v, r) in enumerate(specs)]
        return goals[:n]
