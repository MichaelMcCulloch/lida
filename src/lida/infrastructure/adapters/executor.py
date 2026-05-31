import ast
import base64
import importlib
import io
import re
import traceback
import logging
from typing import Any, Callable, Dict, List

import matplotlib.pyplot as plt
import pandas as pd

from lida.domain.models import ChartExecutorResponse, Summary
from lida.domain.ports import IChartExecutor

logger = logging.getLogger("lida")


def _preprocess_code(code: str) -> str:
    """Preprocess code to remove any preamble and explanation text"""
    code = code.replace("<imports>", "")
    code = code.replace("<stub>", "")
    code = code.replace("<transforms>", "")

    if "chart = plot(data)" in code:
        idx = code.find("chart = plot(data)")
        if idx != -1:
            code = code[: idx + len("chart = plot(data)")]

    md_match = re.findall(r"```(?:\w+)?([\s\S]+?)```", code)
    if md_match:
        code = md_match[0]

    if "import" in code:
        idx = code.find("import")
        if idx != -1:
            code = code[idx:]

    code = code.replace("```", "")
    if "chart = plot(data)" not in code:
        code = code + "\nchart = plot(data)"
    return code.strip()


def _get_globals_dict(code_string, data):
    tree = ast.parse(code_string)
    imported_modules = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = importlib.import_module(alias.name)
                imported_modules.append((alias.name, alias.asname, mod))
        elif isinstance(node, ast.ImportFrom):
            mod = importlib.import_module(node.module)
            for alias in node.names:
                obj = getattr(mod, alias.name)
                imported_modules.append((f"{node.module}.{alias.name}", alias.asname, obj))

    globals_dict = {}
    for module_name, alias, obj in imported_modules:
        globals_dict[alias or module_name.split(".")[-1]] = obj

    globals_dict.update({"pd": pd, "data": data, "plt": plt})
    return globals_dict


def _exec_code(code: str, data: Any) -> Any:
    """Run user-provided code and return the ``chart`` variable from its namespace."""
    ex_locals = _get_globals_dict(code, data)
    exec(code, ex_locals)
    return ex_locals["chart"]


def _png_raster(buf: io.BytesIO) -> str:
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# Each renderer receives the chart object extracted by _exec_code and returns
# a ChartExecutorResponse. They don't repeat the exec step.
def _render_altair(chart, code: str, summary: Summary) -> ChartExecutorResponse:
    vega_spec = chart.to_dict()
    vega_spec.pop("data", None)
    vega_spec.pop("datasets", None)
    vega_spec["data"] = {"url": f"/files/data/{summary.file_name}"}
    return ChartExecutorResponse(spec=vega_spec, status=True, raster=None, code=code, library="altair")


def _render_matplotlib(chart, code: str, summary: Summary) -> ChartExecutorResponse:
    buf = io.BytesIO()
    plt.box(False)
    plt.grid(color="lightgray", linestyle="dashed", zorder=-10)
    plt.savefig(buf, format="png", dpi=100, pad_inches=0.2)
    buf.seek(0)
    raster = _png_raster(buf)
    plt.close()
    return ChartExecutorResponse(spec=None, status=True, raster=raster, code=code, library="matplotlib")


def _render_ggplot(chart, code: str, summary: Summary) -> ChartExecutorResponse:
    buf = io.BytesIO()
    chart.save(buf, format="png")
    return ChartExecutorResponse(spec=None, status=True, raster=_png_raster(buf), code=code, library="ggplot")


def _render_plotly(chart, code: str, summary: Summary) -> ChartExecutorResponse:
    import plotly.io as pio
    chart_bytes = pio.to_image(chart, "png")
    raster = base64.b64encode(chart_bytes).decode("utf-8")
    return ChartExecutorResponse(spec=None, status=True, raster=raster, code=code, library="plotly")


_RENDERERS: Dict[str, Callable[[Any, str, Summary], ChartExecutorResponse]] = {
    "altair": _render_altair,
    "matplotlib": _render_matplotlib,
    "seaborn": _render_matplotlib,
    "ggplot": _render_ggplot,
    "plotly": _render_plotly,
}


class ChartExecutorAdapter(IChartExecutor):
    """Execute code and return chart object"""

    def execute(
        self,
        code_specs: List[str],
        data: Any,
        summary: Summary,
        library: str = "altair",
    ) -> List[ChartExecutorResponse]:
        """Validate and convert code"""

        render = _RENDERERS.get(library)
        if render is None:
            supported = ", ".join(sorted(_RENDERERS.keys()))
            raise ValueError(
                f"Unsupported library. Supported libraries are {supported}. You provided {library}"
            )

        code_specs = [_preprocess_code(c) for c in code_specs]
        charts = []
        for code in code_specs:
            try:
                chart = _exec_code(code, data)
                charts.append(render(chart, code, summary))
            except Exception as exc:
                logger.error(f"Error executing {library} code: {exc}")
                logger.debug(traceback.format_exc())
                charts.append(
                    ChartExecutorResponse(
                        spec=None,
                        status=False,
                        raster=None,
                        code=code,
                        library=library,
                        error={"message": str(exc), "traceback": traceback.format_exc()},
                    )
                )
        return charts
