"""Upload-to-charts orchestration for the web layer.

This is the application-flow glue that sits between the HTTP routes
(:mod:`lida.web.app`) and the LIDA :class:`~lida.components.manager.Manager`.
It owns two concerns:

* **ingestion** — turning an uploaded blob into analyzable tabular units
  (gzip unwrap, SQLite/tar dispatch, foreign-key extraction);
* **pipelines** — the analyze -> goals -> visualize flows, in both the
  non-streaming JSON shape and the SSE streaming shape.

The synchronous ``_run_*`` bodies are handed an ``emit`` callable by
:mod:`lida.web.sse`; the JSON helpers return plain dicts.
"""

import gzip
import logging
import multiprocessing
import os
import shutil
import tarfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from typing import Optional

from fastapi.encoders import jsonable_encoder

from . import runtime as rt
from .sse import EmitFn, GoalStreamParser, emit_safe, token_emitter
from ..components.litellm_generator import token_sink
from ..datamodel import GoalWebRequest, TextGenerationConfig
from ..domain.models import Goal as DomainGoal
from ..utils import (
    is_gzip_file,
    is_sqlite_file,
    is_tar_archive,
    parse_llm_json,
    read_dataframe,
    read_sqlite_foreign_keys,
    read_sqlite_tables,
)

logger = logging.getLogger("lida")

TABLE_CONCURRENCY = max(1, int(os.environ.get("LIDA_TABLE_CONCURRENCY", "4")))


# ---------------------------------------------------------------------------
# Chart execution
# ---------------------------------------------------------------------------
def execute_chart_worker(code, data_df, summary, library):
    """Execute one chart in a separate process (top-level so it is picklable)."""
    import matplotlib

    matplotlib.use("Agg")  # non-interactive backend for the spawned worker
    from lida.infrastructure.adapters.executor import ChartExecutorAdapter

    return ChartExecutorAdapter().execute(code_specs=[code], data=data_df, summary=summary, library=library)


def _execute_charts_parallel(jobs: list, data_df, summary, library: str, max_workers: int) -> list:
    """Run ``jobs`` (``[(index, code), ...]``) through a spawn process pool.

    Returns ``[(index, ChartExecutorResponse), ...]`` for renders that
    succeeded, ordered by ``index``. matplotlib is not safe across threads, so
    execution is offloaded to processes.
    """
    ctx = multiprocessing.get_context("spawn")
    rendered: list = []
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as executor:
        future_to_index = {executor.submit(execute_chart_worker, code, data_df, summary, library): i for i, code in jobs}
        for future in as_completed(future_to_index):
            i = future_to_index[future]
            try:
                charts = future.result()
                if charts:
                    rendered.append((i, charts[0]))
            except Exception as exc:
                logger.warning("Chart exception (idx %d): %s", i, exc)
    rendered.sort(key=lambda x: x[0])
    return rendered


def _heuristic_autoviz(summary, file_location, textgen_config, chart_workers_cap=None):
    """Heuristic goals -> heuristic viz code -> parallel chart execution.

    Shared by the non-streaming JSON paths (single-table ``/summarize`` and
    ``/summarize/url``). Returns ``(goals, charts)`` with charts ordered by goal
    index; charts that fail to render are dropped.
    """
    goals = rt.lida.goals(summary, n=20, textgen_config=textgen_config, method="heuristic")
    jobs = []
    for i, goal in enumerate(goals):
        code_list = rt.lida.visualize(
            summary=summary,
            goal=goal,
            textgen_config=textgen_config,
            library="seaborn",
            method="heuristic",
            return_error=True,
        )
        if code_list:
            jobs.append((i, code_list[0]))
    if not jobs:
        return goals, []
    data_df = read_dataframe(file_location)
    cpu_budget = chart_workers_cap or (os.cpu_count() or 4)
    max_workers = min(len(jobs), max(1, cpu_budget))
    rendered = _execute_charts_parallel(jobs, data_df, summary, "seaborn", max_workers)
    return goals, [chart for _, chart in rendered]


# ---------------------------------------------------------------------------
# Per-table summary (+ legacy JSON viz)
# ---------------------------------------------------------------------------
def summarize_and_visualize(
    file_location: str,
    display_name: str,
    textgen_config: TextGenerationConfig,
    run_visualize: bool,
    emit: Optional[EmitFn] = None,
    chart_workers_cap: Optional[int] = None,
    n_goals: int = 5,
    relationships: Optional[list] = None,
) -> dict:
    """Summarize one tabular file (and, in JSON mode only, run heuristic viz).

    Streaming flow (``emit`` provided): only summary runs here. Goals and plots
    happen at a higher level on the *combined* set of summaries — the user wants
    one goal call across every analyzed table, not one per table. We return
    ``{summary, data_filename, file_path}`` and the orchestrator does the rest.

    JSON flow (``emit`` is None): runs the legacy heuristic goals + viz +
    parallel chart execution path; preserved for ``/summarize`` and CLI callers.
    """
    emit_safe(emit, "summary.started", file_name=display_name)

    sink = token_emitter(emit, "summary", file_name=display_name)
    with token_sink(sink):
        summary = rt.lida.summarize(
            data=file_location,
            file_name=display_name,
            summary_method="llm",
            textgen_config=textgen_config,
            relationships=relationships,
        )
    logger.info("pipeline[%s]: summary ready (%d tokens)", display_name, sink.state["count"])
    emit_safe(emit, "summary.ready", file_name=display_name, summary=jsonable_encoder(summary))

    result = {"summary": summary, "data_filename": display_name, "file_path": file_location}
    if relationships:
        result["relationships"] = relationships

    # Streaming flow ends per-table here; the orchestrator runs cross-dataset
    # goals + parallel plots in later stages.
    if not run_visualize or emit is not None:
        return result

    try:
        goals, charts = _heuristic_autoviz(summary, file_location, textgen_config, chart_workers_cap)
        result["goals"] = goals
        result["charts"] = charts
    except Exception as exc:
        logger.error("Heuristic flow error for %s: %s", display_name, exc)
    return result


# ---------------------------------------------------------------------------
# Cross-dataset goals (streaming)
# ---------------------------------------------------------------------------
CROSS_DATASET_GOAL_SYSTEM = """
You are an experienced data analyst who can generate insightful visualization GOALS spanning one or more related datasets.

The user has uploaded one or more tabular datasets. For each goal, you must:
  i)   ALWAYS pick a single ``data_source`` — the file_name of the dataset the goal queries. Goals must reference a real dataset from the supplied list.
  ii)  Use only fields that exist in that dataset's summary.
  iii) Follow visualization best practices (bar charts, not pie; histograms for distributions; scatter for correlations; maps for lat/long).
  iv)  Each goal must be meaningful, distinct, and complementary to the others — together they should explore the dataset(s) from different angles.

Return a JSON code block.
"""

CROSS_DATASET_FORMAT = """
THE OUTPUT MUST BE A CODE SNIPPET CONTAINING A VALID JSON ARRAY OF OBJECTS WITH THIS EXACT FORMAT:

```[
  {
    "index": 0,
    "data_source": "<file_name from one of the supplied datasets>",
    "question": "<analytic question>",
    "visualization": "<concrete visualization referencing exact column names>",
    "rationale": "<why these columns and what we'll learn>"
  },
  ...
]
```

Do not include preamble or trailing commentary. Output ONLY the JSON array.
"""


def _goal_from_dict(item: dict, idx: int, valid_sources: list) -> Optional[dict]:
    """Build a ``{"goal": Goal, "data_source": file_name}`` entry from a parsed
    goal dict, snapping an unknown/missing ``data_source`` to the first dataset.
    Returns ``None`` if the goal payload is malformed."""
    fallback = valid_sources[0]
    ds = item.get("data_source") or fallback
    if ds not in valid_sources:
        logger.warning("goal[%d]: data_source %r not in %r", idx, ds, valid_sources)
        ds = fallback
    try:
        goal = DomainGoal(
            question=item.get("question", ""),
            visualization=item.get("visualization", ""),
            rationale=item.get("rationale", ""),
            index=idx,
        )
    except Exception as exc:
        logger.warning("goal[%d] malformed: %s", idx, exc)
        return None
    return {"goal": goal, "data_source": ds}


def _generate_cross_dataset_goals(
    analyses: list,
    n_goals: int,
    textgen_config: TextGenerationConfig,
    emit: EmitFn,
) -> list:
    """One LLM call ingests every analysis and returns ``n_goals`` global goals.

    Each goal carries a ``data_source`` field naming the file_name of the
    dataset it queries — plot tasks downstream use that to pick the right
    DataFrame. For a single-dataset upload the prompt degenerates to normal goal
    generation; for SQLite/tar uploads with N tables it becomes cross-table
    planning. Returns ``[{"goal": Goal, "data_source": file_name}, ...]``.
    """
    if not analyses:
        return []

    summary_blocks = []
    valid_sources = []
    for entry in analyses:
        s = entry["summary"]
        valid_sources.append(s.file_name)
        summary_blocks.append(
            {"data_source": s.file_name, "name": s.name, "description": s.dataset_description, "fields": s.fields}
        )

    n_summaries = len(summary_blocks)
    if n_summaries == 1:
        prefix = f"There is 1 dataset to explore. Generate {n_goals} insightful goals."
    else:
        prefix = f"There are {n_summaries} related datasets. Generate {n_goals} insightful goals that together cover the data well — distribute attention across the most informative datasets, not just the largest. Each goal queries exactly one dataset."
    user_prompt = f"{prefix}\n\nAvailable datasets (each goal's ``data_source`` MUST be one of these file_name values exactly: {valid_sources}):\n\n{summary_blocks}\n\n{CROSS_DATASET_FORMAT}"
    messages = [
        {"role": "system", "content": CROSS_DATASET_GOAL_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]

    parser = GoalStreamParser()
    streamed: list = []
    sink = token_emitter(emit, "goals")

    def emit_goal(entry: dict) -> None:
        emit_safe(emit, "goal.ready", index=entry["goal"].index, data_source=entry["data_source"], goal=jsonable_encoder(entry["goal"]))

    def goal_sink(delta: str) -> None:
        sink(delta)
        for goal_dict in parser.feed(delta):
            entry = _goal_from_dict(goal_dict, len(streamed), valid_sources)
            if entry is not None:
                streamed.append(entry)
                emit_goal(entry)

    emit_safe(emit, "goals.started", n_requested=n_goals, n_datasets=n_summaries, sources=valid_sources)
    try:
        with token_sink(goal_sink):
            response = rt.textgen.generate(messages=messages, config=textgen_config)
    except Exception as exc:
        logger.error("goal LLM call failed: %s", exc, exc_info=True)
        emit_safe(emit, "goals.error", error=str(exc))
        if streamed:
            emit_safe(emit, "goals.ready", count=len(streamed))
            return streamed
        raise

    # Reconcile: re-parse the full response in case streaming missed any goals.
    final = list(streamed)
    full_text = response.text[0]["content"] if response.text else ""
    try:
        parsed = parse_llm_json(full_text, "goals")
    except ValueError as exc:
        logger.warning("goal final-parse fallback: %s", exc)
        parsed = []
    seen = {item["goal"].index for item in final}
    for i, item in enumerate(parsed):
        if i in seen:
            continue
        entry = _goal_from_dict(item, i, valid_sources)
        if entry is not None:
            final.append(entry)
            emit_goal(entry)

    final.sort(key=lambda x: x["goal"].index)
    logger.info("goals: %d generated (%d via streaming, %d tokens)", len(final), len(streamed), sink.state["count"])
    if not final:
        # LLM returned but produced nothing parseable — dump the response so we
        # can see whether the model refused, returned [], or emitted non-JSON.
        logger.warning(
            "goals: empty result; n_summaries=%d, prompt_chars=%d, response_chars=%d, response_preview=%r",
            n_summaries, len(user_prompt), len(full_text), full_text[:500],
        )
    emit_safe(emit, "goals.ready", count=len(final))
    return final


# ---------------------------------------------------------------------------
# Parallel plotting (streaming)
# ---------------------------------------------------------------------------
def _run_parallel_plots(
    goals_with_source: list,
    analyses: list,
    textgen_config: TextGenerationConfig,
    emit: EmitFn,
) -> dict:
    """1:1 plot tasks per goal, parallelized via a thread pool.

    Each plot picks its DataFrame via the goal's ``data_source``. LLM viz calls
    run in threads (HTTP I/O); chart execution offloads to a shared process pool
    because matplotlib is not thread-safe. Returns ``{goal_index: chart}``.
    """
    if not goals_with_source:
        return {}

    # Build source lookup: file_name -> (summary, data_df). Each underlying
    # dataframe is read once; threads share the (immutable) DataFrame.
    sources: dict = {}
    for entry in analyses:
        summary = entry["summary"]
        file_path = entry.get("file_path") or os.path.join(rt.data_folder, entry.get("data_filename") or summary.file_name)
        try:
            sources[summary.file_name] = (summary, read_dataframe(file_path))
        except Exception as exc:
            logger.warning("can't load data for %s (%s): %s", summary.file_name, file_path, exc)

    if not sources:
        logger.error("plots: no readable data sources; aborting")
        return {}

    fallback_source = next(iter(sources))
    n_plots = len(goals_with_source)
    cpu_budget = os.cpu_count() or 4
    chart_pool_size = max(1, min(n_plots, cpu_budget))
    plot_pool_size = max(2, min(n_plots, cpu_budget * 2))

    ctx = multiprocessing.get_context("spawn")
    chart_pool = ProcessPoolExecutor(max_workers=chart_pool_size, mp_context=ctx)
    plot_pool = ThreadPoolExecutor(max_workers=plot_pool_size, thread_name_prefix="lida-plot")
    plot_futures: dict = {}

    try:
        emit_safe(emit, "plots.started", total=n_plots)
        for item in goals_with_source:
            goal = item["goal"]
            ds = item.get("data_source") or fallback_source
            if ds not in sources:
                logger.warning("plot[%d]: data_source %r missing, using %r", goal.index, ds, fallback_source)
                ds = fallback_source
            summary, data_df = sources[ds]
            plot_futures[goal.index] = plot_pool.submit(
                _run_plot_task, goal.index, goal, summary, data_df, ds, textgen_config, emit, chart_pool
            )

        chart_results: dict = {}
        for fut in as_completed(list(plot_futures.values())):
            try:
                idx, chart = fut.result()
                if chart is not None:
                    chart_results[idx] = chart
            except Exception as exc:
                logger.warning("plot task crashed: %s", exc)
        logger.info("plots: %d/%d rendered", len(chart_results), n_plots)
        return chart_results
    finally:
        plot_pool.shutdown(wait=True)
        chart_pool.shutdown(wait=True)


def _run_plot_task(
    goal_index: int,
    goal,
    summary,
    data_df,
    data_source: str,
    textgen_config: TextGenerationConfig,
    emit: EmitFn,
    chart_pool: ProcessPoolExecutor,
) -> tuple:
    """Per-goal worker (runs in a thread): LLM viz code -> chart execution.

    Chart execution is dispatched to ``chart_pool`` because matplotlib state is
    not safe to share across threads. ``data_source`` rides on every event so
    the frontend can attribute streamed tokens / the final chart to its table.
    """
    emit_safe(emit, "plot.started", goal_index=goal_index, data_source=data_source, question=getattr(goal, "question", ""))

    # Call the code generator directly — lida.visualize() does code-gen AND
    # execution in one shot, which would double-execute every chart and mismatch
    # the type the chart pool expects (str, not response).
    sink = token_emitter(emit, "plot", goal_index=goal_index, data_source=data_source)
    try:
        with token_sink(sink):
            code_list = rt.lida.vizgen.generate(summary=summary, goal=goal, textgen_config=textgen_config, library="seaborn")
    except Exception as exc:
        logger.warning("plot[%d]: LLM call failed: %s", goal_index, exc)
        emit_safe(emit, "plot.failed", goal_index=goal_index, data_source=data_source, error=str(exc))
        return goal_index, None

    if not code_list:
        emit_safe(emit, "plot.failed", goal_index=goal_index, data_source=data_source, error="no code generated")
        return goal_index, None

    emit_safe(emit, "plot.code.ready", goal_index=goal_index, data_source=data_source)
    try:
        chart_executed = chart_pool.submit(execute_chart_worker, code_list[0], data_df, summary, "seaborn").result()
    except Exception as exc:
        logger.warning("plot[%d]: chart exec failed: %s", goal_index, exc)
        emit_safe(emit, "plot.failed", goal_index=goal_index, data_source=data_source, error=str(exc))
        return goal_index, None

    if not chart_executed:
        emit_safe(emit, "plot.failed", goal_index=goal_index, data_source=data_source, error="exec returned empty")
        return goal_index, None

    chart = chart_executed[0]
    # Charts that hit a runtime error are still wrapped in a ChartExecutorResponse
    # with status=False; emit chart.rendered so the UI gets the error payload.
    emit_safe(emit, "chart.rendered", goal_index=goal_index, data_source=data_source, chart=jsonable_encoder(chart))
    return goal_index, chart


# ---------------------------------------------------------------------------
# Goal-only streaming (/goal/stream)
# ---------------------------------------------------------------------------
def run_goal_stream(req: GoalWebRequest, emit: EmitFn) -> None:
    """Synchronous goal-generation body for the SSE ``/goal/stream`` endpoint.

    Parses streamed tokens incrementally so each goal is surfaced via a
    ``goal.ready`` event the moment its closing brace arrives.
    """
    emit("stage", {"stage": "goals", "status": "start", "label": "Generating goals"})

    parser = GoalStreamParser()
    sink = token_emitter(emit, "goals")
    streamed = {"n": 0}

    def on_token(delta: str) -> None:
        sink(delta)
        for goal in parser.feed(delta):
            emit_safe(emit, "goal.ready", index=streamed["n"], goal=jsonable_encoder(goal))
            streamed["n"] += 1

    textgen_config = req.textgen_config or TextGenerationConfig()
    try:
        with token_sink(on_token):
            goals = rt.lida.goals(req.summary, n=req.n, textgen_config=textgen_config, method=req.method or "default")
    except Exception as exc:
        logger.error("goal stream failed: %s", exc, exc_info=True)
        msg = str(exc)
        if "context length" in msg.lower():
            msg = "The dataset has too many columns. Please reduce columns and try again."
        emit("stage", {"stage": "goals", "status": "error", "message": msg})
        emit("error", {"message": msg})
        return

    logger.info("goal stream: %d goals (%d tokens, %d streamed)", len(goals), sink.state["count"], streamed["n"])
    # Final authoritative list — emitted after the adapter's own (more lenient)
    # JSON parse, which can recover goals our streaming brace tracker missed.
    emit("goals", {"data": jsonable_encoder(goals)})
    emit("stage", {"stage": "goals", "status": "done", "tokens_total": sink.state["count"]})
    emit("complete", {"data": {"status": True, "data": jsonable_encoder(goals), "message": f"Successfully generated {len(goals)} goals"}})


# ---------------------------------------------------------------------------
# Full streaming pipeline (/summarize/stream)
# ---------------------------------------------------------------------------
def run_streaming_pipeline(saved_path: str, upload_filename: str, visualize: bool, n_goals: int, emit: EmitFn) -> None:
    """Three-phase orchestrator running inside asyncio.to_thread().

    1. **analyze** — per-table summaries run in parallel and fence.
    2. **goals** — a single LLM call ingests *all* analyses and produces
       ``n_goals`` goals globally, each tagged with its ``data_source``.
    3. **visualize** — plot tasks run 1:1 per goal through a thread pool; chart
       execution runs in a shared process pool.

    Decompression is folded into the analyze phase (it's sub-second and was just
    visual noise).
    """
    file_location, display_name = _decompress_if_gzipped(saved_path, upload_filename)
    textgen_config = TextGenerationConfig(n=1, temperature=0)

    # Phase 1: analyze (per-table summaries — fence)
    emit("stage", {"stage": "analyze", "status": "start", "label": "Analyzing dataset(s)"})
    try:
        analyses = _process_uploaded_file(file_location, display_name, textgen_config, run_visualize=False, emit=emit, n_goals=n_goals)
    except Exception as exc:
        emit("stage", {"stage": "analyze", "status": "error", "message": str(exc)})
        raise
    emit("stage", {"stage": "analyze", "status": "done", "n_tables": len(analyses)})
    logger.info("pipeline: analyze fence cleared with %d table(s)", len(analyses))

    if not analyses:
        emit("error", {"message": "No tabular data found in upload."})
        return

    if not visualize:
        emit("complete", {"data": jsonable_encoder(_build_payload(analyses, display_name))})
        logger.info("pipeline: emitted complete event (summary-only)")
        return

    # Phase 2: goals (one LLM call across every analysis)
    emit("stage", {"stage": "goals", "status": "start", "label": "Generating goals"})
    try:
        goals_with_source = _generate_cross_dataset_goals(analyses, n_goals, textgen_config, emit)
    except Exception as exc:
        emit("stage", {"stage": "goals", "status": "error", "message": str(exc)})
        raise
    emit("stage", {"stage": "goals", "status": "done", "n_goals": len(goals_with_source)})

    if not goals_with_source:
        emit("complete", {"data": jsonable_encoder(_build_payload(analyses, display_name))})
        return

    # Phase 3: visualize (1:1 plots, parallel)
    emit("stage", {"stage": "visualize", "status": "start", "label": "Rendering charts"})
    try:
        chart_results = _run_parallel_plots(goals_with_source, analyses, textgen_config, emit)
    except Exception as exc:
        emit("stage", {"stage": "visualize", "status": "error", "message": str(exc)})
        raise
    emit("stage", {"stage": "visualize", "status": "done", "n_charts": len(chart_results)})

    emit("complete", {"data": jsonable_encoder(_build_payload(analyses, display_name, goals_with_source, chart_results))})
    logger.info("pipeline: emitted complete event")


def _build_payload(analyses: list, display_name: str, goals_with_source: Optional[list] = None, chart_results: Optional[dict] = None) -> dict:
    """Assemble the ``complete`` SSE payload, with optional post-analysis data."""
    single = len(analyses) == 1 and "table_name" not in analyses[0]
    base: dict = {"status": True}
    if single:
        entry = analyses[0]
        base.update(summary=entry["summary"], data_filename=entry["data_filename"])
    else:
        base.update(
            is_database=True,
            data_filename=display_name,
            tables=[{k: v for k, v in e.items() if k != "file_path"} for e in analyses],
        )
    if goals_with_source:
        base["goals"] = [g["goal"] for g in goals_with_source]
        if chart_results:
            base["charts"] = [chart_results[g["goal"].index] for g in goals_with_source if g["goal"].index in chart_results]
    return base


# ---------------------------------------------------------------------------
# Ingestion: dispatch by file kind
# ---------------------------------------------------------------------------
def _decompress_if_gzipped(saved_path: str, original_filename: str) -> tuple[str, str]:
    """Unwrap a gzip-wrapped upload (detected by magic bytes); ``.tgz`` -> ``.tar``.

    Returns (canonical_path, canonical_filename); the wrapper file is removed.
    """
    if not is_gzip_file(saved_path):
        return saved_path, original_filename

    lower = original_filename.lower()
    if lower.endswith(".tgz"):
        inner_name = original_filename[:-4] + ".tar"
    elif lower.endswith(".gz"):
        inner_name = original_filename[:-3]
    else:
        inner_name = original_filename + ".out"
    if not inner_name:
        return saved_path, original_filename

    inner_path = os.path.join(rt.data_folder, inner_name)
    with gzip.open(saved_path, "rb") as src, open(inner_path, "wb") as dst:
        shutil.copyfileobj(src, dst)
    try:
        os.unlink(saved_path)
    except OSError:
        pass
    return inner_path, inner_name


def _process_uploaded_file(
    file_location: str,
    display_name: str,
    textgen_config: TextGenerationConfig,
    run_visualize: bool,
    emit: Optional[EmitFn] = None,
    n_goals: int = 5,
) -> list:
    """Dispatch on file kind, returning a flat list of per-dataset result dicts."""
    if is_sqlite_file(file_location):
        emit_safe(emit, "dispatch", kind="sqlite", file_name=display_name)
        return _sqlite_entries(file_location, display_name, textgen_config, run_visualize, emit=emit, n_goals=n_goals)
    if is_tar_archive(file_location):
        emit_safe(emit, "dispatch", kind="tar", file_name=display_name)
        return _tar_entries(file_location, display_name, textgen_config, run_visualize, emit=emit, n_goals=n_goals)
    emit_safe(emit, "dispatch", kind="single", file_name=display_name)
    return [summarize_and_visualize(file_location, display_name, textgen_config, run_visualize, emit=emit, n_goals=n_goals)]


def _run_tables_in_parallel(
    units: list,
    textgen_config: TextGenerationConfig,
    run_visualize: bool,
    emit: Optional[EmitFn],
    n_goals: int = 5,
    relationships_by_label: Optional[dict] = None,
) -> list:
    """Fan out summarize_and_visualize across tables concurrently.

    ``units`` is a list of ``(label, csv_path, display_filename)``. Concurrency
    is bounded by LIDA_TABLE_CONCURRENCY (default 4); per-table chart pools share
    CPU rather than oversubscribe. ``relationships_by_label`` (SQLite only) maps
    ``label`` -> FK records so per-table summarization sees foreign keys.
    """
    n = len(units)
    if n == 0:
        return []
    parallelism = min(n, TABLE_CONCURRENCY)
    chart_workers_cap = max(1, (os.cpu_count() or 4) // parallelism)
    logger.info("pipeline: dispatching %d tables across %d workers (chart cap %d/table)", n, parallelism, chart_workers_cap)

    rels = relationships_by_label or {}
    results: dict = {}

    def worker(label: str, csv_path: str, display_filename: str) -> tuple:
        emit_safe(emit, "table.started", name=label)
        try:
            entry = summarize_and_visualize(
                csv_path, display_filename, textgen_config, run_visualize,
                emit=emit, chart_workers_cap=chart_workers_cap, n_goals=n_goals, relationships=rels.get(label),
            )
            entry["table_name"] = label
            emit_safe(emit, "table.done", name=label)
            return label, entry, None
        except Exception as exc:
            logger.warning("table %s failed: %s", label, exc)
            emit_safe(emit, "table.error", name=label, error=str(exc))
            return label, None, exc

    with ThreadPoolExecutor(max_workers=parallelism, thread_name_prefix="lida-table") as ex:
        for fut in as_completed([ex.submit(worker, *u) for u in units]):
            label, entry, _ = fut.result()
            if entry is not None:
                results[label] = entry

    # Preserve original input order in the response.
    return [results[label] for label, _, _ in units if label in results]


def _sqlite_entries(
    file_location: str,
    db_filename: str,
    textgen_config: TextGenerationConfig,
    run_visualize: bool,
    emit: Optional[EmitFn] = None,
    n_goals: int = 5,
) -> list:
    """Materialize each user table as a CSV, then run the standard per-table pipeline.

    Foreign-key declarations are resolved into the display filenames used as
    ``data_source`` downstream. Each per-table summarizer call gets both outgoing
    and incoming references so the agent sees how the table participates in the
    schema; the cross-dataset goal step gets the same edges via the entries.
    """
    tables = read_sqlite_tables(file_location)
    if not tables:
        return []
    fks_by_table = read_sqlite_foreign_keys(file_location)
    emit_safe(emit, "tables.detected", kind="sqlite", count=len(tables), names=list(tables.keys()))
    stem, _ = os.path.splitext(db_filename)
    table_to_data_source = {tn: f"{stem}__{tn}.csv" for tn in tables.keys()}

    # Per-table relationships in both directions, expressed via the display
    # filenames the rest of the pipeline uses as ``data_source``.
    relationships_by_label: dict = {tn: [] for tn in tables.keys()}
    for src_table, fks in fks_by_table.items():
        if src_table not in tables:
            continue  # source table was dropped (e.g., all-BLOB)
        src_ds = table_to_data_source[src_table]
        for fk in fks:
            dst_ds = table_to_data_source.get(fk["to_table"])
            if dst_ds is None:
                continue  # target table missing or dropped
            relationships_by_label[src_table].append(
                {"direction": "out", "local_column": fk["from"], "other_dataset": dst_ds, "other_column": fk["to_column"]}
            )
            relationships_by_label[fk["to_table"]].append(
                {"direction": "in", "local_column": fk["to_column"], "other_dataset": src_ds, "other_column": fk["from"]}
            )

    units = []
    for table_name, df in tables.items():
        csv_filename = table_to_data_source[table_name]
        csv_path = os.path.join(rt.data_folder, csv_filename)
        df.to_csv(csv_path, index=False)
        units.append((table_name, csv_path, csv_filename))
    return _run_tables_in_parallel(units, textgen_config, run_visualize, emit, n_goals=n_goals, relationships_by_label=relationships_by_label)


def _tar_entries(
    file_location: str,
    archive_filename: str,
    textgen_config: TextGenerationConfig,
    run_visualize: bool,
    emit: Optional[EmitFn] = None,
    n_goals: int = 5,
) -> list:
    """Extract each regular file from a tar archive and run the pipeline.

    Sanitizes member names to defeat path traversal and skips directories,
    symlinks, and dotfiles. Tabular members run concurrently; nested recursive
    members (a sqlite or another tar) fall back to sequential dispatch.
    """
    units: list = []
    sequential_targets: list = []
    with tarfile.open(file_location, "r") as tf:
        keep = [m for m in tf.getmembers() if m.isreg() and os.path.basename(m.name) and not os.path.basename(m.name).startswith(".")]
        emit_safe(emit, "tables.detected", kind="tar", count=len(keep), names=[os.path.basename(m.name) for m in keep])
        for member in keep:
            base_name = os.path.basename(member.name)
            dest_path = os.path.join(rt.data_folder, base_name)
            src = tf.extractfile(member)
            if src is None:
                continue
            with open(dest_path, "wb") as out:
                shutil.copyfileobj(src, out)
            # Nested sqlite/tar archives need recursive dispatch and stay
            # sequential to keep event ordering predictable.
            if is_sqlite_file(dest_path) or is_tar_archive(dest_path):
                sequential_targets.append((base_name, dest_path))
            else:
                units.append((base_name, dest_path, base_name))

    results = _run_tables_in_parallel(units, textgen_config, run_visualize, emit, n_goals=n_goals)

    for base_name, dest_path in sequential_targets:
        emit_safe(emit, "table.started", name=base_name)
        try:
            sub_entries = _process_uploaded_file(dest_path, base_name, textgen_config, run_visualize, emit=emit, n_goals=n_goals)
        except Exception as exc:
            logger.warning("Skipping tar entry %s: %s", base_name, exc)
            emit_safe(emit, "table.error", name=base_name, error=str(exc))
            continue
        for entry in sub_entries:
            entry.setdefault("table_name", base_name)
            results.append(entry)
        emit_safe(emit, "table.done", name=base_name)

    return results
