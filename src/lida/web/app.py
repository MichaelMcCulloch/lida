"""HTTP delivery layer: FastAPI app, static mounts, and thin route handlers.

Routes do request/response mapping only; all upload-to-charts orchestration
lives in :mod:`lida.web.pipeline`, SSE transport in :mod:`lida.web.sse`, and the
shared singletons (``lida`` manager, ``textgen``) in :mod:`lida.web.runtime`.
Handlers reach the singletons via ``runtime.<name>`` so they can be patched in
one place for tests.
"""

import logging
import os
import traceback

import requests
from fastapi import FastAPI, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import pipeline
from . import runtime as rt
from .sse import sse_response
from ..datamodel import GoalWebRequest, SummaryUrlRequest, TextGenerationConfig, VisualizeWebRequest
from ..utils import read_dataframe

logger = logging.getLogger("lida")

app = FastAPI()
# Allow cross-origin requests for local-port testing only.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000", "http://localhost:8001"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
api = FastAPI(root_path="/api/v1", docs_url="/docs" if rt.api_docs else None, redoc_url=None)
app.mount("/api/v1", api)

# Mount the frontend (prefer the built dist, fall back to the legacy UI).
frontend_dist = os.path.join(rt.root_file_path, "frontend/dist")
if os.path.exists(frontend_dist):
    logger.info("Mounting frontend from %s", frontend_dist)
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="ui")
else:
    logger.info("Frontend dist not found; falling back to legacy UI.")
    app.mount("/", StaticFiles(directory=rt.static_folder_root, html=True), name="ui")
api.mount("/files", StaticFiles(directory=rt.files_static_root, html=True), name="files")


# ---------------------------------------------------------------------------
# Synchronous endpoints
# ---------------------------------------------------------------------------
@api.post("/visualize")
async def visualize_data(req: VisualizeWebRequest) -> dict:
    """Generate (and execute) visualization charts for a goal."""
    try:
        textgen_config = req.textgen_config or TextGenerationConfig()

        # Non-altair libraries render from a DataFrame; altair uses a URL ref.
        data = None
        if req.library != "altair":
            file_path = os.path.join(rt.data_folder, req.summary.file_name)
            if os.path.exists(file_path):
                data = read_dataframe(file_path)
            else:
                logger.warning("Data file not found at %s", file_path)

        try:
            charts = rt.lida.visualize(
                summary=req.summary, goal=req.goal, textgen_config=textgen_config,
                library=req.library, return_error=True, data=data,
            )
        except Exception as e:
            logger.error("Error generating charts: %s", e)
            logger.error(traceback.format_exc())
            return {"status": False, "message": f"Error generating charts: {e}"}

        logger.info("Found %d charts for goal: %s", len(charts), req.goal.question)
        if not charts:
            return {"status": False, "message": "No charts generated"}
        return {"status": True, "charts": charts, "message": "Successfully generated charts."}
    except Exception as exc:
        logger.error("Error generating visualization: %s", exc)
        return {"status": False, "message": f"Error generating visualization goals. {exc}"}


@api.post("/text/generate")
async def generate_text(textgen_config: TextGenerationConfig) -> dict:
    """Generate text given some prompt."""
    try:
        completions = rt.textgen.generate(textgen_config)
        return {"status": True, "completions": completions.text}
    except Exception as exc:
        logger.error("Error generating text: %s", exc)
        return {"status": False, "message": "Error generating text."}


@api.post("/goal")
async def generate_goal(req: GoalWebRequest) -> dict:
    """Generate goals given a dataset summary."""
    try:
        textgen_config = req.textgen_config or TextGenerationConfig()
        goals = rt.lida.goals(req.summary, n=req.n, textgen_config=textgen_config, method=req.method)
        return {"status": True, "data": goals, "message": f"Successfully generated {len(goals)} goals"}
    except Exception as exc:
        logger.error("Error generating goals: %s", exc)
        if "context length" in str(exc).lower():
            return {"status": False, "message": "The dataset you uploaded has too many columns. Please upload a dataset with fewer columns and try again."}
        return {"status": False, "message": f"Error generating visualization goals. {exc}"}


@api.post("/summarize")
async def upload_file(file: UploadFile, visualize: bool = os.environ.get("LIDA_MO_INSTANT_ANALYSIS", "true").lower() == "true"):
    """Upload a file and return a summary of the data.

    Tabular files are summarized as a single dataset. SQLite/tar uploads are
    unpacked into one summary per table; the response then includes a ``tables``
    list with per-table summaries (and goals/charts when ``visualize`` is true).
    """
    try:
        saved_path = os.path.join(rt.data_folder, file.filename or "upload.bin")
        with open(saved_path, "wb+") as f:
            f.write(file.file.read())

        file_location, display_name = pipeline._decompress_if_gzipped(saved_path, file.filename or "upload.bin")
        textgen_config = TextGenerationConfig(n=1, temperature=0)
        entries = pipeline._process_uploaded_file(file_location, display_name, textgen_config, visualize)

        if not entries:
            return {"status": False, "message": "No tabular data found in upload."}
        if len(entries) == 1 and "table_name" not in entries[0]:
            return {"status": True, **entries[0]}
        return {"status": True, "is_database": True, "data_filename": display_name, "tables": entries}
    except Exception as exc:
        logger.error("Error processing file: %s", exc)
        logger.debug(traceback.format_exc())
        return {"status": False, "message": "Error processing file."}


@api.post("/summarize/url")
async def upload_file_via_url(req: SummaryUrlRequest) -> dict:
    """Download a file from a URL and return a summary (plus heuristic viz)."""
    file_name = req.url.split("/")[-1]
    file_location = os.path.join(rt.data_folder, file_name)
    textgen_config = req.textgen_config or TextGenerationConfig(n=1, temperature=0)

    url_response = requests.get(req.url, allow_redirects=True, timeout=1000)
    with open(file_location, "wb") as f:
        f.write(url_response.content)

    try:
        summary = rt.lida.summarize(data=file_location, file_name=file_name, summary_method="llm", textgen_config=textgen_config)
        response = {"status": True, "summary": summary, "data_filename": file_name}
        if req.visualize:
            goals, charts = pipeline._heuristic_autoviz(summary, file_location, textgen_config)
            response["goals"] = goals
            response["charts"] = charts
        return response
    except Exception as exc:
        logger.error("Error processing file from URL: %s", exc)
        logger.debug(traceback.format_exc())
        return {"status": False, "message": "Error processing file."}


@api.get("/models")
def list_models() -> dict:
    return {
        "status": True,
        "data": {
            "litellm": {
                "name": "litellm",
                "description": "LiteLLM proxy (OpenAI-compatible)",
                "base_url": rt.textgen.base_url,
                "models": [{"name": rt.textgen.model_name}],
            }
        },
        "default": "litellm",
        "message": "Successfully listed models",
    }


# ---------------------------------------------------------------------------
# Streaming endpoints (SSE)
# ---------------------------------------------------------------------------
@api.post("/goal/stream")
async def generate_goal_stream(req: GoalWebRequest):
    """Streaming variant of /goal: pushes stage + llm.token + goal.ready events."""
    return sse_response(lambda emit: pipeline.run_goal_stream(req, emit))


@api.post("/summarize/stream")
async def upload_file_stream(file: UploadFile, visualize: bool = True, n_goals: int = 5):
    """Streaming variant of /summarize: pushes per-stage pipeline progress events."""
    upload_filename = file.filename or "upload.bin"
    saved_path = os.path.join(rt.data_folder, upload_filename)
    contents = await file.read()
    with open(saved_path, "wb") as f:
        f.write(contents)
    n_goals = max(1, min(10, int(n_goals)))
    return sse_response(lambda emit: pipeline.run_streaming_pipeline(saved_path, upload_filename, visualize, n_goals, emit))
