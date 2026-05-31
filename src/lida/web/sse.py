"""Server-sent-events transport for the streaming endpoints.

Pure delivery plumbing — no LLM, dataset, or pipeline knowledge lives here.
A synchronous pipeline body is handed an ``emit(event, payload)`` callable;
this module runs it in a worker thread, drains its events through an asyncio
queue, and yields SSE frames (with keepalives so buffering proxies don't stall).
"""

import asyncio
import json
import logging
import time
from typing import Any, Callable, Dict, List, Optional

from fastapi.responses import StreamingResponse

logger = logging.getLogger("lida")

EmitFn = Callable[[str, dict], None]

SSE_KEEPALIVE_INTERVAL_S = 5.0


def emit_safe(emit: Optional[EmitFn], event: str, **payload: Any) -> None:
    """Emit an event, swallowing callback errors (and no-op when emit is None)."""
    if emit is None:
        return
    try:
        emit(event, payload)
    except Exception:
        logger.debug("emit callback raised; continuing", exc_info=True)


def token_emitter(emit: Optional[EmitFn], phase: str, **extra: Any) -> Callable[[str], None]:
    """Build a token sink that emits ``llm.token`` events with a running count.

    The returned callable is registered via ``litellm_generator.token_sink`` and
    fired per streamed chunk. ``extra`` fields (e.g. ``file_name``,
    ``goal_index``) are attached to every event. The live token count is exposed
    on ``sink.count`` for post-hoc logging.
    """
    state = {"count": 0, "started_at": time.time()}

    def sink(delta: str) -> None:
        state["count"] += 1
        emit_safe(
            emit,
            "llm.token",
            phase=phase,
            delta=delta,
            tokens=state["count"],
            elapsed_ms=int((time.time() - state["started_at"]) * 1000),
            **extra,
        )

    sink.state = state  # type: ignore[attr-defined]
    return sink


def sse_frame(event: str, payload: dict) -> bytes:
    body = {"event": event, "ts": time.time(), **payload}
    return f"data: {json.dumps(body, default=str)}\n\n".encode("utf-8")


async def _stream(run_sync: Callable[[EmitFn], None]):
    """Run ``run_sync`` in a thread and yield its emitted events as SSE frames."""
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    sentinel = object()

    def emit(event: str, payload: dict) -> None:
        # Worker thread -> async queue. call_soon_threadsafe is required because
        # the sync pipeline runs in asyncio.to_thread(), not on the event loop.
        loop.call_soon_threadsafe(queue.put_nowait, (event, payload))

    def run() -> None:
        try:
            run_sync(emit)
        except Exception as exc:
            logger.error("SSE pipeline crashed: %s", exc, exc_info=True)
            emit("error", {"message": str(exc)})
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, sentinel)

    pipeline_task = asyncio.create_task(asyncio.to_thread(run))
    try:
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=SSE_KEEPALIVE_INTERVAL_S)
            except asyncio.TimeoutError:
                yield b": keepalive\n\n"
                continue
            if item is sentinel:
                yield sse_frame("done", {})
                return
            event, payload = item
            yield sse_frame(event, payload)
    finally:
        if not pipeline_task.done():
            pipeline_task.cancel()
            try:
                await pipeline_task
            except (asyncio.CancelledError, Exception):
                pass


def sse_response(run_sync: Callable[[EmitFn], None]) -> StreamingResponse:
    """Wrap a synchronous ``emit``-driven pipeline body as an SSE HTTP response."""
    return StreamingResponse(
        _stream(run_sync),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


class GoalStreamParser:
    """Incremental JSON-array parser that yields goal objects as they close.

    Walks the streamed text once, tracking brace depth, string state, and the
    position of the open ``{`` for each top-level object. When depth returns to
    zero the closed substring is parsed as JSON and yielded. State is preserved
    across feed() calls so we don't rescan from the beginning each time.
    """

    def __init__(self) -> None:
        self.buffer = ""
        self.scan = 0
        self.array_open = False
        self.depth = 0
        self.in_str = False
        self.escape = False
        self.obj_start = -1

    def feed(self, delta: str) -> List[Dict]:
        self.buffer += delta
        out: List[Dict] = []
        n = len(self.buffer)
        i = self.scan
        while i < n:
            c = self.buffer[i]
            if not self.array_open:
                if c == "[":
                    self.array_open = True
                i += 1
                continue
            if self.in_str:
                if self.escape:
                    self.escape = False
                elif c == "\\":
                    self.escape = True
                elif c == '"':
                    self.in_str = False
            else:
                if c == '"':
                    self.in_str = True
                elif c == "{":
                    if self.depth == 0:
                        self.obj_start = i
                    self.depth += 1
                elif c == "}":
                    self.depth -= 1
                    if self.depth == 0 and self.obj_start >= 0:
                        snippet = self.buffer[self.obj_start : i + 1]
                        try:
                            out.append(json.loads(snippet))
                        except json.JSONDecodeError:
                            # Partial JSON; the final adapter parse will catch
                            # whatever the streaming pass missed.
                            pass
                        self.obj_start = -1
                elif c == "]" and self.depth == 0:
                    i = n  # end of array; stop scanning
                    break
            i += 1
        self.scan = i
        return out
