import ast
import asyncio
import json
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from main import telecom_agent, telecom_agent_stream

app = FastAPI(title="Telecom GenAI Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production if needed
    allow_methods=["*"],
    allow_headers=["*"],
)


def extract_user_input(raw_query: Any) -> str:
    """Normalizes string, list, or dict payloads into a clean user string."""
    if isinstance(raw_query, dict):
        return str(
            raw_query.get("content")
            or raw_query.get("text")
            or raw_query.get("query")
            or ""
        ).strip()
    if isinstance(raw_query, list) and raw_query:
        last_msg = raw_query[-1]
        if isinstance(last_msg, dict):
            parts = last_msg.get("parts")
            part_text = (
                parts[0].get("text", "")
                if isinstance(parts, list) and parts and isinstance(parts[0], dict)
                else ""
            )
            return str(last_msg.get("content") or part_text or "").strip()
        return str(last_msg).strip()
    return str(raw_query or "").strip()


def try_parse_python_dict(value: Any) -> dict | None:
    """Safely parses a Python dict string (e.g. from stream final chunk)."""
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            parsed = ast.literal_eval(stripped)
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, SyntaxError):
            return None
    return None


class AgentRequest(BaseModel):
    session: str = "default"
    query: Any


@app.post("/query")
async def query_agent(payload: AgentRequest):
    session = payload.session or "default"
    user_input = extract_user_input(payload.query)
    if not user_input:
        return JSONResponse({"error": "query is required"}, status_code=400)
    if len(user_input) > 2000:
        return JSONResponse({"error": "query too long"}, status_code=413)
    try:
        answer, evaluation, analytics = await asyncio.to_thread(
            telecom_agent,
            user_input,
            session=session,
        )
        return JSONResponse({
            "answer": answer,
            "evaluation": evaluation,
            "analytics": analytics,
        })
    except Exception as exc:
        return JSONResponse({"error": f"Agent failed: {exc}"}, status_code=500)


_SENTINEL = object()


@app.post("/stream")
async def stream_agent(payload: AgentRequest):
    session = payload.session or "default"
    user_input = extract_user_input(payload.query)
    if not user_input:
        return JSONResponse({"error": "query is required"}, status_code=400)
    if len(user_input) > 2000:
        return JSONResponse({"error": "query too long"}, status_code=413)

    try:
        gen = telecom_agent_stream(user_input, session=session)
    except Exception as exc:
        return JSONResponse({"error": f"Agent failed to start stream: {exc}"}, status_code=500)

    async def event_generator():
        try:
            while True:
                chunk = await asyncio.to_thread(next, gen, _SENTINEL)
                if chunk is _SENTINEL:
                    break

                raw_item = chunk.get("text", chunk) if isinstance(chunk, dict) else chunk
                parsed_dict = try_parse_python_dict(raw_item)

                if parsed_dict and parsed_dict.get("type") == "final":
                    yield json.dumps({
                        "type": "final",
                        "answer": parsed_dict.get("answer"),
                        "evaluation": parsed_dict.get("evaluation"),
                        "analytics": parsed_dict.get("analytics", []),
                    }) + "\n"
                elif parsed_dict and ("evaluation" in parsed_dict or "analytics" in parsed_dict):
                    yield json.dumps({
                        "type": "final",
                        "answer": parsed_dict.get("answer"),
                        "evaluation": parsed_dict.get("evaluation"),
                        "analytics": parsed_dict.get("analytics", []),
                    }) + "\n"
                else:
                    yield json.dumps({
                        "type": "chunk",
                        "text": str(raw_item),
                    }) + "\n"

                await asyncio.sleep(0)

            yield json.dumps({"type": "done"}) + "\n"
        except Exception as exc:
            yield json.dumps({"type": "error", "error": str(exc)}) + "\n"
        finally:
            if hasattr(gen, "close"):
                try:
                    gen.close()
                except Exception:
                    pass

    return StreamingResponse(
        event_generator(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/health")
async def health():
    return {"status": "ok", "ram_safe": "8GB ready"}


# Mount frontend AFTER API routes so /query, /stream, and /health take precedence
app.mount("/", StaticFiles(directory="static", html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
    
