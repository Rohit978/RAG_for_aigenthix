import asyncio
import logging
import secrets
import time
import uvicorn
from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from typing import Optional
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
import config
from services.rag_engine import RAGEngine
from services.map_tool import MapTool
from services.agent import ReceptionistAgent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger("receptionist")

limiter = Limiter(key_func=get_remote_address, default_limits=[config.RATE_LIMIT])

app = FastAPI(
    title="Receptionist Core Backend",
    description="Core Backend with RAG and Navigation Tools",
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

rag: RAGEngine = None
map_tool: MapTool = None
agent: ReceptionistAgent = None


def start_watcher(rag_engine: RAGEngine):
    """Background polling thread to watch for document changes and trigger reindex."""
    import threading

    def watch():
        doc_dir = config.DOCUMENTS_DIR
        # Initialise state from directory
        last_state = {}
        if doc_dir.exists():
            for f in doc_dir.iterdir():
                if f.is_file() and f.suffix in (".txt", ".pdf", ".md"):
                    last_state[f.name] = f.stat().st_mtime

        while True:
            time.sleep(5)
            try:
                if not doc_dir.exists():
                    continue
                current_state = {}
                for f in doc_dir.iterdir():
                    if f.is_file() and f.suffix in (".txt", ".pdf", ".md"):
                        current_state[f.name] = f.stat().st_mtime

                if current_state != last_state:
                    logger.info("[WATCHER] Document changes detected. Auto-reindexing...")
                    rag_engine.ingest_documents()
                    last_state = current_state
            except Exception as e:
                logger.error(f"[WATCHER] Directory scan failed: {e}")

    threading.Thread(target=watch, daemon=True).start()


@app.on_event("startup")
async def startup_event():
    global rag, map_tool, agent
    logger.info("[SERVER] Initialising services...")
    rag = RAGEngine()
    map_tool = MapTool()
    agent = ReceptionistAgent(rag_engine=rag, map_tool=map_tool)
    try:
        loop = asyncio.get_event_loop()
        new_chunks = await loop.run_in_executor(None, rag.ingest_documents)
        logger.info(f"[SERVER] Indexed {new_chunks} new chunks on startup.")
        # Start file watcher thread
        start_watcher(rag)
    except Exception as e:
        # log warning but don't crash startup so we can use existing cache
        logger.warning(f"[SERVER] Document ingestion warning on startup: {e}")


@app.on_event("shutdown")
async def shutdown_event():
    logger.info("[SERVER] Shutting down. Releasing resources...")
    if rag is not None:
        rag.cleanup()


async def verify_api_key(request: Request):
    if not config.API_KEY:
        return
    client_key = request.headers.get("X-API-Key", "")
    if not secrets.compare_digest(client_key, config.API_KEY):
        logger.warning(
            f"[AUTH] Rejected request from {request.client.host} — bad or missing API key."
        )
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


class QueryRequest(BaseModel):
    text_query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="User query text. Maximum 2 000 characters.",
    )
    bot_lat: Optional[float] = Field(
        default=None, ge=-90.0, le=90.0, description="Latitude of the kiosk."
    )
    bot_lon: Optional[float] = Field(
        default=None, ge=-180.0, le=180.0, description="Longitude of the kiosk."
    )

    @field_validator("text_query")
    @classmethod
    def strip_control_characters(cls, v: str) -> str:
        # strip control chars
        cleaned = "".join(ch for ch in v if ch >= " " or ch in "\t\n\r")
        return cleaned.strip()


class QueryResponse(BaseModel):
    response: str
    route_meta: Optional[dict] = None


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start) * 1000
    logger.info(
        f'[ACCESS] {request.client.host} "{request.method} {request.url.path}" '
        f'{response.status_code} {duration_ms:.1f}ms'
    )
    return response


@app.get("/health", tags=["ops"])
async def health_check():
    rag_ready = rag is not None
    return {
        "status": "ok" if rag_ready else "degraded",
        "rag_ready": rag_ready,
        "map_provider": config.MAP_PROVIDER,
        "rate_limit": config.RATE_LIMIT,
    }


@app.post("/query", response_model=QueryResponse, dependencies=[Depends(verify_api_key)])
@limiter.limit(config.RATE_LIMIT)
async def handle_query(request: Request, payload: QueryRequest):
    lat = payload.bot_lat if payload.bot_lat is not None else config.DEFAULT_BOT_LAT
    lon = payload.bot_lon if payload.bot_lon is not None else config.DEFAULT_BOT_LON

    try:
        loop = asyncio.get_event_loop()
        result = await asyncio.wait_for(
            loop.run_in_executor(
                None,
                lambda: agent.query(
                    user_query=payload.text_query,
                    bot_lat=lat,
                    bot_lon=lon,
                ),
            ),
            timeout=config.QUERY_TIMEOUT_S,
        )
        return QueryResponse(
            response=result["response"],
            route_meta=result["route_meta"],
        )
    except asyncio.TimeoutError:
        logger.error(f"[SERVER] Query timed out after {config.QUERY_TIMEOUT_S}s.")
        raise HTTPException(
            status_code=504, detail=f"Agent timed out after {config.QUERY_TIMEOUT_S}s."
        )
    except Exception as e:
        logger.error(f"[SERVER] Error processing query: {e}")
        raise HTTPException(status_code=500, detail="Internal agent error.")


@app.post("/query_stream", dependencies=[Depends(verify_api_key)])
@limiter.limit(config.RATE_LIMIT)
async def handle_query_stream(request: Request, payload: QueryRequest):
    import json
    lat = payload.bot_lat if payload.bot_lat is not None else config.DEFAULT_BOT_LAT
    lon = payload.bot_lon if payload.bot_lon is not None else config.DEFAULT_BOT_LON

    async def event_generator():
        import queue
        import threading
        
        q = queue.Queue(maxsize=50)
        
        def run_agent():
            try:
                for chunk in agent.query_stream(user_query=payload.text_query, bot_lat=lat, bot_lon=lon):
                    q.put(chunk)
                q.put(None)
            except Exception as e:
                q.put(e)

        threading.Thread(target=run_agent, daemon=True).start()

        loop = asyncio.get_event_loop()
        while True:
            chunk = await loop.run_in_executor(None, q.get)
            if chunk is None:
                break
            if isinstance(chunk, Exception):
                logger.error(f"[SERVER] Error in streaming agent query: {chunk}")
                yield json.dumps({"type": "error", "message": "Internal agent error"}) + "\n"
                break
            yield json.dumps(chunk) + "\n"

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")


@app.post("/reindex", dependencies=[Depends(verify_api_key)])
@limiter.limit("5/minute")
async def trigger_reindex(request: Request):
    try:
        loop = asyncio.get_event_loop()
        new_chunks = await loop.run_in_executor(None, rag.ingest_documents)
        logger.info(f"[SERVER] Manual reindex complete. {new_chunks} new chunks.")
        return {
            "status": "success",
            "message": f"Ingestion complete. Indexed {new_chunks} new document chunks.",
        }
    except Exception as e:
        logger.error(f"[SERVER] Reindex error: {e}")
        raise HTTPException(status_code=500, detail="Reindex failed.")


if __name__ == "__main__":
    logger.info(f"[SERVER] Starting API server on {config.HOST}:{config.PORT}...")
    uvicorn.run("main:app", host=config.HOST, port=config.PORT, reload=False)
