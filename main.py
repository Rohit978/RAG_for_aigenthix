import asyncio
import base64
import io
import logging
import os
import secrets
import threading
import time
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Depends, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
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

app = FastAPI(title="Receptionist Core Backend", description="Core Backend with RAG and Navigation Tools")

_raw_origins = os.environ.get("ALLOWED_ORIGINS", "*")
_allow_all = _raw_origins.strip() == "*"
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if _allow_all else [o.strip() for o in _raw_origins.split(",")],
    allow_credentials=not _allow_all,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

rag: RAGEngine = None
map_tool: MapTool = None
agent: ReceptionistAgent = None

_voice_lock = threading.Lock()
_asr_engine = None
_tts_engine = None


def _get_voice_engines():
    global _asr_engine, _tts_engine
    if not config.VOICE_ENABLED:
        raise RuntimeError("Voice pipeline is disabled (VOICE_ENABLED=false).")
    if _asr_engine is not None and _tts_engine is not None:
        return _asr_engine, _tts_engine
    with _voice_lock:
        if _asr_engine is None:
            from services.asr import ASREngine
            _asr_engine = ASREngine(model_size=config.WHISPER_MODEL)
        if _tts_engine is None:
            from services.tts import TTSEngine
            _tts_engine = TTSEngine()
    return _asr_engine, _tts_engine


def _load_audio_bytes(raw, target_sr=16000):
    import numpy as np
    import soundfile as sf
    import io as _io

    data, sr = sf.read(_io.BytesIO(raw), dtype="float32", always_2d=False)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if sr != target_sr:
        from scipy.signal import resample_poly
        import math
        gcd = math.gcd(target_sr, sr)
        data = resample_poly(data, target_sr // gcd, sr // gcd)
    return data.astype(np.float32)


def start_watcher(rag_engine):
    import threading

    def watch():
        doc_dir = config.DOCUMENTS_DIR
        last_state = {}
        if doc_dir.exists():
            for f in doc_dir.iterdir():
                if f.is_file() and f.suffix in (".txt", ".pdf", ".md", ".json"):
                    last_state[f.name] = f.stat().st_mtime

        while True:
            time.sleep(5)
            try:
                if not doc_dir.exists():
                    continue
                cur = {f.name: f.stat().st_mtime for f in doc_dir.iterdir() if f.is_file() and f.suffix in (".txt", ".pdf", ".md", ".json")}
                if cur != last_state:
                    logger.info("docs changed, auto reindexing...")
                    rag_engine.ingest_documents()
                    last_state = cur
            except Exception as e:
                logger.error(f"watcher scan failed: {e}")

    threading.Thread(target=watch, daemon=True).start()


@app.on_event("startup")
async def startup_event():
    global rag, map_tool, agent
    rag = RAGEngine()
    map_tool = MapTool()
    agent = ReceptionistAgent(rag_engine=rag, map_tool=map_tool)
    try:
        loop = asyncio.get_event_loop()
        new_chunks = await loop.run_in_executor(None, rag.ingest_documents)
        logger.info(f"indexed {new_chunks} new chunks on startup")
        start_watcher(rag)
    except Exception as e:
        logger.warning(f"startup ingestion warning: {e}")


@app.on_event("shutdown")
async def shutdown_event():
    if rag is not None:
        rag.cleanup()


async def verify_api_key(request: Request):
    if not config.API_KEY:
        return
    client_key = request.headers.get("X-API-Key", "")
    if not secrets.compare_digest(client_key, config.API_KEY):
        logger.warning(f"[AUTH] bad key from {request.client.host}")
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


class QueryRequest(BaseModel):
    text_query: str = Field(..., min_length=1, max_length=2000)
    bot_lat: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    bot_lon: Optional[float] = Field(default=None, ge=-180.0, le=180.0)

    @field_validator("text_query")
    @classmethod
    def strip_control_characters(cls, v):
        return "".join(ch for ch in v if ch >= " " or ch in "\t\n\r").strip()


class QueryResponse(BaseModel):
    response: str
    route_meta: Optional[dict] = None


@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    logger.info(f'[ACCESS] {request.client.host} "{request.method} {request.url.path}" {response.status_code} {ms:.1f}ms')
    return response


@app.get("/health", tags=["ops"])
async def health_check():
    return {
        "status": "ok" if rag else "degraded",
        "rag_ready": bool(rag),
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
            loop.run_in_executor(None, lambda: agent.query(user_query=payload.text_query, bot_lat=lat, bot_lon=lon)),
            timeout=config.QUERY_TIMEOUT_S,
        )
        return QueryResponse(response=result["response"], route_meta=result["route_meta"])
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail=f"Agent timed out after {config.QUERY_TIMEOUT_S}s.")
    except Exception as e:
        logger.error(f"error processing query: {e}")
        raise HTTPException(status_code=500, detail="Internal agent error.")


@app.post("/query_stream", dependencies=[Depends(verify_api_key)])
@limiter.limit(config.RATE_LIMIT)
async def handle_query_stream(request: Request, payload: QueryRequest):
    import json
    lat = payload.bot_lat if payload.bot_lat is not None else config.DEFAULT_BOT_LAT
    lon = payload.bot_lon if payload.bot_lon is not None else config.DEFAULT_BOT_LON

    async def event_generator():
        import queue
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
                logger.error(f"streaming agent error: {chunk}")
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
        return {"status": "success", "message": f"Ingestion complete. Indexed {new_chunks} new document chunks."}
    except Exception as e:
        logger.error(f"reindex error: {e}")
        raise HTTPException(status_code=500, detail="Reindex failed.")


class SynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)


def _voice_unavailable():
    raise HTTPException(status_code=503, detail="Voice pipeline is disabled on this server (VOICE_ENABLED=false).")


@app.post("/voice/transcribe", tags=["voice"], dependencies=[Depends(verify_api_key)])
@limiter.limit(config.RATE_LIMIT)
async def voice_transcribe(request: Request, audio: UploadFile = File(...), denoise: bool = Form(True)):
    if not config.VOICE_ENABLED:
        _voice_unavailable()
    try:
        asr, _ = await asyncio.get_event_loop().run_in_executor(None, _get_voice_engines)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"[VOICE] engine init error: {e}")
        raise HTTPException(status_code=500, detail="Failed to initialise voice engine.")

    raw = await audio.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio file.")

    try:
        def _transcribe():
            import numpy as np
            audio_np = _load_audio_bytes(raw)
            if denoise:
                from services.noise_cancellation import cancel_noise
                from services.asr import SAMPLE_RATE
                audio_np = cancel_noise(audio_np, sample_rate=SAMPLE_RATE, prop_decrease=config.NC_PROP_DECREASE, n_std_thresh=config.NC_N_STD_THRESH, stationary=config.NC_STATIONARY)
            return asr.transcribe_array(audio_np)

        transcript = await asyncio.wait_for(
            asyncio.get_event_loop().run_in_executor(None, _transcribe),
            timeout=config.QUERY_TIMEOUT_S,
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Transcription timed out.")
    except Exception as e:
        logger.error(f"[VOICE] transcription error: {e}")
        raise HTTPException(status_code=500, detail="Transcription failed.")

    return {"transcript": transcript}


@app.post("/voice/synthesize", tags=["voice"], dependencies=[Depends(verify_api_key)])
@limiter.limit(config.RATE_LIMIT)
async def voice_synthesize(request: Request, payload: SynthesizeRequest):
    if not config.VOICE_ENABLED:
        _voice_unavailable()
    try:
        _, tts = await asyncio.get_event_loop().run_in_executor(None, _get_voice_engines)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"[VOICE] engine init error: {e}")
        raise HTTPException(status_code=500, detail="Failed to initialise voice engine.")

    try:
        wav_bytes = await asyncio.wait_for(
            asyncio.get_event_loop().run_in_executor(None, lambda: tts.synthesise_to_bytes(payload.text)),
            timeout=config.QUERY_TIMEOUT_S,
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Speech synthesis timed out.")
    except Exception as e:
        logger.error(f"[VOICE] TTS error: {e}")
        raise HTTPException(status_code=500, detail="Speech synthesis failed.")

    return Response(content=wav_bytes, media_type="audio/wav")


@app.post("/voice/query", tags=["voice"], dependencies=[Depends(verify_api_key)])
@limiter.limit(config.RATE_LIMIT)
async def voice_query(
    request: Request,
    audio: UploadFile = File(...),
    bot_lat: Optional[float] = Form(None, ge=-90.0, le=90.0),
    bot_lon: Optional[float] = Form(None, ge=-180.0, le=180.0),
    denoise: bool = Form(True),
    return_audio: bool = Form(True),
):
    if not config.VOICE_ENABLED:
        _voice_unavailable()
    try:
        asr, tts = await asyncio.get_event_loop().run_in_executor(None, _get_voice_engines)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"[VOICE] engine init error: {e}")
        raise HTTPException(status_code=500, detail="Failed to initialise voice engine.")

    raw = await audio.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio file.")

    lat = bot_lat if bot_lat is not None else config.DEFAULT_BOT_LAT
    lon = bot_lon if bot_lon is not None else config.DEFAULT_BOT_LON

    try:
        def _pipeline():
            import numpy as np
            audio_np = _load_audio_bytes(raw)
            if denoise:
                from services.noise_cancellation import cancel_noise
                from services.asr import SAMPLE_RATE
                audio_np = cancel_noise(audio_np, sample_rate=SAMPLE_RATE, prop_decrease=config.NC_PROP_DECREASE, n_std_thresh=config.NC_N_STD_THRESH, stationary=config.NC_STATIONARY)

            transcript = asr.transcribe_array(audio_np)
            if not transcript:
                return {"transcript": "", "response": "", "route_meta": None, "wav": None}

            result = agent.query(user_query=transcript, bot_lat=lat, bot_lon=lon)
            wav = tts.synthesise_to_bytes(result["response"]) if return_audio and result.get("response") else None
            return {"transcript": transcript, "response": result.get("response", ""), "route_meta": result.get("route_meta"), "wav": wav}

        result = await asyncio.wait_for(
            asyncio.get_event_loop().run_in_executor(None, _pipeline),
            timeout=config.QUERY_TIMEOUT_S * 2,
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail=f"Voice pipeline timed out after {config.QUERY_TIMEOUT_S * 2}s.")
    except Exception as e:
        logger.error(f"[VOICE] pipeline error: {e}")
        raise HTTPException(status_code=500, detail="Voice pipeline error.")

    out = {"transcript": result["transcript"], "response": result["response"], "route_meta": result["route_meta"]}
    if return_audio and result["wav"] is not None:
        out["audio_b64"] = base64.b64encode(result["wav"]).decode()
    return out


if __name__ == "__main__":
    uvicorn.run("main:app", host=config.HOST, port=config.PORT, reload=False)
