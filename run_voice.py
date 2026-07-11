"""
run_voice.py — Standalone CLI entry point for the live-mic voice loop.

Usage:
    python run_voice.py

This script initialises the full RAG stack (RAGEngine, MapTool,
ReceptionistAgent) and then hands control to VoicePipeline, which runs a
continuous Mic → ASR → Agent → TTS loop until Ctrl+C.

Environment variables are loaded from .env automatically via config.py.
Voice-specific variables (WHISPER_MODEL, TTS_MODEL, etc.) can be set there.
"""

import asyncio
import logging
import sys

import config  # loads .env
from services.rag_engine import RAGEngine
from services.map_tool import MapTool
from services.agent import ReceptionistAgent
from services.voice_pipeline import VoicePipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("receptionist.run_voice")


async def _ingest(rag: RAGEngine):
    loop = asyncio.get_event_loop()
    new_chunks = await loop.run_in_executor(None, rag.ingest_documents)
    return new_chunks


def main():
    logger.info("[VOICE] Initialising RAG engine …")
    rag = RAGEngine()

    logger.info("[VOICE] Indexing documents …")
    try:
        new_chunks = asyncio.run(_ingest(rag))
        logger.info(f"[VOICE] Indexed {new_chunks} new chunks.")
    except Exception as exc:
        logger.warning(f"[VOICE] Document ingestion warning (using existing cache): {exc}")

    logger.info("[VOICE] Initialising MapTool …")
    map_tool = MapTool()

    logger.info("[VOICE] Initialising ReceptionistAgent …")
    agent = ReceptionistAgent(rag_engine=rag, map_tool=map_tool)

    logger.info("[VOICE] Starting VoicePipeline …")
    pipeline = VoicePipeline(
        agent=agent,
        bot_lat=config.DEFAULT_BOT_LAT,
        bot_lon=config.DEFAULT_BOT_LON,
        whisper_model=getattr(config, "WHISPER_MODEL", "base"),
    )
    pipeline.run()

    # Cleanup
    logger.info("[VOICE] Cleaning up RAG engine …")
    rag.cleanup()


if __name__ == "__main__":
    main()
