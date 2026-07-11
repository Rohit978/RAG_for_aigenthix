"""
voice_pipeline.py — Live-streaming Voice Pipeline for the AI Receptionist.

Conversation state machine (runs in a continuous loop):
────────────────────────────────────────────────────────
  LISTENING   mic unmuted, buffer flushed, VAD-endpointed capture → Whisper
  PROCESSING  transcript sent directly to ReceptionistAgent (no HTTP hop)
  SPEAKING    response streamed to Coqui TTS sentence-by-sentence and played;
              mic stays muted; a barge-in monitor watches for the user
              talking over the assistant and can cut playback short
  (flush)     mic settles + buffer is flushed to drop TTS tail-echo
              before returning to LISTENING

Design note:
  Unlike the standalone voice_rag_pipeline/, this class calls agent.query()
  directly rather than POSTing to localhost:8000/query. This removes the
  HTTP round-trip and the requirement for the server to be running separately.
  The HTTP server (main.py) remains independent and exposes /voice/transcribe
  and /voice/synthesize for browser/hardware clients that can't run Python.
"""

import logging
import threading
import time
from enum import Enum, auto

import numpy as np
import config
from services.asr import ASREngine, SAMPLE_RATE
from services.noise_cancellation import cancel_noise
from services.tts import TTSEngine

logger = logging.getLogger("receptionist.voice_pipeline")

# ── Config (overridable via env / config.py) ───────────────────────────────────
BARGE_IN_ENABLED     = True
BARGE_IN_POLL_SECS   = 0.03     # how often the monitor thread checks for barge-in
POST_TTS_SETTLE_SECS = 0.35     # let room/speaker echo decay before flushing + listening


class ConversationState(Enum):
    LISTENING   = auto()
    PROCESSING  = auto()
    SPEAKING    = auto()


class VoicePipeline:
    """
    Coordinates the full live-streaming voice loop:
      Mic → VAD → ASR → ReceptionistAgent → streamed TTS → speaker

    Parameters
    ----------
    agent : ReceptionistAgent
        An already-initialised agent. The pipeline calls agent.query() directly,
        bypassing the HTTP server entirely.
    bot_lat : float, optional
        Latitude passed to the agent for routing queries.
    bot_lon : float, optional
        Longitude passed to the agent for routing queries.
    whisper_model : str, optional
        Whisper model size ('tiny' | 'base' | 'small' | 'medium' | 'large').
    """

    def __init__(
        self,
        agent,
        bot_lat: float = None,
        bot_lon: float = None,
        whisper_model: str = None,
    ):
        self._agent   = agent
        self._bot_lat = bot_lat if bot_lat is not None else config.DEFAULT_BOT_LAT
        self._bot_lon = bot_lon if bot_lon is not None else config.DEFAULT_BOT_LON

        model_size = whisper_model or getattr(config, "WHISPER_MODEL", "base")
        logger.info("[PIPELINE] Initialising ASR engine …")
        self.asr = ASREngine(model_size=model_size)

        logger.info("[PIPELINE] Initialising TTS engine …")
        self.tts = TTSEngine()

        self.state = ConversationState.LISTENING
        logger.info("[PIPELINE] Voice pipeline ready.")

    def run(self):
        """Start the pipeline loop. Blocks until Ctrl+C."""
        self.asr.start()
        logger.info("[PIPELINE] Listening. Press Ctrl+C to quit.")

        self._speak_and_settle(
            "Hello! I am your campus receptionist. How may I help you today?"
        )

        try:
            while True:
                self._handle_one_turn()
        except KeyboardInterrupt:
            logger.info("[PIPELINE] Interrupted by user.")
        finally:
            self.asr.stop()
            logger.info("[PIPELINE] Shut down cleanly.")

    # ── Private: one listen → respond cycle ────────────────────────────────────

    def _handle_one_turn(self):
        # ── LISTENING ────────────────────────────────────────────────────────
        self.state = ConversationState.LISTENING
        self.asr.flush_buffer()   # drop anything stale before a fresh utterance
        self.asr.unmute()

        logger.info("[PIPELINE] ── Waiting for user speech …")
        _, transcript = self.asr.listen_raw(denoise_fn=self._denoise)

        # Mute immediately once we're done listening — nothing more should be
        # queued for Whisper until we explicitly want input again.
        self.asr.mute()

        if not transcript:
            logger.info("[PIPELINE] No speech / discarded short transcript; re-listening.")
            return

        logger.info(f"[PIPELINE] Heard: {transcript!r}")

        # ── PROCESSING ───────────────────────────────────────────────────────
        self.state = ConversationState.PROCESSING
        response_text = self._query_agent(transcript)
        if not response_text:
            response_text = "I'm sorry, I couldn't process that request right now."

        logger.info(f"[PIPELINE] Responding: {response_text[:120]!r}…")

        # ── SPEAKING (with barge-in) ─────────────────────────────────────────
        self._speak_and_settle(response_text)

    def _speak_and_settle(self, text: str):
        """
        Speak *text* with streamed synthesis and a live barge-in monitor,
        then leave the mic muted for a short settle period and flush any
        tail-echo before the caller resumes listening.
        """
        self.state = ConversationState.SPEAKING
        self.asr.mute()  # belt-and-braces: never listen while we're talking

        stop_event = threading.Event()
        monitor_thread = None
        if BARGE_IN_ENABLED:
            monitor_thread = threading.Thread(
                target=self._barge_in_monitor, args=(stop_event,),
                daemon=True, name="barge-in-monitor",
            )
            monitor_thread.start()

        completed = self.tts.speak_streaming(text, stop_event=stop_event)

        stop_event.set()  # make sure the monitor thread exits even if unused
        if monitor_thread is not None:
            monitor_thread.join(timeout=1.0)

        if not completed:
            logger.info("[PIPELINE] Playback interrupted by user (barge-in detected).")

        self.asr.mute()
        # Only sleep and settle if TTS completed naturally. If barge-in occurred,
        # the user is actively speaking — unmute immediately to capture the rest.
        if completed:
            time.sleep(POST_TTS_SETTLE_SECS)
        self.asr.flush_buffer()

    def _barge_in_monitor(self, stop_event: threading.Event):
        """
        Runs only while the assistant is speaking. Polls the ASR engine's
        continuously-updated speech signal and requests playback stop as soon
        as sustained, loud speech is detected on the mic.
        """
        while not stop_event.is_set():
            if self.asr.speech_detected():
                logger.info("[PIPELINE] Barge-in: sustained speech detected during playback.")
                stop_event.set()
                break
            time.sleep(BARGE_IN_POLL_SECS)

    def _denoise(self, audio_np: np.ndarray) -> np.ndarray:
        """Spectral-gate denoise, injected into ASREngine.listen_raw()."""
        logger.info("[PIPELINE] Applying spectral-gate noise cancellation …")
        return cancel_noise(
            audio_np,
            sample_rate=SAMPLE_RATE,
            prop_decrease=getattr(config, "NC_PROP_DECREASE", 1.0),
            n_std_thresh=getattr(config, "NC_N_STD_THRESH", 1.5),
            stationary=getattr(config, "NC_STATIONARY", True),
        )

    def _query_agent(self, text: str) -> str:
        """
        Call the ReceptionistAgent directly (no HTTP).
        Returns the plain-text response string.
        """
        try:
            result = self._agent.query(
                user_query=text,
                bot_lat=self._bot_lat,
                bot_lon=self._bot_lon,
            )
            return result.get("response", "")
        except Exception as exc:
            logger.error(f"[PIPELINE] Agent query error: {exc}")
            return ""
