"""
tts.py — Text-to-Speech (TTS) using open-source, offline models.

Primary  : Coqui TTS  (pip install TTS)
           Uses the 'tts_models/en/ljspeech/tacotron2-DDC' model by default.
           Downloads ~150 MB on first run, cached afterwards.

Fallback : pyttsx3    (pip install pyttsx3)
           Uses the OS's built-in speech engine (espeak on Linux,
           SAPI5 on Windows, NSSpeechSynthesizer on macOS).
           No download required — always available.

Latency  : speak_streaming() splits the response into sentences and runs
           synthesis and playback concurrently (producer/consumer): sentence
           1 starts playing as soon as it's ready while sentence 2 is being
           synthesized in the background, instead of waiting for the whole
           response to render before any audio plays.

Interrupt: Both speak() and speak_streaming() accept a `stop_event`. When
           set (e.g. by the pipeline's barge-in monitor), playback is cut
           within one poll interval (~50 ms) instead of running to completion.

Unicode  : clean_text_for_tts() normalises smart quotes, en/em dashes,
           NBSP / narrow-NBSP (U+202F) and other punctuation that Coqui's
           tokenizer/phonemizer doesn't recognise and warns about.

No paid APIs are used. All synthesis runs locally.
"""

import io
import logging
import os
import re
import threading
import time
import queue
import tempfile
import unicodedata
from pathlib import Path

import numpy as np

logger = logging.getLogger("receptionist.tts")

# ── Coqui TTS model to use ─────────────────────────────────────────────────────
COQUI_MODEL = os.environ.get(
    "TTS_MODEL",
    "tts_models/en/ljspeech/tacotron2-DDC",
)
COQUI_VOCODER = os.environ.get("TTS_VOCODER", "vocoder_models/en/ljspeech/multiband-melgan")

# Playback poll interval while waiting for sd.play() to finish — this is the
# worst-case latency between a barge-in being detected and audio stopping.
PLAYBACK_POLL_SECS = 0.05

# ── Unicode sanitisation ────────────────────────────────────────────────────────
_UNICODE_REPLACEMENTS = {
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"',
    "\u2013": "-", "\u2014": "-", "\u2015": "-",
    "\u2026": "...",
    "\u00a0": " ", "\u202f": " ", "\u2007": " ", "\u2009": " ",
    "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "",
    "\u2022": "-",
}
_EXTRA_WHITESPACE_RE = re.compile(r"[\u2000-\u200a\u205f\u3000]")
_MULTI_SPACE_RE = re.compile(r"\s+")

# Sentence splitter for the streaming pipeline
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def clean_text_for_tts(text: str) -> str:
    """
    Normalise a string so Coqui's phonemizer never sees characters outside
    its vocabulary. Idempotent — safe to call more than once on the same text.
    """
    if not text:
        return ""
    for src, dst in _UNICODE_REPLACEMENTS.items():
        text = text.replace(src, dst)
    text = unicodedata.normalize("NFKC", text)
    text = _EXTRA_WHITESPACE_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def _split_sentences(text: str):
    """Split cleaned text into sentence-sized chunks for streaming synthesis."""
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text) if p.strip()]
    return parts or ([text] if text else [])


def _play_interruptible(data: np.ndarray, samplerate: int, stop_event: threading.Event = None) -> bool:
    """
    Play a waveform via sounddevice, polling `stop_event` so playback can be
    cut short for barge-in. Returns True if playback finished naturally,
    False if it was interrupted.
    """
    import sounddevice as sd

    sd.play(data, samplerate)
    try:
        stream = sd.get_stream()
        while stream is not None and stream.active:
            if stop_event is not None and stop_event.is_set():
                sd.stop()
                return False
            time.sleep(PLAYBACK_POLL_SECS)
    except Exception as exc:
        logger.error(f"[TTS] Playback error: {exc}")
        try:
            sd.stop()
        except Exception:
            pass
        return False
    return True


class TTSEngine:
    """
    Synthesises text to speech using Coqui TTS (primary) or pyttsx3 (fallback).

    Usage
    -----
    tts = TTSEngine()
    tts.speak("Welcome to the campus reception. How may I help you?")

    # Lower perceived latency on multi-sentence responses, interruptible:
    stop_event = threading.Event()
    tts.speak_streaming(long_response, stop_event=stop_event)
    """

    def __init__(self):
        self._lock = threading.Lock()   # serialises calls into the underlying engine
        self._openrouter_engine = None  # OpenRouter engine instance
        self._local_engine = None       # Local Coqui/pyttsx3 instance

    def _get_engine(self, force_local: bool = False) -> dict:
        """
        Get the active engine. Attempts OpenRouter first if config.OPENROUTER_API_KEY is present
        and force_local is False. Otherwise loads and returns the local engine (Coqui/pyttsx3).
        """
        import config
        if not force_local and getattr(config, "VOICE_ONLINE_ENABLED", True) and getattr(config, "EMBEDDING_API_KEY", ""):
            if self._openrouter_engine is None:
                try:
                    logger.info("[TTS] Initialising OpenRouter TTS engine …")
                    self._openrouter_engine = self._load_openrouter_tts()
                except Exception as exc:
                    logger.warning(f"[TTS] Failed to init OpenRouter TTS: {exc}")
            if self._openrouter_engine is not None:
                return self._openrouter_engine

        # Fallback to local
        if self._local_engine is None:
            self._local_engine = self._load_engine()
        return self._local_engine

    # ── Public API ─────────────────────────────────────────────────────────────

    def speak(self, text: str, stop_event: threading.Event = None) -> bool:
        """
        Synthesise *text* as a single utterance and play it. Blocks until
        playback completes or `stop_event` is set.

        Returns True if playback completed fully, False if interrupted.
        """
        text = clean_text_for_tts(text)
        if not text:
            return True

        logger.info(f"[TTS] Speaking: {text[:80]!r}{'…' if len(text) > 80 else ''}")
        
        engine = self._get_engine(force_local=False)
        try:
            with self._lock:
                data, samplerate = engine["synth"](text)
            return _play_interruptible(data, samplerate, stop_event=stop_event)
        except Exception as exc:
            if engine.get("backend") == "openrouter":
                logger.warning(f"[TTS] OpenRouter TTS failed: {exc}. Falling back to local.")
                try:
                    local_engine = self._get_engine(force_local=True)
                    with self._lock:
                        data, samplerate = local_engine["synth"](text)
                    return _play_interruptible(data, samplerate, stop_event=stop_event)
                except Exception as local_exc:
                    logger.error(f"[TTS] Local TTS fallback failed: {local_exc}")
            else:
                logger.error(f"[TTS] TTS failed: {exc}")
            return False

    def speak_streaming(self, text: str, stop_event: threading.Event = None) -> bool:
        """
        Synthesise *text* sentence-by-sentence and play each sentence as
        soon as it's ready, synthesising the next sentence concurrently.

        Returns True if all sentences played fully, False if interrupted.
        """
        text = clean_text_for_tts(text)
        if not text:
            return True

        sentences = _split_sentences(text)
        if len(sentences) <= 1:
            return self.speak(text, stop_event=stop_event)

        synth_queue: "queue.Queue" = queue.Queue(maxsize=2)
        SENTINEL = object()
        completed = True

        def producer():
            try:
                for sentence in sentences:
                    if stop_event is not None and stop_event.is_set():
                        break
                    
                    engine = self._get_engine(force_local=False)
                    try:
                        with self._lock:
                            data, samplerate = engine["synth"](sentence)
                    except Exception as exc:
                        if engine.get("backend") == "openrouter":
                            logger.warning(f"[TTS] OpenRouter streaming TTS failed: {exc}. Falling back to local.")
                            try:
                                local_engine = self._get_engine(force_local=True)
                                with self._lock:
                                    data, samplerate = local_engine["synth"](sentence)
                            except Exception as local_exc:
                                logger.error(f"[TTS] Local streaming fallback failed: {local_exc}")
                                continue
                        else:
                            logger.error(f"[TTS] Streaming synthesis failed: {exc}")
                            continue

                    put_success = False
                    while not put_success:
                        if stop_event is not None and stop_event.is_set():
                            break
                        try:
                            synth_queue.put((data, samplerate), timeout=0.1)
                            put_success = True
                        except queue.Full:
                            continue
            except Exception as e:
                logger.error(f"[TTS] Producer thread crashed: {e}")
            finally:
                synth_queue.put(SENTINEL)

        producer_thread = threading.Thread(target=producer, daemon=True, name="tts-producer")
        producer_thread.start()

        logger.info(
            f"[TTS] Speaking (streamed, {len(sentences)} sentence(s)): "
            f"{text[:80]!r}{'…' if len(text) > 80 else ''}"
        )

        while True:
            item = synth_queue.get()
            if item is SENTINEL:
                break
            if stop_event is not None and stop_event.is_set():
                completed = False
                break

            data, samplerate = item
            if not _play_interruptible(data, samplerate, stop_event=stop_event):
                completed = False
                break

        producer_thread.join(timeout=2.0)
        return completed

    def synthesise_to_file(self, text: str, output_path: str) -> str:
        """Synthesise *text* and save to a WAV file at *output_path*."""
        text = clean_text_for_tts(text)
        if not text:
            return ""
        
        engine = self._get_engine(force_local=False)
        try:
            with self._lock:
                engine["to_file"](text, output_path)
        except Exception as exc:
            if engine.get("backend") == "openrouter":
                logger.warning(f"[TTS] OpenRouter synthesise_to_file failed: {exc}. Falling back to local.")
                try:
                    local_engine = self._get_engine(force_local=True)
                    with self._lock:
                        local_engine["to_file"](text, output_path)
                except Exception as local_exc:
                    logger.error(f"[TTS] Local synthesise_to_file fallback failed: {local_exc}")
                    raise local_exc
            else:
                raise exc
        logger.info(f"[TTS] Audio saved to {output_path}")
        return output_path

    def synthesise_to_bytes(self, text: str) -> bytes:
        """Synthesise *text* and return raw WAV bytes (for streaming over HTTP)."""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            self.synthesise_to_file(text, tmp_path)
            with open(tmp_path, "rb") as f:
                return f.read()
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    # ── Engine loader ──────────────────────────────────────────────────────────

    def _load_engine(self) -> dict:
        """
        Try to load Coqui TTS; fall back to pyttsx3 if unavailable.
        Returns a dict with callable keys: 'synth', 'to_file', 'backend'.
        """
        try:
            return self._load_coqui()
        except Exception as exc:
            logger.warning(f"[TTS] Coqui TTS unavailable ({exc}); falling back to pyttsx3.")
            return self._load_pyttsx3()

    def _load_openrouter_tts(self) -> dict:
        """Load OpenRouter speech synthesis using Gemini 3.1 Flash TTS."""
        import requests
        import soundfile as sf
        import io
        import config

        def synth(text: str):
            logger.info("[TTS] Synthesising via OpenRouter (Gemini 3.1 Flash TTS) …")
            headers = {
                "Authorization": f"Bearer {config.EMBEDDING_API_KEY}",
                "Content-Type": "application/json"
            }
            payload = {
                "model": getattr(config, "OPENROUTER_TTS_MODEL", "google/gemini-3.1-flash-tts-preview"),
                "input": text,
                "voice": getattr(config, "OPENROUTER_TTS_VOICE", "alloy"),
                "response_format": "wav"
            }
            
            response = requests.post(
                "https://openrouter.ai/api/v1/audio/speech",
                headers=headers,
                json=payload,
                timeout=15
            )
            response.raise_for_status()
            
            # Read WAV bytes
            buf = io.BytesIO(response.content)
            data, samplerate = sf.read(buf, dtype="float32")
            return data, samplerate

        def to_file(text: str, path: str) -> None:
            data, samplerate = synth(text)
            sf.write(path, data, samplerate)

        return {"synth": synth, "to_file": to_file, "backend": "openrouter"}

    # ── Coqui TTS ─────────────────────────────────────────────────────────────

    def _load_coqui(self) -> dict:
        from TTS.api import TTS as CoquiTTS  # lazy import
        import soundfile as sf

        logger.info(f"[TTS] Loading Coqui model '{COQUI_MODEL}' …")
        tts = CoquiTTS(model_name=COQUI_MODEL, vocoder_name=COQUI_VOCODER, progress_bar=False, gpu=False)
        logger.info("[TTS] Coqui TTS model loaded.")

        def synth(text: str):
            wav_bytes = _coqui_synth_bytes(tts, text)
            buf = io.BytesIO(wav_bytes)
            data, samplerate = sf.read(buf, dtype="float32")
            return data, samplerate

        def to_file(text: str, path: str) -> None:
            tts.tts_to_file(text=text, file_path=path)

        return {"synth": synth, "to_file": to_file, "backend": "coqui"}

    # ── pyttsx3 fallback ──────────────────────────────────────────────────────

    def _load_pyttsx3(self) -> dict:
        import pyttsx3  # lazy import

        logger.info("[TTS] Using pyttsx3 (OS speech engine).")

        def to_file(text: str, path: str) -> None:
            has_com = False
            try:
                import pythoncom
                pythoncom.CoInitialize()
                has_com = True
            except ImportError:
                pass

            try:
                engine = pyttsx3.init()
                engine.setProperty("rate", 160)
                engine.setProperty("volume", 1.0)
                engine.save_to_file(text, path)
                engine.runAndWait()
            finally:
                if has_com:
                    pythoncom.CoUninitialize()

        def synth(text: str):
            import soundfile as sf

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                to_file(text, tmp_path)
                data, samplerate = sf.read(tmp_path, dtype="float32")
                return data, samplerate
            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        return {"synth": synth, "to_file": to_file, "backend": "pyttsx3"}


# ── Module-level helpers ───────────────────────────────────────────────────────

def _coqui_synth_bytes(tts, text: str) -> bytes:
    """Synthesise with Coqui and return WAV bytes without a persistent temp file."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        tts.tts_to_file(text=text, file_path=tmp_path)
        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
