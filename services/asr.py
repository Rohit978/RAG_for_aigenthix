"""
asr.py — Automatic Speech Recognition (ASR) using OpenAI Whisper (local, open-source).

Live streaming:  PyAudio captures audio from the microphone in fixed-size
                 frames (30 ms, sized for webrtcvad). Frames are buffered
                 until voice-activity endpointing detects the end of an
                 utterance, then the buffer is transcribed with Whisper.

Echo prevention: The capture thread NEVER stops reading the microphone
                 (PyAudio buffers overflow / drift if you stop reading), but
                 it only pushes frames into the transcription queue while
                 `_muted` is clear. The pipeline mutes the mic while the
                 assistant is speaking so Whisper never sees its own voice.

                 The same capture thread also keeps a live "is anyone
                 talking right now" signal (`speech_detected()`) even while
                 muted — this is what powers barge-in detection during TTS
                 playback, without needing a second audio stream.

No paid APIs — Whisper runs entirely on local hardware (CPU or GPU).
"""

import logging
import queue
import threading
import time
import config

import numpy as np

try:
    import webrtcvad
    _HAS_WEBRTC_VAD = True
except ImportError:  # optional dependency — degrade gracefully
    _HAS_WEBRTC_VAD = False

logger = logging.getLogger("receptionist.asr")

# ── Tunable constants ──────────────────────────────────────────────────────────
SAMPLE_RATE = 16000                 # Whisper expects 16 kHz

CHANNELS = 1

# webrtcvad only accepts 10/20/30 ms frames at 16 kHz mono 16-bit PCM.
# 30 ms gives the best speech/non-speech discrimination of the three options.
VAD_FRAME_MS = 30
CHUNK_FRAMES = int(SAMPLE_RATE * VAD_FRAME_MS / 1000)   # 480 samples/frame
VAD_AGGRESSIVENESS = 2              # 0 (permissive) .. 3 (aggressive filtering)

# RMS fallback (used only if webrtcvad isn't installed)
SILENCE_THRESHOLD = 300

SILENCE_DURATION = 0.6              # seconds of trailing silence that end an utterance
MAX_RECORD_SECS = 8                 # hard cap on a single utterance
MIN_UTTERANCE_SECS = 0.35           # discard captures shorter than this (pops/clicks/echo tail)
MIN_TRANSCRIPT_CHARS = 2            # discard near-empty transcripts

# Barge-in: how "loud + sustained" mic input must be, while the assistant is
# speaking, before we treat it as the user interrupting rather than speaker
# bleed/room echo picked up by the mic. NOTE: this is a heuristic, not true
# acoustic echo cancellation (AEC) — there is no AEC stage in this stack, so
# tune these for your room/speaker/mic combo, and prefer a headset for
# reliable barge-in in production.
BARGE_IN_RMS_THRESHOLD = 1800
BARGE_IN_MIN_FRAMES = 8             # ~240 ms of sustained loud speech at 30 ms/frame

# Whisper on short/silent clips tends to hallucinate a small set of stock
# phrases. Filter them out rather than sending them to the RAG backend.
_HALLUCINATION_PHRASES = {
    "you", "thank you.", "thank you", "thanks for watching.",
    "thanks for watching", "bye.", "bye", "bye-bye.", "the end.",
    "the end", "...", ".", "",
}


class ASREngine:
    """
    Streams audio from the microphone and transcribes speech using Whisper.

    Usage
    -----
    asr = ASREngine(model_size="base")
    asr.start()
    asr.unmute()

    audio_np, text = asr.listen_raw(denoise_fn=my_denoise_fn)

    asr.stop()
    """

    def __init__(self, model_size: str = "base", vad_aggressiveness: int = VAD_AGGRESSIVENESS):
        self.model_size = model_size
        self._local_model = None
        logger.info("[ASR] ASR initialised .")

        self._pa = None
        self._stream = None
        self._audio_queue: "queue.Queue[bytes]" = queue.Queue()
        self._running = False
        self._capture_thread = None

        # Mic gating — muted while the assistant is speaking to prevent
        # Whisper from ever transcribing the assistant's own TTS output.
        # Starts muted; the pipeline explicitly unmutes when it wants input.
        self._muted = threading.Event()
        self._muted.set()

        # Barge-in signal, updated continuously by the capture thread
        # regardless of mute state.
        self._consec_speech_frames = 0

        if _HAS_WEBRTC_VAD:
            self._vad = webrtcvad.Vad(vad_aggressiveness)
        else:
            self._vad = None
            logger.warning(
                "[ASR] webrtcvad not installed; falling back to RMS-based VAD. "
                "Install with `pip install webrtcvad` for more reliable endpointing "
                "and barge-in detection."
            )

    # ── Mic gating (echo prevention) ────────────────────────────────────────────

    def mute(self):
        """Stop feeding captured audio into the transcription queue."""
        self._muted.set()

    def unmute(self):
        """Resume feeding captured audio into the transcription queue."""
        self._muted.clear()

    @property
    def is_muted(self) -> bool:
        return self._muted.is_set()

    def flush_buffer(self):
        """
        Drop any frames sitting in the queue. Call this after unmuting (to
        discard stale frames queued before the mute took effect) and right
        before starting a new listen() so a fresh utterance starts clean.
        """
        drained = 0
        while True:
            try:
                self._audio_queue.get_nowait()
                drained += 1
            except queue.Empty:
                break
        if drained:
            logger.debug(f"[ASR] Flushed {drained} stale audio chunk(s) from buffer.")

    # ── Barge-in signal ──────────────────────────────────────────────────────────

    def speech_detected(self, min_consecutive_frames: int = BARGE_IN_MIN_FRAMES) -> bool:
        """
        True if sustained, loud, speech-like energy was *just* seen on the
        mic — including while muted. Used by the pipeline to detect the user
        talking over the assistant (barge-in) during TTS playback.
        """
        return self._consec_speech_frames >= min_consecutive_frames

    # ── Public API ─────────────────────────────────────────────────────────────

    def start(self):
        """Open the microphone stream and begin background capture."""
        if self._running:
            return
        self._running = True
        import pyaudio
        if self._pa is None:
            self._pa = pyaudio.PyAudio()
        self._stream = self._pa.open(
            format=pyaudio.paInt16,
            channels=CHANNELS,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK_FRAMES,
        )
        self._capture_thread = threading.Thread(
            target=self._capture_loop, daemon=True, name="asr-capture"
        )
        self._capture_thread.start()
        logger.info("[ASR] Microphone capture started (muted).")

    def stop(self):
        """Stop microphone capture and release resources."""
        self._running = False
        if self._capture_thread:
            self._capture_thread.join(timeout=1.0)
        if self._stream:
            self._stream.stop_stream()
            self._stream.close()
            self._stream = None
        if self._pa is not None:
            self._pa.terminate()
            self._pa = None
        logger.info("[ASR] Microphone capture stopped.")

    def listen(self, denoise_fn=None, stop_event: threading.Event = None) -> str:
        """Convenience wrapper around listen_raw() that returns just the text."""
        _, transcript = self.listen_raw(denoise_fn=denoise_fn, stop_event=stop_event)
        return transcript

    def listen_raw(self, denoise_fn=None, stop_event: threading.Event = None):
        """
        Block until a complete utterance is captured (VAD-based endpointing),
        optionally denoise it, then transcribe with Whisper.

        Parameters
        ----------
        denoise_fn : callable(np.ndarray) -> np.ndarray, optional
            Applied to the float32 waveform before transcription.
        stop_event : threading.Event, optional
            If set while listening, returns immediately with (None, "").

        Returns
        -------
        (audio_np, transcript) : (np.ndarray | None, str)
        """
        frames = []
        pre_roll = []
        silent_chunks = 0
        speaking = False
        silence_chunks_needed = max(1, int(SILENCE_DURATION * 1000 / VAD_FRAME_MS))
        max_chunks = int(MAX_RECORD_SECS * 1000 / VAD_FRAME_MS)
        pre_roll_len = 6  # ~180 ms of pre-roll

        logger.info("[ASR] Listening for speech …")

        while True:
            if stop_event is not None and stop_event.is_set():
                return None, ""

            try:
                chunk = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                if speaking:
                    break  # queue dried up — assume utterance ended
                continue

            is_speech = self._is_speech(chunk)

            if is_speech:
                if not speaking:
                    speaking = True
                    frames.extend(pre_roll)
                    pre_roll.clear()
                frames.append(chunk)
                silent_chunks = 0
            elif speaking:
                frames.append(chunk)
                silent_chunks += 1
                if silent_chunks >= silence_chunks_needed:
                    break
            else:
                pre_roll.append(chunk)
                if len(pre_roll) > pre_roll_len:
                    pre_roll.pop(0)

            if len(frames) >= max_chunks:
                logger.warning("[ASR] Max recording length reached.")
                break

        if not frames or not speaking:
            return None, ""

        raw_pcm = b"".join(frames)
        if len(raw_pcm) % 2 != 0:
            raw_pcm = raw_pcm[:len(raw_pcm) - 1]
        duration_secs = len(raw_pcm) / 2 / SAMPLE_RATE
        if duration_secs < MIN_UTTERANCE_SECS:
            logger.debug(f"[ASR] Discarding {duration_secs:.2f}s capture (too short).")
            return None, ""

        audio_np = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0

        if denoise_fn is not None:
            audio_np = denoise_fn(audio_np)

        transcript = self._transcribe_array(audio_np)
        transcript = self._filter_transcript(transcript)
        return audio_np, transcript

    def transcribe_array(self, audio_np: np.ndarray) -> str:
        """
        Transcribe a pre-processed float32 numpy waveform with Whisper.
        Public wrapper for use by HTTP endpoints (e.g. /voice/transcribe).
        """
        transcript = self._transcribe_array(audio_np)
        return self._filter_transcript(transcript)

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _capture_loop(self):
        """
        Read raw PCM from the microphone continuously (never pause the
        stream itself — that causes buffer overruns/drift on most drivers).

        Always updates the barge-in signal. Only pushes to the transcription
        queue while unmuted, which is what actually prevents self-transcription.
        """
        while self._running:
            try:
                data = self._stream.read(CHUNK_FRAMES, exception_on_overflow=False)
            except Exception as exc:
                logger.error(f"[ASR] Capture error: {exc}")
                time.sleep(0.05)
                continue

            is_speech = self._is_speech(data)
            rms = self._rms(data)
            if is_speech and rms > BARGE_IN_RMS_THRESHOLD:
                self._consec_speech_frames += 1
            else:
                self._consec_speech_frames = 0

            if not self._muted.is_set():
                self._audio_queue.put(data)

    def _is_speech(self, chunk: bytes) -> bool:
        """VAD decision for a single frame. Prefers webrtcvad, falls back to RMS."""
        if self._vad is not None:
            try:
                return self._vad.is_speech(chunk, SAMPLE_RATE)
            except Exception:
                pass  # malformed frame length etc. — fall through to RMS
        return self._rms(chunk) > SILENCE_THRESHOLD

    @staticmethod
    def _rms(chunk: bytes) -> float:
        """Root-mean-square energy of a PCM int16 chunk."""
        if len(chunk) % 2 != 0:
            chunk = chunk[:len(chunk) - 1]
        arr = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
        if arr.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(arr ** 2)))

    def _get_local_model(self):
        """Get or load the local Whisper model lazily."""
        if self._local_model is None:
            import whisper
            logger.info(f"[ASR] Loading local Whisper model '{self.model_size}' (fallback) …")
            self._local_model = whisper.load_model(self.model_size)
            logger.info("[ASR] Local Whisper model loaded.")
        return self._local_model

    def _transcribe_array(self, audio_np: np.ndarray) -> str:
        """Transcribe a pre-processed float32 numpy waveform."""
        duration_s = len(audio_np) / SAMPLE_RATE
        logger.info(f"[ASR] Transcribing {duration_s:.1f}s of audio …")

        # Try OpenRouter API first if enabled
        if getattr(config, "VOICE_ONLINE_ENABLED", True) and getattr(config, "EMBEDDING_API_KEY", ""):
            try:
                logger.info("[ASR] Attempting transcription via OpenRouter API …")
                import base64
                import io
                import soundfile as sf
                import requests

                wav_io = io.BytesIO()
                sf.write(wav_io, audio_np, SAMPLE_RATE, format='WAV', subtype='PCM_16')
                wav_bytes = wav_io.getvalue()
                b64_audio = base64.b64encode(wav_bytes).decode('utf-8')

                headers = {
                    "Authorization": f"Bearer {config.EMBEDDING_API_KEY}",
                    "Content-Type": "application/json"
                }
                payload = {
                    "model": getattr(config, "OPENROUTER_ASR_MODEL", "openai/whisper-large-v3"),
                    "input_audio": {
                        "data": b64_audio,
                        "format": "wav"
                    }
                }
                response = requests.post(
                    "https://openrouter.ai/api/v1/audio/transcriptions",
                    headers=headers,
                    json=payload,
                    timeout=15
                )
                response.raise_for_status()
                res_data = response.json()
                text = res_data.get("text", "").strip()
                logger.info(f"[ASR] OpenRouter transcript: {text!r}")
                if text:
                    return text
            except Exception as exc:
                logger.warning(f"[ASR] OpenRouter transcription failed, falling back to local: {exc}")

        # Local fallback
        model = self._get_local_model()
        result = model.transcribe(audio_np, language="en", fp16=False)
        text = result.get("text", "").strip()
        logger.info(f"[ASR] Local Whisper transcript: {text!r}")
        return text

    @staticmethod
    def _filter_transcript(text: str) -> str:
        """Drop empty/too-short/known-hallucination transcripts."""
        cleaned = text.strip()
        if len(cleaned) < MIN_TRANSCRIPT_CHARS:
            return ""
        if cleaned.lower().strip(" .") in _HALLUCINATION_PHRASES:
            logger.debug(f"[ASR] Dropping likely hallucination: {cleaned!r}")
            return ""
        return cleaned
