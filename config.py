import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
PLACES_JSON_PATH = DATA_DIR / "places.json"
EMBEDDING_CACHE_PATH = DATA_DIR / "embedding_cache.json"
MATRIX_CACHE_PATH = DATA_DIR / "vectors_matrix.npy"
CHUNKS_CACHE_PATH = DATA_DIR / "chunks_list.json"
SOURCE_MANIFEST_PATH = DATA_DIR / "source_manifest.json"
CHROMA_DB_PATH = DATA_DIR / "chroma_db"
ENV_PATH = BASE_DIR / ".env"


def load_env(env_file):
    if not env_file.exists():
        return
    try:
        with open(env_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, val = line.split("=", 1)
                    os.environ[key.strip()] = val.strip()
    except Exception as e:
        print(f"[CONFIG] warning: failed to parse .env: {e}")

load_env(ENV_PATH)

DATA_DIR.mkdir(exist_ok=True)
DOCUMENTS_DIR.mkdir(exist_ok=True)

OPENROUTER_API_KEY_RAW = os.environ.get("OPENROUTER_API_KEY", "")

EMBEDDING_API_KEY = OPENROUTER_API_KEY_RAW
OPENROUTER_EMBEDDING_URL = "https://openrouter.ai/api/v1/embeddings"
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "nvidia/llama-nemotron-embed-vl-1b-v2:free")

OPENROUTER_API_KEY = OPENROUTER_API_KEY_RAW
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
LLM_MODEL = os.environ.get("LLM_MODEL", "openai/gpt-oss-20b:free")

SIMILARITY_METRIC = os.environ.get("SIMILARITY_METRIC", "cosine")

DEFAULT_CAMPUS_CITY = os.environ.get("DEFAULT_CAMPUS_CITY", "Noida")

DEFAULT_BOT_LAT = float(os.environ.get("DEFAULT_BOT_LAT", "28.61460"))
DEFAULT_BOT_LON = float(os.environ.get("DEFAULT_BOT_LON", "77.35820"))

MAP_PROVIDER = os.environ.get("MAP_PROVIDER", "osm")
GOOGLE_MAPS_API_KEY = os.environ.get("GOOGLE_MAPS_API_KEY", "")

OSRM_FOOT_URL = "https://router.project-osrm.org/route/v1/foot"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
# nominatim needs contact email in user agent to avoid 403
USER_AGENT = os.environ.get("USER_AGENT", "ReceptionistBot/1.0 (contact@example.com)")

HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))

API_KEY = os.environ.get("API_KEY", "")
RATE_LIMIT = os.environ.get("RATE_LIMIT", "20/minute")
QUERY_TIMEOUT_S = int(os.environ.get("QUERY_TIMEOUT_S", "30"))

MAX_ITER_PASSES = int(os.environ.get("MAX_ITER_PASSES", "3"))
ITER_TOP_K = int(os.environ.get("ITER_TOP_K", "3"))

VOICE_ENABLED = os.environ.get("VOICE_ENABLED", "true").lower() == "true"
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base")

NC_PROP_DECREASE = float(os.environ.get("NC_PROP_DECREASE", "1.0"))
NC_N_STD_THRESH  = float(os.environ.get("NC_N_STD_THRESH",  "1.5"))
NC_STATIONARY    = os.environ.get("NC_STATIONARY", "true").lower() == "true"

VOICE_ONLINE_ENABLED = os.environ.get("VOICE_ONLINE_ENABLED", "true").lower() == "true"
OPENROUTER_ASR_MODEL = os.environ.get("OPENROUTER_ASR_MODEL", "openai/whisper-large-v3")
OPENROUTER_TTS_MODEL = os.environ.get("OPENROUTER_TTS_MODEL", "google/gemini-3.1-flash-tts-preview")
OPENROUTER_TTS_VOICE = os.environ.get("OPENROUTER_TTS_VOICE", "alloy")
