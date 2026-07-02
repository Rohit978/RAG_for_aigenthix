import os
from pathlib import Path

# paths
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


# env loader
def load_env(env_file):
    if env_file.exists():
        try:
            with open(env_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        key, val = line.split("=", 1)
                        os.environ.setdefault(key.strip(), val.strip())
        except Exception as e:
            print(f"[CONFIG] Warning: Failed to parse .env file: {e}")

load_env(ENV_PATH)

# dirs
DATA_DIR.mkdir(exist_ok=True)
DOCUMENTS_DIR.mkdir(exist_ok=True)

# urls
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_EMBEDDING_URL = "https://openrouter.ai/api/v1/embeddings"

LLM_MODEL = os.environ.get("LLM_MODEL", "openai/gpt-oss-20b:free")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "nvidia/llama-nemotron-embed-vl-1b-v2:free")

# metric
SIMILARITY_METRIC = os.environ.get("SIMILARITY_METRIC", "cosine")

DEFAULT_CAMPUS_CITY = os.environ.get("DEFAULT_CAMPUS_CITY", "Noida")

# fallback coords
DEFAULT_BOT_LAT = float(os.environ.get("DEFAULT_BOT_LAT", "28.61460"))
DEFAULT_BOT_LON = float(os.environ.get("DEFAULT_BOT_LON", "77.35820"))

# routing urls
MAP_PROVIDER = os.environ.get("MAP_PROVIDER", "osm")
GOOGLE_MAPS_API_KEY = os.environ.get("GOOGLE_MAPS_API_KEY", "")

OSRM_FOOT_URL = "https://router.project-osrm.org/route/v1/foot"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
# nominatim needs contact email in user agent to avoid 403
USER_AGENT = os.environ.get(
    "USER_AGENT",
    "ReceptionistBot/1.0 (contact@example.com)"
)

HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))

# optional api key verification
API_KEY = os.environ.get("API_KEY", "")
# rate limiting configuration
RATE_LIMIT = os.environ.get("RATE_LIMIT", "20/minute")
# llm response timeout
QUERY_TIMEOUT_S = int(os.environ.get("QUERY_TIMEOUT_S", "30"))
