import json
import urllib.request
import urllib.parse
import os
import sys
import logging
from pathlib import Path

# Setup simple logger
logger = logging.getLogger("okf_converter.generator")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(handler)

# Load env variables from RAG_Pipeline config if available, or os.environ
try:
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    import config
    API_KEY = config.OPENROUTER_API_KEY
    CHAT_URL = config.OPENROUTER_CHAT_URL
    LLM_MODEL = config.LLM_MODEL
except Exception:
    API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
    CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
    LLM_MODEL = os.environ.get("LLM_MODEL", "google/gemini-2.5-flash")

# Fallback free model just in case the configured LLM_MODEL is not available or fails
FALLBACK_MODEL = "google/gemini-2.5-flash"


def query_llm(prompt: str, system_prompt: str, model: str) -> str:
    """Helper to query OpenRouter chat completions."""
    if not API_KEY:
        raise ValueError("OPENROUTER_API_KEY is not set. Please add it to your .env file.")

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ],
        "response_format": {"type": "json_object"}
    }

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8000"
    }

    # Import ssl context from services if possible to handle local certificate issues
    ssl_context = None
    try:
        from services.ssl_utils import ssl_context as service_context
        ssl_context = service_context
    except ImportError:
        import ssl
        ssl_context = ssl._create_unverified_context()

    req = urllib.request.Request(
        CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST"
    )

    try:
        response = urllib.request.urlopen(req, context=ssl_context, timeout=90)
        res_data = json.loads(response.read().decode("utf-8"))
        if "choices" in res_data and len(res_data["choices"]) > 0:
            return res_data["choices"][0]["message"]["content"]
        else:
            raise RuntimeError(f"OpenRouter response error: {res_data}")
    except Exception as e:
        logger.error(f"LLM request failed using model {model}: {e}")
        raise e


def generate_okf_documents(raw_text: str, source_filename: str) -> list[dict]:
    """
    Calls OpenRouter LLM to convert the raw unstructured text into
    a list of OKF-structured files (JSON format).
    """
    system_prompt = """You are an expert knowledge engineer specializing in Google Cloud's Open Knowledge Format (OKF) v0.1.
Your task is to take raw unstructured text from a source document and decompose/restructure it into one or more highly modular, clean, and interlinked OKF documents.

Guidelines for OKF (v0.1):
1. Split the text into separate files. Each file should focus on ONE modular concept, landmark, policy, or schedule. Keep files relatively short and focused.
2. Every file MUST begin with a YAML frontmatter block enclosed in triple dashes (---).
3. The YAML frontmatter MUST contain:
   - type (mandatory): The category of document (e.g., 'event_schedule', 'landmark', 'policy', 'calendar', 'support_program').
   - title: A clear title.
   - description: A short 1-2 sentence description.
   - resource: The original file source reference (e.g., 'event.txt#section_3').
   - tags: A list of relevant keyword tags (e.g., ['venue', 'auditorium']).
   - timestamp: A ISO timestamp (e.g. '2026-07-01').
4. The rest of the file must be clean Markdown body.
5. Create relative links (e.g., [Main Auditorium](venues/main_auditorium.md) or [Booking Policies](../policies/venue_booking.md)) between documents that reference each other. This creates a Knowledge Graph of relative links.

You must respond with a JSON object containing a 'documents' list of objects. Each object represents an OKF file and must contain:
- filename: The relative filepath including extension (e.g., 'venues/main_auditorium.md' or 'calendar/academic_dates.md'). Use subfolders to organize them logically.
- content: The full content of the file (YAML frontmatter + markdown body).

Output JSON structure:
{
  "documents": [
    {
      "filename": "...",
      "content": "---\\ntype: ...\\ntitle: ...\\n---\\n# Content..."
    }
  ]
}"""

    prompt = f"""Source Filename: {source_filename}
Raw Text Content:
---
{raw_text}
---

Decompose the above text and format it into OKF documents as specified. Ensure all files are outputted in the JSON schema requested."""

    logger.info(f"Generating OKF documents for {source_filename}...")
    
    # Try configured LLM_MODEL first
    try:
        response_text = query_llm(prompt, system_prompt, LLM_MODEL)
    except Exception as e:
        logger.warning(f"Configured model {LLM_MODEL} failed. Retrying with fallback model {FALLBACK_MODEL}...")
        try:
            response_text = query_llm(prompt, system_prompt, FALLBACK_MODEL)
        except Exception as ex:
            logger.error(f"Fallback model also failed: {ex}")
            raise ex

    try:
        data = json.loads(response_text)
        if "documents" in data:
            return data["documents"]
        else:
            logger.error("JSON response does not contain 'documents' field.")
            return []
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse JSON response from LLM: {e}")
        logger.debug(f"Raw response: {response_text}")
        return []
