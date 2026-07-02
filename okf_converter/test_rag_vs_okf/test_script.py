import os
import sys
import json
import urllib.request
from pathlib import Path

# Setup paths
base_dir = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(base_dir))

try:
    import config
    API_KEY = config.OPENROUTER_API_KEY
    CHAT_URL = config.OPENROUTER_CHAT_URL
    LLM_MODEL = config.LLM_MODEL
except Exception:
    API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
    CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
    LLM_MODEL = os.environ.get("LLM_MODEL", "google/gemini-2.5-flash")

# Test files paths
test_dir = base_dir / "okf_converter" / "test_rag_vs_okf"
hackathon_file = test_dir / "hackathon.md"
apex_lab_file = test_dir / "venues" / "apex_lab.md"


def query_llm(prompt: str, context: str) -> str:
    """Helper to query OpenRouter chat completion."""
    if not API_KEY:
        return "ERROR: OPENROUTER_API_KEY is not set. Please add it to your .env file."

    full_prompt = f"Retrieved Context:\n{context}\n\nUser Query: {prompt}\n\nAnswer the query strictly based on the context provided. If details are missing, state that you do not have them."
    
    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "user", "content": full_prompt}
        ]
    }

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8000"
    }

    # Import ssl context from services if possible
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
        response = urllib.request.urlopen(req, context=ssl_context, timeout=60)
        res_data = json.loads(response.read().decode("utf-8"))
        if "choices" in res_data and len(res_data["choices"]) > 0:
            return res_data["choices"][0]["message"]["content"]
        else:
            return f"Error from API: {res_data}"
    except Exception as e:
        return f"Error executing request: {e}"


def main():
    print("=====================================================================")
    print("Testing Standard RAG vs. RAG + OKF (Graph Relationship & Metadata)")
    print("=====================================================================")
    
    if not hackathon_file.exists() or not apex_lab_file.exists():
        print("Error: Test files are missing. Please verify file paths.")
        return

    # 1. Read the test files
    with open(hackathon_file, "r", encoding="utf-8") as f:
        hackathon_content = f.read()
    with open(apex_lab_file, "r", encoding="utf-8") as f:
        apex_lab_content = f.read()

    query = "Where is the Annual Campus Hackathon 2026 located, what are its coordinates, and when does that building open?"
    print(f"User Query:\n  '{query}'\n")

    # -------------------------------------------------------------------------
    # Scenario A: Standard RAG (Isolated Ingestion)
    # The search matches 'hackathon.md' because of semantic similarity.
    # It misses 'venues/apex_lab.md' since its embedding is about computing labs
    # and has low similarity to 'Hackathon event query'.
    # -------------------------------------------------------------------------
    print("--- Running Scenario A: Standard RAG (Isolated Context) ---")
    standard_context = f"File: hackathon.md\n{hackathon_content}"
    print("Retrieved Context: Only 'hackathon.md'")
    standard_response = query_llm(query, standard_context)
    print(f"LLM Answer:\n{standard_response}\n")

    # -------------------------------------------------------------------------
    # Scenario B: RAG + OKF (Graph-based Context Expansion)
    # The engine retrieves 'hackathon.md'.
    # It parses the markdown and detects the link: [Apex Lab](venues/apex_lab.md).
    # It fetches the linked document and appends it to the context.
    # -------------------------------------------------------------------------
    print("--- Running Scenario B: RAG + OKF (Graph-Expanded Context) ---")
    okf_context = f"File: hackathon.md\n{hackathon_content}\n\n---\n\nFile: venues/apex_lab.md\n{apex_lab_content}"
    print("Retrieved Context: 'hackathon.md' + expanded link 'venues/apex_lab.md'")
    okf_response = query_llm(query, okf_context)
    print(f"LLM Answer:\n{okf_response}\n")
    print("=====================================================================")


if __name__ == "__main__":
    main()
