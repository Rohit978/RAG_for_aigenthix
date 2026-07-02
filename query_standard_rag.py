import sys
import os
import shutil
import urllib.request
import json
from pathlib import Path

# path setup
base_dir = Path(__file__).resolve().parent
sys.path.append(str(base_dir))

import config
from services.rag_engine import RAGEngine

def query_llm(query, context):
    # wrapper for openrouter chat completions
    api_key = config.OPENROUTER_API_KEY
    url = config.OPENROUTER_CHAT_URL
    model = config.LLM_MODEL
    
    if not api_key:
        return "ERROR: API key not configured"

    prompt = (
        "You are a helpful campus assistant. Answer the user query using only the retrieved context below. "
        "Be direct and factual. If information is missing from the context, state that you do not have it.\n\n"
        f"Retrieved Context:\n{context}\n\n"
        f"User Query: {query}\n"
    )
    
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8000"
    }

    from services.ssl_utils import ssl_context
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST"
    )

    # retry logic for openrouter transient errors
    for i in range(3):
        try:
            with urllib.request.urlopen(req, context=ssl_context, timeout=30) as res:
                resp = json.loads(res.read().decode("utf-8"))
                if "choices" in resp and resp["choices"]:
                    return resp["choices"][0]["message"]["content"]
                elif "error" in resp:
                    if i < 2:
                        import time; time.sleep(3)
                        continue
                    return f"API Error: {resp['error']}"
        except Exception as e:
            if i < 2:
                import time; time.sleep(3)
                continue
            return f"LLM call failed: {e}"
    return "API request failed after retries"

def _wipe_cache(base_dir: Path):
    """Delete all binary caches so stale data never pollutes results."""
    data_dir = base_dir / "data"
    for name in ("vectors_matrix.npy", "chunks_list.json", "embedding_cache.json", "source_manifest.json"):
        p = data_dir / name
        if p.exists():
            try:
                p.unlink()
            except Exception:
                pass
    chroma = data_dir / "chroma_db"
    if chroma.exists():
        shutil.rmtree(chroma, ignore_errors=True)

def main():
    docs_dir = base_dir / "data" / "documents"
    test_documents_dir = base_dir / "okf_converter" / "test_rag_vs_okf" / "test_documents"
    backup_dir = base_dir / "data" / "documents_backup"
    
    if not test_documents_dir.exists():
        print("Error: test_documents folder is missing in okf_converter/test_rag_vs_okf")
        return

    # backup existing docs silently
    backup_dir.mkdir(exist_ok=True)
    for f in docs_dir.iterdir():
        if f.is_file():
            shutil.move(f, backup_dir / f.name)

    # Wipe stale cache so old data (e.g. Aegis Prime) never bleeds in
    _wipe_cache(base_dir)

    try:
        # Copy all test documents
        for f in test_documents_dir.iterdir():
            if f.is_file():
                shutil.copy(f, docs_dir / f.name)
        
        rag = RAGEngine()
        rag.ingest_documents()
        
        print("\n==============================================================")
        print("                     RAG PIPELINE                              ")
        print("==============================================================")
        
        while True:
            try:
                q = input("\nQuery: ").strip()
                if not q:
                    continue
                if q.lower() == 'exit':
                    break
                
                ctx = rag.retrieve_context(q, top_k=3)
                reply = query_llm(q, ctx)
                print(f"\nReply:\n{reply.strip()}")
                print("-" * 60)
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"Error: {e}")

    finally:
        # Remove copied test docs
        if test_documents_dir.exists():
            for f in test_documents_dir.iterdir():
                dst_f = docs_dir / f.name
                if dst_f.exists():
                    try:
                        os.remove(dst_f)
                    except Exception:
                        pass
        
        # Restore original documents from backup
        if backup_dir.exists():
            for f in backup_dir.iterdir():
                if f.is_file():
                    shutil.move(f, docs_dir / f.name)
            try:
                backup_dir.rmdir()
            except Exception:
                pass

        # Wipe cache so restored originals get a clean re-index next boot
        _wipe_cache(base_dir)
        print("[RAG] Cleanup done. Cache wiped for next run.")

if __name__ == "__main__":
    main()
