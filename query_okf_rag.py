import sys
import os
import shutil
import urllib.request
import json
import re
from pathlib import Path

# Setup paths
base_dir = Path(__file__).resolve().parent
sys.path.append(str(base_dir))

import config
from services.rag_engine import RAGEngine

def query_llm(query: str, context: str) -> str:
    api_key = config.OPENROUTER_API_KEY
    chat_url = config.OPENROUTER_CHAT_URL
    model = config.LLM_MODEL
    
    if not api_key:
        return "ERROR: OPENROUTER_API_KEY is not set."

    full_prompt = (
        f"You are a helpful campus assistant. Answer the user query using only the retrieved context below. "
        f"Be direct and factual. If information is missing from the context, state that you do not have it.\n\n"
        f"Retrieved Context:\n{context}\n\n"
        f"User Query: {query}\n"
    )
    
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": full_prompt}],
        "temperature": 0.0
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8000"
    }

    from services.ssl_utils import ssl_context
    req = urllib.request.Request(
        chat_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST"
    )

    for attempt in range(3):
        try:
            response = urllib.request.urlopen(req, context=ssl_context, timeout=30)
            res_data = json.loads(response.read().decode("utf-8"))
            if "choices" in res_data and len(res_data["choices"]) > 0:
                return res_data["choices"][0]["message"]["content"]
            elif "error" in res_data:
                if attempt < 2:
                    import time; time.sleep(3)
                    continue
                return f"API Error: {res_data['error']}"
        except Exception as e:
            if attempt < 2:
                import time; time.sleep(3)
                continue
            return f"Error executing LLM call: {e}"
    return "API request failed after all retries."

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
    documents_dir = base_dir / "data" / "documents"
    test_documents_dir = base_dir / "okf_converter" / "test_rag_vs_okf" / "test_documents"
    backup_dir = base_dir / "data" / "documents_backup"
    
    if not test_documents_dir.exists():
        print("Error: test_documents folder is missing in okf_converter/test_rag_vs_okf")
        return

    # Back up silently
    backup_dir.mkdir(exist_ok=True)
    for f in documents_dir.iterdir():
        if f.is_file():
            shutil.move(f, backup_dir / f.name)

    # Wipe stale cache so old data (e.g. Aegis Prime) never bleeds in
    _wipe_cache(base_dir)

    try:
        # Copy all test documents
        for f in test_documents_dir.iterdir():
            if f.is_file():
                shutil.copy(f, documents_dir / f.name)
        
        rag = RAGEngine()
        rag.ingest_documents()
        
        print("\n==============================================================")
        print("                   RAG + OKF PIPELINE                        ")
        print("==============================================================")
        
        while True:
            try:
                query = input("\nQuery: ").strip()
                if not query:
                    continue
                if query.lower() == 'exit':
                    break
                
                # Fetch primary matched chunks
                primary_match = rag.retrieve_context(query, top_k=3)
                
                expanded_contents = [primary_match]
                
                # Parse links in the matched chunk and resolve them
                links = re.findall(r'\[([^\]]+)\]\(([^)]+\.md)\)', primary_match)
                if links:
                    print(f"\n[OKF] Detected {len(links)} link(s) in primary context. Resolving...")
                
                for label, link_path in links:
                    filename = Path(link_path).name
                    resolved_path = documents_dir / filename
                    if resolved_path.exists():
                        print(f"  -> [OKF Traversal] Loading linked document: {filename} (Label: {label})")
                        with open(resolved_path, "r", encoding="utf-8") as f_link:
                            expanded_contents.append(f_link.read())
                
                okf_context = "\n\n---\n\n".join(expanded_contents)
                reply = query_llm(query, okf_context)
                print(f"\nReply:\n{reply.strip()}")
                print("-" * 60)
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"Error: {e}")

    finally:
        # Remove copied test docs from documents dir
        if test_documents_dir.exists():
            for f in test_documents_dir.iterdir():
                dst_f = documents_dir / f.name
                if dst_f.exists():
                    try:
                        os.remove(dst_f)
                    except Exception:
                        pass
        
        # Restore original documents from backup
        if backup_dir.exists():
            for f in backup_dir.iterdir():
                if f.is_file():
                    shutil.move(f, documents_dir / f.name)
            try:
                backup_dir.rmdir()
            except Exception:
                pass
        
        # Wipe cache so restored originals get a clean re-index next boot
        _wipe_cache(base_dir)
        print("[OKF] Cleanup done. Cache wiped for next run.")

if __name__ == "__main__":
    main()
