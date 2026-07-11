import urllib.request
import json
import os
import tempfile
import hashlib
import atexit
import logging
from pathlib import Path
import numpy as np
import config
from services.ssl_utils import ssl_context

logger = logging.getLogger("receptionist.rag")

_MAX_CACHE_BYTES = 50 * 1024 * 1024

class RAGEngine:
    def __init__(self):
        self.cache_path = config.EMBEDDING_CACHE_PATH
        self.matrix_cache_path = config.MATRIX_CACHE_PATH
        self.chunks_cache_path = config.CHUNKS_CACHE_PATH
        self.manifest_path = config.SOURCE_MANIFEST_PATH
        self.documents_dir = config.DOCUMENTS_DIR
        self.api_key = getattr(config, "EMBEDDING_API_KEY", config.OPENROUTER_API_KEY)
        self.embedding_url = config.OPENROUTER_EMBEDDING_URL
        self.model = config.EMBEDDING_MODEL

        self.cache = None
        self.chunks = []
        self._vectors_matrix_raw = None
        self.vectors_matrix = np.empty((0, 0), dtype=np.float32)

        self.chroma_client = None
        self.collection = None
        self.chroma_available = False

        if self.matrix_cache_path.exists() and self.chunks_cache_path.exists():
            try:
                with open(self.chunks_cache_path, "r", encoding="utf-8") as f:
                    self.chunks = json.load(f)
                self._load_mmap()
            except Exception:
                logger.warning("failed to load numpy cache, rebuilding")
                self._build_binary()
        else:
            self._build_binary()

        atexit.register(self.cleanup)

    def _init_chroma(self):
        if hasattr(self, "_chroma_initialized"):
            return self.chroma_available

        self._chroma_initialized = True
        try:
            import chromadb
            self.chroma_client = chromadb.PersistentClient(path=str(config.CHROMA_DB_PATH))
            self.collection = self.chroma_client.get_or_create_collection(
                name="campus_documents",
                metadata={"hnsw:space": "cosine"}
            )
            self.chroma_available = True
        except Exception as e:
            logger.warning(f"failed to load chroma: {e}")
            self.chroma_available = False
        return self.chroma_available

    def _load_mmap(self):
        self._release_mmap()
        mmap_obj = np.load(self.matrix_cache_path, mmap_mode='r')
        self._vectors_matrix_raw = mmap_obj
        self.vectors_matrix = mmap_obj

    def _release_mmap(self):
        if self._vectors_matrix_raw is not None:
            try:
                if hasattr(self._vectors_matrix_raw, '_mmap'):
                    self._vectors_matrix_raw._mmap.close()
            except Exception:
                pass
            del self._vectors_matrix_raw
            self._vectors_matrix_raw = None
        self.vectors_matrix = np.empty((0, 0), dtype=np.float32)

    def cleanup(self):
        self._release_mmap()

    def _build_binary(self):
        if not self.cache:
            self.cache = self._load_cache()
        self._save_binary_cache()

    def _load_manifest(self):
        if self.manifest_path.exists():
            try:
                with open(self.manifest_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"failed to load manifest: {e}")
        return {}

    def _save_manifest(self, manifest):
        tmp = f"{self.manifest_path}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(manifest, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.manifest_path)
        except Exception as e:
            logger.warning(f"failed to save manifest: {e}")

    def _hash_file(self, path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(65536), b""):
                h.update(block)
        return h.hexdigest()

    def _remove_chunks(self, filename, manifest):
        if not self.cache:
            self.cache = self._load_cache()
        
        prefix = f"{filename}\x00"
        keys = [k for k in self.cache if k.startswith(prefix)]
        for k in keys:
            self.cache.pop(k, None)
            
        if self._init_chroma() and self.collection:
            try:
                self.collection.delete(where={"file": filename})
            except Exception as e:
                logger.warning(f"chromadb delete failed for {filename}: {e}")
        logger.info(f"purged chunks for {filename}")

    def _load_cache(self):
        p = self.cache_path
        if not p.exists() or p.stat().st_size > _MAX_CACHE_BYTES:
            return {}
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except Exception as e:
            logger.warning(f"failed to load cache: {e}")
            return {}

    def _save_cache(self):
        if not self.cache:
            return
        try:
            dir_ = self.cache_path.parent
            with tempfile.NamedTemporaryFile("w", dir=dir_, delete=False, suffix=".tmp", encoding="utf-8") as tmp:
                json.dump(self.cache, tmp, ensure_ascii=False, indent=2)
                tmp_path = tmp.name
            os.replace(tmp_path, self.cache_path)
        except Exception as e:
            logger.warning(f"failed to save cache: {e}")

    def _save_binary_cache(self):
        if not self.cache:
            return
        try:
            self.chunks = list(self.cache.keys())
            vectors = [self.cache[chunk] for chunk in self.chunks]
            if vectors:
                self.matrix_cache_path.parent.mkdir(parents=True, exist_ok=True)
                matrix = np.array(vectors, dtype=np.float32)
                
                # normalize
                norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                norms = np.where(norms == 0, 1.0, norms)
                matrix = matrix / norms

                self._release_mmap()

                t_matrix = f"{self.matrix_cache_path}.tmp.npy"
                np.save(t_matrix, matrix)
                os.replace(t_matrix, self.matrix_cache_path)

                t_chunks = f"{self.chunks_cache_path}.tmp.json"
                with open(t_chunks, "w", encoding="utf-8") as f:
                    json.dump(self.chunks, f, ensure_ascii=False, indent=2)
                os.replace(t_chunks, self.chunks_cache_path)

                self._load_mmap()
            else:
                self.vectors_matrix = np.empty((0, 0), dtype=np.float32)
        except Exception as e:
            logger.warning(f"failed to save binary cache: {e}")

    def _embed_batch(self, texts, input_type="passage"):
        import time
        import urllib.error

        texts = [t.strip() for t in texts if t.strip()]
        if not texts:
            return []

        if not self.api_key:
            raise ValueError("api key not set")

        payload = {
            "model": self.model,
            "input": texts,
            "input_type": input_type
        }
        # print("DEBUG embed payload:", payload)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000"
        }

        req = urllib.request.Request(
            self.embedding_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST"
        )

        tries = 5
        delay = 3.0

        for attempt in range(tries):
            try:
                time.sleep(1.0)
                res = urllib.request.urlopen(req, context=ssl_context, timeout=25)
                res_data = json.loads(res.read().decode())
                if "data" in res_data and res_data["data"]:
                    return [item["embedding"] for item in sorted(res_data["data"], key=lambda x: x["index"])]
                else:
                    raise RuntimeError(f"error from embed api: {res_data}")
            except ValueError as e:
                logger.error(f"config error: {e}")
                raise e
            except Exception as e:
                sleep_time = delay * (2 ** attempt)
                if isinstance(e, urllib.error.HTTPError):
                    if e.code == 429:
                        retry_after = e.headers.get("Retry-After")
                        if retry_after:
                            try:
                                sleep_time = float(retry_after) + 2.0
                            except ValueError:
                                pass
                        logger.warning(f"rate limited, retrying in {sleep_time:.2f}s...")
                    else:
                        logger.warning(f"HTTP error {e.code}, retrying in {sleep_time:.2f}s...")
                else:
                    logger.warning(f"request failed: {e}, retrying in {sleep_time:.2f}s...")
                
                if attempt < tries - 1:
                    time.sleep(sleep_time)
                else:
                    logger.error(f"embedding failed after {tries} attempts: {e}")
                    raise e

        raise RuntimeError("batch embedding failed")

    def _embed(self, text, input_type="passage"):
        text = text.strip()
        if not text:
            return []

        if input_type == "passage":
            if not self.cache:
                self.cache = self._load_cache()
            if text in self.cache:
                return self.cache[text]

        vectors = self._embed_batch([text], input_type=input_type)
        vector = vectors[0] if vectors else []

        if input_type == "passage" and vector:
            if not self.cache:
                self.cache = self._load_cache()
            
            arr = np.array(vector, dtype=np.float32)
            mag = np.linalg.norm(arr)
            if mag > 0:
                arr = arr / mag
            self.cache[text] = arr.tolist()
            self._save_cache()

        return vector

    def _chunk(self, text, filename=None, max_words=150):
        text = text.replace("\u200b", " ")
        for zw in ["\u200c", "\u200d", "\ufeff"]:
            text = text.replace(zw, "")

        if text.startswith("---"):
            end = text.find("---", 3)
            if end > -1:
                text = text[end + 3:].lstrip()

        prefix = ""
        clean_name = ""
        if filename:
            clean_name = filename.rsplit(".", 1)[0].replace("_", " ").title()
            prefix = f"Document: {clean_name}\n"

        for line in text.splitlines():
            line_strip = line.strip()
            if line_strip.startswith("# "):
                prefix = f"Document: {line_strip.lstrip('# ').strip()}\n"
                break

        paragraphs = text.split("\n\n")
        chunks = []
        for p in paragraphs:
            p = p.strip()
            if not p:
                continue

            chunk_text = p
            if prefix and not (prefix.strip() in p or (clean_name and clean_name in p)):
                chunk_text = f"{prefix}{p}"

            words = chunk_text.split()
            if len(words) > max_words:
                body_words = p.split()
                body_limit = max_words - len(prefix.split())
                if body_limit <= 0:
                    body_limit = max_words // 2

                for i in range(0, len(body_words), body_limit):
                    sub = " ".join(body_words[i:i + body_limit])
                    chunks.append(f"{prefix}{sub}")
            else:
                chunks.append(chunk_text)
        return chunks

    def _pdf_text(self, pdf_path):
        text = ""
        try:
            import pypdf
            reader = pypdf.PdfReader(str(pdf_path))
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        except ImportError:
            logger.warning("pypdf not installed")
            text = f"PDF parsing failed: Please install pypdf to read {pdf_path.name}"
        except Exception as e:
            logger.error(f"error parsing pdf {pdf_path.name}: {e}")
        return text

    def ingest_documents(self, batch_size=8):
        if not self.documents_dir.exists():
            self.documents_dir.mkdir(parents=True, exist_ok=True)
            return 0

        if not self.cache:
            self.cache = self._load_cache()

        manifest = self._load_manifest()

        files = {}
        for path in self.documents_dir.iterdir():
            if path.is_symlink():
                continue
            try:
                path.resolve().relative_to(self.documents_dir.resolve())
            except ValueError:
                continue
            if path.suffix in (".txt", ".pdf", ".md", ".json"):
                try:
                    files[path.name] = self._hash_file(path)
                except Exception as e:
                    logger.error(f"could not hash {path.name}: {e}")

        deleted = {f for f in manifest if f not in files}
        modified = {f for f in manifest if f in files and manifest[f]["hash"] != files[f]}
        added = {f for f in files if f not in manifest}

        if not deleted and not modified and not added:
            logger.info("no changes, skipping index")
            return 0

        for f in deleted | modified:
            self._remove_chunks(f, manifest)
            manifest.pop(f, None)

        count = 0
        chroma_ok = self._init_chroma() and self.collection is not None

        for filename in added | modified:
            path = self.documents_dir / filename
            if not path.exists():
                continue

            try:
                if path.suffix in (".txt", ".md"):
                    with open(path, "r", encoding="utf-8") as f:
                        sub = self._chunk(f.read(), filename=filename)
                        raw = [(c, filename) for c in sub]
                elif path.suffix == ".json":
                    with open(path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    raw = []
                    if isinstance(data, list):
                        for item in data:
                            if "source_id" in item and "content" in item:
                                sid = item["source_id"]
                                c_str = json.dumps(item["content"]) if isinstance(item["content"], dict) else str(item["content"])
                                raw.extend([(c, sid) for c in self._chunk(c_str, filename=sid)])
                            else:
                                q = item.get("question", "")
                                a = item.get("answer", "")
                                if q or a:
                                    chunk_text = f"Document: {filename.rsplit('.', 1)[0].replace('_', ' ').title()}\nQuestion: {q}\nAnswer: {a}"
                                    raw.append((chunk_text, filename))
                    else:
                        raw.extend([(c, filename) for c in self._chunk(json.dumps(data), filename=filename)])
                elif path.suffix == ".pdf":
                    raw = [(c, filename) for c in self._chunk(self._pdf_text(path), filename=filename)]
                else:
                    continue
            except Exception as e:
                logger.error(f"error reading {filename}: {e}")
                continue

            embedded = []
            ok = True
            for i in range(0, len(raw), batch_size):
                batch = raw[i:i + batch_size]
                batch_texts = [t[0] for t in batch]
                batch_sources = [t[1] for t in batch]
                try:
                    vectors = self._embed_batch(batch_texts, input_type="passage")
                    for (text, source), vec in zip(batch, vectors):
                        self.cache[f"{source}\x00{text}"] = vec
                        embedded.append(text)
                        count += 1

                    if chroma_ok:
                        ids = [hashlib.sha256(f"{s}\x00{t}".encode()).hexdigest() for t, s in zip(batch_texts, batch_sources)]
                        self.collection.add(
                            ids=ids,
                            embeddings=vectors,
                            documents=batch_texts,
                            metadatas=[{"source": s, "file": filename} for s in batch_sources]
                        )
                except Exception as e:
                    logger.error(f"batch embed failed for {filename} batch {i//batch_size}: {e}")
                    ok = False

            if ok:
                manifest[filename] = {
                    "hash": files[filename],
                    "chunks": embedded
                }
                logger.info(f"indexed {filename} ({len(embedded)} chunks)")
            else:
                logger.warning(f"failed to fully ingest {filename}")

        self._save_cache()
        self._save_binary_cache()
        self._save_manifest(manifest)
        return count

    def _cosine(self, matrix, q_arr):
        q_mag = np.linalg.norm(q_arr)
        if q_mag == 0:
            return np.zeros(len(matrix), dtype=np.float32)
        return np.dot(matrix, q_arr / q_mag)

    def retrieve_context(self, query, top_k=3):
        query_vector = []
        try:
            query_vector = self._embed(query, input_type="query")
        except Exception as e:
            logger.error(f"query embedding failed: {e}")

        fallback = not query_vector or len(self.chunks) == 0 or self.vectors_matrix.size == 0 or self.vectors_matrix.ndim < 2

        if not fallback:
            try:
                q_arr = np.array(query_vector, dtype=np.float32)
                if np.linalg.norm(q_arr) == 0:
                    return ""

                sims = self._cosine(self.vectors_matrix, q_arr)
                indices = np.argsort(sims)[::-1]

                results = []
                for idx in indices[:top_k]:
                    if sims[idx] > 0.15:
                        val = self.chunks[idx]
                        if "\x00" in val:
                            val = val.split("\x00", 1)[1]
                        results.append(val)

                return "\n\n---\n\n".join(results)
            except Exception as e:
                logger.error(f"numpy similarity search failed: {e}")
                fallback = True

        if fallback:
            if self._init_chroma() and self.collection:
                try:
                    if not query_vector:
                        query_vector = self._embed(query, input_type="query")
                    if not query_vector:
                        return ""

                    res = self.collection.query(
                        query_embeddings=[query_vector],
                        n_results=top_k
                    )
                    results = []
                    if res and "documents" in res and res["documents"]:
                        docs = res["documents"][0]
                        dists = res["distances"][0]
                        for doc, dist in zip(docs, dists):
                            if dist < 0.85:
                                results.append(doc)
                    return "\n\n---\n\n".join(results)
                except Exception as ex:
                    logger.error(f"chroma query failed: {ex}")
        return ""

    def retrieve_context_from_file(self, query, filename, top_k=1):
        query_vector = []
        try:
            query_vector = self._embed(query, input_type="query")
        except Exception as e:
            logger.error(f"query embedding failed: {e}")

        fallback = not query_vector or len(self.chunks) == 0 or self.vectors_matrix.size == 0 or self.vectors_matrix.ndim < 2

        if not fallback:
            try:
                manifest = self._load_manifest()
                if filename not in manifest or not manifest[filename].get("chunks"):
                    filepath = self.documents_dir / filename
                    if filepath.exists():
                        with open(filepath, "r", encoding="utf-8") as f:
                            return " ".join(f.read().split()[:400])
                    return ""

                prefix = f"{filename}\x00"
                indices = [i for i, chunk in enumerate(self.chunks) if chunk.startswith(prefix)]
                if not indices:
                    return ""

                q_arr = np.array(query_vector, dtype=np.float32)
                if np.linalg.norm(q_arr) == 0:
                    return ""
                    
                sims = self._cosine(self.vectors_matrix[indices], q_arr)
                sub_indices = np.argsort(sims)[::-1]
                
                results = []
                for s_idx in sub_indices[:top_k]:
                    val = self.chunks[indices[s_idx]]
                    if "\x00" in val:
                        val = val.split("\x00", 1)[1]
                    results.append(val)

                return "\n\n---\n\n".join(results)
            except Exception as e:
                logger.error(f"numpy file search failed: {e}")
                fallback = True

        if fallback:
            if self._init_chroma() and self.collection:
                try:
                    if not query_vector:
                        query_vector = self._embed(query, input_type="query")
                    if not query_vector:
                        return ""

                    res = self.collection.query(
                        query_embeddings=[query_vector],
                        n_results=top_k,
                        where={"source": filename}
                    )
                    results = []
                    if res and "documents" in res and res["documents"]:
                        for doc in res["documents"][0]:
                            results.append(doc)
                    if results:
                        return "\n\n---\n\n".join(results)
                except Exception as ex:
                    logger.error(f"fallback chroma query failed: {ex}")
            
            filepath = self.documents_dir / filename
            if filepath.exists():
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        return " ".join(f.read().split()[:400])
                except Exception:
                    pass
        return ""

    # compatibility aliases
    _ensure_chroma_initialized = _init_chroma
    _get_embedding = _embed
    _compute_cosine = _cosine

