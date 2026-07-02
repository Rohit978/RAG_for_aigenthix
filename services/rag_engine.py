import urllib.request
import json
import os
import math
import hashlib
import atexit
import tempfile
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
        self.api_key = config.OPENROUTER_API_KEY
        self.embedding_url = config.OPENROUTER_EMBEDDING_URL
        self.model = config.EMBEDDING_MODEL

        # lazy load JSON cache
        self.cache = None
        self.chunks = []
        self._vectors_matrix_raw = None          # holds the np.memmap reference
        self.vectors_matrix = np.empty((0, 0), dtype=np.float32)

        # ChromaDB references are initially empty and loaded on-demand
        self.chroma_client = None
        self.collection = None
        self.chroma_available = False

        # load binary cache
        if self.matrix_cache_path.exists() and self.chunks_cache_path.exists():
            try:
                with open(self.chunks_cache_path, "r", encoding="utf-8") as f:
                    self.chunks = json.load(f)
                self._load_mmap()
            except Exception as e:
                logger.warning(f"[RAG] Failed to load numpy binary cache: {e}. Rebuilding...")
                self._build_binary_cache_from_json()
        else:
            self._build_binary_cache_from_json()

        atexit.register(self.cleanup)

    def _ensure_chroma_initialized(self) -> bool:
        """Lazy load and initialize ChromaDB fallback only when requested."""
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
            logger.info("[RAG] ChromaDB fallback client lazy-loaded successfully.")
        except Exception as e:
            logger.warning(f"[RAG] Failed to lazy-initialize ChromaDB: {e}")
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

    # ── cache I/O ─────────────────────────────────────────────────────────────

    def _build_binary_cache_from_json(self):
        if self.cache is None:
            self.cache = self._load_cache()
        self._save_binary_cache()

    # ── manifest I/O ──────────────────────────────────────────────────────────

    def _load_manifest(self) -> dict:
        """Load source manifest: {filename: {hash, chunks}}."""
        if self.manifest_path.exists():
            try:
                with open(self.manifest_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"[RAG] Failed to load source manifest: {e}")
        return {}

    def _save_manifest(self, manifest: dict):
        tmp = str(self.manifest_path) + ".tmp.json"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(manifest, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.manifest_path)
        except Exception as e:
            logger.warning(f"[RAG] Failed to save source manifest: {e}")

    def _hash_file(self, path: Path) -> str:
        """SHA-256 of file bytes — cheap change detector."""
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(65536), b""):
                h.update(block)
        return h.hexdigest()

    def _remove_file_chunks(self, filename: str, manifest: dict):
        """Purge all chunks for a source file from every store."""
        old_chunks = manifest.get(filename, {}).get("chunks", [])
        if not old_chunks:
            return
        if self.cache is None:
            self.cache = self._load_cache()
        for chunk in old_chunks:
            self.cache.pop(chunk, None)
        if self._ensure_chroma_initialized() and self.collection:
            ids = [hashlib.sha256(c.encode()).hexdigest() for c in old_chunks]
            try:
                self.collection.delete(ids=ids)
            except Exception as e:
                logger.warning(f"[RAG] ChromaDB delete failed for {filename}: {e}")
        logger.info(f"[RAG] Purged {len(old_chunks)} chunks from '{filename}'.")

    def _load_cache(self):
        if self.cache_path.exists():
            size = self.cache_path.stat().st_size
            if size > _MAX_CACHE_BYTES:
                logger.error(
                    f"[RAG] Embedding cache file is {size} bytes — exceeds "
                    f"{_MAX_CACHE_BYTES} byte limit. Discarding and starting fresh."
                )
                return {}
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, dict):
                    logger.error("[RAG] Embedding cache is not a JSON object. Discarding.")
                    return {}
                return data
            except Exception as e:
                logger.warning(f"[RAG] Warning: Failed to load embedding cache: {e}")
        return {}

    def _save_cache(self):
        if self.cache is None:
            return
        try:
            dir_ = self.cache_path.parent
            with tempfile.NamedTemporaryFile(
                "w", dir=dir_, delete=False,
                suffix=".tmp", encoding="utf-8"
            ) as tmp:
                json.dump(self.cache, tmp, ensure_ascii=False, indent=2)
                tmp_path = tmp.name
            os.replace(tmp_path, self.cache_path)
        except Exception as e:
            logger.warning(f"[RAG] Warning: Failed to save embedding cache: {e}")

    def _save_binary_cache(self):
        if self.cache is None:
            return
        try:
            self.chunks = list(self.cache.keys())
            vectors = [self.cache[chunk] for chunk in self.chunks]
            if vectors:
                self.matrix_cache_path.parent.mkdir(parents=True, exist_ok=True)
                matrix = np.array(vectors, dtype=np.float32)

                self._release_mmap()

                tmp_matrix = str(self.matrix_cache_path) + ".tmp.npy"
                np.save(tmp_matrix, matrix)
                os.replace(tmp_matrix, self.matrix_cache_path)

                tmp_chunks = str(self.chunks_cache_path) + ".tmp.json"
                with open(tmp_chunks, "w", encoding="utf-8") as f:
                    json.dump(self.chunks, f, ensure_ascii=False, indent=2)
                os.replace(tmp_chunks, self.chunks_cache_path)

                self._load_mmap()   # re-attach the new file
            else:
                self.vectors_matrix = np.empty((0, 0), dtype=np.float32)
        except Exception as e:
            logger.warning(f"[RAG] Warning: Failed to save binary cache: {e}")

    # ── embedding API ─────────────────────────────────────────────────────────

    def _get_embeddings_batch(self, texts: list[str], input_type: str = "passage") -> list[list]:
        texts = [t.strip() for t in texts if t.strip()]
        if not texts:
            return []

        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY is not set.")

        payload = {
            "model": self.model,
            "input": texts,
            "input_type": input_type
        }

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

        try:
            response = urllib.request.urlopen(req, context=ssl_context, timeout=60)
            res_data = json.loads(response.read().decode("utf-8"))
            if "data" in res_data and len(res_data["data"]) > 0:
                return [item["embedding"] for item in sorted(res_data["data"], key=lambda x: x["index"])]
            else:
                raise RuntimeError(f"OpenRouter embedding error: {res_data}")
        except Exception as e:
            logger.error(f"[RAG] Batch embedding request failed (type={type(e).__name__}).")
            raise e

    def _get_embedding(self, text: str, input_type: str = "passage") -> list:
        text = text.strip()
        if not text:
            return []

        if input_type == "passage":
            if self.cache is None:
                self.cache = self._load_cache()
            if text in self.cache:
                return self.cache[text]

        vectors = self._get_embeddings_batch([text], input_type=input_type)
        vector = vectors[0] if vectors else []

        if input_type == "passage" and vector:
            if self.cache is None:
                self.cache = self._load_cache()
            self.cache[text] = vector
            self._save_cache()

        return vector

    # ── text processing ───────────────────────────────────────────────────────

    def _chunk_text(self, text: str, max_words: int = 150) -> list:
        text = text.replace("\u200b", " ")
        for zw in ["\u200c", "\u200d", "\ufeff"]:
            text = text.replace(zw, "")

        paragraphs = text.split("\n\n")
        chunks = []
        for p in paragraphs:
            p = p.strip()
            if not p:
                continue
            words = p.split()
            if len(words) > max_words:
                for i in range(0, len(words), max_words):
                    chunks.append(" ".join(words[i:i + max_words]))
            else:
                chunks.append(p)
        return chunks

    def extract_text_from_pdf(self, pdf_path: Path) -> str:
        text = ""
        try:
            import pypdf
            reader = pypdf.PdfReader(str(pdf_path))
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        except ImportError:
            logger.warning("[RAG] 'pypdf' package not installed.")
            text = f"PDF parsing failed: Please install pypdf to read {pdf_path.name}"
        except Exception as e:
            logger.error(f"[RAG] Error parsing PDF {pdf_path.name}: {e}")
        return text

    # ── document ingestion ────────────────────────────────────────────────────

    def ingest_documents(self, batch_size: int = 32) -> int:
        if not self.documents_dir.exists():
            self.documents_dir.mkdir(parents=True, exist_ok=True)
            return 0

        if self.cache is None:
            self.cache = self._load_cache()

        manifest = self._load_manifest()

        # ── scan current files and hash them ──────────────────────────────────
        current_files: dict[str, str] = {}  # filename → hash
        for file_path in self.documents_dir.iterdir():
            if file_path.is_symlink():
                logger.warning(f"[RAG] Skipping symlink: {file_path.name}")
                continue
            try:
                file_path.resolve().relative_to(self.documents_dir.resolve())
            except ValueError:
                logger.warning(f"[RAG] Path traversal detected — skipping: {file_path.name}")
                continue
            if file_path.suffix in (".txt", ".pdf", ".md"):
                try:
                    current_files[file_path.name] = self._hash_file(file_path)
                except Exception as e:
                    logger.error(f"[RAG] Could not hash {file_path.name}: {e}")

        # ── diff against manifest ─────────────────────────────────────────────
        deleted  = {f for f in manifest if f not in current_files}
        modified = {f for f in manifest if f in current_files and manifest[f]["hash"] != current_files[f]}
        added    = {f for f in current_files if f not in manifest}
        unchanged = set(current_files) - modified - added

        logger.info(
            f"[RAG] Diff — added: {len(added)}, modified: {len(modified)}, "
            f"deleted: {len(deleted)}, unchanged: {len(unchanged)}"
        )

        if not deleted and not modified and not added:
            logger.info("[RAG] No file changes detected. Skipping reindex.")
            return 0

        # ── purge chunks for deleted and modified files ────────────────────────
        for filename in deleted | modified:
            self._remove_file_chunks(filename, manifest)
            manifest.pop(filename, None)

        # ── embed and store chunks for new and modified files ─────────────────
        new_count = 0
        chroma_ok = self._ensure_chroma_initialized() and self.collection is not None

        for filename in added | modified:
            file_path = self.documents_dir / filename
            if not file_path.exists():
                continue

            # read content
            try:
                if file_path.suffix in (".txt", ".md"):
                    with open(file_path, "r", encoding="utf-8") as f:
                        raw_chunks = self._chunk_text(f.read())
                elif file_path.suffix == ".pdf":
                    raw_chunks = self._chunk_text(self.extract_text_from_pdf(file_path))
                else:
                    continue
            except Exception as e:
                logger.error(f"[RAG] Error reading {filename}: {e}")
                continue

            # embed in batches
            file_chunks_embedded = []
            for i in range(0, len(raw_chunks), batch_size):
                batch = raw_chunks[i: i + batch_size]
                try:
                    vectors = self._get_embeddings_batch(batch, input_type="passage")
                    for chunk, vector in zip(batch, vectors):
                        self.cache[chunk] = vector
                        file_chunks_embedded.append(chunk)
                        new_count += 1

                    if chroma_ok:
                        ids = [hashlib.sha256(c.encode()).hexdigest() for c in batch]
                        self.collection.add(
                            ids=ids,
                            embeddings=vectors,
                            documents=batch,
                            metadatas=[{"source": filename} for _ in batch],
                        )
                except Exception as e:
                    logger.error(f"[RAG] Batch embed failed for {filename} batch {i // batch_size + 1}: {e}")

            # record in manifest
            manifest[filename] = {
                "hash": current_files[filename],
                "chunks": file_chunks_embedded,
            }
            logger.info(f"[RAG] Indexed '{filename}' — {len(file_chunks_embedded)} chunks.")

        # ── rebuild binary cache and persist manifest ─────────────────────────
        logger.info("[RAG] Rebuilding NumPy matrix cache...")
        self._save_cache()
        self._save_binary_cache()
        self._save_manifest(manifest)

        return new_count

    # ── similarity search ─────────────────────────────────────────────────────

    def _compute_cosine(self, matrix: np.ndarray, q_arr: np.ndarray) -> np.ndarray:
        dot_products = np.dot(matrix, q_arr)
        mags = np.linalg.norm(matrix, axis=1)
        q_mag = np.linalg.norm(q_arr)
        if q_mag == 0:
            logger.warning("[RAG] Zero-magnitude query vector received.")
        denominators = mags * q_mag
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(denominators > 0, dot_products / denominators, 0.0)

    def retrieve_context(self, query: str, top_k: int = 3) -> str:
        query_vector = []
        try:
            query_vector = self._get_embedding(query, input_type="query")
        except Exception as e:
            logger.error(f"[RAG] Query embedding failed: {e}.")

        fallback_used = False

        if not query_vector:
            fallback_used = True
        elif len(self.chunks) == 0 or self.vectors_matrix.size == 0 or self.vectors_matrix.ndim < 2:
            logger.warning("[RAG] NumPy matrix cache is empty or corrupt. Falling back to ChromaDB...")
            fallback_used = True

        if not fallback_used:
            try:
                q_arr = np.array(query_vector, dtype=np.float32)

                # ponytail: cosine similarity is the standard and only required vector metric here
                sims = self._compute_cosine(self.vectors_matrix, q_arr)
                threshold = 0.15

                indices = np.argsort(sims)[::-1]

                top_results = []
                for idx in indices[:top_k]:
                    if sims[idx] > threshold:
                        top_results.append(self.chunks[idx])

                return "\n\n---\n\n".join(top_results)
            except Exception as e:
                logger.error(f"[RAG] NumPy similarity search failed: {e}. Falling back to ChromaDB...")
                fallback_used = True

        if fallback_used:
            if self._ensure_chroma_initialized() and self.collection:
                try:
                    if not query_vector:
                        query_vector = self._get_embedding(query, input_type="query")
                    if not query_vector:
                        logger.error("[RAG] Failed to generate query embedding for fallback.")
                        return ""

                    results = self.collection.query(
                        query_embeddings=[query_vector],
                        n_results=top_k
                    )
                    top_results = []
                    if results and "documents" in results and len(results["documents"]) > 0:
                        documents = results["documents"][0]
                        distances = results["distances"][0]
                        for doc, dist in zip(documents, distances):
                            if dist < 0.85:
                                top_results.append(doc)
                    logger.info("[RAG] Context retrieved from ChromaDB fallback.")
                    return "\n\n---\n\n".join(top_results)
                except Exception as ex:
                    logger.error(f"[RAG] Fallback ChromaDB query failed: {ex}. Returning empty context.")
                    return ""
            else:
                logger.warning("[RAG] ChromaDB fallback unavailable. Returning empty context.")
                return ""
