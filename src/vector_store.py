"""ChromaDB vector store with section-aware chunking and hybrid lexical boost."""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import threading
from pathlib import Path
from typing import Any

from src.config import CHROMA_DIR, DOCS_DIR, resolve_llm_provider
from src.schemas import EvidenceItem

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "does", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to",
    "was", "what", "when", "where", "which", "who", "with", "our", "its",
}


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9][a-z0-9._-]*", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def _local_hash_embedding(text: str, dim: int = 384) -> list[float]:
    """Deterministic lightweight embedding for zero-key offline ChromaDB usage."""
    vec = [0.0] * dim
    tokens = _tokenize(text)
    if not tokens:
        return vec
    # Include unigrams and adjacent bigrams for richer phrase similarity
    features = tokens + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest[:4], "little")
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        idx = h % dim
        vec[idx] += sign
        # Also boost character 4-grams for exact code/ID matching
        if len(feat) >= 4:
            for j in range(0, min(len(feat) - 3, 6)):
                ng = hashlib.md5(feat[j:j+4].encode("utf-8")).digest()
                vec[int.from_bytes(ng[:4], "little") % dim] += 0.35 * sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _lexical_overlap_score(query: str, content: str) -> float:
    q_tokens = set(_tokenize(query))
    if not q_tokens:
        return 0.0
    c_tokens = set(_tokenize(content))
    if not c_tokens:
        return 0.0
    overlap = len(q_tokens & c_tokens)
    base = overlap / len(q_tokens)
    # Extra bonus for exact uppercase/code/number tokens like INC-2026-041, AES-256-GCM
    exact_codes = re.findall(r"\b[A-Z]{2,}-\d{2,}(?:-\d+)?\b|\bTLS\s*\d\.\d\b|\bAES-\d+-[A-Z]+\b", query)
    if exact_codes:
        hits = sum(1 for code in exact_codes if code.lower() in content.lower())
        base = min(1.0, base + 0.35 * (hits / len(exact_codes)))
    return round(min(1.0, base), 4)


def chunk_markdown(text: str, filename: str, max_chars: int = 1200) -> list[dict[str, Any]]:
    """Split markdown by ## headings, keeping file#section metadata intact."""
    sections = re.split(r"(?m)^(?=##\s+)", text.strip())
    chunks: list[dict[str, Any]] = []
    seen_ids: dict[str, int] = {}
    doc_title = filename

    def _unique_id(base_slug: str) -> str:
        raw_id = f"{filename}#{base_slug}"
        count = seen_ids.get(raw_id, 0) + 1
        seen_ids[raw_id] = count
        return raw_id if count == 1 else f"{raw_id}-{count}"

    for raw_sec in sections:
        sec = raw_sec.strip()
        if not sec:
            continue
        lines = sec.splitlines()
        first = lines[0].strip()
        if first.startswith("# "):
            doc_title = first.lstrip("# ").strip()
            sec_title = "Title"
        elif first.startswith("## "):
            sec_title = first.lstrip("# ").strip()
        else:
            sec_title = "General"

        # If a section is very large, split on paragraphs with small overlap
        slug = re.sub(r"[^a-z0-9]+", "-", sec_title.lower()).strip("-") or "section"
        if len(sec) <= max_chars:
            chunks.append(
                {
                    "id": _unique_id(slug),
                    "source_id": f"{filename}#{sec_title}",
                    "title": f"{doc_title} — {sec_title}",
                    "content": sec,
                    "filename": filename,
                    "section": sec_title,
                }
            )
        else:
            # Split on blank lines, numbered items (e.g. "12. "), or single lines if PDF lacks \n\n
            if "\n\n" in sec:
                paragraphs = [p.strip() for p in sec.split("\n\n") if p.strip()]
            else:
                q_split = re.split(r"(?m)(?=^\d{1,2}\.\s+)", sec)
                paragraphs = [p.strip() for p in q_split if p.strip()]
                if len(paragraphs) <= 1:
                    paragraphs = [p.strip() for p in sec.splitlines() if p.strip()]
            buf: list[str] = []
            buf_len = 0
            part = 1
            for para in paragraphs:
                if buf and buf_len + len(para) > max_chars:
                    chunks.append(
                        {
                            "id": _unique_id(f"{slug}-{part}"),
                            "source_id": f"{filename}#{sec_title} (p{part})",
                            "title": f"{doc_title} — {sec_title} (Part {part})",
                            "content": "\n\n".join(buf),
                            "filename": filename,
                            "section": sec_title,
                        }
                    )
                    part += 1
                    buf = [buf[-1], para]
                    buf_len = len(buf[0]) + len(para)
                else:
                    buf.append(para)
                    buf_len += len(para)
            if buf:
                chunks.append(
                    {
                        "id": _unique_id(f"{slug}-{part}"),
                        "source_id": f"{filename}#{sec_title} (p{part})",
                        "title": f"{doc_title} — {sec_title} (Part {part})",
                        "content": "\n\n".join(buf),
                        "filename": filename,
                        "section": sec_title,
                    }
                )
    return chunks


class LocalEmbeddingFunction:
    """Chroma-compatible embedding wrapper using deterministic local vectors."""

    @staticmethod
    def name() -> str:
        return "local-hash-384"

    def is_legacy(self) -> bool:
        return False

    @staticmethod
    def supported_spaces() -> list[str]:
        return ["cosine", "l2", "ip"]

    def get_config(self) -> dict[str, Any]:
        return {"name": self.name(), "dim": 384}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "LocalEmbeddingFunction":
        return LocalEmbeddingFunction()

    def __call__(self, input: list[str]) -> list[list[float]]:
        return [_local_hash_embedding(doc) for doc in input]

    def embed_query(self, input: list[str]) -> list[list[float]]:
        return [_local_hash_embedding(doc) for doc in input]


class DocumentVectorStore:
    """Persistent ChromaDB store over NovaCloud & user-uploaded documents."""

    def __init__(self, docs_dir: Path = DOCS_DIR, persist_dir: Path = CHROMA_DIR):
        self.docs_dir = docs_dir
        self.persist_dir = persist_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._use_openai_emb = (
            resolve_llm_provider() == "openai" and bool(os.getenv("OPENAI_API_KEY", "").strip())
        )
        self._collection_name = (
            "novacloud_docs_openai" if self._use_openai_emb else "novacloud_docs_local"
        )
        self._chunks_cache: list[dict[str, Any]] = []
        self._collection = self._init_chroma()
        self.ensure_indexed()

    def _init_chroma(self):
        import chromadb
        from chromadb.api.shared_system_client import SharedSystemClient

        def _open_client():
            return chromadb.PersistentClient(path=str(self.persist_dir))

        try:
            self._chroma_client = _open_client()
        except Exception:
            # Clear any poisoned ChromaDB SharedSystemClient state and rebuild DB if corrupted
            try:
                SharedSystemClient.clear_system_cache()
            except Exception:
                pass
            try:
                self._chroma_client = _open_client()
            except Exception:
                shutil.rmtree(self.persist_dir, ignore_errors=True)
                self.persist_dir.mkdir(parents=True, exist_ok=True)
                try:
                    SharedSystemClient.clear_system_cache()
                except Exception:
                    pass
                self._chroma_client = _open_client()

        if self._use_openai_emb:
            from chromadb.utils import embedding_functions

            emb_fn = embedding_functions.OpenAIEmbeddingFunction(
                api_key=os.getenv("OPENAI_API_KEY"),
                model_name=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            )
            return self._chroma_client.get_or_create_collection(
                name=self._collection_name,
                embedding_function=emb_fn,
                metadata={"hnsw:space": "cosine"},
            )
        return self._chroma_client.get_or_create_collection(
            name=self._collection_name,
            embedding_function=LocalEmbeddingFunction(),
            metadata={"hnsw:space": "cosine"},
        )

    def _fallback_to_local_collection(self) -> None:
        self._use_openai_emb = False
        self._collection_name = "novacloud_docs_local"
        self._collection = self._chroma_client.get_or_create_collection(
            name=self._collection_name,
            embedding_function=LocalEmbeddingFunction(),
            metadata={"hnsw:space": "cosine"},
        )

    def _load_all_chunks(self) -> list[dict[str, Any]]:
        chunks: list[dict[str, Any]] = []
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        for path in sorted(self.docs_dir.iterdir()):
            if not path.is_file():
                continue
            ext = path.suffix.lower()
            if ext in {".md", ".txt"}:
                text = path.read_text(encoding="utf-8", errors="replace")
                chunks.extend(chunk_markdown(text, path.name))
            elif ext == ".pdf":
                text = self._extract_pdf(path)
                if text.strip():
                    chunks.extend(chunk_markdown(text, path.name))
        return chunks

    @staticmethod
    def _extract_pdf(path: Path) -> str:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            t = page.extract_text() or ""
            if t.strip():
                pages.append(f"## Page {idx}\n{t.strip()}")
        return "\n\n".join(pages)

    def ensure_indexed(self, force: bool = False) -> int:
        chunks = self._load_all_chunks()
        self._chunks_cache = chunks
        if not chunks:
            return 0
        existing_ids = set(self._collection.get(include=[])["ids"])
        chunk_ids = [c["id"] for c in chunks]
        if force or set(chunk_ids) != existing_ids:
            try:
                if existing_ids:
                    self._collection.delete(ids=list(existing_ids))
                self._collection.upsert(
                    ids=chunk_ids,
                    documents=[c["content"] for c in chunks],
                    metadatas=[
                        {
                            "source_id": c["source_id"],
                            "title": c["title"],
                            "filename": c["filename"],
                            "section": c["section"],
                        }
                        for c in chunks
                    ],
                )
            except Exception:
                if not self._use_openai_emb:
                    raise
                # Gracefully degrade to local ChromaDB embeddings if OpenAI key has no quota/credits
                self._fallback_to_local_collection()
                return self.ensure_indexed(force=force)
        return len(chunks)

    def add_document(self, filename: str, content_bytes: bytes) -> int:
        """Save an uploaded file into docs_dir and re-index it."""
        safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(filename).name)
        target = self.docs_dir / safe_name
        target.write_bytes(content_bytes)
        return self.ensure_indexed(force=True)

    def delete_document(self, filename: str) -> int:
        """Remove a document from docs_dir and re-index the vector store."""
        safe_name = Path(filename).name
        target = self.docs_dir / safe_name
        if target.exists() and target.is_file():
            target.unlink()
        return self.ensure_indexed(force=True)

    def list_documents(self) -> list[dict[str, Any]]:
        docs: list[dict[str, Any]] = []
        for path in sorted(self.docs_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in {".md", ".txt", ".pdf"}:
                docs.append(
                    {
                        "filename": path.name,
                        "size_bytes": path.stat().st_size,
                        "chunks": sum(1 for c in self._chunks_cache if c["filename"] == path.name),
                    }
                )
        return docs

    def search(self, query: str, top_k: int = 4, filename_filter: str | None = None) -> list[EvidenceItem]:
        """Hybrid vector + lexical search returning ranked EvidenceItem list."""
        self.ensure_indexed(force=False)
        count = self._collection.count()
        if count == 0:
            return []
        fetch_k = min(count, max(top_k * 8, 40))
        query_kwargs: dict[str, Any] = {
            "query_texts": [query],
            "n_results": fetch_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if filename_filter:
            query_kwargs["where"] = {"filename": filename_filter}
        res = self._collection.query(**query_kwargs)
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]

        q_num_match = re.search(r"\b(?:question|q|prob(?:lem)?)\s*#?\s*(\d{1,3})\b", query, re.IGNORECASE)
        q_num = q_num_match.group(1) if q_num_match else None

        scored: list[EvidenceItem] = []
        for doc, meta, dist in zip(docs, metas, dists):
            vec_sim = max(0.0, min(1.0, 1.0 - float(dist)))
            lex_sim = _lexical_overlap_score(query, f"{meta['title']} {doc}")
            num_bonus = 0.0
            if q_num and re.search(rf"(?m)^\s*{re.escape(q_num)}[\.\)]\s+", doc):
                num_bonus = 0.35
            hybrid = round(min(1.0, 0.45 * vec_sim + 0.55 * lex_sim + num_bonus), 4)
            scored.append(
                EvidenceItem(
                    source_type="documents",
                    source_id=meta["source_id"],
                    title=meta["title"],
                    content=doc,
                    score=hybrid,
                    is_live=True,
                    metadata={
                        "filename": meta["filename"],
                        "section": meta["section"],
                        "vector_score": round(vec_sim, 4),
                        "lexical_score": lex_sim,
                    },
                )
            )
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]


_STORE_INSTANCE: DocumentVectorStore | None = None
_STORE_LOCK = threading.Lock()


def get_vector_store() -> DocumentVectorStore:
    global _STORE_INSTANCE
    if _STORE_INSTANCE is None:
        with _STORE_LOCK:
            if _STORE_INSTANCE is None:
                _STORE_INSTANCE = DocumentVectorStore()
    return _STORE_INSTANCE
