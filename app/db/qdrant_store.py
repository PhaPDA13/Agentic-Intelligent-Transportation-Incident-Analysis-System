"""Qdrant vector store and Markdown chunking for Traffic Law & Protocol RAG."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
import uuid
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import RLock
from typing import Any, Callable, Protocol, Sequence

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_HEADING_RE = re.compile(r"^(#{2,3})\s+(.+?)\s*$")
_UUID_NAMESPACE = uuid.UUID("7f3f9a1c-5b2e-4f10-9c74-2a4e8c9d1b63")


@dataclass(frozen=True)
class KnowledgeChunk:
    """One section chunk extracted from a knowledge base document."""

    chunk_id: str
    source: str
    title: str
    section: str
    category: str
    text: str


@dataclass(frozen=True)
class RetrievedDocument:
    """Search result returned from Qdrant or any LawRetriever."""

    score: float
    source: str
    title: str
    section: str
    category: str
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LawRetriever(Protocol):
    def search(self, query: str, top_k: int = 3) -> list[RetrievedDocument]: ...


def normalize_text(text: str) -> str:
    """Lowercase and strip Vietnamese diacritics so lexical hashing matches both forms."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    without_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return without_marks.replace("đ", "d")


class SimpleHashEmbedder:
    """Deterministic local n-gram hash embedder (no API key or model download required).

    Suitable for local development and offline RAG wiring in Qdrant; swap with a
    dense embedding model (e.g. Gemini embeddings or bge-m3) for production quality.
    """

    def __init__(self, dim: int = 384) -> None:
        if dim < 32:
            raise ValueError("Embedding dimension must be at least 32.")
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        tokens = _TOKEN_RE.findall(normalize_text(text))
        vec = [0.0] * self.dim
        if not tokens:
            return vec

        features = list(tokens)
        features.extend(f"{a}_{b}" for a, b in zip(tokens, tokens[1:]))
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


def load_markdown_chunks(path: str | Path) -> list[KnowledgeChunk]:
    """Split a Markdown file by level-2/3 headings into structured RAG chunks."""
    file_path = Path(path)
    raw = file_path.read_text(encoding="utf-8")
    lines = raw.splitlines()

    doc_title = file_path.stem
    for line in lines:
        if line.startswith("# ") and not line.startswith("##"):
            doc_title = line[2:].strip()
            break

    chunks: list[KnowledgeChunk] = []
    current_section: str | None = None
    buffer: list[str] = []

    def _flush() -> None:
        if current_section is None:
            return
        body = "\n".join(buffer).strip()
        if not body:
            return
        cat_match = re.search(r"\(([a-zA-Z0-9_]+)\)\s*$", current_section)
        category = cat_match.group(1) if cat_match else "general"
        chunk_id = str(uuid.uuid5(_UUID_NAMESPACE, f"{file_path.name}::{current_section}"))
        chunks.append(
            KnowledgeChunk(
                chunk_id=chunk_id,
                source=file_path.name,
                title=doc_title,
                section=current_section,
                category=category,
                text=f"{current_section}\n{body}",
            )
        )

    for line in lines:
        match = _HEADING_RE.match(line)
        if match:
            _flush()
            current_section = match.group(2).strip()
            buffer = []
        elif current_section is not None:
            buffer.append(line)

    _flush()
    return chunks


def load_knowledge_base_chunks(kb_dir: str | Path) -> list[KnowledgeChunk]:
    """Load all Markdown chunks from a knowledge base directory."""
    directory = Path(kb_dir)
    if not directory.is_dir():
        raise NotADirectoryError(f"Knowledge base directory not found: {directory}")
    chunks: list[KnowledgeChunk] = []
    for md_file in sorted(directory.glob("*.md")):
        chunks.extend(load_markdown_chunks(md_file))
    return chunks


def _in_use(directory: Path) -> bool:
    """Probe the embedded client's lock before it opens any SQLite files on Windows."""
    import portalocker

    path = directory / ".lock"
    if not path.is_file():
        return False
    with path.open("r+") as stream:
        try:
            portalocker.lock(stream, portalocker.LOCK_EX | portalocker.LOCK_NB)
        except portalocker.exceptions.LockException:
            return True
        portalocker.unlock(stream)
    return False


class QdrantLawStore:
    """Manages indexing and semantic/vector search against Qdrant."""

    def __init__(
        self,
        collection_name: str = "traffic_laws",
        url: str | None = None,
        api_key: str | None = None,
        local_path: str | Path | None = None,
        embedder: SimpleHashEmbedder | None = None,
        embed_fn: Callable[[str], list[float]] | None = None,
        vector_size: int | None = None,
    ) -> None:
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams
        except ImportError as exc:
            raise ImportError(
                "qdrant-client is required for QdrantLawStore. "
                "Install it with: pip install qdrant-client"
            ) from exc

        self._lock = RLock()
        self._directory: Path | None = None
        self._chunks: list[KnowledgeChunk] | None = None
        self._Distance = Distance
        self._VectorParams = VectorParams
        self.collection_name = collection_name

        if embed_fn is not None:
            self._embed_fn = embed_fn
            self.vector_size = vector_size or len(embed_fn("dimension_probe"))
        else:
            default_embedder = embedder or SimpleHashEmbedder(dim=vector_size or 384)
            self._embed_fn = default_embedder.embed
            self.vector_size = default_embedder.dim

        if url:
            self.client = QdrantClient(url=url, api_key=api_key)
            self.location = url
        elif local_path is not None and str(local_path) != ":memory:":
            target = Path(local_path)
            target.mkdir(parents=True, exist_ok=True)
            busy = _in_use(target)
            if not busy:
                try:
                    self.client = QdrantClient(path=str(target), force_disable_check_same_thread=True)
                    self.location = target.as_posix()
                except RuntimeError as exc:
                    # Another process can acquire the lock between our probe and initialization.
                    if "already accessed" not in str(exc):
                        raise
                    busy = True
            if busy:
                warnings.warn("Local Qdrant in use. Indexing Markdown in memory for this process.", RuntimeWarning)
                self.client = QdrantClient(location=":memory:")
                self.location = ":memory:"
        else:
            self.client = QdrantClient(location=":memory:")
            self.location = ":memory:"

        try:
            self.ensure_collection()
        except Exception:
            self.client.close()
            raise

    def ensure_collection(self) -> None:
        existing = {col.name for col in self.client.get_collections().collections}
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=self._VectorParams(size=self.vector_size, distance=self._Distance.COSINE),
            )

    def index_chunks(self, chunks: Sequence[KnowledgeChunk]) -> int:
        if not chunks:
            return 0
        from qdrant_client.models import PointStruct

        points = [
            PointStruct(
                id=chunk.chunk_id,
                vector=self._embed_fn(chunk.text),
                payload={
                    "source": chunk.source,
                    "title": chunk.title,
                    "section": chunk.section,
                    "category": chunk.category,
                    "text": chunk.text,
                },
            )
            for chunk in chunks
        ]
        with self._lock:
            self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def index_directory(self, kb_dir: str | Path) -> int:
        """Synchronize only points created by this Markdown indexer, including removals."""
        with self._lock:
            self._directory = Path(kb_dir)
            chunks = load_knowledge_base_chunks(self._directory)
            if self._chunks == chunks:
                return len(chunks)
            existing = {}
            offset = None
            while True:
                points, offset = self.client.scroll(
                    collection_name=self.collection_name, offset=offset, limit=128,
                    with_payload=True, with_vectors=False,
                )
                for point in points:
                    payload = point.payload or {}
                    identity = f"{payload.get('source')}::{payload.get('section')}"
                    if str(point.id) == str(uuid.uuid5(_UUID_NAMESPACE, identity)):
                        existing[str(point.id)] = payload
                if offset is None:
                    break
            changed = [
                chunk for chunk in chunks
                if any(existing.get(chunk.chunk_id, {}).get(k) != getattr(chunk, k)
                       for k in ("source", "title", "category", "section", "text"))
            ]
            self.index_chunks(changed)
            stale = existing.keys() - {chunk.chunk_id for chunk in chunks}
            if stale:
                self.client.delete(collection_name=self.collection_name, points_selector=list(stale), wait=True)
            self._chunks = chunks
            return len(chunks)

    def close(self) -> None:
        with self._lock:
            self.client.close()

    def count(self) -> int:
        with self._lock:
            return int(self.client.count(collection_name=self.collection_name, exact=True).count)

    def search(self, query: str, top_k: int = 3) -> list[RetrievedDocument]:
        with self._lock:
            if self._directory is not None:
                self.index_directory(self._directory)
            return self._search(query, top_k)

    def _search(self, query: str, top_k: int) -> list[RetrievedDocument]:
        vector = self._embed_fn(query)
        if hasattr(self.client, "query_points"):
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=vector,
                limit=top_k,
                with_payload=True,
            )
            hits = response.points
        else:
            hits = self.client.search(
                collection_name=self.collection_name,
                query_vector=vector,
                limit=top_k,
                with_payload=True,
            )

        results: list[RetrievedDocument] = []
        for hit in hits:
            payload = hit.payload or {}
            results.append(
                RetrievedDocument(
                    score=float(hit.score),
                    source=str(payload.get("source", "")),
                    title=str(payload.get("title", "")),
                    section=str(payload.get("section", "")),
                    category=str(payload.get("category", "general")),
                    text=str(payload.get("text", "")),
                )
            )
        return results
