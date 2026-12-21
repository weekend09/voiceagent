"""Multi-source Qdrant knowledge base with FastEmbed and metadata filtering."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal, Protocol, Sequence

import numpy as np
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams

from voice_agent.config import DEFAULT_COLLECTION, TOP_K
from voice_agent.ingestion import CrawledPage, chunk_markdown


class Embedder(Protocol):
    """Minimal embedding protocol compatible with ``fastembed.TextEmbedding``."""

    def embed(self, documents: Sequence[str]) -> Any: ...


@dataclass(frozen=True)
class DocSource:
    """Metadata describing an indexed documentation source in Qdrant."""

    source_id: str
    name: str
    origin: str
    source_type: Literal["web", "file"]
    page_count: int
    chunk_count: int
    crawler_used: str
    indexed_at: str


@dataclass(frozen=True)
class RetrievedHit:
    """A retrieved documentation chunk with citation and relevance score."""

    content: str
    url: str
    title: str
    section: str
    source_id: str
    source_name: str
    source_type: str
    score: float


def create_qdrant_client(
    backend: Literal["cloud", "local", "memory"],
    *,
    qdrant_url: str = "",
    qdrant_api_key: str = "",
    local_path: str = "./.qdrant_local",
) -> QdrantClient:
    """Create a Qdrant client for Cloud, persistent local disk, or in-memory storage."""
    if backend == "cloud":
        if not qdrant_url.strip():
            raise ValueError("Qdrant Cloud selected without a Qdrant URL.")
        return QdrantClient(url=qdrant_url.strip(), api_key=qdrant_api_key.strip() or None)
    if backend == "memory":
        return QdrantClient(":memory:")
    return QdrantClient(path=local_path)


def create_embedding_model() -> TextEmbedding:
    """Instantiate the local FastEmbed model."""
    return TextEmbedding()


class KnowledgeBase:
    """Manages multi-source indexing and filtered semantic retrieval in Qdrant."""

    def __init__(
        self,
        client: QdrantClient,
        embedder: Embedder,
        collection_name: str = DEFAULT_COLLECTION,
    ) -> None:
        self.client = client
        self.embedder = embedder
        self.collection_name = collection_name

    def ensure_collection(self) -> None:
        """Create the Qdrant collection and payload indexes if they do not exist."""
        if not self.client.collection_exists(self.collection_name):
            probe = list(self.embedder.embed(["dimension probe"]))[0]
            dim = len(probe)
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
        for field in ("source_id", "source_name", "source_type"):
            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
            except Exception:
                # Local in-memory / disk Qdrant doesn't require server payload indexes.
                pass

    def rebuild_collection(self) -> None:
        """Drop and recreate the collection from scratch."""
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)
        self.ensure_collection()

    def remove_source(self, source_id: str) -> None:
        """Delete every chunk belonging to ``source_id``."""
        if not self.client.collection_exists(self.collection_name):
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="source_id",
                            match=models.MatchValue(value=source_id),
                        )
                    ]
                )
            ),
        )

    def index_pages(
        self,
        *,
        source_id: str,
        source_name: str,
        origin: str,
        source_type: Literal["web", "file"],
        crawler_used: str,
        pages: list[CrawledPage],
        batch_size: int = 64,
    ) -> DocSource:
        """Replace any prior chunks for ``source_id`` and index ``pages`` in batches."""
        self.ensure_collection()
        self.remove_source(source_id)

        indexed_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        records: list[dict[str, Any]] = []
        for page in pages:
            for chunk in chunk_markdown(page.content):
                records.append(
                    {
                        "content": chunk["content"],
                        "section": chunk["section"],
                        "chunk_index": chunk["chunk_index"],
                        "url": page.url,
                        "title": page.title,
                        "source_id": source_id,
                        "source_name": source_name,
                        "source_type": source_type,
                        "origin": origin,
                        "crawler_used": crawler_used,
                        "indexed_at": indexed_at,
                    }
                )

        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            vectors = list(self.embedder.embed([r["content"] for r in batch]))
            points = [
                models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vec.tolist() if isinstance(vec, np.ndarray) else list(vec),
                    payload=record,
                )
                for vec, record in zip(vectors, batch)
            ]
            self.client.upsert(collection_name=self.collection_name, points=points)

        return DocSource(
            source_id=source_id,
            name=source_name,
            origin=origin,
            source_type=source_type,
            page_count=len(pages),
            chunk_count=len(records),
            crawler_used=crawler_used,
            indexed_at=indexed_at,
        )

    def discover_sources(self) -> dict[str, DocSource]:
        """Reconstruct indexed ``DocSource`` entries from payloads in Qdrant."""
        if not self.client.collection_exists(self.collection_name):
            return {}

        grouped: dict[str, dict[str, Any]] = {}
        offset: Any = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                sid = payload.get("source_id")
                if not sid:
                    continue
                bucket = grouped.setdefault(
                    sid,
                    {
                        "name": payload.get("source_name", sid),
                        "origin": payload.get("origin", payload.get("url", "")),
                        "source_type": payload.get("source_type", "web"),
                        "crawler_used": payload.get("crawler_used", "unknown"),
                        "indexed_at": payload.get("indexed_at", ""),
                        "urls": set(),
                        "chunks": 0,
                    },
                )
                bucket["chunks"] += 1
                if payload.get("url"):
                    bucket["urls"].add(payload["url"])

            if next_offset is None:
                break
            offset = next_offset

        return {
            sid: DocSource(
                source_id=sid,
                name=info["name"],
                origin=info["origin"],
                source_type="file" if info["source_type"] == "file" else "web",
                page_count=len(info["urls"]),
                chunk_count=info["chunks"],
                crawler_used=info["crawler_used"],
                indexed_at=info["indexed_at"],
            )
            for sid, info in grouped.items()
        }

    def search(
        self,
        query: str,
        *,
        top_k: int = TOP_K,
        source_ids: Sequence[str] | None = None,
        source_types: Sequence[str] | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedHit]:
        """Embed ``query`` and search Qdrant with optional metadata filters."""
        if not self.client.collection_exists(self.collection_name):
            return []

        conditions: list[models.Condition] = []
        if source_ids:
            conditions.append(
                models.FieldCondition(
                    key="source_id",
                    match=models.MatchAny(any=list(source_ids)),
                )
            )
        if source_types:
            conditions.append(
                models.FieldCondition(
                    key="source_type",
                    match=models.MatchAny(any=list(source_types)),
                )
            )

        query_filter = models.Filter(must=conditions) if conditions else None
        query_vec = list(self.embedder.embed([query]))[0]
        vec_list = query_vec.tolist() if isinstance(query_vec, np.ndarray) else list(query_vec)

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=vec_list,
            query_filter=query_filter,
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
        )

        hits: list[RetrievedHit] = []
        for point in response.points:
            payload = point.payload or {}
            hits.append(
                RetrievedHit(
                    content=str(payload.get("content", "")),
                    url=str(payload.get("url", "")),
                    title=str(payload.get("title", "")),
                    section=str(payload.get("section", "")),
                    source_id=str(payload.get("source_id", "")),
                    source_name=str(payload.get("source_name", "")),
                    source_type=str(payload.get("source_type", "web")),
                    score=float(getattr(point, "score", 0.0) or 0.0),
                )
            )
        return hits
