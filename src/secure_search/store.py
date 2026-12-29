"""The Qdrant collection: one place that searches, and every path in it is filtered."""

from collections.abc import Iterable
from typing import Literal

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client import models as q

from .access import User, build_filter
from .sparse import document_vector, query_vector

Mode = Literal["dense", "bm25", "hybrid"]
CANDIDATES = 50


class Store:
    def __init__(self, client: QdrantClient, collection: str = "docs", hnsw_ef: int = 128):
        self.client, self.name, self.hnsw_ef = client, collection, hnsw_ef

    def create(self, size: int) -> None:
        if self.client.collection_exists(self.name):
            self.client.delete_collection(self.name)
        self.client.create_collection(
            self.name,
            vectors_config={"dense": q.VectorParams(size=size, distance=q.Distance.COSINE)},
            sparse_vectors_config={"bm25": q.SparseVectorParams(modifier=q.Modifier.IDF)},
            hnsw_config=q.HnswConfigDiff(m=16, ef_construct=128),
        )
        # Created before loading, so the index graph also links documents that share a value.
        for field, kind in {
            "acl": "keyword",
            "embargo_until": "integer",
            "year": "integer",
        }.items():
            self.client.create_payload_index(self.name, field, field_schema=kind, wait=True)

    def add(self, docs: list[dict], vectors: np.ndarray) -> None:
        points = [
            q.PointStruct(
                id=int(d["id"]),
                vector={
                    "dense": v.tolist(),
                    "bm25": document_vector(f"{d['title']} {d['abstract']}"),
                },
                payload={k: d[k] for k in ("title", "year", "acl", "embargo_until")},
            )
            for d, v in zip(docs, vectors, strict=True)
        ]
        self.client.upsert(self.name, points, wait=True)

    def search(
        self,
        user: User,
        text: str,
        vector: np.ndarray,
        *,
        mode: Mode = "hybrid",
        limit: int = 10,
        year_from: int | None = None,
        year_to: int | None = None,
    ) -> list[q.ScoredPoint]:
        allowed = build_filter(user, year_from, year_to)
        # Each branch carries the filter. Fusion would merge in whatever an unfiltered one found.
        branches = []
        if mode in ("dense", "hybrid"):
            params = q.SearchParams(hnsw_ef=self.hnsw_ef)
            branches.append(self._branch(vector.tolist(), "dense", allowed, params))
        if mode in ("bm25", "hybrid"):
            branches.append(self._branch(query_vector(text), "bm25", allowed))
        return self.client.query_points(
            self.name,
            prefetch=branches,
            query=q.FusionQuery(fusion=q.Fusion.RRF),
            limit=limit,
            with_payload=True,
        ).points

    def similar(self, user: User, doc_id: int, limit: int = 10) -> list[q.ScoredPoint] | None:
        """None when the document does not exist or is hidden: callers must not tell which."""
        allowed = build_filter(user)
        source, _ = self.client.scroll(
            self.name,
            scroll_filter=q.Filter(must=[allowed, q.HasIdCondition(has_id=[doc_id])]),
            limit=1,
            with_vectors=["dense"],
        )
        if not source:
            return None
        return self.client.query_points(
            self.name,
            query=source[0].vector["dense"],
            using="dense",
            query_filter=q.Filter(must=[allowed], must_not=[q.HasIdCondition(has_id=[doc_id])]),
            limit=limit,
        ).points

    def _branch(self, query, using: str, allowed: q.Filter, params=None) -> q.Prefetch:
        return q.Prefetch(query=query, using=using, filter=allowed, params=params, limit=CANDIDATES)


def batches(items: list, size: int) -> Iterable[slice]:
    for i in range(0, len(items), size):
        yield slice(i, i + size)
