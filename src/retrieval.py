from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


DISTANCES = {
    "cosine": Distance.COSINE,
    "dot": Distance.DOT,
    "euclid": Distance.EUCLID,
}


class QdrantRetrieval:
    def __init__(
        self,
        storage_path: str | Path,
        collection_name: str,
        vector_size: int | None = None,
        distance: str = "cosine",
    ) -> None:
        self.storage_path = Path(storage_path)
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.distance = DISTANCES[distance]
        self.client = QdrantClient(path=str(self.storage_path))

    def collection_exists(self) -> bool:
        if hasattr(self.client, "collection_exists"):
            return bool(self.client.collection_exists(self.collection_name))
        collections = self.client.get_collections().collections
        return any(collection.name == self.collection_name for collection in collections)

    def ensure_collection(self, recreate: bool = False) -> None:
        if self.vector_size is None:
            raise ValueError("vector_size is required to create a Qdrant collection.")
        if recreate and self.collection_exists():
            self.client.delete_collection(self.collection_name)
        if not self.collection_exists():
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.vector_size, distance=self.distance),
            )

    def upsert_embeddings(
        self,
        embeddings: np.ndarray,
        payloads: Iterable[dict[str, Any]],
        ids: Iterable[int] | None = None,
    ) -> None:
        embeddings = np.asarray(embeddings, dtype=np.float32)
        point_ids = list(range(len(embeddings))) if ids is None else list(ids)
        points = [
            PointStruct(id=int(point_id), vector=vector.tolist(), payload=dict(payload))
            for point_id, vector, payload in zip(point_ids, embeddings, payloads)
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> list[dict[str, Any]]:
        vector = np.asarray(query_vector, dtype=np.float32).tolist()
        if hasattr(self.client, "search"):
            points = self.client.search(
                collection_name=self.collection_name,
                query_vector=vector,
                limit=top_k,
                with_payload=True,
            )
        else:
            points = self.client.query_points(
                collection_name=self.collection_name,
                query=vector,
                limit=top_k,
                with_payload=True,
            ).points
        return [
            {
                "id": point.id,
                "score": float(point.score),
                "payload": point.payload or {},
            }
            for point in points
        ]

    def count(self) -> int:
        return int(self.client.count(collection_name=self.collection_name).count)

