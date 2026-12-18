from datetime import datetime
from pathlib import Path
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    Range,
    VectorParams,
)

from app.core.config import settings
from app.vision.analyzer import PhotoFeatures


def _photo_point_id(photo_id: str) -> str:
    """Deterministic UUIDv5 so re-scanning the same photo performs idempotent upsert."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"moments-photo:{photo_id}"))


class QdrantPhotoVectorStore:
    """
    Qdrant vector store supporting both Docker server (QDRANT_URL)
    and zero-setup local on-disk persistence (QDRANT_LOCAL_PATH).
    """

    def __init__(
        self,
        *,
        vector_dim: int,
        collection_name: str | None = None,
        qdrant_url: str | None = None,
        local_path: Path | None = None,
    ) -> None:
        self.vector_dim = vector_dim
        self.collection_name = collection_name or settings.qdrant_collection
        url = qdrant_url if qdrant_url is not None else settings.qdrant_url

        if url:
            self.mode = f"remote({url})"
            self._client = QdrantClient(url=url)
        else:
            path = local_path or settings.qdrant_local_path
            path.mkdir(parents=True, exist_ok=True)
            self.mode = f"local({path})"
            self._client = QdrantClient(path=str(path))

        self._ensure_collection()

    def _ensure_collection(self) -> None:
        existing = [c.name for c in self._client.get_collections().collections]
        if self.collection_name not in existing:
            self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_dim, distance=Distance.COSINE
                ),
            )
            return

        info = self._client.get_collection(self.collection_name)
        current_dim = info.config.params.vectors.size  # type: ignore[union-attr]
        if current_dim != self.vector_dim:
            # Recreate if user switched embedder backend (e.g. 64-D fast -> 512-D CLIP)
            self._client.recreate_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_dim, distance=Distance.COSINE
                ),
            )

    def upsert_photo(self, feat: PhotoFeatures, vector: list[float]) -> None:
        taken_ts = datetime.fromisoformat(feat.taken_at).timestamp()
        point = PointStruct(
            id=_photo_point_id(feat.photo_id),
            vector=vector,
            payload={
                "photo_id": feat.photo_id,
                "taken_ts": taken_ts,
                "is_usable": feat.is_usable,
                "dominant_hex": feat.dominant_hex,
                "lab_l": feat.lab_l,
                "lab_a": feat.lab_a,
                "lab_b": feat.lab_b,
            },
        )
        self._client.upsert(collection_name=self.collection_name, points=[point])

    def count(self) -> int:
        return int(self._client.count(collection_name=self.collection_name).count)

    def clear_all(self) -> None:
        """Delete all points in-place without unlinking storage.sqlite (Windows file-lock safe)."""
        self._client.delete(
            collection_name=self.collection_name,
            points_selector=FilterSelector(filter=Filter()),
        )

    def get_vector(self, photo_id: str) -> list[float] | None:
        pts = self._client.retrieve(
            collection_name=self.collection_name,
            ids=[_photo_point_id(photo_id)],
            with_vectors=True,
        )
        if not pts:
            return None
        vec = pts[0].vector
        return list(vec) if isinstance(vec, list) else None

    def existing_photo_ids(self, photo_ids: list[str]) -> set[str]:
        """Batch check which photo_ids already have vectors stored in Qdrant."""
        if not photo_ids:
            return set()
        id_map = {_photo_point_id(pid): pid for pid in photo_ids}
        pts = self._client.retrieve(
            collection_name=self.collection_name,
            ids=list(id_map.keys()),
            with_vectors=False,
            with_payload=False,
        )
        return {id_map[str(pt.id)] for pt in pts if str(pt.id) in id_map}

    def search_similar(
        self,
        *,
        query_vector: list[float],
        exclude_photo_id: str,
        exclude_photo_ids: set[str] | list[str] | None = None,
        min_taken_ts: float | None = None,
        max_taken_ts: float | None = None,
        top_k: int = 12,
    ) -> list[tuple[str, float]]:
        """Filtered cosine vector search inside Qdrant (usable photos + optional time window)."""
        must_conditions = [
            FieldCondition(key="is_usable", match=MatchValue(value=True))
        ]
        if min_taken_ts is not None and max_taken_ts is not None:
            must_conditions.append(
                FieldCondition(
                    key="taken_ts",
                    range=Range(gte=min_taken_ts, lte=max_taken_ts),
                )
            )

        excluded = {exclude_photo_id}
        if exclude_photo_ids:
            excluded.update(exclude_photo_ids)

        query_filter = Filter(
            must=must_conditions,
            must_not=[
                FieldCondition(key="photo_id", match=MatchValue(value=pid))
                for pid in sorted(excluded)
            ],
        )

        response = self._client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

        results: list[tuple[str, float]] = []
        for pt in response.points:
            payload = pt.payload or {}
            pid = payload.get("photo_id")
            if pid:
                results.append((str(pid), round(float(pt.score), 4)))
        return results
