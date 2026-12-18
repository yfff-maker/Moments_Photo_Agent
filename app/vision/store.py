from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
import sqlite3

import numpy as np

from app.core.config import settings
from app.vision.analyzer import PhotoFeatures, analyze_photo, lab_delta_e
from app.vision.embedder import BaseVisualEmbedder, visual_embedder
from app.vision.vector_store import QdrantPhotoVectorStore

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}


def _strategy_limits(strategy_mode: str) -> tuple[float, float]:
    """Return (max_hours, max_delta_e) for each progressive relaxation stage."""
    if strategy_mode == "strict_trip":
        return 24.0, 28.0
    if strategy_mode == "relaxed_vibe":
        return 24.0 * 30, 32.0
    return 24.0 * 3650, 45.0


class BasePhotoRetriever(ABC):
    """Abstract retriever interface for M1 metadata and M2 Qdrant+RRF hybrid recall."""

    @abstractmethod
    def recall(
        self,
        *,
        hero_photo_id: str,
        strategy_mode: str,
        user_intent: str = "",
        recall_mode: str = "hybrid_rrf",
        top_k: int = 12,
        exclude_photo_ids: set[str] | None = None,
        max_hours_override: float | None = None,
        max_delta_e_override: float | None = None,
        text_weight: float = 0.3,
    ) -> list[dict]: ...


class SQLiteAlbumStore(BasePhotoRetriever):
    """Persistent SQLite photo index + multi-strategy (time + CIELAB tone) retriever."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS photos (
                    photo_id TEXT PRIMARY KEY,
                    file_path TEXT NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    taken_at TEXT NOT NULL,
                    lab_l REAL NOT NULL,
                    lab_a REAL NOT NULL,
                    lab_b REAL NOT NULL,
                    dominant_hex TEXT NOT NULL,
                    sharpness REAL NOT NULL,
                    is_usable INTEGER NOT NULL,
                    reject_reason TEXT NOT NULL
                )
                """
            )

    def upsert(self, feat: PhotoFeatures) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO photos (
                    photo_id, file_path, width, height, taken_at,
                    lab_l, lab_a, lab_b, dominant_hex, sharpness, is_usable, reject_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(photo_id) DO UPDATE SET
                    file_path=excluded.file_path,
                    width=excluded.width,
                    height=excluded.height,
                    taken_at=excluded.taken_at,
                    lab_l=excluded.lab_l,
                    lab_a=excluded.lab_a,
                    lab_b=excluded.lab_b,
                    dominant_hex=excluded.dominant_hex,
                    sharpness=excluded.sharpness,
                    is_usable=excluded.is_usable,
                    reject_reason=excluded.reject_reason
                """,
                (
                    feat.photo_id,
                    feat.file_path,
                    feat.width,
                    feat.height,
                    feat.taken_at,
                    feat.lab_l,
                    feat.lab_a,
                    feat.lab_b,
                    feat.dominant_hex,
                    feat.sharpness,
                    1 if feat.is_usable else 0,
                    feat.reject_reason,
                ),
            )

    def clear_all(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM photos")

    def scan_directory(
        self,
        folder: Path,
        *,
        embedder: BaseVisualEmbedder | None = None,
        vstore: QdrantPhotoVectorStore | None = None,
        force_reembed: bool = False,
        replace_existing: bool = False,
        recursive: bool = False,
    ) -> dict:
        iterator = folder.rglob("*") if recursive else folder.iterdir()
        image_paths = sorted(
            p for p in iterator if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
        )
        if replace_existing and not image_paths:
            raise ValueError(f"目录 {folder} 中未找到支持的图片文件（jpg/png/webp/heic）")

        if replace_existing:
            self.clear_all()
            if vstore is not None:
                vstore.clear_all()

        scanned = 0
        usable = 0
        rejected = 0
        vectors_indexed = 0
        vectors_skipped = 0
        usable_items: list[tuple[PhotoFeatures, Path]] = []
        for p in image_paths:
            try:
                feat = analyze_photo(p)
            except Exception:
                rejected += 1
                continue
            self.upsert(feat)
            scanned += 1
            if feat.is_usable:
                usable += 1
                usable_items.append((feat, p))
            else:
                rejected += 1

        if embedder is not None and vstore is not None and usable_items:
            if force_reembed or replace_existing:
                to_embed = usable_items
            else:
                already_indexed = vstore.existing_photo_ids(
                    [feat.photo_id for feat, _ in usable_items]
                )
                to_embed = [
                    (feat, p)
                    for feat, p in usable_items
                    if feat.photo_id not in already_indexed
                ]
                vectors_skipped = len(usable_items) - len(to_embed)

            if to_embed:
                vecs = embedder.embed_images([p for _, p in to_embed])
                for (feat, _), vec in zip(to_embed, vecs):
                    vstore.upsert_photo(feat, vec)
                    vectors_indexed += 1

        return {
            "scanned": scanned,
            "usable": usable,
            "rejected": rejected,
            "vectors_indexed": vectors_indexed,
            "vectors_skipped": vectors_skipped,
            "replaced": replace_existing,
            "recursive": recursive,
        }

    def reindex_vectors(
        self,
        *,
        embedder: BaseVisualEmbedder,
        vstore: QdrantPhotoVectorStore,
    ) -> dict:
        """Re-embed all usable photos currently in SQLite into Qdrant (e.g. after switching embedder)."""
        rows = self.list_photos(usable_only=True)
        items: list[tuple[PhotoFeatures, Path]] = []
        missing_files = 0
        for r in rows:
            p = Path(r["file_path"])
            if not p.exists():
                missing_files += 1
                continue
            feat = PhotoFeatures(
                photo_id=r["photo_id"],
                file_path=r["file_path"],
                width=r["width"],
                height=r["height"],
                taken_at=r["taken_at"],
                lab_l=r["lab_l"],
                lab_a=r["lab_a"],
                lab_b=r["lab_b"],
                dominant_hex=r["dominant_hex"],
                sharpness=r["sharpness"],
                is_usable=bool(r["is_usable"]),
                reject_reason=r["reject_reason"],
            )
            items.append((feat, p))

        indexed = 0
        if items:
            vecs = embedder.embed_images([p for _, p in items])
            for (feat, _), vec in zip(items, vecs):
                vstore.upsert_photo(feat, vec)
                indexed += 1
        return {
            "usable_in_db": len(rows),
            "vectors_indexed": indexed,
            "missing_files": missing_files,
        }

    def get_photo(self, photo_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM photos WHERE photo_id = ?", (photo_id,)
            ).fetchone()
            return dict(row) if row else None

    def list_photos(self, usable_only: bool = False) -> list[dict]:
        sql = "SELECT * FROM photos"
        if usable_only:
            sql += " WHERE is_usable = 1"
        sql += " ORDER BY taken_at DESC"
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql).fetchall()]

    def count(self) -> tuple[int, int]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0]
            usable = conn.execute(
                "SELECT COUNT(*) FROM photos WHERE is_usable = 1"
            ).fetchone()[0]
            return total, usable

    def recall(
        self,
        *,
        hero_photo_id: str,
        strategy_mode: str,
        user_intent: str = "",
        recall_mode: str = "metadata_only",
        top_k: int = 12,
        exclude_photo_ids: set[str] | None = None,
        max_hours_override: float | None = None,
        max_delta_e_override: float | None = None,
        text_weight: float = 0.3,
    ) -> list[dict]:
        hero = self.get_photo(hero_photo_id)
        if not hero:
            raise ValueError(f"Hero photo not found: {hero_photo_id}")

        hero_lab = (hero["lab_l"], hero["lab_a"], hero["lab_b"])
        hero_dt = datetime.fromisoformat(hero["taken_at"])
        default_hours, default_delta_e = _strategy_limits(strategy_mode)
        max_hours = max_hours_override if max_hours_override is not None else default_hours
        max_delta_e = (
            max_delta_e_override if max_delta_e_override is not None else default_delta_e
        )
        excluded = {hero_photo_id} | set(exclude_photo_ids or set())

        candidates: list[dict] = []
        for row in self.list_photos(usable_only=True):
            if row["photo_id"] in excluded:
                continue
            dt = datetime.fromisoformat(row["taken_at"])
            time_diff_hours = abs((dt - hero_dt).total_seconds()) / 3600.0
            delta_e = lab_delta_e(hero_lab, (row["lab_l"], row["lab_a"], row["lab_b"]))

            if time_diff_hours > max_hours or delta_e > max_delta_e:
                continue

            color_score = max(0.0, 1.0 - delta_e / 60.0)
            time_score = 1.0 / (1.0 + time_diff_hours / 48.0)
            meta_score = round(0.7 * color_score + 0.3 * time_score, 4)

            candidates.append(
                {
                    "photo_id": row["photo_id"],
                    "file_path": row["file_path"],
                    "dominant_hex": row["dominant_hex"],
                    "taken_at": row["taken_at"],
                    "color_delta_e": delta_e,
                    "time_diff_hours": round(time_diff_hours, 1),
                    "metadata_score": meta_score,
                    "vector_score": 0.0,
                    "rrf_score": meta_score,
                }
            )

        candidates.sort(key=lambda c: c["metadata_score"], reverse=True)
        return candidates[:top_k]


class HybridPhotoRetriever(BasePhotoRetriever):
    """
    M2 Hybrid Multimodal Retriever:
      1) Qdrant Filtered Cosine Vector Search (visual + optional CLIP text intent fusion)
      2) SQLite Perceptual Metadata Ranking (EXIF temporal proximity + CIELAB ΔE)
      3) Reciprocal Rank Fusion (RRF): sum(1 / (k + rank))
    Supports recall_mode in {"hybrid_rrf", "vector_only", "metadata_only"} for M3 ablation eval.
    """

    def __init__(
        self,
        store: SQLiteAlbumStore,
        vstore: QdrantPhotoVectorStore,
        embedder: BaseVisualEmbedder,
        rrf_k: int = 60,
    ) -> None:
        self.store = store
        self.vstore = vstore
        self.embedder = embedder
        self.rrf_k = rrf_k

    def _build_query_vector(
        self, hero: dict, user_intent: str, *, text_weight: float = 0.3
    ) -> list[float]:
        hero_vec = self.vstore.get_vector(hero["photo_id"])
        if hero_vec is None:
            hero_vec = self.embedder.embed_image(Path(hero["file_path"]))

        if user_intent:
            text_vec = self.embedder.embed_text(user_intent)
            if text_vec is not None and len(text_vec) == len(hero_vec):
                tw = min(max(text_weight, 0.0), 0.9)
                fused = (1.0 - tw) * np.asarray(hero_vec, dtype=np.float32) + tw * np.asarray(
                    text_vec, dtype=np.float32
                )
                norm = float(np.linalg.norm(fused))
                if norm > 0:
                    fused = fused / norm
                return fused.tolist()
        return hero_vec

    def recall(
        self,
        *,
        hero_photo_id: str,
        strategy_mode: str,
        user_intent: str = "",
        recall_mode: str = "hybrid_rrf",
        top_k: int = 12,
        exclude_photo_ids: set[str] | None = None,
        max_hours_override: float | None = None,
        max_delta_e_override: float | None = None,
        text_weight: float = 0.3,
    ) -> list[dict]:
        excluded = set(exclude_photo_ids or set())
        if recall_mode == "metadata_only":
            return self.store.recall(
                hero_photo_id=hero_photo_id,
                strategy_mode=strategy_mode,
                top_k=top_k,
                exclude_photo_ids=excluded,
                max_hours_override=max_hours_override,
                max_delta_e_override=max_delta_e_override,
            )

        hero = self.store.get_photo(hero_photo_id)
        if not hero:
            raise ValueError(f"Hero photo not found: {hero_photo_id}")

        hero_lab = (hero["lab_l"], hero["lab_a"], hero["lab_b"])
        hero_dt = datetime.fromisoformat(hero["taken_at"])
        hero_ts = hero_dt.timestamp()
        default_hours, default_delta_e = _strategy_limits(strategy_mode)
        max_hours = max_hours_override if max_hours_override is not None else default_hours
        max_delta_e = (
            max_delta_e_override if max_delta_e_override is not None else default_delta_e
        )

        # Path 1a: Qdrant filtered visual image-to-image cosine search
        hero_vec = self.vstore.get_vector(hero["photo_id"])
        if hero_vec is None:
            hero_vec = self.embedder.embed_image(Path(hero["file_path"]))

        window_sec = max_hours * 3600.0
        search_limit = max(top_k * 2, 20)
        vec_hits = self.vstore.search_similar(
            query_vector=hero_vec,
            exclude_photo_id=hero_photo_id,
            exclude_photo_ids=excluded,
            min_taken_ts=hero_ts - window_sec,
            max_taken_ts=hero_ts + window_sec,
            top_k=search_limit,
        )
        vec_rank_map = {pid: (rank + 1, score) for rank, (pid, score) in enumerate(vec_hits)}

        # Path 1b: Qdrant cross-modal text-to-image cosine search (immune to CLIP/SigLIP modality gap)
        text_rank_map: dict[str, tuple[int, float]] = {}
        if user_intent:
            text_vec = self.embedder.embed_text(user_intent)
            if text_vec is not None and len(text_vec) == len(hero_vec):
                text_hits = self.vstore.search_similar(
                    query_vector=text_vec,
                    exclude_photo_id=hero_photo_id,
                    exclude_photo_ids=excluded,
                    min_taken_ts=hero_ts - window_sec,
                    max_taken_ts=hero_ts + window_sec,
                    top_k=search_limit,
                )
                text_rank_map = {
                    pid: (rank + 1, score) for rank, (pid, score) in enumerate(text_hits)
                }

        tw = min(max(text_weight, 0.0), 0.9)

        # Path 2: Metadata perceptual ranking (EXIF time + CIELAB ΔE)
        meta_hits = self.store.recall(
            hero_photo_id=hero_photo_id,
            strategy_mode=strategy_mode,
            top_k=search_limit,
            exclude_photo_ids=excluded,
            max_hours_override=max_hours,
            max_delta_e_override=max_delta_e,
        )
        meta_rank_map = {c["photo_id"]: (rank + 1, c) for rank, c in enumerate(meta_hits)}

        if recall_mode == "vector_only":
            out: list[dict] = []
            if text_rank_map:
                vec_all_ids = set(vec_rank_map.keys()) | set(text_rank_map.keys())
                for pid in vec_all_ids:
                    row = self.store.get_photo(pid)
                    if not row or not row["is_usable"]:
                        continue
                    dt = datetime.fromisoformat(row["taken_at"])
                    v_score = 0.0
                    t_score = 0.0
                    score = 0.0
                    if pid in vec_rank_map:
                        v_rank, v_score = vec_rank_map[pid]
                        score += (1.0 - tw) / (self.rrf_k + v_rank)
                    if pid in text_rank_map:
                        t_rank, t_score = text_rank_map[pid]
                        score += tw / (self.rrf_k + t_rank)
                    out.append(
                        {
                            "photo_id": pid,
                            "file_path": row["file_path"],
                            "dominant_hex": row["dominant_hex"],
                            "taken_at": row["taken_at"],
                            "color_delta_e": lab_delta_e(
                                hero_lab, (row["lab_l"], row["lab_a"], row["lab_b"])
                            ),
                            "time_diff_hours": round(
                                abs((dt - hero_dt).total_seconds()) / 3600.0, 1
                            ),
                            "metadata_score": 0.0,
                            "vector_score": round(v_score, 4),
                            "text_score": round(t_score, 4),
                            "rrf_score": round(score, 6),
                        }
                    )
                out.sort(key=lambda c: c["rrf_score"], reverse=True)
                return out[:top_k]

            for pid, score in vec_hits[:top_k]:
                row = self.store.get_photo(pid)
                if not row:
                    continue
                dt = datetime.fromisoformat(row["taken_at"])
                out.append(
                    {
                        "photo_id": pid,
                        "file_path": row["file_path"],
                        "dominant_hex": row["dominant_hex"],
                        "taken_at": row["taken_at"],
                        "color_delta_e": lab_delta_e(
                            hero_lab, (row["lab_l"], row["lab_a"], row["lab_b"])
                        ),
                        "time_diff_hours": round(
                            abs((dt - hero_dt).total_seconds()) / 3600.0, 1
                        ),
                        "metadata_score": 0.0,
                        "vector_score": score,
                        "text_score": 0.0,
                        "rrf_score": score,
                    }
                )
            return out

        # Path 3: Weighted Reciprocal Rank Fusion (RRF) across visual, semantic text & metadata
        all_ids = set(vec_rank_map.keys()) | set(text_rank_map.keys()) | set(meta_rank_map.keys())
        has_text_path = bool(text_rank_map)
        visual_w = max(0.2, 1.0 - tw) if has_text_path else 1.0
        meta_w = max(0.2, 1.0 - tw) if has_text_path else 1.0
        text_w = max(0.3, 3.0 * tw) if has_text_path else 0.0

        fused_results: list[dict] = []
        for pid in all_ids:
            row = self.store.get_photo(pid)
            if not row or not row["is_usable"]:
                continue

            dt = datetime.fromisoformat(row["taken_at"])
            time_diff_hours = round(abs((dt - hero_dt).total_seconds()) / 3600.0, 1)
            delta_e = lab_delta_e(hero_lab, (row["lab_l"], row["lab_a"], row["lab_b"]))

            # Keep color harmony guardrail consistent with the active strategy,
            # except when the Agent explicitly requests a high-contrast semantic search
            # (text_weight >= 0.5 with relaxed max_delta_e >= 55, e.g. day hero + night scene).
            allow_semantic_contrast = (
                has_text_path
                and tw >= 0.5
                and max_delta_e >= 55.0
                and pid in text_rank_map
                and text_rank_map[pid][0] <= top_k
                and text_rank_map[pid][1] > 0.0
            )
            if delta_e > max_delta_e and not allow_semantic_contrast:
                continue

            rrf = 0.0
            vec_score = 0.0
            text_score = 0.0
            meta_score = 0.0

            if pid in vec_rank_map:
                v_rank, vec_score = vec_rank_map[pid]
                rrf += visual_w / (self.rrf_k + v_rank)
            if pid in text_rank_map:
                t_rank, text_score = text_rank_map[pid]
                if text_score > 0.0:
                    # Use sharper rank decay when Agent explicitly invokes semantic search
                    # (tw >= 0.5) so a #1 text match isn't drowned out by flat k=60 metadata scores.
                    text_k = 10 if tw >= 0.5 else self.rrf_k
                    rrf += text_w / (text_k + t_rank)
            if pid in meta_rank_map:
                m_rank, meta_item = meta_rank_map[pid]
                meta_score = meta_item["metadata_score"]
                rrf += meta_w / (self.rrf_k + m_rank)

            fused_results.append(
                {
                    "photo_id": pid,
                    "file_path": row["file_path"],
                    "dominant_hex": row["dominant_hex"],
                    "taken_at": row["taken_at"],
                    "color_delta_e": delta_e,
                    "time_diff_hours": time_diff_hours,
                    "metadata_score": meta_score,
                    "vector_score": round(vec_score, 4),
                    "text_score": round(text_score, 4),
                    "rrf_score": round(rrf, 6),
                }
            )

        fused_results.sort(key=lambda c: c["rrf_score"], reverse=True)
        return fused_results[:top_k]


album_store = SQLiteAlbumStore()
vector_store = QdrantPhotoVectorStore(vector_dim=visual_embedder.dim)
hybrid_retriever = HybridPhotoRetriever(
    store=album_store,
    vstore=vector_store,
    embedder=visual_embedder,
    rrf_k=settings.rrf_k,
)
