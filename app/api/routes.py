import asyncio
import json
from pathlib import Path
from typing import AsyncGenerator, Literal

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.agent.graph import (
    build_candidate_pool,
    compose_manual_selection,
    get_session_snapshot,
    stream_photo_refinement,
    stream_photo_selection,
)
from app.core.config import settings
from app.core.vlm import vlm_client
from app.vision.analyzer import HEIF_ENABLED, analyze_photo
from app.vision.embedder import visual_embedder
from app.vision.store import SUPPORTED_EXTS, album_store, vector_store

LayoutOption = Literal[
    "auto",
    "grid",
    "vertical_strip",
    "top_hero_bottom_two",
    "left_hero_right_two",
]

router = APIRouter()


class ScanRequest(BaseModel):
    folder_path: str | None = Field(
        default=None, description="待扫描本地照片目录，留空则扫描默认 demo_album"
    )
    replace_existing: bool = Field(
        default=False,
        description="为 true 时清空旧相册索引并只保留该目录照片；false 为追加合并",
    )
    recursive: bool = Field(
        default=False,
        description="是否递归扫描子目录中的照片",
    )


class SelectRequest(BaseModel):
    hero_photo_id: str = Field(
        default="hero_sunset_portrait.jpg",
        min_length=1,
        description="主图文件名，例如 hero_sunset_portrait.jpg",
    )
    user_intent: str = Field(
        default="凑一组色调和谐、有呼吸感的朋友圈九宫格",
        min_length=1,
        max_length=500,
    )
    target_count: int = Field(default=5, ge=1, le=8, description="需要挑选的配图张数（不含主图）")
    recall_mode: Literal["hybrid_rrf", "vector_only", "metadata_only"] = Field(
        default="hybrid_rrf",
        description="召回策略：hybrid_rrf（Qdrant向量+元数据RRF融合）/ vector_only / metadata_only",
    )
    layout: LayoutOption = Field(
        default="auto",
        description="成片排版：auto / grid / vertical_strip / top_hero_bottom_two / left_hero_right_two",
    )
    session_id: str | None = Field(
        default=None,
        description="可选会话 ID；留空将自动生成并通过 LangGraph Checkpointer 持久化，用于后续多轮局部重选",
    )


class RefineRequest(BaseModel):
    session_id: str = Field(
        ...,
        min_length=1,
        description="上一轮选图返回的 session_id（LangGraph thread_id）",
    )
    feedback: str = Field(
        default="第2张换成更简洁的氛围空镜",
        min_length=1,
        max_length=500,
        description="用户的局部修改意见，例如：第2张换成夜景 / 把第1、3张换成建筑空镜",
    )
    replace_positions: list[int] | None = Field(
        default=None,
        description="可选：显式指定要替换的配图槽位号（1-based，不含主图），例如 [2]；留空则自动从 feedback 解析",
    )
    layout: LayoutOption | None = Field(
        default=None,
        description="可选：本次追问时切换排版；留空则沿用会话原排版",
    )


class CandidatePoolRequest(BaseModel):
    hero_photo_id: str = Field(
        default="hero_sunset_portrait.jpg",
        min_length=1,
        description="主图文件名",
    )
    user_intent: str = Field(
        default="凑一组色调和谐、氛围适配的配图",
        max_length=500,
    )
    pool_size: Literal[10, 20, 30] = Field(
        default=20,
        description="AI 预筛选候选池大小：支持 10、20 或 30 张",
    )
    recall_mode: Literal["hybrid_rrf", "vector_only", "metadata_only"] = Field(
        default="hybrid_rrf",
    )
    strategy_mode: Literal["auto", "strict_trip", "relaxed_vibe", "cross_album"] = Field(
        default="auto",
        description="auto 会从同行程逐步放宽补齐到目标候选池张数",
    )


class TileAdjustment(BaseModel):
    rotate: int = Field(default=0, description="顺时针旋转角度：0 / 90 / 180 / 270")
    zoom: float = Field(default=1.0, ge=1.0, le=3.0, description="缩放裁切倍率（1.0~3.0）")
    offset_x: float = Field(default=0.0, ge=-1.0, le=1.0, description="水平裁切偏移（-1.0最左 ~ 1.0最右）")
    offset_y: float = Field(default=0.0, ge=-1.0, le=1.0, description="垂直裁切偏移（-1.0最上 ~ 1.0最下）")


class ComposeRequest(BaseModel):
    hero_photo_id: str = Field(..., min_length=1, description="主图文件名")
    selected_photo_ids: list[str] = Field(
        ...,
        min_length=1,
        max_length=8,
        description="用户在候选池中勾选的配图 ID 列表（按展示顺序）",
    )
    layout: LayoutOption = Field(
        default="vertical_strip",
        description="成片排版模板",
    )
    user_intent: str = Field(default="", max_length=500)
    padding: int = Field(default=0, ge=0, le=40, description="外边框留白像素，默认 0 无白边")
    gap: int = Field(default=0, ge=0, le=40, description="图间缝隙像素，默认 0 无缝拼接")
    adjustments: dict[str, TileAdjustment] = Field(
        default_factory=dict,
        description="按 photo_id 指定的单图旋转/缩放/裁切微调参数",
    )


@router.get("/health")
async def health():
    total, usable = await asyncio.to_thread(album_store.count)
    vec_count = await asyncio.to_thread(vector_store.count)
    return {
        "status": "ok",
        "mock_vlm": vlm_client.is_mock,
        "embedder": visual_embedder.name,
        "embedder_dim": visual_embedder.dim,
        "qdrant_mode": vector_store.mode,
        "qdrant_vectors": vec_count,
        "heif_enabled": HEIF_ENABLED,
        "total_photos": total,
        "usable_photos": usable,
    }


@router.post("/api/v1/album/scan")
async def scan_album(req: ScanRequest):
    raw_path = (req.folder_path or "").strip().strip('"').strip("'")
    folder = Path(raw_path) if raw_path else settings.demo_album_dir
    if not folder.exists() or not folder.is_dir():
        raise HTTPException(status_code=400, detail=f"目录不存在: {folder}")
    try:
        stats = await asyncio.to_thread(
            album_store.scan_directory,
            folder,
            embedder=visual_embedder,
            vstore=vector_store,
            replace_existing=req.replace_existing,
            recursive=req.recursive,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"{type(exc).__name__}: {exc}"
        ) from exc
    return {"folder": str(folder), **stats}


@router.post("/api/v1/album/pick-folder")
async def pick_local_folder():
    """Open the OS native folder picker dialog on the local machine and return the selected path."""

    def _choose_dir() -> str:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        selected = filedialog.askdirectory(title="选择照片相册文件夹")
        root.destroy()
        return selected or ""

    try:
        chosen = await asyncio.to_thread(_choose_dir)
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"无法打开系统文件夹选择器，请手动粘贴路径: {exc}"
        ) from exc
    return {"folder_path": chosen, "cancelled": not bool(chosen)}


@router.post("/api/v1/album/reindex")
async def reindex_album_vectors():
    """Re-embed all usable photos in SQLite into Qdrant with the active embedder."""
    stats = await asyncio.to_thread(
        album_store.reindex_vectors,
        embedder=visual_embedder,
        vstore=vector_store,
    )
    return {"embedder": visual_embedder.name, "embedder_dim": visual_embedder.dim, **stats}


@router.get("/api/v1/album/photos")
async def list_album_photos(usable_only: bool = False):
    photos = await asyncio.to_thread(album_store.list_photos, usable_only)
    folders = list(dict.fromkeys(str(Path(p["file_path"]).parent) for p in photos if p.get("file_path")))
    return {"count": len(photos), "folders": folders, "photos": photos}


@router.get("/api/v1/album/photos/{photo_id}/image")
async def get_album_photo_image(photo_id: str):
    """Serve an indexed album photo for frontend thumbnail & hero preview."""
    row = await asyncio.to_thread(album_store.get_photo, photo_id)
    if not row:
        raise HTTPException(status_code=404, detail=f"未找到照片: {photo_id}")
    target = Path(row["file_path"])
    if not target.exists():
        raise HTTPException(status_code=404, detail="照片文件不存在")
    return FileResponse(target)


@router.post("/api/v1/album/upload")
async def upload_hero_photo(file: UploadFile = File(...)):
    """Upload a user photo from frontend, analyze EXIF/LAB, and index into SQLite + Qdrant."""
    original_name = Path(file.filename or "upload.jpg").name
    suffix = Path(original_name).suffix.lower() or ".jpg"
    if suffix not in SUPPORTED_EXTS:
        raise HTTPException(status_code=400, detail=f"不支持的图片格式: {suffix}")

    uploads_dir = settings.artifacts_dir.parent / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = Path(original_name).stem[:40].replace(" ", "_") or "hero"
    import uuid as _uuid

    saved_name = f"upload_{_uuid.uuid4().hex[:8]}_{safe_stem}{suffix}"
    target = uploads_dir / saved_name
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="上传文件为空")
    await asyncio.to_thread(target.write_bytes, content)

    def _index_uploaded():
        feat = analyze_photo(target)
        # Allow uploaded hero photos to be used even if soft-focus/portrait bokeh
        feat.is_usable = True
        feat.reject_reason = ""
        album_store.upsert(feat)
        vec = visual_embedder.embed_image(target)
        vector_store.upsert_photo(feat, vec)
        return feat

    feat = await asyncio.to_thread(_index_uploaded)
    return {
        "photo_id": feat.photo_id,
        "dominant_hex": feat.dominant_hex,
        "taken_at": feat.taken_at,
        "preview_url": f"http://127.0.0.1:8000/api/v1/album/photos/{feat.photo_id}/image",
    }


@router.get("/api/v1/artifacts/{filename}")
async def get_artifact(filename: str):
    """Serve generated Moments grid preview or Contact Sheet image directly in browser."""
    safe_name = Path(filename).name
    target = (settings.artifacts_dir / safe_name).resolve()
    if target.parent != settings.artifacts_dir.resolve() or not target.exists():
        raise HTTPException(status_code=404, detail="图片不存在")
    return FileResponse(target, media_type="image/jpeg")


@router.post("/api/v1/agent/select/stream")
async def select_photos_stream(req: SelectRequest, request: Request):
    hero = await asyncio.to_thread(album_store.get_photo, req.hero_photo_id)
    if not hero:
        raise HTTPException(status_code=404, detail=f"未找到主图: {req.hero_photo_id}")

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            async for item in stream_photo_selection(
                hero_photo_id=req.hero_photo_id,
                user_intent=req.user_intent,
                target_count=req.target_count,
                recall_mode=req.recall_mode,
                layout=req.layout,
                session_id=req.session_id,
            ):
                if await request.is_disconnected():
                    break
                payload = json.dumps(item["data"], ensure_ascii=False)
                yield f"event: {item['event']}\ndata: {payload}\n\n"
        except Exception as exc:
            err = json.dumps(
                {"message": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False
            )
            yield f"event: error\ndata: {err}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/api/v1/agent/sessions/{session_id}")
async def get_agent_session(session_id: str):
    """Inspect persisted LangGraph Checkpointer state for a multi-turn photo curation session."""
    snap = await get_session_snapshot(session_id)
    if not snap:
        raise HTTPException(status_code=404, detail=f"未找到会话: {session_id}")
    return snap


@router.post("/api/v1/agent/refine/stream")
async def refine_photos_stream(req: RefineRequest, request: Request):
    """Human-in-the-Loop partial re-selection: keep untouched photos and only re-run Agent for replaced slots."""
    snap = await get_session_snapshot(req.session_id)
    if not snap:
        raise HTTPException(status_code=404, detail=f"未找到会话: {req.session_id}")

    selected_count = snap["selected_count"]
    if selected_count == 0:
        raise HTTPException(status_code=400, detail="该会话当前没有已选配图，请先发起选图请求")

    if req.replace_positions:
        invalid = [p for p in req.replace_positions if p < 1 or p > selected_count]
        if invalid:
            raise HTTPException(
                status_code=400,
                detail=f"替换槽位 {invalid} 超出当前已选配图范围 1..{selected_count}",
            )

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            async for item in stream_photo_refinement(
                session_id=req.session_id,
                feedback=req.feedback,
                replace_positions=req.replace_positions,
                layout=req.layout,
            ):
                if await request.is_disconnected():
                    break
                payload = json.dumps(item["data"], ensure_ascii=False)
                yield f"event: {item['event']}\ndata: {payload}\n\n"
        except Exception as exc:
            err = json.dumps(
                {"message": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False
            )
            yield f"event: error\ndata: {err}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/api/v1/agent/candidate-pool")
async def generate_candidate_pool(req: CandidatePoolRequest):
    """Return an AI-ranked 10/20/30 candidate photo pool for user hand-picking."""
    try:
        return await build_candidate_pool(
            hero_photo_id=req.hero_photo_id,
            user_intent=req.user_intent,
            pool_size=req.pool_size,
            recall_mode=req.recall_mode,
            strategy_mode=req.strategy_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/api/v1/agent/compose")
async def compose_from_candidate_pool(req: ComposeRequest):
    """Compose final Moments collage from user-selected photos with optional per-tile edits."""
    try:
        adj_map = {pid: adj.model_dump() for pid, adj in req.adjustments.items()}
        return await compose_manual_selection(
            hero_photo_id=req.hero_photo_id,
            selected_photo_ids=req.selected_photo_ids,
            layout=req.layout,
            user_intent=req.user_intent,
            padding=req.padding,
            gap=req.gap,
            adjustments=adj_map,
        )
    except ValueError as exc:
        status = 404 if "未找到" in str(exc) else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc
