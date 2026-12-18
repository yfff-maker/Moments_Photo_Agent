from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import settings
from app.vision.embedder import visual_embedder
from app.vision.store import album_store, vector_store
from scripts.generate_demo_album import generate_demo_album


def _bootstrap_demo_album() -> None:
    if not any(settings.demo_album_dir.glob("*.jpg")):
        generate_demo_album(settings.demo_album_dir)
    total, usable = album_store.count()
    vec_count = vector_store.count()
    if total == 0:
        album_store.scan_directory(
            settings.demo_album_dir,
            embedder=visual_embedder,
            vstore=vector_store,
        )
    elif vec_count < usable:
        # e.g. Embedder switched from fast(64-D) to siglip(768-D): re-embed all existing photos
        album_store.reindex_vectors(
            embedder=visual_embedder,
            vstore=vector_store,
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _bootstrap_demo_album()
    yield


app = FastAPI(
    title="Moments Photo Agent",
    version="0.1.0",
    description="Multimodal Agentic RAG for Social Moments Photo Curation (FastAPI SSE + LangGraph)",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)
