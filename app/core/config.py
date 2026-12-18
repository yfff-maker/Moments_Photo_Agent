from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    mock_vlm: bool = True
    vlm_api_key: str = ""
    vlm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    vlm_model: str = "qwen-vl-max"

    max_strategy_retries: int = 2
    candidate_top_k: int = 12
    node_timeout_seconds: float = 20.0
    contact_sheet_tile_size: int = 256
    contact_sheet_cols: int = 4

    embedder_backend: str = "fast"
    clip_model_name: str = "ViT-B-32"
    clip_pretrained: str = "laion2b_s34b_b79k"
    siglip_model_name: str = "ViT-B-16-SigLIP2"
    siglip_pretrained: str = "webli"

    qdrant_url: str = ""
    qdrant_collection: str = "moments_photos"
    rrf_k: int = 60

    demo_album_dir: Path = PROJECT_ROOT / "data" / "demo_album"
    artifacts_dir: Path = PROJECT_ROOT / "data" / "artifacts"
    db_path: Path = PROJECT_ROOT / "data" / "album_index.db"
    qdrant_local_path: Path = PROJECT_ROOT / "data" / "qdrant_local"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
