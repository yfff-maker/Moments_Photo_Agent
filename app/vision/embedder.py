from abc import ABC, abstractmethod
from contextlib import nullcontext
import os
from pathlib import Path
import threading

import numpy as np
from PIL import Image, ImageFilter

from app.core.config import settings

# Known output dimensions so Qdrant collection init doesn't force eager model loading at import time
_KNOWN_MODEL_DIMS: dict[str, int] = {
    "ViT-B-16-SigLIP2": 768,
    "ViT-B-16-SigLIP2-256": 768,
    "ViT-B-16-SigLIP2-384": 768,
    "ViT-B-16-SigLIP2-512": 768,
    "ViT-B-16-SigLIP": 768,
    "ViT-B-32": 512,
    "ViT-B-16": 512,
    "ViT-L-14": 768,
}


class BaseVisualEmbedder(ABC):
    """Abstract visual/multimodal embedder interface (Fast built-in vs OpenCLIP/SigLIP)."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def dim(self) -> int: ...

    @abstractmethod
    def embed_image(self, image_path: Path) -> list[float]: ...

    def embed_images(self, image_paths: list[Path], batch_size: int = 16) -> list[list[float]]:
        """Batch image embedding (overridden by GPU/CPU neural backends for throughput)."""
        return [self.embed_image(p) for p in image_paths]

    def embed_text(self, text: str) -> list[float] | None:
        """Optional cross-modal text embedding (supported by CLIP/SigLIP backends)."""
        return None


class FastVisualEmbedder(BaseVisualEmbedder):
    """
    Lightweight 64-D L2-normalized visual descriptor (2x2 spatial HSV/RGB histograms +
    edge texture energy). Zero model-download overhead for fast local dev & CI tests.
    """

    @property
    def name(self) -> str:
        return "fast-spatial-color-texture-64d"

    @property
    def dim(self) -> int:
        return 64

    def embed_image(self, image_path: Path) -> list[float]:
        with Image.open(image_path) as im:
            rgb = im.convert("RGB").resize((128, 128))
            hsv = rgb.convert("HSV")
            gray = rgb.convert("L")
            edges = gray.filter(ImageFilter.FIND_EDGES).crop((2, 2, 126, 126))

            hsv_arr = np.asarray(hsv, dtype=np.float32)
            rgb_arr = np.asarray(rgb, dtype=np.float32)
            edge_arr = np.asarray(edges, dtype=np.float32)

        feats: list[np.ndarray] = []

        # 1. Global HSV histogram: H(16) + S(8) + V(8) = 32 dims
        h_hist, _ = np.histogram(hsv_arr[:, :, 0], bins=16, range=(0, 256), density=True)
        s_hist, _ = np.histogram(hsv_arr[:, :, 1], bins=8, range=(0, 256), density=True)
        v_hist, _ = np.histogram(hsv_arr[:, :, 2], bins=8, range=(0, 256), density=True)
        feats.extend([h_hist, s_hist, v_hist])

        # 2. 2x2 spatial grid mean & std RGB: 4 cells * 6 = 24 dims (captures composition/sky vs ground)
        half = 64
        for r0 in (0, half):
            for c0 in (0, half):
                patch = rgb_arr[r0 : r0 + half, c0 : c0 + half] / 255.0
                feats.append(patch.mean(axis=(0, 1)))
                feats.append(patch.std(axis=(0, 1)))

        # 3. Edge texture distribution: 8 bins = 8 dims (distinguishes clean empty shots vs busy scenes)
        e_hist, _ = np.histogram(edge_arr, bins=8, range=(0, 256), density=True)
        feats.append(e_hist)

        vec = np.concatenate(feats).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        return vec.tolist()


class OpenCLIPVisualEmbedder(BaseVisualEmbedder):
    """
    Production CLIP / SigLIP 2 cross-modal embedder (512-D / 768-D).
    Features:
      - Lazy initialization (zero import-time blocking)
      - Local HF cache offline-first loading (skips remote HEAD checks when cached)
      - Automatic CUDA bfloat16/float16 autocast on RTX GPUs
    Enabled via EMBEDDER_BACKEND=siglip (multilingual Chinese+English) or clip.
    """

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
    ) -> None:
        self._model_name = model_name
        self._pretrained = pretrained
        self._known_dim = _KNOWN_MODEL_DIMS.get(model_name)
        self._lock = threading.Lock()
        self._loaded = False
        self._torch = None
        self._device = "cpu"
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._dim: int | None = self._known_dim

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            # Set HF_HUB_OFFLINE before importing open_clip/huggingface_hub so cached
            # models load directly from disk without remote HEAD requests.
            prev_offline = os.environ.get("HF_HUB_OFFLINE")
            if prev_offline is None:
                os.environ["HF_HUB_OFFLINE"] = "1"
            try:
                import open_clip  # type: ignore
                import torch  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "EMBEDDER_BACKEND=clip/siglip 需要安装 open-clip-torch 与 torch，"
                    "或将 .env 中的 EMBEDDER_BACKEND 保持为 fast。"
                ) from exc

            self._torch = torch
            self._device = "cuda" if torch.cuda.is_available() else "cpu"

            model, preprocess, tokenizer = self._load_with_offline_first(
                open_clip, prev_offline=prev_offline
            )
            self._model = model
            self._preprocess = preprocess
            self._tokenizer = tokenizer
            self._model.eval()
            self._dim = self._infer_output_dim()
            self._loaded = True

    def _load_with_offline_first(self, open_clip, *, prev_offline: str | None):
        try:
            model, _, preprocess = open_clip.create_model_and_transforms(
                self._model_name, pretrained=self._pretrained, device=self._device
            )
            tokenizer = open_clip.get_tokenizer(self._model_name)
            return model, preprocess, tokenizer
        except Exception:
            if prev_offline is not None:
                raise
            # Cache miss on a fresh machine: re-enable online download and retry once
            os.environ.pop("HF_HUB_OFFLINE", None)
            try:
                import huggingface_hub.constants as hf_const  # type: ignore

                hf_const.HF_HUB_OFFLINE = False
            except Exception:
                pass
            model, _, preprocess = open_clip.create_model_and_transforms(
                self._model_name, pretrained=self._pretrained, device=self._device
            )
            tokenizer = open_clip.get_tokenizer(self._model_name)
            return model, preprocess, tokenizer

    def _autocast_ctx(self):
        if self._device == "cuda" and self._torch is not None:
            dtype = (
                self._torch.bfloat16
                if self._torch.cuda.is_bf16_supported()
                else self._torch.float16
            )
            return self._torch.amp.autocast("cuda", dtype=dtype)
        return nullcontext()

    def _infer_output_dim(self) -> int:
        out_dim = getattr(self._model.visual, "output_dim", None)
        if isinstance(out_dim, int) and out_dim > 0:
            return out_dim
        embed_dim = getattr(self._model, "embed_dim", None)
        if isinstance(embed_dim, int) and embed_dim > 0:
            return embed_dim
        with self._torch.no_grad(), self._autocast_ctx():
            dummy = Image.new("RGB", (224, 224), color=(128, 128, 128))
            tensor = self._preprocess(dummy).unsqueeze(0).to(self._device)
            feat = self._model.encode_image(tensor)
            return int(feat.shape[-1])

    @property
    def name(self) -> str:
        dev = self._device if self._loaded else "lazy"
        return f"openclip-{self._model_name}({dev})"

    @property
    def dim(self) -> int:
        if self._dim is not None:
            return self._dim
        self._ensure_loaded()
        assert self._dim is not None
        return self._dim

    def embed_image(self, image_path: Path) -> list[float]:
        self._ensure_loaded()
        with Image.open(image_path) as im:
            tensor = self._preprocess(im.convert("RGB")).unsqueeze(0).to(self._device)
        with self._torch.no_grad(), self._autocast_ctx():
            feat = self._model.encode_image(tensor)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat[0].float().cpu().numpy().astype(np.float32).tolist()

    def embed_images(self, image_paths: list[Path], batch_size: int = 32) -> list[list[float]]:
        if not image_paths:
            return []
        self._ensure_loaded()
        results: list[list[float]] = []
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i : i + batch_size]
            tensors = []
            for p in batch_paths:
                with Image.open(p) as im:
                    tensors.append(self._preprocess(im.convert("RGB")))
            batch_tensor = self._torch.stack(tensors, dim=0).to(self._device)
            with self._torch.no_grad(), self._autocast_ctx():
                feats = self._model.encode_image(batch_tensor)
                feats = feats / feats.norm(dim=-1, keepdim=True)
            results.extend(feats.float().cpu().numpy().astype(np.float32).tolist())
        return results

    def embed_text(self, text: str) -> list[float] | None:
        cleaned = text.strip()
        if not cleaned:
            return None
        self._ensure_loaded()
        tokens = self._tokenizer([cleaned]).to(self._device)
        with self._torch.no_grad(), self._autocast_ctx():
            feat = self._model.encode_text(tokens)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat[0].float().cpu().numpy().astype(np.float32).tolist()


def create_embedder() -> BaseVisualEmbedder:
    backend = settings.embedder_backend.strip().lower()
    if backend == "siglip":
        return OpenCLIPVisualEmbedder(
            model_name=settings.siglip_model_name,
            pretrained=settings.siglip_pretrained,
        )
    if backend in ("clip", "openclip"):
        return OpenCLIPVisualEmbedder(
            model_name=settings.clip_model_name,
            pretrained=settings.clip_pretrained,
        )
    return FastVisualEmbedder()


visual_embedder = create_embedder()
