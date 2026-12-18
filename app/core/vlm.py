import asyncio
import base64
from io import BytesIO
import json
from pathlib import Path
import re

from openai import AsyncOpenAI, BadRequestError
from PIL import Image, ImageOps

from app.core.config import settings
from app.core.retry import run_with_retry

ALLOWED_AGENT_TOOLS = {
    "search_semantic_companion",
    "search_same_tone_cross_album",
    "search_same_trip_relaxed_color",
    "finish",
}


def sanitize_next_action(raw: object) -> dict:
    """Validate and normalize VLM-proposed next_action so invalid tool calls degrade safely."""
    if not isinstance(raw, dict):
        return {}
    tool = str(raw.get("tool", "")).strip()
    if tool not in ALLOWED_AGENT_TOOLS:
        return {}

    cleaned: dict = {"tool": tool}
    query = raw.get("query") or raw.get("query_en")
    if isinstance(query, str) and query.strip():
        cleaned["query"] = query.strip()[:200]

    max_hours = raw.get("max_hours")
    if isinstance(max_hours, (int, float)) and max_hours > 0:
        cleaned["max_hours"] = min(float(max_hours), 24.0 * 3650)

    max_delta_e = raw.get("max_delta_e")
    if isinstance(max_delta_e, (int, float)) and max_delta_e > 0:
        cleaned["max_delta_e"] = min(float(max_delta_e), 60.0)

    return cleaned


def _encode_image_data_url(image_path: Path, max_side: int = 768) -> str:
    """Resize large real-world photos before base64 encoding to keep VLM calls fast and cheap."""
    with Image.open(image_path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        if max(rgb.width, rgb.height) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = BytesIO()
        rgb.save(buf, format="JPEG", quality=82)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _extract_json_object(raw_text: str) -> dict:
    """Robustly extract JSON from VLM/reasoning model responses (strips <think> & ```json fences)."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    return json.loads(cleaned)


class VLMClient:
    """OpenAI-compatible multimodal VLM client (Qwen-VL / Gemini / GPT-4o) with Mock mode."""

    def __init__(self) -> None:
        self._client: AsyncOpenAI | None = None
        self._supports_json_mode: bool = True
        if not settings.mock_vlm and settings.vlm_api_key:
            self._client = AsyncOpenAI(
                api_key=settings.vlm_api_key,
                base_url=settings.vlm_base_url,
                max_retries=0,
            )

    @property
    def is_mock(self) -> bool:
        return settings.mock_vlm or self._client is None

    async def rerank_contact_sheet(
        self,
        *,
        hero_path: Path,
        contact_sheet_path: Path,
        candidates: list[dict],
        user_intent: str,
        target_count: int,
        strategy_mode: str,
        locked_photos: list[dict] | None = None,
        context_image_path: Path | None = None,
        refinement_feedback: str = "",
    ) -> dict:
        locked = locked_photos or []
        remaining_count = max(0, target_count - len(locked))

        if self.is_mock:
            return self._mock_rerank(
                candidates=candidates,
                target_count=target_count,
                strategy_mode=strategy_mode,
                user_intent=user_intent,
                locked_photos=locked,
                refinement_feedback=refinement_feedback,
            )

        has_locked = len(locked) > 0
        first_img_desc = (
            "第一张是当前已选组合图（包含标注为 HERO 的主图，以及前几轮已锁定保留的 LOCKED 1/2... 配图）"
            if has_locked
            else "第一张是用户选定的人像主图"
        )
        system_prompt = (
            "你是一位资深视觉审美与朋友圈九宫格策展 Agent。"
            f"你会收到两张图：{first_img_desc}；第二张是本轮新召回的带编号（#1, #2, ...）候选配图网格（Contact Sheet）。\n"
            "请结合色调和谐度、光线一致性、景别节奏（特写/空镜/静物交替）以及用户意图，从本轮候选中挑选最适配的配图编号加入组合。\n"
            "如果本轮选完后仍未凑够目标张数，你必须诊断缺少什么画面（missing_vibe），并自主规划下一步检索动作 next_action：\n"
            "- search_semantic_companion: 按你构造的语义检索词 query（中英文均可，如 城市夜景 / warm sunset ocean horizon empty shot）+ max_hours + max_delta_e 精准搜补位图；若用户需要与主图色调反差较大的场景（如白天主图配夜景），请将 max_delta_e 设为 60\n"
            "- search_same_tone_cross_album: 不限时间跨相册找色调接近的氛围图（可给 max_delta_e）\n"
            "- search_same_trip_relaxed_color: 锁死同行程时间窗口但放宽色差（可给 max_hours、max_delta_e）\n"
            "- finish: 已凑够或确定无需继续检索\n"
            "只返回合法 JSON：\n"
            '{"satisfied": true/false, "keep_indices": [1, 2], '
            '"reason": "整体审美与搭配理由", "missing_vibe": "若未满足，说明缺什么类型的图", '
            '"next_action": {"tool": "search_semantic_companion", "query": "...", "max_hours": 720, "max_delta_e": 35}}'
        )
        locked_lines = (
            "\n".join(
                f"LOCKED {i + 1}: {p['photo_id']} | 色差ΔE={p['color_delta_e']:.1f} | 时间差={p['time_diff_hours']:.1f}h"
                for i, p in enumerate(locked)
            )
            if locked
            else "（暂无，当前为首轮选图）"
        )
        meta_lines = "\n".join(
            f"#{idx + 1} {c['photo_id']} | 色差ΔE={c['color_delta_e']:.1f} | 时间差={c['time_diff_hours']:.1f}h"
            for idx, c in enumerate(candidates)
        )
        refine_block = (
            f"用户本轮局部重选指令（请优先满足该替换要求，同时与已锁定图片和谐）：{refinement_feedback}\n"
            if refinement_feedback
            else ""
        )
        user_text = (
            f"用户原始需求：{user_intent}\n"
            f"{refine_block}"
            f"总目标配图张数：{target_count}，已锁定：{len(locked)} 张，本轮最多再选：{remaining_count} 张\n"
            f"当前召回策略：{strategy_mode}\n"
            f"已锁定配图：\n{locked_lines}\n"
            f"本轮新候选图元数据：\n{meta_lines}"
        )

        primary_img = context_image_path if (has_locked and context_image_path) else hero_path
        hero_url = await asyncio.to_thread(_encode_image_data_url, primary_img, 640)
        sheet_url = await asyncio.to_thread(_encode_image_data_url, contact_sheet_path, 896)

        async def _call() -> dict:
            assert self._client is not None
            messages = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": hero_url}},
                        {"type": "image_url", "image_url": {"url": sheet_url}},
                    ],
                },
            ]
            kwargs: dict = {
                "model": settings.vlm_model,
                "messages": messages,
                "temperature": 0.2,
                "max_tokens": 800,
            }
            if self._supports_json_mode:
                try:
                    resp = await self._client.chat.completions.create(
                        **kwargs,
                        response_format={"type": "json_object"},
                    )
                except BadRequestError:
                    # Endpoint rejects response_format; remember and fall back without wasting future calls
                    self._supports_json_mode = False
                    resp = await self._client.chat.completions.create(**kwargs)
            else:
                resp = await self._client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content or "{}"
            parsed = _extract_json_object(content)
            parsed["next_action"] = sanitize_next_action(parsed.get("next_action"))
            usage = getattr(resp, "usage", None)
            if usage is not None:
                parsed["_usage"] = {
                    "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                    "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                    "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
                }
            return parsed

        return await run_with_retry(
            _call,
            timeout=settings.node_timeout_seconds,
            max_retries=1,
            operation_name="vlm_rerank_contact_sheet",
        )

    def _mock_rerank(
        self,
        *,
        candidates: list[dict],
        target_count: int,
        strategy_mode: str,
        user_intent: str,
        locked_photos: list[dict],
        refinement_feedback: str = "",
    ) -> dict:
        remaining = max(0, target_count - len(locked_photos))
        # Filter candidates with acceptable LAB color harmony (deltaE <= 32)
        harmonious = [
            (idx + 1, c) for idx, c in enumerate(candidates) if c["color_delta_e"] <= 32.0
        ]
        keep_indices = [idx for idx, _ in harmonious[:remaining]]
        total_selected = len(locked_photos) + len(keep_indices)
        satisfied = total_selected >= target_count

        if satisfied:
            refine_note = f"（局部重选：{refinement_feedback}）" if refinement_feedback else ""
            return {
                "satisfied": True,
                "keep_indices": keep_indices,
                "selected_indices": keep_indices,
                "reason": (
                    f"（Mock VLM 审美精排，策略={strategy_mode}）{refine_note}本轮新锁定 {len(keep_indices)} 张，"
                    f"累计已凑齐 {total_selected}/{target_count} 张与主图暖色调和光线协调的配图。"
                ),
                "missing_vibe": "",
                "next_action": {"tool": "finish"},
            }

        if strategy_mode == "strict_trip":
            next_action = {
                "tool": "search_semantic_companion",
                "query": f"{user_intent} warm tone minimalist empty shot",
                "max_hours": 24.0 * 30,
                "max_delta_e": 32.0,
            }
        else:
            next_action = {
                "tool": "search_same_tone_cross_album",
                "query": f"{user_intent} atmospheric scenery companion",
                "max_hours": 24.0 * 3650,
                "max_delta_e": 45.0,
            }

        return {
            "satisfied": False,
            "keep_indices": keep_indices,
            "selected_indices": keep_indices,
            "reason": (
                f"当前策略（{strategy_mode}）下本轮锁定 {len(keep_indices)} 张，累计 {total_selected}/{target_count} 张，"
                f"还差 {target_count - total_selected} 张，规划调用 {next_action['tool']} 精准补位。"
            ),
            "missing_vibe": "需要更多与主图主色板接近的氛围空镜/静物配图",
            "next_action": next_action,
        }


vlm_client = VLMClient()
