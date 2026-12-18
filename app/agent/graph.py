import asyncio
from pathlib import Path
import re
from typing import AsyncGenerator
import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.agent.state import PhotoAgentState
from app.core.config import settings
from app.core.vlm import sanitize_next_action, vlm_client
from app.vision.analyzer import (
    build_contact_sheet,
    build_left_hero_right_two,
    build_moments_grid,
    build_selection_context_strip,
    build_top_hero_bottom_two,
    build_vertical_strip,
    resolve_layout,
)
from app.vision.store import album_store, hybrid_retriever

STRATEGY_ORDER = ["strict_trip", "relaxed_vibe", "cross_album"]


async def analyze_hero_node(state: PhotoAgentState) -> PhotoAgentState:
    hero = await asyncio.to_thread(album_store.get_photo, state["hero_photo_id"])
    if not hero:
        raise ValueError(f"相册中未找到主图: {state['hero_photo_id']}")
    return {
        "hero_meta": hero,
        "strategy_mode": STRATEGY_ORDER[0],
        "retry_count": 0,
        "locked_photos": [],
        "seen_photo_ids": [],
        "rejected_photo_ids": [],
        "next_action": {},
        "action_history": [],
        "context_strip_path": "",
        "refinement_feedback": "",
        "replace_positions": [],
        "turn_count": 1,
    }


def _resolve_recall_params(state: PhotoAgentState) -> dict:
    """Translate VLM-planned next_action into concrete retriever parameters."""
    action = sanitize_next_action(state.get("next_action"))
    tool = action.get("tool", "")
    base_intent = state.get("user_intent", "")

    if tool == "search_semantic_companion":
        return {
            "user_intent": action.get("query") or state.get("missing_vibe") or base_intent,
            "max_hours_override": action.get("max_hours"),
            "max_delta_e_override": action.get("max_delta_e"),
            "text_weight": 0.65,
        }
    if tool == "search_same_tone_cross_album":
        return {
            "user_intent": action.get("query") or base_intent,
            "max_hours_override": action.get("max_hours", 24.0 * 3650),
            "max_delta_e_override": action.get("max_delta_e", 35.0),
            "text_weight": 0.4,
        }
    if tool == "search_same_trip_relaxed_color":
        return {
            "user_intent": action.get("query") or base_intent,
            "max_hours_override": action.get("max_hours", 24.0),
            "max_delta_e_override": action.get("max_delta_e", 42.0),
            "text_weight": 0.3,
        }
    return {
        "user_intent": base_intent,
        "max_hours_override": None,
        "max_delta_e_override": None,
        "text_weight": 0.3,
    }


async def recall_candidates_node(state: PhotoAgentState) -> PhotoAgentState:
    locked_ids = {p["photo_id"] for p in state.get("locked_photos", [])}
    seen_ids = set(state.get("seen_photo_ids", []))
    rejected_ids = set(state.get("rejected_photo_ids", []))
    exclude_ids = locked_ids | seen_ids | rejected_ids

    params = _resolve_recall_params(state)
    candidates = await asyncio.to_thread(
        hybrid_retriever.recall,
        hero_photo_id=state["hero_photo_id"],
        strategy_mode=state["strategy_mode"],
        user_intent=params["user_intent"],
        recall_mode=state.get("recall_mode", "hybrid_rrf"),
        top_k=settings.candidate_top_k,
        exclude_photo_ids=exclude_ids,
        max_hours_override=params["max_hours_override"],
        max_delta_e_override=params["max_delta_e_override"],
        text_weight=params["text_weight"],
    )

    # Guardrail fallback: if model-chosen tight thresholds yield 0 photos, fall back to strategy defaults
    if not candidates and (
        params["max_hours_override"] is not None or params["max_delta_e_override"] is not None
    ):
        candidates = await asyncio.to_thread(
            hybrid_retriever.recall,
            hero_photo_id=state["hero_photo_id"],
            strategy_mode=state["strategy_mode"],
            user_intent=state.get("user_intent", ""),
            recall_mode=state.get("recall_mode", "hybrid_rrf"),
            top_k=settings.candidate_top_k,
            exclude_photo_ids=exclude_ids,
        )
    return {"candidates": candidates}


async def build_contact_sheet_node(state: PhotoAgentState) -> PhotoAgentState:
    candidates = state.get("candidates", [])
    if not candidates:
        return {"contact_sheet_path": "", "context_strip_path": ""}

    sheet_name = f"contact_sheet_{state['strategy_mode']}_{uuid.uuid4().hex[:8]}.jpg"
    out_path = settings.artifacts_dir / sheet_name
    paths = [Path(c["file_path"]) for c in candidates]

    # Offload CPU-heavy image resizing & stitching so asyncio event loop stays responsive
    saved = await asyncio.to_thread(
        build_contact_sheet,
        paths,
        out_path,
        tile_size=settings.contact_sheet_tile_size,
        cols=settings.contact_sheet_cols,
    )

    context_strip_path = ""
    locked = state.get("locked_photos", [])
    if locked and state.get("hero_meta"):
        strip_name = f"context_strip_{state['strategy_mode']}_{uuid.uuid4().hex[:8]}.jpg"
        strip_out = settings.artifacts_dir / strip_name
        saved_strip = await asyncio.to_thread(
            build_selection_context_strip,
            Path(state["hero_meta"]["file_path"]),
            [Path(p["file_path"]) for p in locked],
            strip_out,
            tile_size=settings.contact_sheet_tile_size,
        )
        context_strip_path = str(saved_strip)

    return {"contact_sheet_path": str(saved), "context_strip_path": context_strip_path}


async def vlm_rerank_and_grade_node(state: PhotoAgentState) -> PhotoAgentState:
    candidates = state.get("candidates", [])
    target_count = state["target_count"]
    locked = list(state.get("locked_photos", []))
    seen = list(state.get("seen_photo_ids", []))
    history = list(state.get("action_history", []))

    if not candidates:
        history.append(
            {
                "round": state.get("retry_count", 0) + 1,
                "strategy_mode": state["strategy_mode"],
                "newly_locked": [],
                "total_locked": len(locked),
                "next_action": {},
            }
        )
        return {
            "satisfied": len(locked) >= target_count,
            "locked_photos": locked,
            "selected_photos": locked,
            "seen_photo_ids": seen,
            "next_action": {},
            "action_history": history,
            "aesthetic_reason": f"策略 {state['strategy_mode']} 未召回新的候选照片",
            "missing_vibe": "需要放宽时空与色差阈值",
        }

    # Record all shown candidates so subsequent refill rounds never show duplicates
    seen_set = set(seen)
    for c in candidates:
        pid = c["photo_id"]
        if pid not in seen_set:
            seen.append(pid)
            seen_set.add(pid)

    context_path_str = state.get("context_strip_path", "")
    try:
        result = await vlm_client.rerank_contact_sheet(
            hero_path=Path(state["hero_meta"]["file_path"]),
            contact_sheet_path=Path(state["contact_sheet_path"]),
            candidates=candidates,
            user_intent=state["user_intent"],
            target_count=target_count,
            strategy_mode=state["strategy_mode"],
            locked_photos=locked,
            context_image_path=Path(context_path_str) if context_path_str else None,
            refinement_feedback=state.get("refinement_feedback", ""),
        )
    except (asyncio.TimeoutError, TimeoutError):
        # Graceful degradation: fall back to top-ranked hybrid RRF candidates instead of failing the stream
        remaining = max(0, target_count - len(locked))
        fallback_indices = list(range(1, min(remaining, len(candidates)) + 1))
        result = {
            "satisfied": True,
            "keep_indices": fallback_indices,
            "reason": (
                "视觉大模型接口本次响应超时，已自动降级采用 SigLIP 2 + 三路 RRF 排名最高的候选图补齐成片。"
                "若想微调，可直接点下方「✂ 编辑微调」或「⊞ 候选池自选」。"
            ),
            "missing_vibe": "",
            "next_action": {"tool": "finish"},
        }

    raw_indices = result.get("keep_indices")
    if raw_indices is None:
        raw_indices = result.get("selected_indices", [])
    if not isinstance(raw_indices, list):
        raw_indices = []

    remaining = max(0, target_count - len(locked))
    locked_ids = {p["photo_id"] for p in locked}
    newly_locked: list[dict] = []
    for idx in raw_indices:
        if len(newly_locked) >= remaining:
            break
        if isinstance(idx, int) and not isinstance(idx, bool) and 1 <= idx <= len(candidates):
            cand = candidates[idx - 1]
            if cand["photo_id"] not in locked_ids:
                locked.append(cand)
                locked_ids.add(cand["photo_id"])
                newly_locked.append(cand)

    next_action = sanitize_next_action(result.get("next_action"))
    satisfied = bool(result.get("satisfied", False)) and len(locked) >= target_count
    if satisfied:
        next_action = {"tool": "finish"}

    history.append(
        {
            "round": state.get("retry_count", 0) + 1,
            "strategy_mode": state["strategy_mode"],
            "newly_locked": [p["photo_id"] for p in newly_locked],
            "total_locked": len(locked),
            "next_action": next_action,
        }
    )

    return {
        "satisfied": satisfied,
        "locked_photos": locked,
        "selected_photos": locked,
        "seen_photo_ids": seen,
        "next_action": next_action,
        "action_history": history,
        "aesthetic_reason": str(result.get("reason", "")),
        "missing_vibe": str(result.get("missing_vibe", "")),
    }


async def relax_strategy_node(state: PhotoAgentState) -> PhotoAgentState:
    next_retry = state.get("retry_count", 0) + 1
    fallback_mode = STRATEGY_ORDER[min(next_retry, len(STRATEGY_ORDER) - 1)]
    action = sanitize_next_action(state.get("next_action"))
    tool = action.get("tool", "")

    if tool == "search_same_tone_cross_album":
        next_mode = "cross_album"
    elif tool == "search_semantic_companion":
        next_mode = fallback_mode
    elif tool == "search_same_trip_relaxed_color":
        next_mode = "strict_trip"
    else:
        next_mode = fallback_mode

    return {"retry_count": next_retry, "strategy_mode": next_mode}


def route_after_rerank(state: PhotoAgentState) -> str:
    if state.get("satisfied"):
        return END
    action = sanitize_next_action(state.get("next_action"))
    if action.get("tool") == "finish":
        return END
    if state.get("retry_count", 0) < min(settings.max_strategy_retries, len(STRATEGY_ORDER) - 1):
        return "relax_strategy"
    return END


def build_photo_agent_graph(checkpointer: MemorySaver | None = None):
    builder = StateGraph(PhotoAgentState)
    builder.add_node("analyze_hero", analyze_hero_node)
    builder.add_node("recall_candidates", recall_candidates_node)
    builder.add_node("build_contact_sheet", build_contact_sheet_node)
    builder.add_node("vlm_rerank_and_grade", vlm_rerank_and_grade_node)
    builder.add_node("relax_strategy", relax_strategy_node)

    builder.add_edge(START, "analyze_hero")
    builder.add_edge("analyze_hero", "recall_candidates")
    builder.add_edge("recall_candidates", "build_contact_sheet")
    builder.add_edge("build_contact_sheet", "vlm_rerank_and_grade")
    builder.add_conditional_edges(
        "vlm_rerank_and_grade",
        route_after_rerank,
        {
            "relax_strategy": "relax_strategy",
            END: END,
        },
    )
    builder.add_edge("relax_strategy", "recall_candidates")
    return builder.compile(checkpointer=checkpointer)


session_checkpointer = MemorySaver()
photo_agent_graph = build_photo_agent_graph(checkpointer=session_checkpointer)

_CN_DIGITS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8}


def parse_replace_positions(feedback: str, total_slots: int) -> list[int]:
    """Extract 1-based companion slot numbers from natural-language Chinese/English feedback."""
    positions: list[int] = []
    for match in re.finditer(r"第\s*([1-8一二两三四五六七八])", feedback):
        token = match.group(1)
        val = int(token) if token.isdigit() else _CN_DIGITS.get(token, 0)
        if 1 <= val <= total_slots and val not in positions:
            positions.append(val)
    if ("最后一张" in feedback or "最后1张" in feedback) and total_slots >= 1:
        if total_slots not in positions:
            positions.append(total_slots)
    return sorted(positions)


def _merge_slot_order(
    prev_selected: list[dict],
    replace_positions: list[int],
    final_locked: list[dict],
) -> list[dict]:
    """Place newly chosen replacement photos back into the exact slots vacated by the user."""
    replace_set = set(replace_positions)
    kept_ids = {
        p["photo_id"]
        for idx, p in enumerate(prev_selected, start=1)
        if idx not in replace_set
    }
    replacements = [p for p in final_locked if p["photo_id"] not in kept_ids]
    rep_iter = iter(replacements)

    ordered: list[dict] = []
    for idx, old_photo in enumerate(prev_selected, start=1):
        if idx in replace_set:
            nxt = next(rep_iter, None)
            if nxt is not None:
                ordered.append(nxt)
        else:
            ordered.append(old_photo)
    # Append any extra photos if target_count grew
    ordered.extend(list(rep_iter))
    return ordered


def _format_selected_photos(selected: list[dict]) -> list[dict]:
    return [
        {
            "slot": idx,
            "photo_id": p["photo_id"],
            "dominant_hex": p["dominant_hex"],
            "color_delta_e": p["color_delta_e"],
            "time_diff_hours": p["time_diff_hours"],
            "vector_score": p.get("vector_score", 0.0),
            "metadata_score": p.get("metadata_score", 0.0),
            "rrf_score": p.get("rrf_score", 0.0),
        }
        for idx, p in enumerate(selected, start=1)
    ]


async def _render_final_artifact(
    *,
    hero_path: Path,
    selected: list[dict],
    resolved_layout: str,
    padding: int = 0,
    gap: int = 0,
    adjustments: dict[str, dict] | None = None,
) -> tuple[str, str]:
    if not selected:
        return "", ""
    renderers = {
        "vertical_strip": ("vertical_strip", build_vertical_strip),
        "top_hero_bottom_two": ("top_hero_bottom_two", build_top_hero_bottom_two),
        "left_hero_right_two": ("left_hero_right_two", build_left_hero_right_two),
    }
    prefix, renderer = renderers.get(resolved_layout, ("moments_grid", build_moments_grid))
    grid_name = f"{prefix}_{uuid.uuid4().hex[:8]}.jpg"
    grid_out = settings.artifacts_dir / grid_name
    saved_grid = await asyncio.to_thread(
        renderer,
        hero_path,
        [Path(p["file_path"]) for p in selected],
        grid_out,
        padding=padding,
        gap=gap,
        adjustments=adjustments,
    )
    return str(saved_grid), f"http://127.0.0.1:8000/api/v1/artifacts/{grid_name}"


async def build_candidate_pool(
    *,
    hero_photo_id: str,
    user_intent: str,
    pool_size: int = 20,
    recall_mode: str = "hybrid_rrf",
    strategy_mode: str = "auto",
) -> dict:
    """
    Generate a curated candidate pool (10 / 20 / 30 photos) via progressive hybrid recall
    so users can freely hand-pick companion photos from a much smaller, AI-filtered set.
    """
    hero = await asyncio.to_thread(album_store.get_photo, hero_photo_id)
    if not hero:
        raise ValueError(f"未找到主图: {hero_photo_id}")

    if strategy_mode == "auto":
        stages: list[tuple[str, float | None, float | None]] = [
            ("strict_trip", None, None),
            ("relaxed_vibe", None, None),
            ("cross_album", None, None),
            # Final broad fill so users requesting 20/30 candidates get full pool when album allows
            ("cross_album_broad", 24.0 * 3650, 120.0),
        ]
    else:
        stages = [(strategy_mode, None, None)]

    collected: list[dict] = []
    seen_ids: set[str] = set()

    for tier_name, hours_override, delta_override in stages:
        remaining = pool_size - len(collected)
        if remaining <= 0:
            break
        base_strategy = "cross_album" if tier_name == "cross_album_broad" else tier_name
        batch = await asyncio.to_thread(
            hybrid_retriever.recall,
            hero_photo_id=hero_photo_id,
            strategy_mode=base_strategy,
            user_intent=user_intent,
            recall_mode=recall_mode,
            top_k=remaining,
            exclude_photo_ids=seen_ids,
            max_hours_override=hours_override,
            max_delta_e_override=delta_override,
            text_weight=0.5 if user_intent else 0.0,
        )
        for item in batch:
            pid = item["photo_id"]
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            collected.append({**item, "strategy_tier": tier_name})
            if len(collected) >= pool_size:
                break

    formatted = [
        {
            "rank": idx,
            "photo_id": c["photo_id"],
            "dominant_hex": c["dominant_hex"],
            "taken_at": c.get("taken_at", ""),
            "color_delta_e": c["color_delta_e"],
            "time_diff_hours": c["time_diff_hours"],
            "vector_score": c.get("vector_score", 0.0),
            "metadata_score": c.get("metadata_score", 0.0),
            "rrf_score": c.get("rrf_score", 0.0),
            "strategy_tier": c.get("strategy_tier", "strict_trip"),
            "preview_url": f"http://127.0.0.1:8000/api/v1/album/photos/{c['photo_id']}/image",
        }
        for idx, c in enumerate(collected, start=1)
    ]
    return {
        "hero_photo_id": hero_photo_id,
        "user_intent": user_intent,
        "recall_mode": recall_mode,
        "requested_pool_size": pool_size,
        "actual_count": len(formatted),
        "candidates": formatted,
    }


async def compose_manual_selection(
    *,
    hero_photo_id: str,
    selected_photo_ids: list[str],
    layout: str = "vertical_strip",
    user_intent: str = "",
    padding: int = 0,
    gap: int = 0,
    adjustments: dict[str, dict] | None = None,
) -> dict:
    """Render a final collage directly from user-chosen candidate pool photos."""
    hero = await asyncio.to_thread(album_store.get_photo, hero_photo_id)
    if not hero:
        raise ValueError(f"未找到主图: {hero_photo_id}")

    from datetime import datetime
    from app.vision.analyzer import lab_delta_e

    hero_lab = (hero["lab_l"], hero["lab_a"], hero["lab_b"])
    hero_dt = datetime.fromisoformat(hero["taken_at"])

    selected_rows: list[dict] = []
    seen: set[str] = set()
    for pid in selected_photo_ids:
        if pid in seen or pid == hero_photo_id:
            continue
        row = await asyncio.to_thread(album_store.get_photo, pid)
        if not row:
            raise ValueError(f"未找到配图: {pid}")
        seen.add(pid)
        dt = datetime.fromisoformat(row["taken_at"])
        selected_rows.append(
            {
                "photo_id": row["photo_id"],
                "file_path": row["file_path"],
                "dominant_hex": row["dominant_hex"],
                "color_delta_e": lab_delta_e(
                    hero_lab, (row["lab_l"], row["lab_a"], row["lab_b"])
                ),
                "time_diff_hours": round(abs((dt - hero_dt).total_seconds()) / 3600.0, 1),
                "vector_score": 0.0,
                "metadata_score": 0.0,
                "rrf_score": 0.0,
            }
        )

    if not selected_rows:
        raise ValueError("请至少选择 1 张配图（不能与主图相同）")

    resolved_layout = resolve_layout(layout, user_intent)
    grid_path, grid_url = await _render_final_artifact(
        hero_path=Path(hero["file_path"]),
        selected=selected_rows,
        resolved_layout=resolved_layout,
        padding=padding,
        gap=gap,
        adjustments=adjustments,
    )
    return {
        "hero_photo_id": hero_photo_id,
        "layout": resolved_layout,
        "padding": padding,
        "gap": gap,
        "selected_count": len(selected_rows),
        "selected_photos": _format_selected_photos(selected_rows),
        "moments_grid_url": grid_url,
        "moments_grid_path": grid_path,
        "aesthetic_reason": f"已按「{resolved_layout}」模板重新生成高清成片（共 {len(selected_rows) + 1} 张图）。",
    }


async def get_session_snapshot(session_id: str) -> dict | None:
    """Read persisted LangGraph checkpoint state for a given session_id."""
    config = {"configurable": {"thread_id": session_id}}
    snapshot = await photo_agent_graph.aget_state(config)
    values = snapshot.values if snapshot else None
    if not values or not values.get("hero_photo_id"):
        return None
    selected = values.get("selected_photos", [])
    return {
        "session_id": session_id,
        "turn_count": values.get("turn_count", 1),
        "hero_photo_id": values.get("hero_photo_id"),
        "user_intent": values.get("user_intent", ""),
        "target_count": values.get("target_count", len(selected)),
        "recall_mode": values.get("recall_mode", "hybrid_rrf"),
        "layout": values.get("layout", "grid"),
        "final_strategy": values.get("strategy_mode"),
        "satisfied": bool(values.get("satisfied", False)),
        "selected_count": len(selected),
        "selected_photos": _format_selected_photos(selected),
        "rejected_photo_ids": values.get("rejected_photo_ids", []),
        "seen_count": len(values.get("seen_photo_ids", [])),
        "action_history": values.get("action_history", []),
        "aesthetic_reason": values.get("aesthetic_reason", ""),
    }


async def stream_photo_selection(
    *,
    hero_photo_id: str,
    user_intent: str,
    target_count: int,
    recall_mode: str = "hybrid_rrf",
    layout: str = "auto",
    session_id: str | None = None,
) -> AsyncGenerator[dict, None]:
    """Stream structured SSE step events and persist session state via LangGraph Checkpointer."""
    sid = session_id or f"sess_{uuid.uuid4().hex[:8]}"
    resolved_layout = resolve_layout(layout, user_intent)
    config = {"configurable": {"thread_id": sid}}

    initial_state: PhotoAgentState = {
        "hero_photo_id": hero_photo_id,
        "user_intent": user_intent,
        "target_count": target_count,
        "recall_mode": recall_mode,
        "layout": resolved_layout,
    }
    final_state: PhotoAgentState = dict(initial_state)

    async for update in photo_agent_graph.astream(
        initial_state, config=config, stream_mode="updates"
    ):
        for node_name, node_output in update.items():
            final_state.update(node_output)
            yield {
                "event": "step",
                "data": {
                    "session_id": sid,
                    "turn": final_state.get("turn_count", 1),
                    "node": node_name,
                    "strategy_mode": final_state.get("strategy_mode"),
                    "candidate_count": len(final_state.get("candidates", [])),
                    "locked_count": len(final_state.get("locked_photos", [])),
                    "satisfied": final_state.get("satisfied"),
                    "retry_count": final_state.get("retry_count", 0),
                    "next_action": final_state.get("next_action") or {},
                    "note": final_state.get("aesthetic_reason") or final_state.get("missing_vibe") or "",
                },
            }

    selected = final_state.get("selected_photos", [])
    moments_grid_path, moments_grid_url = (
        await _render_final_artifact(
            hero_path=Path(final_state["hero_meta"]["file_path"]),
            selected=selected,
            resolved_layout=resolved_layout,
        )
        if final_state.get("hero_meta")
        else ("", "")
    )

    yield {
        "event": "result",
        "data": {
            "session_id": sid,
            "turn": final_state.get("turn_count", 1),
            "hero_photo_id": hero_photo_id,
            "recall_mode": recall_mode,
            "layout": resolved_layout,
            "final_strategy": final_state.get("strategy_mode"),
            "satisfied": bool(final_state.get("satisfied", False)),
            "selected_count": len(selected),
            "selected_photos": _format_selected_photos(selected),
            "moments_grid_url": moments_grid_url,
            "moments_grid_path": moments_grid_path,
            "contact_sheet_path": final_state.get("contact_sheet_path", ""),
            "context_strip_path": final_state.get("context_strip_path", ""),
            "seen_count": len(final_state.get("seen_photo_ids", [])),
            "rejected_photo_ids": final_state.get("rejected_photo_ids", []),
            "action_history": final_state.get("action_history", []),
            "aesthetic_reason": final_state.get("aesthetic_reason", ""),
        },
    }
    yield {"event": "done", "data": {"ok": True, "session_id": sid}}


async def stream_photo_refinement(
    *,
    session_id: str,
    feedback: str,
    replace_positions: list[int] | None = None,
    layout: str | None = None,
) -> AsyncGenerator[dict, None]:
    """
    Human-in-the-Loop partial re-selection:
    Loads prior state from LangGraph Checkpointer, keeps untouched companion photos locked,
    blacklists replaced photos, injects user feedback, and resumes from recall_candidates.
    """
    config = {"configurable": {"thread_id": session_id}}
    snapshot = await photo_agent_graph.aget_state(config)
    prev = snapshot.values if snapshot else None
    if not prev or not prev.get("hero_photo_id"):
        raise KeyError(f"未找到会话: {session_id}")

    prev_selected: list[dict] = list(prev.get("selected_photos", []))
    if not prev_selected:
        raise ValueError("该会话当前没有已选配图，请重新发起选图请求")

    if replace_positions:
        positions = sorted(set(replace_positions))
    else:
        positions = parse_replace_positions(feedback, len(prev_selected))
        if not positions:
            positions = [len(prev_selected)]

    invalid = [p for p in positions if p < 1 or p > len(prev_selected)]
    if invalid:
        raise ValueError(
            f"替换槽位 {invalid} 超出当前已选配图范围 1..{len(prev_selected)}"
        )

    replace_set = set(positions)
    kept_photos = [
        p for idx, p in enumerate(prev_selected, start=1) if idx not in replace_set
    ]
    newly_rejected = [
        p["photo_id"]
        for idx, p in enumerate(prev_selected, start=1)
        if idx in replace_set
    ]
    all_rejected = list(dict.fromkeys(list(prev.get("rejected_photo_ids", [])) + newly_rejected))

    resolved_layout = (
        resolve_layout(layout, feedback)
        if layout is not None
        else prev.get("layout", "grid")
    )
    next_turn = int(prev.get("turn_count", 1)) + 1

    # Inject human feedback into LangGraph checkpoint as if analyze_hero just completed,
    # so execution resumes cleanly at recall_candidates with kept photos locked.
    patch: PhotoAgentState = {
        "locked_photos": kept_photos,
        "selected_photos": kept_photos,
        "rejected_photo_ids": all_rejected,
        "seen_photo_ids": list(all_rejected),
        "refinement_feedback": feedback,
        "replace_positions": positions,
        "strategy_mode": STRATEGY_ORDER[0],
        "retry_count": 0,
        "satisfied": False,
        "layout": resolved_layout,
        "turn_count": next_turn,
        "next_action": {
            "tool": "search_semantic_companion",
            "query": feedback,
        },
    }
    await photo_agent_graph.aupdate_state(config, patch, as_node="analyze_hero")

    final_state: PhotoAgentState = dict(prev)
    final_state.update(patch)

    async for update in photo_agent_graph.astream(
        None, config=config, stream_mode="updates"
    ):
        for node_name, node_output in update.items():
            final_state.update(node_output)
            yield {
                "event": "step",
                "data": {
                    "session_id": session_id,
                    "turn": next_turn,
                    "node": node_name,
                    "strategy_mode": final_state.get("strategy_mode"),
                    "candidate_count": len(final_state.get("candidates", [])),
                    "locked_count": len(final_state.get("locked_photos", [])),
                    "satisfied": final_state.get("satisfied"),
                    "retry_count": final_state.get("retry_count", 0),
                    "next_action": final_state.get("next_action") or {},
                    "note": final_state.get("aesthetic_reason") or final_state.get("missing_vibe") or "",
                },
            }

    ordered_selected = _merge_slot_order(
        prev_selected, positions, final_state.get("selected_photos", [])
    )
    # Persist slot-ordered final selection back to Checkpointer for subsequent turns
    await photo_agent_graph.aupdate_state(
        config,
        {
            "selected_photos": ordered_selected,
            "locked_photos": ordered_selected,
            "layout": resolved_layout,
        },
        as_node="vlm_rerank_and_grade",
    )

    moments_grid_path, moments_grid_url = (
        await _render_final_artifact(
            hero_path=Path(final_state["hero_meta"]["file_path"]),
            selected=ordered_selected,
            resolved_layout=resolved_layout,
        )
        if final_state.get("hero_meta")
        else ("", "")
    )

    yield {
        "event": "result",
        "data": {
            "session_id": session_id,
            "turn": next_turn,
            "replaced_positions": positions,
            "replaced_photo_ids": newly_rejected,
            "kept_photo_ids": [p["photo_id"] for p in kept_photos],
            "hero_photo_id": final_state["hero_photo_id"],
            "recall_mode": final_state.get("recall_mode", "hybrid_rrf"),
            "layout": resolved_layout,
            "final_strategy": final_state.get("strategy_mode"),
            "satisfied": bool(final_state.get("satisfied", False)),
            "selected_count": len(ordered_selected),
            "selected_photos": _format_selected_photos(ordered_selected),
            "moments_grid_url": moments_grid_url,
            "moments_grid_path": moments_grid_path,
            "contact_sheet_path": final_state.get("contact_sheet_path", ""),
            "context_strip_path": final_state.get("context_strip_path", ""),
            "seen_count": len(final_state.get("seen_photo_ids", [])),
            "rejected_photo_ids": all_rejected,
            "action_history": final_state.get("action_history", []),
            "aesthetic_reason": final_state.get("aesthetic_reason", ""),
        },
    }
    yield {"event": "done", "data": {"ok": True, "session_id": session_id}}
