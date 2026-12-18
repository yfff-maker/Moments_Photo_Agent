from typing import TypedDict


class PhotoAgentState(TypedDict, total=False):
    hero_photo_id: str
    hero_meta: dict
    user_intent: str
    target_count: int
    recall_mode: str  # hybrid_rrf | vector_only | metadata_only

    strategy_mode: str  # strict_trip -> relaxed_vibe -> cross_album
    retry_count: int
    candidates: list[dict]
    contact_sheet_path: str
    context_strip_path: str

    locked_photos: list[dict]
    seen_photo_ids: list[str]
    rejected_photo_ids: list[str]
    next_action: dict
    action_history: list[dict]

    layout: str
    refinement_feedback: str
    replace_positions: list[int]
    turn_count: int

    satisfied: bool
    selected_photos: list[dict]
    aesthetic_reason: str
    missing_vibe: str
