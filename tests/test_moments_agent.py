import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.agent.graph import parse_replace_positions
from app.core.vlm import sanitize_next_action
from app.main import app


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name, data_str = "", ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_str = line.split(":", 1)[1].strip()
        if event_name and data_str:
            events.append((event_name, json.loads(data_str)))
    return events


def test_health_and_junk_filtering():
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["total_photos"] >= 12
        # At least the blurry demo junk photo should be filtered out automatically
        assert body["usable_photos"] < body["total_photos"]
        assert body["qdrant_vectors"] >= body["usable_photos"]
        assert body["heif_enabled"] is True


def test_strict_trip_succeeds_without_relax_when_count_small():
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/agent/select/stream",
            json={
                "hero_photo_id": "hero_sunset_portrait.jpg",
                "user_intent": "挑2张同一天日落氛围配图",
                "target_count": 2,
            },
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        step_nodes = [d["node"] for name, d in events if name == "step"]
        assert "relax_strategy" not in step_nodes

        result = [d for name, d in events if name == "result"][0]
        assert result["satisfied"] is True
        assert result["final_strategy"] == "strict_trip"
        assert result["selected_count"] == 2
        assert Path(result["contact_sheet_path"]).exists()
        assert Path(result["moments_grid_path"]).exists()
        grid_name = Path(result["moments_grid_path"]).name
        img_resp = client.get(f"/api/v1/artifacts/{grid_name}")
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"] == "image/jpeg"


def test_agent_autonomously_relaxes_strategy_to_fill_moments_grid():
    """Same-day trip only has 3 warm photos; requesting 5 forces Agent to relax_strategy."""
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/agent/select/stream",
            json={
                "hero_photo_id": "hero_sunset_portrait.jpg",
                "user_intent": "凑一个5张图的暖调日落朋友圈拼图",
                "target_count": 5,
            },
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

        step_nodes = [d["node"] for name, d in events if name == "step"]
        assert "relax_strategy" in step_nodes

        result = [d for name, d in events if name == "result"][0]
        assert result["satisfied"] is True
        assert result["final_strategy"] == "relaxed_vibe"
        assert result["selected_count"] == 5

        selected_ids = [p["photo_id"] for p in result["selected_photos"]]
        assert len(selected_ids) == len(set(selected_ids))  # no duplicate picks across rounds
        selected_set = set(selected_ids)
        # Mismatched cold/green photos and blurry junk must NOT be selected
        assert "trip_04_noon_cold_sky.jpg" not in selected_set
        assert "trip_05_neon_blue_night.jpg" not in selected_set
        assert "hist_04_green_forest.jpg" not in selected_set
        assert "junk_01_blurry_pocket.jpg" not in selected_set
        # Verify incremental locking & agent action planning across 2 rounds
        history = result["action_history"]
        assert len(history) == 2
        assert len(history[0]["newly_locked"]) == 3
        assert history[0]["next_action"]["tool"] == "search_semantic_companion"
        assert len(history[1]["newly_locked"]) == 2
        assert history[1]["total_locked"] == 5
        assert set(history[0]["newly_locked"]).isdisjoint(set(history[1]["newly_locked"]))
        # Refill round should build HERO + LOCKED context strip for visual continuity
        assert result["context_strip_path"]
        assert Path(result["context_strip_path"]).exists()
        # Verify M2 hybrid RRF scores & Qdrant vector scores are populated
        assert all(p["vector_score"] > 0 for p in result["selected_photos"])
        assert all(p["rrf_score"] > 0 for p in result["selected_photos"])


def test_sanitize_next_action_guardrails():
    assert sanitize_next_action({"tool": "drop_database"}) == {}
    assert sanitize_next_action("invalid") == {}
    cleaned = sanitize_next_action(
        {
            "tool": "search_semantic_companion",
            "query_en": "  warm sunset ocean empty shot  ",
            "max_hours": 999999,
            "max_delta_e": 120,
        }
    )
    assert cleaned["tool"] == "search_semantic_companion"
    assert cleaned["query"] == "warm sunset ocean empty shot"
    assert cleaned["max_hours"] == 24.0 * 3650
    assert cleaned["max_delta_e"] == 60.0


def test_recall_modes_vector_only_and_metadata_only():
    """Verify M2 supports switching recall_mode cleanly for M3 ablation benchmarks."""
    with TestClient(app) as client:
        for mode in ("vector_only", "metadata_only", "hybrid_rrf"):
            resp = client.post(
                "/api/v1/agent/select/stream",
                json={
                    "hero_photo_id": "hero_sunset_portrait.jpg",
                    "user_intent": "日落暖调海边",
                    "target_count": 3,
                    "recall_mode": mode,
                },
            )
            assert resp.status_code == 200
            events = _parse_sse(resp.text)
            result = [d for name, d in events if name == "result"][0]
            assert result["recall_mode"] == mode
            assert result["selected_count"] == 3


def test_vertical_strip_layout_explicit_and_auto():
    """Verify cinematic vertical strip rendering via both auto intent detection and explicit layout."""
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/agent/select/stream",
            json={
                "hero_photo_id": "hero_sunset_portrait.jpg",
                "user_intent": "凑三张暖调日落图，我要竖拼起来",
                "target_count": 2,
                "layout": "auto",
            },
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        result = [d for name, d in events if name == "result"][0]
        assert result["layout"] == "vertical_strip"
        strip_path = Path(result["moments_grid_path"])
        assert strip_path.exists()
        assert strip_path.name.startswith("vertical_strip_")
        with Image.open(strip_path) as im:
            assert im.height > im.width
            assert im.width == 1080
            assert im.height == 640 * 3
        img_resp = client.get(f"/api/v1/artifacts/{strip_path.name}")
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"] == "image/jpeg"


def test_parse_replace_positions():
    assert parse_replace_positions("把第2张换成夜景", 3) == [2]
    assert parse_replace_positions("第二张和第3张换一下", 3) == [2, 3]
    assert parse_replace_positions("最后一张换个空镜", 4) == [4]
    assert parse_replace_positions("第9张换掉", 3) == []


def test_human_in_the_loop_partial_reselection():
    """Verify LangGraph Checkpointer memory and slot-preserving partial re-selection."""
    with TestClient(app) as client:
        # Turn 1: initial selection of 3 companion photos
        resp1 = client.post(
            "/api/v1/agent/select/stream",
            json={
                "hero_photo_id": "hero_sunset_portrait.jpg",
                "user_intent": "凑3张暖调日落配图",
                "target_count": 3,
            },
        )
        assert resp1.status_code == 200
        events1 = _parse_sse(resp1.text)
        res1 = [d for name, d in events1 if name == "result"][0]
        session_id = res1["session_id"]
        assert session_id.startswith("sess_")
        turn1_ids = [p["photo_id"] for p in res1["selected_photos"]]
        assert len(turn1_ids) == 3

        # Inspect persisted checkpoint state via session API
        snap_resp = client.get(f"/api/v1/agent/sessions/{session_id}")
        assert snap_resp.status_code == 200
        snap = snap_resp.json()
        assert snap["turn_count"] == 1
        assert [p["photo_id"] for p in snap["selected_photos"]] == turn1_ids

        # Turn 2: natural-language partial refinement replacing only slot #2
        resp2 = client.post(
            "/api/v1/agent/refine/stream",
            json={
                "session_id": session_id,
                "feedback": "第2张换成更简洁的日落空镜",
            },
        )
        assert resp2.status_code == 200
        events2 = _parse_sse(resp2.text)
        step_nodes2 = [d["node"] for name, d in events2 if name == "step"]
        # Resumes directly from recall_candidates without re-running analyze_hero
        assert "analyze_hero" not in step_nodes2
        assert step_nodes2[0] == "recall_candidates"

        res2 = [d for name, d in events2 if name == "result"][0]
        assert res2["turn"] == 2
        assert res2["replaced_positions"] == [2]
        assert res2["replaced_photo_ids"] == [turn1_ids[1]]
        assert res2["selected_count"] == 3

        turn2_ids = [p["photo_id"] for p in res2["selected_photos"]]
        # Slot 1 and Slot 3 stay locked in their exact original positions
        assert turn2_ids[0] == turn1_ids[0]
        assert turn2_ids[2] == turn1_ids[2]
        # Slot 2 is replaced with a brand-new photo and old Slot 2 is blacklisted
        assert turn2_ids[1] != turn1_ids[1]
        assert turn1_ids[1] not in turn2_ids
        assert turn1_ids[1] in res2["rejected_photo_ids"]
        assert len(set(turn2_ids)) == 3
        assert Path(res2["context_strip_path"]).exists()
        assert Path(res2["moments_grid_path"]).exists()

        # Verify updated checkpoint & error handling
        snap2 = client.get(f"/api/v1/agent/sessions/{session_id}").json()
        assert snap2["turn_count"] == 2
        assert [p["photo_id"] for p in snap2["selected_photos"]] == turn2_ids

        assert client.get("/api/v1/agent/sessions/sess_missing").status_code == 404
        bad_slot = client.post(
            "/api/v1/agent/refine/stream",
            json={
                "session_id": session_id,
                "feedback": "换掉",
                "replace_positions": [9],
            },
        )
        assert bad_slot.status_code == 400


def test_three_way_weighted_rrf_cross_modal_and_reindex(tmp_path: Path):
    """
    Verify 3-way Weighted RRF pulls a text-matched contrasting scene (e.g. night shot)
    to Top-1 despite Modality Gap & large visual distance, and verify reindex_vectors().
    """
    from app.vision.embedder import BaseVisualEmbedder
    from app.vision.store import HybridPhotoRetriever, SQLiteAlbumStore
    from app.vision.vector_store import QdrantPhotoVectorStore

    class StubCrossModalEmbedder(BaseVisualEmbedder):
        @property
        def name(self) -> str:
            return "stub-siglip-4d"

        @property
        def dim(self) -> int:
            return 4

        def embed_image(self, image_path: Path) -> list[float]:
            name = image_path.name
            if "night" in name:
                return [0.0, 1.0, 0.0, 0.0]
            if "forest" in name:
                return [0.0, 0.0, 1.0, 0.0]
            return [1.0, 0.0, 0.0, 0.0]

        def embed_text(self, text: str) -> list[float] | None:
            if "夜景" in text or "night" in text.lower():
                return [0.0, 1.0, 0.0, 0.0]
            return [1.0, 0.0, 0.0, 0.0]

    embedder = StubCrossModalEmbedder()
    store = SQLiteAlbumStore(db_path=tmp_path / "test_album.db")
    vstore = QdrantPhotoVectorStore(
        vector_dim=embedder.dim,
        collection_name="test_cross_modal",
        qdrant_url="",
        local_path=tmp_path / "qdrant_test",
    )

    # First scan metadata without vectors, then verify reindex_vectors populates Qdrant
    store.scan_directory(Path("data/demo_album"))
    assert vstore.count() == 0
    stats = store.reindex_vectors(embedder=embedder, vstore=vstore)
    assert stats["vectors_indexed"] == stats["usable_in_db"]
    assert vstore.count() == stats["vectors_indexed"]

    # Second scan with embedder should skip already-indexed photos incrementally
    inc_stats = store.scan_directory(Path("data/demo_album"), embedder=embedder, vstore=vstore)
    assert inc_stats["vectors_indexed"] == 0
    assert inc_stats["vectors_skipped"] == stats["usable_in_db"]

    retriever = HybridPhotoRetriever(store=store, vstore=vstore, embedder=embedder, rrf_k=60)
    hits = retriever.recall(
        hero_photo_id="hero_sunset_portrait.jpg",
        strategy_mode="cross_album",
        user_intent="城市夜景",
        recall_mode="hybrid_rrf",
        top_k=5,
        max_delta_e_override=60.0,
        text_weight=0.65,
    )
    assert hits, "Expected cross-modal recall to return candidates"
    night_hit = next((h for h in hits if h["photo_id"] == "trip_05_neon_blue_night.jpg"), None)
    assert night_hit is not None, "Night scene should be recalled when user_intent asks for 夜景"
    assert night_hit["text_score"] > 0.99


def test_candidate_pool_and_manual_compose():
    """Verify 10/20/30 AI candidate pool generation and manual collage composition."""
    with TestClient(app) as client:
        for size in (10, 20, 30):
            resp = client.post(
                "/api/v1/agent/candidate-pool",
                json={
                    "hero_photo_id": "hero_sunset_portrait.jpg",
                    "user_intent": "暖调日落海边",
                    "pool_size": size,
                    "recall_mode": "hybrid_rrf",
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["requested_pool_size"] == size
            cands = body["candidates"]
            assert 1 <= len(cands) <= size
            ids = [c["photo_id"] for c in cands]
            assert len(ids) == len(set(ids))
            assert "hero_sunset_portrait.jpg" not in ids
            assert "junk_01_blurry_pocket.jpg" not in ids

        # Invalid pool size should be rejected by Pydantic Literal[10, 20, 30]
        bad_size = client.post(
            "/api/v1/agent/candidate-pool",
            json={
                "hero_photo_id": "hero_sunset_portrait.jpg",
                "user_intent": "测试",
                "pool_size": 15,
            },
        )
        assert bad_size.status_code == 422

        # Hand-pick 2 photos from the 10-photo pool and compose a vertical strip
        pool_resp = client.post(
            "/api/v1/agent/candidate-pool",
            json={
                "hero_photo_id": "hero_sunset_portrait.jpg",
                "user_intent": "暖调日落",
                "pool_size": 10,
            },
        ).json()
        picked = [c["photo_id"] for c in pool_resp["candidates"][:2]]
        comp_resp = client.post(
            "/api/v1/agent/compose",
            json={
                "hero_photo_id": "hero_sunset_portrait.jpg",
                "selected_photo_ids": picked,
                "layout": "vertical_strip",
                "padding": 0,
                "gap": 0,
                "adjustments": {
                    picked[0]: {"rotate": 90, "zoom": 1.4, "offset_x": -0.2, "offset_y": -0.5}
                },
            },
        )
        assert comp_resp.status_code == 200
        comp = comp_resp.json()
        assert comp["layout"] == "vertical_strip"
        assert comp["selected_count"] == 2
        assert [p["photo_id"] for p in comp["selected_photos"]] == picked
        assert Path(comp["moments_grid_path"]).exists()


def test_exif_orientation_preserved_in_crop_resize():
    """Portrait photo stored raw as landscape with EXIF Orientation=6 must NOT end up sideways."""
    from app.vision.analyzer import _center_crop_resize

    # Raw 200x100 image: top half red, bottom half blue.
    # With EXIF Orientation=6 (90° CW), top becomes right and bottom becomes left,
    # resulting in a 100x200 portrait image with left=blue, right=red.
    raw = Image.new("RGB", (200, 100), color=(255, 0, 0))
    for y in range(50, 100):
        for x in range(200):
            raw.putpixel((x, y), (0, 0, 255))
    exif = raw.getexif()
    exif[274] = 6  # Orientation = Rotate 90 CW

    from io import BytesIO

    buf = BytesIO()
    raw.save(buf, format="JPEG", exif=exif)
    buf.seek(0)
    with Image.open(buf) as loaded:
        out = _center_crop_resize(loaded, 100, 100)
        left_px = out.getpixel((10, 50))
        right_px = out.getpixel((90, 50))
        # Left side should be blue (B > R), right side should be red (R > B)
        assert left_px[2] > left_px[0]
        assert right_px[0] > right_px[2]


def test_album_switch_folder_replace_and_empty_guard(tmp_path: Path):
    """Verify switching album folder with replace_existing and safeguarding against empty folders."""
    from PIL import ImageDraw

    empty_dir = tmp_path / "empty_folder"
    empty_dir.mkdir()

    new_dir = tmp_path / "new_trip"
    sub_dir = new_dir / "nested"
    sub_dir.mkdir(parents=True)

    # Create two sharp synthetic photos (one root, one nested)
    for target_file, bg in (
        (new_dir / "new_01.jpg", (230, 140, 90)),
        (sub_dir / "new_02_nested.jpg", (210, 120, 80)),
    ):
        im = Image.new("RGB", (600, 600), color=bg)
        draw = ImageDraw.Draw(im)
        for i in range(0, 600, 30):
            draw.line([(i, 0), (i, 600)], fill=(30, 30, 40), width=3)
            draw.line([(0, i), (600, i)], fill=(255, 255, 255), width=2)
        im.save(target_file, format="JPEG", quality=90)

    with TestClient(app) as client:
        before_count = client.get("/api/v1/album/photos").json()["count"]
        assert before_count >= 12

        # Replacing with an empty folder must fail 400 and NOT wipe existing photos
        empty_resp = client.post(
            "/api/v1/album/scan",
            json={"folder_path": str(empty_dir), "replace_existing": True},
        )
        assert empty_resp.status_code == 400
        assert client.get("/api/v1/album/photos").json()["count"] == before_count

        # Replace with new_dir recursively -> only the 2 new photos remain
        rep_resp = client.post(
            "/api/v1/album/scan",
            json={
                "folder_path": str(new_dir),
                "replace_existing": True,
                "recursive": True,
            },
        )
        assert rep_resp.status_code == 200
        body = rep_resp.json()
        assert body["scanned"] == 2
        assert body["usable"] == 2
        assert body["replaced"] is True

        listed = client.get("/api/v1/album/photos?usable_only=true").json()
        assert listed["count"] == 2
        assert {p["photo_id"] for p in listed["photos"]} == {"new_01.jpg", "new_02_nested.jpg"}
        assert str(new_dir) in listed["folders"]

