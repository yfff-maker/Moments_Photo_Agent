"""
M3 Offline Evaluation Harness for Moments Photo Agent.

Quantifies 4 core engineering & Agent-layer dimensions:
  1. Single-Shot Pipeline vs LangGraph Agentic Loop (completion rate, fill ratio, color ΔE, latency)
  2. Retrieval Ablation: Fast(64-D) vs SigLIP 2(768-D) x (metadata_only / vector_only / hybrid_rrf)
  3. Contact Sheet Token & Payload Compression vs Naive Multi-Image VLM input
  4. Human-in-the-Loop Multi-Turn Refinement Reliability (slot preservation & blacklist compliance)

Usage:
  python eval/run_eval.py                  # Full eval with SigLIP 2 (auto-falls back if unavailable)
  python eval/run_eval.py --fast-only      # Skip SigLIP 2 load for instant CI verification
  python eval/run_eval.py --live-vlm       # Use real VLM API from .env instead of Mock VLM
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
from io import BytesIO
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _estimate_vision_tokens(width: int, height: int, max_side: int = 768) -> int:
    """Estimate vision tokens using standard 512x512 high-detail tile pricing (85 base + 170/tile)."""
    scale = min(1.0, max_side / max(width, height))
    w = max(1, int(width * scale))
    h = max(1, int(height * scale))
    tiles = math.ceil(w / 512) * math.ceil(h / 512)
    return 85 + 170 * tiles


def _jpeg_payload_kb(image_path: Path, max_side: int = 768) -> tuple[float, int, int]:
    from PIL import Image

    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        if max(rgb.width, rgb.height) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        w, h = rgb.size
        buf = BytesIO()
        rgb.save(buf, format="JPEG", quality=82)
        return len(buf.getvalue()) / 1024.0, w, h


async def _run_agent_cases(
    cases: list[dict],
    *,
    max_retries: int,
    label: str,
) -> dict:
    from app.agent.graph import stream_photo_selection
    from app.core.config import settings

    prev_retries = settings.max_strategy_retries
    settings.max_strategy_retries = max_retries
    per_case: list[dict] = []
    try:
        for case in cases:
            t0 = time.perf_counter()
            result_data: dict = {}
            steps = 0
            async for ev in stream_photo_selection(
                hero_photo_id=case["hero_photo_id"],
                user_intent=case["user_intent"],
                target_count=case["target_count"],
                recall_mode="hybrid_rrf",
                layout="auto",
                session_id=f"eval_{label}_{case['id']}",
            ):
                if ev["event"] == "step":
                    steps += 1
                elif ev["event"] == "result":
                    result_data = ev["data"]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            selected = result_data.get("selected_photos", [])
            selected_ids = [p["photo_id"] for p in selected]
            forbidden = set(case.get("forbidden_ids", []))
            clean_picks = sum(1 for pid in selected_ids if pid not in forbidden)
            precision = (clean_picks / len(selected_ids)) if selected_ids else 0.0
            fill_ratio = min(1.0, len(selected_ids) / max(1, case["target_count"]))
            completed = bool(
                len(selected_ids) >= case["target_count"] and clean_picks == len(selected_ids)
            )
            avg_de = (
                statistics.mean(p["color_delta_e"] for p in selected) if selected else 0.0
            )
            rounds = len(result_data.get("action_history", [])) or 1
            layout_ok = (
                result_data.get("layout") == case["expected_layout"]
                if "expected_layout" in case
                else True
            )

            per_case.append(
                {
                    "case_id": case["id"],
                    "target_count": case["target_count"],
                    "selected_count": len(selected_ids),
                    "completed": completed,
                    "fill_ratio": round(fill_ratio, 4),
                    "clean_precision": round(precision, 4),
                    "avg_delta_e": round(avg_de, 2),
                    "rounds": rounds,
                    "steps": steps,
                    "layout_ok": layout_ok,
                    "latency_ms": round(elapsed_ms, 1),
                }
            )
    finally:
        settings.max_strategy_retries = prev_retries

    latencies = [c["latency_ms"] for c in per_case]
    latencies_sorted = sorted(latencies)
    p95_idx = min(len(latencies_sorted) - 1, max(0, math.ceil(0.95 * len(latencies_sorted)) - 1))
    return {
        "mode": label,
        "cases": len(per_case),
        "completion_rate": round(
            sum(1 for c in per_case if c["completed"]) / max(1, len(per_case)), 4
        ),
        "avg_fill_ratio": round(statistics.mean(c["fill_ratio"] for c in per_case), 4),
        "avg_clean_precision": round(
            statistics.mean(c["clean_precision"] for c in per_case), 4
        ),
        "avg_delta_e": round(statistics.mean(c["avg_delta_e"] for c in per_case), 2),
        "avg_rounds": round(statistics.mean(c["rounds"] for c in per_case), 2),
        "p95_latency_ms": round(latencies_sorted[p95_idx], 1) if latencies_sorted else 0.0,
        "details": per_case,
    }


def _run_retrieval_ablation(
    cases: list[dict],
    album_dir: Path,
    work_dir: Path,
    *,
    include_siglip: bool,
) -> list[dict]:
    from app.vision.embedder import FastVisualEmbedder, OpenCLIPVisualEmbedder
    from app.vision.store import HybridPhotoRetriever, SQLiteAlbumStore
    from app.vision.vector_store import QdrantPhotoVectorStore

    embedders: list[tuple[str, object]] = [("fast_64d", FastVisualEmbedder())]
    if include_siglip:
        try:
            embedders.append(
                ("siglip2_768d", OpenCLIPVisualEmbedder("ViT-B-16-SigLIP2", "webli"))
            )
        except Exception as exc:
            print(f"[warn] Skipping SigLIP 2 in retrieval ablation: {exc}")

    rows: list[dict] = []
    for emb_key, emb in embedders:
        db_file = work_dir / f"ablation_{emb_key}.db"
        q_dir = work_dir / f"ablation_qdrant_{emb_key}"
        store = SQLiteAlbumStore(db_path=db_file)
        vstore = QdrantPhotoVectorStore(
            vector_dim=emb.dim,  # type: ignore[attr-defined]
            collection_name=f"eval_{emb_key}",
            qdrant_url="",
            local_path=q_dir,
        )
        t_scan = time.perf_counter()
        store.scan_directory(album_dir, embedder=emb, vstore=vstore)  # type: ignore[arg-type]
        scan_ms = (time.perf_counter() - t_scan) * 1000.0
        retriever = HybridPhotoRetriever(
            store=store,
            vstore=vstore,
            embedder=emb,  # type: ignore[arg-type]
            rrf_k=60,
        )

        for recall_mode in ("metadata_only", "vector_only", "hybrid_rrf"):
            hit_at_1 = 0
            hit_at_5 = 0
            mrr_sum = 0.0
            query_latencies: list[float] = []
            case_details: list[dict] = []

            for case in cases:
                t0 = time.perf_counter()
                hits = retriever.recall(
                    hero_photo_id=case["hero_photo_id"],
                    strategy_mode="cross_album",
                    user_intent=case["query"],
                    recall_mode=recall_mode,
                    top_k=5,
                    max_delta_e_override=case.get("max_delta_e", 60.0),
                    text_weight=case.get("text_weight", 0.65),
                )
                query_latencies.append((time.perf_counter() - t0) * 1000.0)
                hit_ids = [h["photo_id"] for h in hits]
                expected = set(case["expected_ids"])
                first_rank = next(
                    (idx + 1 for idx, pid in enumerate(hit_ids) if pid in expected), None
                )
                if first_rank == 1:
                    hit_at_1 += 1
                if first_rank is not None and first_rank <= 5:
                    hit_at_5 += 1
                    mrr_sum += 1.0 / first_rank
                case_details.append(
                    {
                        "case_id": case["id"],
                        "query": case["query"],
                        "top1": hit_ids[0] if hit_ids else None,
                        "first_expected_rank": first_rank,
                    }
                )

            n = max(1, len(cases))
            rows.append(
                {
                    "embedder": emb_key,
                    "embedder_name": emb.name,  # type: ignore[attr-defined]
                    "recall_mode": recall_mode,
                    "recall_at_1": round(hit_at_1 / n, 4),
                    "recall_at_5": round(hit_at_5 / n, 4),
                    "mrr_at_5": round(mrr_sum / n, 4),
                    "avg_query_ms": round(statistics.mean(query_latencies), 1),
                    "index_scan_ms": round(scan_ms, 1),
                    "details": case_details,
                }
            )
        vstore._client.close()
    return rows


def _run_contact_sheet_efficiency(album_dir: Path, work_dir: Path) -> dict:
    from app.vision.analyzer import build_contact_sheet

    hero = album_dir / "hero_sunset_portrait.jpg"
    candidates = [
        p
        for p in sorted(album_dir.glob("*.jpg"))
        if p.name != hero.name and "junk" not in p.name
    ][:12]
    sheet_path = work_dir / "eval_contact_sheet.jpg"
    build_contact_sheet(candidates, sheet_path, tile_size=256, cols=4)

    hero_kb, hw, hh = _jpeg_payload_kb(hero, max_side=768)
    hero_tok = _estimate_vision_tokens(hw, hh, max_side=768)

    naive_kb = hero_kb
    naive_tok = hero_tok
    for p in candidates:
        kb, w, h = _jpeg_payload_kb(p, max_side=768)
        naive_kb += kb
        naive_tok += _estimate_vision_tokens(w, h, max_side=768)

    sheet_kb, sw, sh = _jpeg_payload_kb(sheet_path, max_side=1024)
    sheet_tok = hero_tok + _estimate_vision_tokens(sw, sh, max_side=1024)
    sheet_total_kb = hero_kb + sheet_kb

    return {
        "candidate_count": len(candidates),
        "naive_multi_image_tokens": naive_tok,
        "contact_sheet_tokens": sheet_tok,
        "token_reduction_pct": round((1.0 - sheet_tok / max(1, naive_tok)) * 100.0, 1),
        "naive_payload_kb": round(naive_kb, 1),
        "contact_sheet_payload_kb": round(sheet_total_kb, 1),
        "payload_reduction_pct": round(
            (1.0 - sheet_total_kb / max(0.01, naive_kb)) * 100.0, 1
        ),
    }


async def _run_hitl_eval(cases: list[dict]) -> dict:
    from app.agent.graph import stream_photo_refinement, stream_photo_selection

    details: list[dict] = []
    for case in cases:
        sid = f"eval_hitl_{case['id']}"
        r1: dict = {}
        async for ev in stream_photo_selection(
            hero_photo_id=case["hero_photo_id"],
            user_intent=case["user_intent"],
            target_count=case["target_count"],
            recall_mode="hybrid_rrf",
            layout="auto",
            session_id=sid,
        ):
            if ev["event"] == "result":
                r1 = ev["data"]

        prev_ids = [p["photo_id"] for p in r1.get("selected_photos", [])]
        t0 = time.perf_counter()
        r2: dict = {}
        async for ev in stream_photo_refinement(
            session_id=sid,
            feedback=case["feedback"],
        ):
            if ev["event"] == "result":
                r2 = ev["data"]
        refine_ms = (time.perf_counter() - t0) * 1000.0

        new_ids = [p["photo_id"] for p in r2.get("selected_photos", [])]
        replaced_slots = set(case["expected_replaced_slots"])
        untouched_ok = all(
            prev_ids[i] == new_ids[i]
            for i in range(min(len(prev_ids), len(new_ids)))
            if (i + 1) not in replaced_slots
        )
        old_replaced = {
            prev_ids[s - 1] for s in replaced_slots if 1 <= s <= len(prev_ids)
        }
        blacklist_ok = all(pid not in new_ids for pid in old_replaced)
        slot_changed = all(
            prev_ids[s - 1] != new_ids[s - 1]
            for s in replaced_slots
            if 1 <= s <= min(len(prev_ids), len(new_ids))
        )

        details.append(
            {
                "case_id": case["id"],
                "feedback": case["feedback"],
                "untouched_slots_preserved": untouched_ok,
                "blacklist_compliant": blacklist_ok,
                "target_slot_replaced": slot_changed,
                "refine_latency_ms": round(refine_ms, 1),
            }
        )

    n = max(1, len(details))
    return {
        "cases": len(details),
        "slot_preservation_rate": round(
            sum(1 for d in details if d["untouched_slots_preserved"]) / n, 4
        ),
        "blacklist_compliance_rate": round(
            sum(1 for d in details if d["blacklist_compliant"]) / n, 4
        ),
        "replacement_success_rate": round(
            sum(1 for d in details if d["target_slot_replaced"]) / n, 4
        ),
        "avg_refine_latency_ms": round(
            statistics.mean(d["refine_latency_ms"] for d in details), 1
        ),
        "details": details,
    }


def _render_markdown_report(report: dict) -> str:
    single = report["exp1_agent_loop"]["single_shot"]
    agentic = report["exp1_agent_loop"]["agentic_loop"]
    eff = report["exp3_contact_sheet_efficiency"]
    hitl = report["exp4_hitl_refinement"]

    lines = [
        "# Moments Photo Agent — M3 离线量化评测报告",
        "",
        f"- **评测时间**: `{report['timestamp']}`",
        f"- **VLM 模式**: `{report['vlm_mode']}`",
        f"- **SigLIP 2 评测**: `{'已启用' if report['siglip_evaluated'] else '已跳过 (--fast-only)'}`",
        "",
        "## 1. Agent 闭环对比：Single-Shot 流水线 vs LangGraph Agentic Loop",
        "",
        "| 策略 | 任务完成率 | 平均补全率 | 无废片/误配精确率 | 平均色差 ΔE | 平均轮次 | P95 耗时 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| Single-Shot（单轮无反思） | {single['completion_rate']*100:.1f}% | {single['avg_fill_ratio']*100:.1f}% | {single['avg_clean_precision']*100:.1f}% | {single['avg_delta_e']} | {single['avg_rounds']} | {single['p95_latency_ms']} |",
        f"| **LangGraph Agentic Loop** | **{agentic['completion_rate']*100:.1f}%** | **{agentic['avg_fill_ratio']*100:.1f}%** | **{agentic['avg_clean_precision']*100:.1f}%** | **{agentic['avg_delta_e']}** | **{agentic['avg_rounds']}** | **{agentic['p95_latency_ms']}** |",
        "",
        "## 2. 多模态检索消融：`Fast 64-D` vs `SigLIP 2 768-D` × 召回模式",
        "",
        "| 向量模型 | 召回模式 | Recall@1 | Recall@5 | MRR@5 | 单次检索耗时 (ms) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in report["exp2_retrieval_ablation"]:
        lines.append(
            f"| `{r['embedder']}` | `{r['recall_mode']}` | {r['recall_at_1']*100:.1f}% | {r['recall_at_5']*100:.1f}% | {r['mrr_at_5']:.3f} | {r['avg_query_ms']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Contact Sheet 网格拼图成本压缩（12 张候选 + 1 张主图）",
            "",
            "| 输入方案 | 估算 Vision Tokens | JPEG 请求体 (KB) | 压缩比例 |",
            "| :--- | :---: | :---: | :---: |",
            f"| 逐张原图送 VLM（Naive Multi-Image） | {eff['naive_multi_image_tokens']} | {eff['naive_payload_kb']} KB | Baseline |",
            f"| **Contact Sheet 网格拼图** | **{eff['contact_sheet_tokens']}** | **{eff['contact_sheet_payload_kb']} KB** | **Token -{eff['token_reduction_pct']}% / 流量 -{eff['payload_reduction_pct']}%** |",
            "",
            "## 4. Human-in-the-Loop 多轮局部重选可靠性",
            "",
            f"- **未修改槽位保留率**: `{hitl['slot_preservation_rate']*100:.1f}%`",
            f"- **否决图黑名单零复现率**: `{hitl['blacklist_compliance_rate']*100:.1f}%`",
            f"- **目标槽位成功替换率**: `{hitl['replacement_success_rate']*100:.1f}%`",
            f"- **第 2 轮局部重选平均耗时**: `{hitl['avg_refine_latency_ms']} ms`",
            "",
        ]
    )
    return "\n".join(lines)


async def run_all_benchmarks(*, include_siglip: bool = True, live_vlm: bool = False) -> dict:
    cases_path = PROJECT_ROOT / "eval" / "benchmark_cases.json"
    dataset = json.loads(cases_path.read_text(encoding="utf-8"))

    # Use isolated temp DB + Qdrant so eval never collides with a running uvicorn server
    work_dir = Path(tempfile.mkdtemp(prefix="moments_m3_eval_"))
    os.environ["QDRANT_LOCAL_PATH"] = str(work_dir / "qdrant_agent")
    os.environ["DB_PATH"] = str(work_dir / "agent_eval.db")
    os.environ["EMBEDDER_BACKEND"] = "fast"
    if not live_vlm:
        os.environ["MOCK_VLM"] = "true"

    from app.core.config import settings
    from app.vision.embedder import visual_embedder
    from app.vision.store import album_store, vector_store
    from scripts.generate_demo_album import generate_demo_album

    album_dir = settings.demo_album_dir
    if not any(album_dir.glob("*.jpg")):
        generate_demo_album(album_dir)
    album_store.scan_directory(album_dir, embedder=visual_embedder, vstore=vector_store)

    exp1_single = await _run_agent_cases(
        dataset["agent_cases"], max_retries=0, label="single_shot"
    )
    exp1_agentic = await _run_agent_cases(
        dataset["agent_cases"], max_retries=2, label="agentic_loop"
    )
    exp2_ablation = _run_retrieval_ablation(
        dataset["semantic_retrieval_cases"],
        album_dir,
        work_dir,
        include_siglip=include_siglip,
    )
    exp3_efficiency = _run_contact_sheet_efficiency(album_dir, work_dir)
    exp4_hitl = await _run_hitl_eval(dataset["hitl_cases"])

    vector_store._client.close()

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "vlm_mode": f"live({settings.vlm_model})" if live_vlm else "mock_vlm",
        "siglip_evaluated": any(r["embedder"] == "siglip2_768d" for r in exp2_ablation),
        "exp1_agent_loop": {
            "single_shot": exp1_single,
            "agentic_loop": exp1_agentic,
        },
        "exp2_retrieval_ablation": exp2_ablation,
        "exp3_contact_sheet_efficiency": exp3_efficiency,
        "exp4_hitl_refinement": exp4_hitl,
    }

    results_dir = PROJECT_ROOT / "eval" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "latest_eval.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = _render_markdown_report(report)
    (results_dir / "latest_report.md").write_text(md, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Moments Photo Agent M3 Evaluation Harness")
    parser.add_argument(
        "--fast-only",
        action="store_true",
        help="Skip SigLIP 2 model loading (fast CI / smoke check)",
    )
    parser.add_argument(
        "--live-vlm",
        action="store_true",
        help="Run Agent cases against live VLM configured in .env instead of Mock VLM",
    )
    args = parser.parse_args()

    report = asyncio.run(
        run_all_benchmarks(include_siglip=not args.fast_only, live_vlm=args.live_vlm)
    )
    md_path = PROJECT_ROOT / "eval" / "results" / "latest_report.md"
    print(md_path.read_text(encoding="utf-8"))
    print(f"Saved JSON -> {PROJECT_ROOT / 'eval' / 'results' / 'latest_eval.json'}")
    print(f"Saved Markdown -> {md_path}")


if __name__ == "__main__":
    main()
