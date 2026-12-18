# Moments Photo Agent（多模态朋友圈智能配图 Agent）

基于 **FastAPI 全异步 SSE + LangGraph 多模态 Agentic RAG** 的智能选图后端：给定 1 张人像主图与氛围需求，自动从相册中综合 **时空连贯性（EXIF）、色调光线一致性（CIELAB ΔE）、景别节奏与审美评分** 挑选最佳拼图配图。

## 核心工程亮点（M1 + M2 已落地）

1. **多模态混合检索 + RRF（Reciprocal Rank Fusion）**：
   - 接入 **Qdrant 向量数据库**（支持 Docker 容器 `docker compose up -d` 或本地磁盘模式零配置运行）；
   - **双路召回融合**：Qdrant Filtered Cosine Vector Search（带 `is_usable` + 时间窗口 Payload 过滤）+ SQLite 感知元数据排序（EXIF 时空差 + CIELAB ΔE），经 **RRF** 合并；
   - 支持 `recall_mode` 切换（`hybrid_rrf` / `vector_only` / `metadata_only`），开箱支持 M3 消融对比评测；
   - 已集成 `pillow-heif`，直接支持 iPhone `.HEIC` 照片；编码器支持默认 64 维轻量视觉特征与 `EMBEDDER_BACKEND=clip`（OpenCLIP 图文跨模态检索）一键切换。
2. **LangGraph 自主决策闭环（非死板流水线）**：
   - `analyze_hero`（分析主图主色调/拍摄时间）→ `recall_candidates`（多路混合召回）→ `build_contact_sheet`（拼编号缩略图网格）→ `vlm_rerank_and_grade`（VLM 审美精排与完整性检查）
   - 若同行程照片不足或氛围不达标，自动触发 **`relax_strategy`**：从 `strict_trip`（同行程+严色调）→ `relaxed_vibe`（跨天+同色系）→ `cross_album`（全相册空镜补位）动态重试。
2. **Contact Sheet 网格拼图（VLM Token 成本压缩 80%+）**：
   - 将多张候选缩略图拼成 1 张带编号标签的网格图（`data/artifacts/contact_sheet_*.jpg`），一次 VLM 请求完成多图横向审美对比。
3. **FastAPI 全异步 SSE 流式接口**：
   - 实时推送每一步 Agent 思考状态、召回策略切换与最终配图组合；CPU 密集型图像处理通过 `asyncio.to_thread` 卸载，不阻塞事件循环。
4. **零成本开箱即跑**：
   - 启动时自动生成 12 张模拟相册图片并入库，默认 `MOCK_VLM=true` 无需 API Key 即可跑通完整链路与 `pytest`。

## 目录结构

```text
moments-photo-agent/
├── app/
│   ├── main.py                # FastAPI 入口（自动初始化示例相册与 SQLite 索引）
│   ├── api/routes.py          # /health, /album/scan, /album/photos, /agent/select/stream (SSE)
│   ├── agent/
│   │   ├── state.py           # LangGraph 状态定义
│   │   └── graph.py           # 多模态选图 Agent 状态机
│   ├── vision/
│   │   ├── analyzer.py        # EXIF/清晰度过滤、RGB→CIELAB 主色调与 ΔE 色差、Contact Sheet 拼图
│   │   └── store.py           # SQLite 索引持久化 & BasePhotoRetriever 混合召回器
│   └── core/
│       ├── config.py          # 环境变量配置
│       ├── retry.py           # 超时 + 指数退避重试
│       └── vlm.py             # 多模态大模型客户端（Qwen-VL/Gemini/OpenAI 协议 & Mock）
├── scripts/
│   └── generate_demo_album.py # 生成示例相册（含日落主图、同日配图、历史同色补位图、冷光不搭图、模糊废片）
├── eval/                      # M3 评测基准与对比图表目录
└── tests/                     # 自动化端到端测试
```

## 快速启动

```powershell
# 1. 创建并激活虚拟环境
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. 安装依赖
pip install -r requirements.txt

# 3. 准备环境变量（默认 MOCK_VLM=true，填入 Qwen-VL / Gemini / OpenAI Key 后改 false）
Copy-Item .env.example .env

# 4. 启动服务
uvicorn app.main:app --reload --port 8000
```

访问 `http://127.0.0.1:8000/docs` 查看接口文档，或直接测试 SSE 流式选图：

```powershell
curl.exe -N -X POST "http://127.0.0.1:8000/api/v1/agent/select/stream" `
  -H "Content-Type: application/json" `
  -d "{\"hero_photo_id\": \"hero_sunset_portrait.jpg\", \"user_intent\": \"凑一个5张图的日落海边松弛感九宫格\", \"target_count\": 5}"
```

## 运行测试

```powershell
pytest -v
```
