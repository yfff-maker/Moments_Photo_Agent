# Moments Photo Agent — Project Instructions

## 项目定位
面向大厂 AI 应用 / 多模态 Agent 开发实习岗的差异化工程项目：**多模态朋友圈智能配图 Agent（Multimodal Agentic RAG）**。
用真实高频 C 端痛点（人像主图自动匹配色调、光线、景别、时空连贯的风景/空镜配图），承载大厂硬核后端与多模态工程深度。

## 演进路线（Milestones）
- **M1（当前）**：FastAPI 全异步 SSE + LangGraph 自主决策状态图（主图分析 → 时空/LAB色差混合召回 → Contact Sheet 网格拼图压缩 → VLM 审美精排 → 不足时自动放宽策略跨相册补位）+ SQLite 持久化索引 + 超时重试 + `MOCK_VLM` 零成本闭环验证。
- **M2（多模态检索深挖）**：接入 CLIP / SigLIP 视觉向量 + Qdrant（或 PostgreSQL `pgvector`）实现「视觉语义向量 + EXIF/LAB色板元数据」混合召回；支持 `pillow-heif` 解析 iPhone `.HEIC` 照片。
- **M3（评测立碑）**：在 `eval/` 搭建 20~30 组真实相册测试集，量化对比纯 CLIP 搜图 vs 混合召回 + 网格 VLM 重排 + Agent 迭代在「色调一致性 ΔE」「景别多样性」「VLM-as-a-Judge 审美胜率」「Contact Sheet 压缩前后 Token/延迟下降比例」上的数据与图表。
- **M4（工程加固）**：接入 Redis 缓存高频相册特征与接口防重、PostgreSQL 持久化会话与 Checkpointer、真实异步任务队列处理大相册扫描。

## 代码与工程约定
1. **异步不阻塞**：图像解码、LAB 色板提取、Contact Sheet 拼接等 CPU/IO 密集操作必须通过 `asyncio.to_thread` 卸载到线程池，禁止阻塞 FastAPI `asyncio` 事件循环。
2. **检索接口解耦**：检索层遵循 `BasePhotoRetriever` 抽象接口，确保 M2 无缝升级为 CLIP/SigLIP + Qdrant 混合检索。
3. **Token 成本意识**：严禁将大量高清原图直接发送给 VLM；默认先经 Contact Sheet 编号网格拼图压缩后再送 VLM 精排。
4. **容错默认开启**：所有外部 VLM 调用统一经过 `app/core/retry.py` 的超时与指数退避重试封装。
5. **包安装源**：如处于受限内网环境，pip 可指定 `-i https://packagefeedproxy.microsoft.io/pypi/simple/`。
