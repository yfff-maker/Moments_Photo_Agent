# Evaluation Harness（M3 多模态 Agent 离线量化评测框架）

本目录提供可一键复现的离线评测套件，量化对比 **Agent 闭环能力、跨模态检索消融、Token 成本压缩、多轮人机协同可靠性** 4 组核心指标。

## 快速运行

```powershell
# 1. 完整评测（含真实 SigLIP 2 768-D vs Fast 64-D 跨模态检索消融）
.\.venv\Scripts\python.exe eval\run_eval.py

# 2. 快速冒烟评测（跳过 SigLIP 2 模型加载，几秒出结果，适合 CI）
.\.venv\Scripts\python.exe eval\run_eval.py --fast-only

# 3. 接入 .env 中的真实 VLM 跑端到端评测
.\.venv\Scripts\python.exe eval\run_eval.py --live-vlm
```

运行完成后自动生成两份产物（可直接用于 README / 面试 PPT）：
- `eval/results/latest_report.md`（结构化 Markdown 对比表格）
- `eval/results/latest_eval.json`（完整逐条明细 JSON）

## 4 组评测维度

1. **Single-Shot vs LangGraph Agentic Loop**：对比单轮流水线与多轮自主反思/工具调用的任务完成率、补全率、无废片精确率、平均 CIELAB ΔE 色差与 P95 延迟。
2. **多模态检索消融（`Fast 64-D` vs `SigLIP 2 768-D` × `metadata_only / vector_only / hybrid_rrf`）**：在中英文反差场景查询（如 `"蓝调夜晚城市灯光"`、`"绿色森林"`、`"暖调日落海边"`）上量化 Recall@1、Recall@5、MRR@5 与单次检索耗时。
3. **Contact Sheet 成本与延迟优化**：对比“逐张原图送 VLM”与“4×3 Contact Sheet 网格拼图”的 Vision Token 消耗与 JPEG 请求体流量压缩比例。
4. **Human-in-the-Loop 多轮局部重选可靠性**：检验 LangGraph Checkpointer 驱动下的未修改槽位保留率、被替换旧图黑名单零复现率与局部替换成功率。
