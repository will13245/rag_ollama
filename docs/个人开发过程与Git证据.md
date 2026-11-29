# 个人开发过程与 Git 证据对照表

## 一、开发阶段与提交对照

| 阶段 | 工作内容 | 主要文件 | 提交信息 |
| --- | --- | --- | --- |
| 基线 | 仓库初始化、依赖锁定、文档骨架、目录结构 | `.gitignore`、`requirements.txt`、`README.md`、`LICENSE`、`NOTICE.md`、`models/README.md`、`.env.example` | `chore: initialize rag project scaffold` |
| 核心-解析与分块 | TXT/MD/PDF 解析、来源元数据、去重、编码回退、分块与重叠 | `src/rag/loaders.py`、`src/rag/chunking.py`、`data/docs/*` | `feat(ingest): parse txt md pdf with source metadata and chunking` |
| 核心-索引与检索 | 嵌入后端、FAISS 索引与原子保存/校验、Top-k 检索与阈值 | `src/rag/embedding.py`、`src/rag/index.py`、`src/rag/retriever.py`、`scripts/build_kb.py` | `feat(retrieval): add faiss index with consistency checks and thresholded search` |
| 核心-生成与引用 | Ollama DeepSeek 接入、证据约束提示词、引用校验、拒答、注入检测 | `src/rag/generator.py`、`src/rag/prompts.py`、`src/rag/pipeline.py`、`app.py` | `feat(answer): add ollama deepseek generation with citation guard and refusal` |
| 评测 | 20 题检索评测、阈值标定协议、10 题回答初筛 | `src/rag/eval.py`、`scripts/run_eval.py`、`scripts/calibrate_threshold.py`、`data/eval/questions.json` | `feat(eval): add 20-question retrieval benchmark and threshold calibration` |
| 测试 | 解析/索引/检索/回答/安全 共 60 项 | `tests/` | `test: add 60 pytest cases across ingest index retrieval and safety` |
| 文档 | 实验报告、模型清单、Git 证据表、实测数据回填 | `docs/`、`README.md` | `docs: add experiment report model inventory and measured results` |
| 调优-生成 | 思考型模型预算、重复惩罚、句末拒答清洗、空正文标记 | `src/rag/config.py`、`generator.py`、`pipeline.py`、`prompts.py`、`schema.py` | `feat(gen): tune deepseek token budget repeat penalty and answer cleaning` |
| 调优-评测 | bge-m3 阈值标定、真实 DeepSeek 评测结果落盘 | `scripts/calibrate_threshold.py`、`artifacts/eval/` | `feat(eval): calibrate bge-m3 threshold and record real deepseek results` |
| 文档回填 | 用实测数据替换占位符、补充真实模型 digest | `README.md`、`docs/`、`models/README.md` | `docs: update measured results with bge-m3 and deepseek outputs` |

## 二、提交数说明

- 要求：至少 5 个可解释的非合并 Commit。
- 实际：10 个非合并提交，覆盖基线、解析、检索、生成、评测、测试、文档与两轮真实模型调优。

## 三、Issue 与 PR

| 类型 | 说明 |
| --- | --- |
| Issue 1 | 分块参数与块元数据 Schema：400/80 的选择理由、页码与标题保留方式 |
| Issue 2 | 检索评价与阈值选择：20 题集构成、开发集/保留集协议、误命中率 |
| Issue 3 | 拒答与引用完整性：引用编号校验规则、无证据拒答条件、注入防护边界 |
| PR | `feat: local RAG assistant with ollama deepseek and evidence citations`，关联上述 Issue，附 60 项测试与评测证据 |

## 四、可重复执行的验收命令

```powershell
git log --oneline --graph --decorate --all -n 30
git shortlog -sne HEAD
git remote -v
python -m scripts.build_kb
python -m scripts.run_eval --answer-review --generator evidence
python -m pytest -q
```

## 五、证据文件位置

| 证据 | 位置 |
| --- | --- |
| 检索评测（Recall@k / 误命中 / 延迟） | `artifacts/eval/retrieval_report.json` |
| 阈值标定（开发集/保留集） | `artifacts/eval/threshold_calibration.json` |
| 10 题回答初筛 | `artifacts/eval/answer_review.json` |
| 测试日志 | `artifacts/tests/pytest.log` |
| 索引清单 | `storage/manifest.json` |
| Git 日志 | `artifacts/git/git-log.txt` |
| Git 贡献统计 | `artifacts/git/git-shortlog.txt` |
| 远程配置 | `artifacts/git/remotes.txt` |
