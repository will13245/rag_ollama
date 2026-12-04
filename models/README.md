# 模型清单与下载说明

本项目的模型全部通过 **Ollama** 在本地运行，不依赖收费 API，也不把权重提交到 Git。

## 运行方式

```powershell
# 1. 安装 Ollama 并启动服务（默认监听 http://127.0.0.1:11434）
ollama serve

# 2. 拉取嵌入模型与生成模型
ollama pull bge-m3
ollama pull deepseek-r1:1.5b

# 3. 查看已拉取模型
ollama list
```

## 模型清单（2026-11-30 本机实测）

| 用途 | 模型 ID | Ollama ID（digest 前 12 位） | 大小 | 量化 | 参数量 | 上下文 | 许可证 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 文本嵌入 | `bge-m3:latest` | `790764642607` | 1.2 GB | F16 | 566.70M（bert） | 8192 | MIT |
| 生成 | `deepseek-r1:1.5b` | `e0979632db5a` | 1.1 GB | Q4_K_M | 1.8B（qwen2） | 131072 | MIT |

来源：

- bge-m3：https://ollama.com/library/bge-m3 （上游 BAAI）
- deepseek-r1：https://ollama.com/library/deepseek-r1 （上游 DeepSeek）

实测命令与关键输出：

```powershell
ollama list
# bge-m3:latest      790764642607    1.2 GB
# deepseek-r1:1.5b   e0979632db5a    1.1 GB

ollama show bge-m3
# embedding length 1024, quantization F16, parameters 566.70M

ollama show deepseek-r1:1.5b
# quantization Q4_K_M, parameters 1.8B, capabilities: tools thinking completion
```

> 复现时请以本机 `ollama list` / `ollama show` 输出为准：同一模型可能随上游更新而变更 digest 与量化包。

## 离线说明

- 模型文件由 Ollama 保存在用户目录的模型库中（非本仓库），不随 Git 分发。
- 断网后 `ollama serve` 仍可加载已缓存模型并完成推理；首次拉取必须联网。
- 若本机无法安装 Ollama，可把生成模式切换为 **evidence（证据抽取降级模式）**：
  只展示检索原文，不调用生成模型，界面与报告会明确标注该模式未进行生成。

## 替代路线

若需要纯 Python 离线嵌入（不依赖 Ollama），可安装 `sentence-transformers` 与
`BAAI/bge-small-zh-v1.5`（Revision 7999e1d3359715c523056ef9478215996d62a620，MIT），
把 `RAG_EMBED_MODEL` 指向本地目录。本仓库默认不启用该路线，以减少依赖体积。
