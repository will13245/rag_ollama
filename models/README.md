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

## 模型清单

| 用途 | 模型 ID | 参数量 | 上下文 | 许可证 | 来源 |
| --- | --- | --- | --- | --- | --- |
| 文本嵌入 | `bge-m3` | 约 568M | 8192 | MIT（BAAI，以模型卡为准） | https://ollama.com/library/bge-m3 |
| 生成 | `deepseek-r1:1.5b` | 1.5B（q4 量化） | 默认 2048 | MIT（DeepSeek-R1，以模型卡为准） | https://ollama.com/library/deepseek-r1 |

> 实际下载大小、量化方式与摘要以本机 `ollama list` / `ollama show <model>` 输出为准；
> 不同 Ollama 版本可能更新量化包，请自行记录。

## 记录要求

首次拉取后请在本文件补充实测信息：

```
ollama list
ollama show bge-m3
ollama show deepseek-r1:1.5b
```

需要记录的字段：模型 ID、digest（SHA256）、大小、量化格式、拉取日期。

## 离线说明

- 模型文件由 Ollama 保存在用户目录的模型库中（非本仓库），不随 Git 分发。
- 断网后 `ollama serve` 仍可加载已缓存模型并完成推理；首次拉取必须联网。
- 若本机无法安装 Ollama，可把生成模式切换为 **evidence（证据抽取降级模式）**：
  只展示检索原文，不调用生成模型，界面与报告会明确标注该模式未进行生成。

## 替代路线

若需要纯 Python 离线嵌入（不依赖 Ollama），可安装 `sentence-transformers` 与
`BAAI/bge-small-zh-v1.5`（Revision 7999e1d3359715c523056ef9478215996d62a620，MIT），
把 `RAG_EMBED_MODEL` 指向本地目录。本仓库默认不启用该路线，以减少依赖体积。
