# 第三方来源与许可证说明

## 上游开源项目

| 项目 | 仓库 | 固定版本 | 许可证 | 用途 |
| --- | --- | --- | --- | --- |
| Ollama | https://github.com/ollama/ollama | 0.40.19（安装版本） | MIT | 本地模型运行时，提供 `/api/embed` 与 `/api/chat` |
| FAISS | https://github.com/facebookresearch/faiss | faiss-cpu 1.16.0 | MIT | 本地向量索引与相似检索 |
| pypdf | https://github.com/py-pdf/pypdf | 5.9.0 | BSD-3-Clause | PDF 文本抽取与页码保留 |
| Streamlit | https://github.com/streamlit/streamlit | 1.50.0 | Apache-2.0 | Web 交互界面 |
| NumPy | https://github.com/numpy/numpy | 2.5.5 | BSD-3-Clause | 向量运算与归一化 |

## 模型

| 模型 | 来源 | 许可证 | 说明 |
| --- | --- | --- | --- |
| `bge-m3` | https://ollama.com/library/bge-m3（上游 BAAI） | MIT | 文本嵌入，由 Ollama 托管分发 |
| `deepseek-r1:1.5b` | https://ollama.com/library/deepseek-r1（上游 DeepSeek） | MIT | 本地生成，量化版 |

模型权重不随本仓库分发，由使用者在本地 `ollama pull` 获取。量化格式与实际 digest 以本机 `ollama show` 输出为准。

## 数据与文档

`data/docs/` 下 4 份演示文档（图书馆借阅规则、实验室设备使用规范、课程考核说明、宿舍网络管理办法）与 `data/eval/questions.json` 中的 20 个问题，均为本项目作者为课程演示撰写的合成内容，不含真实个人信息，随本仓库以 MIT 许可证发布。

## 参考但未直接使用的项目

实验指导书推荐的 `Transformers`、`Sentence Transformers`、`BAAI/bge-small-zh-v1.5` 与 `Qwen2.5` 路线本项目未采用：本次按作业要求改用 Ollama 运行 DeepSeek 模型，以减少依赖体积并统一模型运行时。未复制上述项目的代码。

## 个人实现范围

- 文档解析、编码回退、空文档/重复文档处理；
- 分块与来源元数据（`chunk_id` / `doc_id` / 页码 / 标题 / 字符区间）；
- 索引构建、原子保存、四重一致性校验；
- 检索阈值标定协议（开发集选值、保留集验证）；
- 证据约束提示词、引用编号校验、拒答策略、提示注入检测；
- Streamlit 界面、评测脚本与自动化测试。

未修改上游项目源码，未把上游项目重新包装为原创。
