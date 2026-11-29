"""生成层：Ollama + DeepSeek（主）与证据抽取降级模式。"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

from src.rag.config import (
    GEN_MAX_TOKENS,
    GEN_MODEL,
    GEN_REPEAT_PENALTY,
    GEN_TEMPERATURE,
    OLLAMA_BASE_URL,
    OLLAMA_TIMEOUT,
)
from src.rag.prompts import SYSTEM_RULES, build_user_prompt
from src.rag.schema import Retrieved

THINKING_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL)


class GeneratorError(Exception):
    """生成模型不可用或返回异常。"""


def strip_thinking(text: str) -> str:
    """去掉 DeepSeek-R1 的  thinking...<｜end▁of▁thinking｜> 推理段，只保留最终回答。"""
    return THINKING_RE.sub("", text).strip()


class BaseGenerator:
    mode: str = "base"
    model: str | None = None

    def generate(self, question: str, retrieved: list[Retrieved]) -> str:  # pragma: no cover
        raise NotImplementedError


class OllamaGenerator(BaseGenerator):
    """通过 Ollama /api/chat 调用本地 DeepSeek 模型，CPU 推理。"""

    mode = "ollama"

    def __init__(
        self,
        model: str = GEN_MODEL,
        base_url: str = OLLAMA_BASE_URL,
        max_tokens: int = GEN_MAX_TOKENS,
        temperature: float = GEN_TEMPERATURE,
        repeat_penalty: float = GEN_REPEAT_PENALTY,
        timeout: float = OLLAMA_TIMEOUT,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.repeat_penalty = repeat_penalty
        self.timeout = timeout

    @staticmethod
    def health(base_url: str = OLLAMA_BASE_URL, timeout: float = 3.0) -> bool:
        try:
            with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=timeout):
                return True
        except Exception:
            return False

    @staticmethod
    def list_models(base_url: str = OLLAMA_BASE_URL, timeout: float = 5.0) -> list[str]:
        try:
            with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
            return [item.get("name", "") for item in data.get("models", [])]
        except Exception:
            return []

    def generate(self, question: str, retrieved: list[Retrieved]) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_RULES},
                {"role": "user", "content": build_user_prompt(question, retrieved)},
            ],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
                "repeat_penalty": self.repeat_penalty,
            },
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise GeneratorError(
                f"无法连接 Ollama（{self.base_url}），请确认 ollama serve 已启动并已拉取 {self.model}"
            ) from exc
        except Exception as exc:
            raise GeneratorError(f"Ollama 生成调用失败：{exc}") from exc

        content = (data.get("message") or {}).get("content", "")
        if not content.strip():
            raise GeneratorError(
                f"模型返回空正文（可能是 max_tokens={self.max_tokens} 不足，"
                f"思考型模型会先消耗预算输出推理段；请调大 RAG_GEN_MAX_TOKENS）"
            )
        return content


class EvidenceGenerator(BaseGenerator):
    """资源不足时的降级模式：不调用生成模型，直接给出证据摘录。

    界面必须标注「证据抽取模式，未进行生成」。
    """

    mode = "evidence"
    model = None

    def generate(self, question: str, retrieved: list[Retrieved]) -> str:
        if not retrieved:
            return "证据不足，无法回答。"
        parts = ["（证据抽取模式：以下为检索片段摘录，未经生成模型改写）"]
        for index, item in enumerate(retrieved[:3], start=1):
            snippet = item.chunk.text.strip().replace("\n", " ")
            if len(snippet) > 120:
                snippet = snippet[:120] + "…"
            parts.append(f"[S{index}] {snippet}")
        return "\n".join(parts)


def build_generator(kind: str = "auto", model: str = GEN_MODEL) -> BaseGenerator:
    """kind: auto | ollama | evidence。"""
    if kind == "evidence":
        return EvidenceGenerator()
    if kind == "ollama":
        return OllamaGenerator(model=model)
    if OllamaGenerator.health():
        return OllamaGenerator(model=model)
    return EvidenceGenerator()
