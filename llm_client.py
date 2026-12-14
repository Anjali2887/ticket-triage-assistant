"""Chapter 7: one client for two kinds of model server.
The rest of your code keeps speaking Ollama's message format. When PROVIDER is "openai",
this file translates each request to the OpenAI format and each reply back again.
"""
import json

import requests

import llm_config as cfg


class LLMError(RuntimeError):
    """The model server failed or refused. rate_limited=True means: wait and retry later."""

    def __init__(self, message: str, rate_limited: bool = False):
        super().__init__(message)
        self.rate_limited = rate_limited


def _post(url: str, payload: dict, api_key: str = "", timeout: int = 120) -> dict:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
    except requests.RequestException as exc:
        raise LLMError(f"model server unreachable: {type(exc).__name__}") from exc
    if resp.status_code == 429:
        raise LLMError("rate limited by the model provider", rate_limited=True)
    if resp.status_code >= 400:
        raise LLMError(f"model server error {resp.status_code}")
    return resp.json()


def _to_openai(messages: list[dict]) -> list[dict]:
    """Ollama-style history -> OpenAI-style history. Tool replies must name their call id."""
    out, pending = [], []
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls = []
            for call in m["tool_calls"]:
                call_id = f"call_{len(out)}_{len(calls)}"
                calls.append({"id": call_id, "type": "function", "function": {
                    "name": call["function"]["name"],
                    "arguments": json.dumps(call["function"].get("arguments") or {})}})
            pending = [c["id"] for c in calls]
            out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": pending.pop(0) if pending else "call_unknown",
                        "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m.get("content") or ""})
    return out


def _from_openai(message: dict) -> dict:
    """OpenAI reply -> Ollama-style message. Arguments arrive as a JSON string."""
    calls = []
    for call in message.get("tool_calls") or []:
        try:
            arguments = json.loads(call["function"].get("arguments") or "{}")
        except json.JSONDecodeError:
            arguments = {"unparsed": call["function"]["arguments"]}   # the gate will reject it
        calls.append({"function": {"name": call["function"]["name"], "arguments": arguments}})
    reply = {"role": "assistant", "content": message.get("content") or ""}
    if calls:
        reply["tool_calls"] = calls
    return reply


def chat(messages: list[dict], tools: list[dict] | None = None) -> dict:
    """Send the conversation, get back the model's next message (Ollama format)."""
    if cfg.PROVIDER == "ollama":
        payload = {"model": cfg.MODEL, "messages": messages, "stream": False,
                   "options": {**cfg.OPTIONS, "temperature": 0, "seed": 42,
                               "num_ctx": 4096, "num_predict": 300}}
        if tools:
            payload["tools"] = tools
        data = _post(f"{cfg.OLLAMA_URL}/api/chat", payload, timeout=600)
        if "error" in data:
            raise LLMError(str(data["error"]))
        return data["message"]
    payload = {"model": cfg.CHAT_MODEL, "messages": _to_openai(messages),
               "temperature": 0, "max_tokens": 1024}
    if tools:
        payload["tools"] = tools
    data = _post(f"{cfg.CHAT_BASE_URL}/chat/completions", payload, cfg.CHAT_API_KEY)
    return _from_openai(data["choices"][0]["message"])


def embed(texts: list[str]) -> list[list[float]]:
    """One vector per text, from whichever provider is configured."""
    if cfg.PROVIDER == "ollama":
        data = _post(f"{cfg.OLLAMA_URL}/api/embed",
                     {"model": cfg.EMBED_MODEL, "input": texts, "options": cfg.OPTIONS}, timeout=300)
        if "error" in data:
            raise LLMError(str(data["error"]))
        return data["embeddings"]
    data = _post(f"{cfg.EMBED_BASE_URL}/embeddings",
                 {"model": cfg.EMBED_API_MODEL, "input": texts}, cfg.EMBED_API_KEY)
    return [item["embedding"] for item in data["data"]]
