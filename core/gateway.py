# -*- coding: utf-8 -*-
"""LLM网关：全系统唯一的模型调用入口。
换引擎=改config.yaml，本文件和所有调用方零改动。
- cloud：Anthropic Messages 风格端点（复用 boss_agent 的 llm 配置，运行时读取，不落盘不打印）
- local：Ollama OpenAI 兼容接口
"""
import json
import os
import urllib.request

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config():
    with open(os.path.join(ROOT, "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


_cloud = None


def _cloud_cfg():
    global _cloud
    if _cloud is None:
        c = load_config()["cloud"]
        src = os.path.normpath(os.path.join(ROOT, os.path.expanduser(c["source"])))
        if src.endswith(".json"):
            # Claude Code settings.json: env 区 Anthropic 标准变量(运行时直读, 不打印不落盘)
            with open(src, encoding="utf-8") as f:
                env = json.load(f).get(c["section"], {})
            _cloud = {
                "url": env["ANTHROPIC_BASE_URL"].rstrip("/") + "/v1/messages",
                "key": env.get("ANTHROPIC_AUTH_TOKEN") or env.get("ANTHROPIC_API_KEY"),
                "model": env.get("ANTHROPIC_MODEL") or env.get("ANTHROPIC_DEFAULT_SONNET_MODEL"),
            }
        else:
            with open(src, encoding="utf-8") as f:
                sec = yaml.safe_load(f)[c["section"]]
            _cloud = {
                "url": sec["base_url"].rstrip("/") + "/v1/messages",
                "key": sec["api_key"],
                "model": sec["model"],
            }
    return _cloud


def _split_system(messages):
    """抽出system，其余转成 Anthropic messages 格式。"""
    sys_parts, msgs = [], []
    for m in messages:
        if m["role"] == "system":
            sys_parts.append(m["content"])
        else:
            msgs.append({"role": m["role"], "content": m["content"]})
    return chr(10).join(sys_parts), msgs


def _cloud_payload(messages, temperature, stream, max_tokens=2048):
    cfg = _cloud_cfg()
    system, msgs = _split_system(messages)
    payload = {"model": cfg["model"], "max_tokens": max_tokens,
               "messages": msgs, "stream": stream}
    if system:
        payload["system"] = system
    if temperature is not None:
        payload["temperature"] = temperature
    return cfg, payload


def _cloud_stream(messages, temperature):
    cfg, payload = _cloud_payload(messages, temperature, True)
    req = urllib.request.Request(
        cfg["url"], data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 "x-api-key": cfg["key"],
                 "anthropic-version": "2023-06-01",
                 "Accept": "text/event-stream"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data or data == "[DONE]":
                continue
            try:
                ev = json.loads(data)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "content_block_delta":
                text = ev.get("delta", {}).get("text")
                if text:
                    yield text


def _cloud_chat(messages, temperature, max_tokens=2048, timeout=120):
    cfg, payload = _cloud_payload(messages, temperature, False, max_tokens)
    req = urllib.request.Request(
        cfg["url"], data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 "x-api-key": cfg["key"],
                 "anthropic-version": "2023-06-01"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    return "".join(b.get("text", "") for b in data.get("content", []))


def chat_stream(messages, temperature=0.7):
    """流式对话。messages=[{"role","content"}...]，逐段yield文本。"""
    if load_config().get("engine") == "local":
        yield from _local_stream(messages, temperature)
    else:
        yield from _cloud_stream(messages, temperature)


def chat(messages, temperature=0.7, max_tokens=2048, timeout=None):
    """非流式，返回完整文本（巩固工序、判定类任务用）。timeout秒数可覆盖默认120。"""
    if load_config().get("engine") == "local":
        return _local_chat(messages, temperature)
    return _cloud_chat(messages, temperature, max_tokens, timeout or 120)


# ---------- local 引擎（Ollama，显卡到位后启用） ----------

_local_client = None


def _local_engine():
    global _local_client
    from openai import OpenAI
    if _local_client is None:
        loc = load_config()["local"]
        _local_client = OpenAI(base_url=loc["base_url"],
                               api_key=loc.get("api_key", "ollama"))
    return _local_client, load_config()["local"]["model"]


def _local_stream(messages, temperature):
    client, model = _local_engine()
    resp = client.chat.completions.create(model=model, messages=messages,
                                          temperature=temperature, stream=True)
    for chunk in resp:
        delta = chunk.choices[0].delta
        if delta and delta.content:
            yield delta.content


def _local_chat(messages, temperature):
    client, model = _local_engine()
    resp = client.chat.completions.create(model=model, messages=messages,
                                          temperature=temperature)
    return resp.choices[0].message.content
