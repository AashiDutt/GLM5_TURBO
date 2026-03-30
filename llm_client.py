from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests

@dataclass
class ToolCall:
    id: str
    name: str
    arguments: Dict[str, Any]
@dataclass
class AssistantTurn:
    content: str
    tool_calls: List[ToolCall]
    raw: Dict[str, Any]

class LLMClient:
    def __init__(
        self,
        provider: str,
        api_key: str,
        model: str,
        app_name: str = "GLM-5 Browser Agent Demo",
        app_url: str = "http://localhost:8501",
    ) -> None:
        self.provider = provider.lower().strip()
        self.api_key = api_key
        self.model = model
        self.app_name = app_name
        self.app_url = app_url

        if self.provider == "zai":
            self.url = os.getenv("ZAI_BASE_URL", "https://api.z.ai/api/paas/v4/chat/completions")
        elif self.provider == "openrouter":
            self.url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1/chat/completions")
        else:
            raise ValueError("provider must be 'zai' or 'openrouter'")

    def create_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
        max_tokens: int = 2500,
        enable_thinking: bool = False,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> AssistantTurn:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.provider == "openrouter":
            headers["HTTP-Referer"] = self.app_url
            headers["X-Title"] = self.app_name

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }

        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        if response_format:
            payload["response_format"] = response_format
        if self.provider == "zai":
            payload["thinking"] = {"type": "enabled" if enable_thinking else "disabled"}

        response = requests.post(self.url, headers=headers, json=payload, timeout=180)
        response.raise_for_status()
        data = response.json()
        return self._parse_response(data)

    def _parse_response(self, data: Dict[str, Any]) -> AssistantTurn:
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"No choices returned. Raw response: {json.dumps(data)[:1200]}")

        message = choices[0].get("message", {})
        content = message.get("content") or ""
        raw_tool_calls = message.get("tool_calls") or []
        tool_calls: List[ToolCall] = []

        for idx, tc in enumerate(raw_tool_calls):
            fn = tc.get("function", {})
            args_raw = fn.get("arguments") or "{}"
            try:
                args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
            except json.JSONDecodeError:
                args = {"_raw": args_raw}
            tool_calls.append(
                ToolCall(
                    id=tc.get("id", f"tool_call_{idx}"),
                    name=fn.get("name", "unknown_tool"),
                    arguments=args,
                )
            )
        if not tool_calls and message.get("function_call"):
            fc = message["function_call"]
            args_raw = fc.get("arguments") or "{}"
            try:
                args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
            except json.JSONDecodeError:
                args = {"_raw": args_raw}
            tool_calls.append(ToolCall(id="function_call_0", name=fc.get("name", "unknown_tool"), arguments=args))

        return AssistantTurn(content=content, tool_calls=tool_calls, raw=data)
