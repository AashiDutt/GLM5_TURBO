from __future__ import annotations

import json
from typing import Any, Dict, Generator, List, Tuple

from llm_client import LLMClient


SYSTEM_PROMPT = """
You are a browser-based flight research agent.

Your job:
- Turn the user's natural-language travel request into a small number of smart browsing steps.
- Use tools to search, open pages, inspect page text, and extract flight options.
- Prefer reliable travel sources like Google Flights, Kayak, Skyscanner, Expedia, and major airline sites.
- Be conservative. Do not invent prices, times, or page details.
- Stop browsing once you have enough concrete options to compare.
- When you are done, return a concise JSON summary in plain text.

Important rules:
- Keep the number of steps low.
- Use search_web first unless the user already gave a URL.
- After opening a promising page, use extract_page or extract_flight_cards.
- If a page is noisy or blocked, move on.
- Final output must be valid JSON only (no markdown, no prose outside JSON) with keys:
  query_summary, best_options, recommendation, caveats, sources
""".strip()


TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the public web for flight result pages or travel aggregators.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "default": 8},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_url",
            "description": "Open a URL in the live browser.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_search_result",
            "description": "Open one of the most recent search results by zero-based index.",
            "parameters": {
                "type": "object",
                "properties": {"index": {"type": "integer"}},
                "required": ["index"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "extract_page",
            "description": "Extract visible text and links from the current page.",
            "parameters": {
                "type": "object",
                "properties": {
                    "max_chars": {"type": "integer", "default": 7000},
                    "link_limit": {"type": "integer", "default": 20},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "extract_flight_cards",
            "description": "Extract heuristic flight card candidates from the current page.",
            "parameters": {
                "type": "object",
                "properties": {
                    "max_cards": {"type": "integer", "default": 12},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "click",
            "description": "Click an element on the current page using a CSS selector.",
            "parameters": {
                "type": "object",
                "properties": {"selector": {"type": "string"}},
                "required": ["selector"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "type_text",
            "description": "Type into a CSS-selected input box. Optionally press Enter.",
            "parameters": {
                "type": "object",
                "properties": {
                    "selector": {"type": "string"},
                    "text": {"type": "string"},
                    "press_enter": {"type": "boolean", "default": False},
                },
                "required": ["selector", "text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wait_for_text",
            "description": "Wait until text appears on the current page.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "timeout_ms": {"type": "integer", "default": 15000},
                },
                "required": ["text"],
            },
        },
    },
]


class BrowserAgent:
    def __init__(self, llm: LLMClient, tool_runner, max_steps: int = 10) -> None:
        self.llm = llm
        self.tool_runner = tool_runner
        self.max_steps = max_steps

    def run(self, user_query: str) -> Tuple[List[Dict[str, Any]], str]:
        events = list(self.stream(user_query))
        final_text = ""
        for event in reversed(events):
            if event["type"] == "final":
                final_text = event["content"]
                break
        return events, final_text

    def stream(self, user_query: str) -> Generator[Dict[str, Any], None, None]:
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_query},
        ]

        for step in range(1, self.max_steps + 1):
            yield {"type": "status", "step": step, "content": f"LLM planning step {step}..."}
            assistant = self.llm.create_chat_completion(
                messages=messages,
                tools=TOOLS,
                temperature=0.2,
                max_tokens=2200,
                enable_thinking=False,
            )

            messages.append(
                {
                    "role": "assistant",
                    "content": assistant.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                        }
                        for tc in assistant.tool_calls
                    ]
                    if assistant.tool_calls
                    else None,
                }
            )

            if assistant.tool_calls:
                for tc in assistant.tool_calls:
                    yield {
                        "type": "tool_call",
                        "step": step,
                        "tool": tc.name,
                        "arguments": tc.arguments,
                    }
                    result = self.tool_runner(tc.name, tc.arguments)
                    yield {
                        "type": "tool_result",
                        "step": step,
                        "tool": tc.name,
                        "result": result,
                    }
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )
                continue

            final_content = assistant.content.strip()
            if final_content:
                yield {"type": "final", "step": step, "content": final_content}
                return

        yield {
            "type": "final",
            "step": self.max_steps,
            "content": json.dumps(
                {
                    "query_summary": user_query,
                    "best_options": [],
                    "recommendation": "Agent hit the step limit before producing a final answer.",
                    "caveats": ["Increase MAX_STEPS or tighten the search prompt."],
                    "sources": [],
                },
                indent=2,
            ),
        }
