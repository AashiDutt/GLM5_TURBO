from __future__ import annotations

import json
import os
import re
from contextlib import contextmanager
from typing import Any, Dict
from urllib.parse import urlparse

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from agent import BrowserAgent
from browser_tools import BrowserTools
from llm_client import LLMClient

load_dotenv()

st.set_page_config(page_title="GLM-5 Browser Agent", page_icon="✈️", layout="wide")
st.title("✈️ GLM-5-Turbo Real-Time Browser Agent")

@contextmanager
def managed_browser(headless: bool):
    browser = BrowserTools(headless=headless)
    try:
        yield browser
    finally:
        browser.close()


def make_tool_runner(browser: BrowserTools):
    def run(name: str, args: Dict[str, Any]):
        if name == "search_web":
            return browser.search_web(**args)
        if name == "open_url":
            return browser.open_url(**args)
        if name == "open_search_result":
            return browser.open_search_result(**args)
        if name == "extract_page":
            return browser.extract_page(**args)
        if name == "extract_flight_cards":
            return browser.extract_flight_cards(**args)
        if name == "click":
            return browser.click(**args)
        if name == "type_text":
            return browser.type_text(**args)
        if name == "wait_for_text":
            return browser.wait_for_text(**args)
        return {"error": f"Unknown tool: {name}"}

    return run


def parse_final_json(text: str) -> Dict[str, Any] | None:
    try:
        return json.loads(text)
    except Exception:
        pass

    # Recover JSON from fenced blocks or extra wrapper text.
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[0].startswith("```") and lines[-1].startswith("```"):
            candidate = "\n".join(lines[1:-1]).strip()
            if candidate.lower().startswith("json"):
                candidate = candidate[4:].strip()
            try:
                return json.loads(candidate)
            except Exception:
                pass

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(stripped[start : end + 1])
        except Exception:
            return None

    return None


def render_final_markdown(parsed: Dict[str, Any]) -> str:
    query_summary = parsed.get("query_summary", "Trip summary not available.")
    recommendation = parsed.get("recommendation", "No recommendation available.")
    caveats = parsed.get("caveats") or []
    sources = parsed.get("sources") or []
    md = "## Best flight summary\n\n"
    md += f"{recommendation}\n\n"
    md += f"**Trip searched:** {query_summary}\n\n"

    if caveats:
        md += "## Caveats\n\n"
        for caveat in caveats:
            md += f"- {caveat}\n"
        md += "\n"

    if sources:
        md += "## Sources checked\n\n"
        for source in sources:
            md += f"- {source}\n"

    return md


def normalize_url(value: Any) -> str:
    if not value:
        return ""
    url = str(value).strip()
    parsed = urlparse(url)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return url
    return ""


def first_present(opt: Dict[str, Any], keys: list[str], default: str = "N/A") -> Any:
    for key in keys:
        value = opt.get(key)
        if value is not None and str(value).strip() != "":
            return value
    return default


def extract_times_from_text(opt: Dict[str, Any]) -> tuple[str, str]:
    # Last-resort fallback for outputs that only include times inside text blobs.
    time_pattern = re.compile(r"(\d{1,2}:\d{2}\s?(?:AM|PM))", re.IGNORECASE)
    text_fields = [
        "title",
        "summary",
        "description",
        "notes",
        "flight",
        "itinerary",
        "route",
    ]
    for key in text_fields:
        value = opt.get(key)
        if not value:
            continue
        matches = time_pattern.findall(str(value))
        if len(matches) >= 2:
            return matches[0].upper().replace(" ", ""), matches[1].upper().replace(" ", "")
    return "N/A", "N/A"


def build_options_dataframe(parsed: Dict[str, Any]) -> pd.DataFrame:
    options = parsed.get("best_options") or []
    sources = parsed.get("sources") or []
    default_source = normalize_url(sources[0]) if sources else ""
    default_source_domain = urlparse(default_source).netloc if default_source else "N/A"

    rows = []
    for i, opt in enumerate(options, 1):
        timing = opt.get("timing") if isinstance(opt.get("timing"), dict) else {}
        schedule = opt.get("schedule") if isinstance(opt.get("schedule"), dict) else {}
        times = opt.get("times") if isinstance(opt.get("times"), dict) else {}

        departure = first_present(
            opt,
            [
                "departure_time",
                "depart",
                "departure",
                "depart_time",
                "outbound_departure_time",
                "departure_local_time",
            ],
            default="",
        )
        if departure == "":
            departure = (
                first_present(timing, ["departure", "depart", "departure_time"], default="")
                or first_present(schedule, ["departure", "depart", "departure_time"], default="")
                or first_present(times, ["departure", "depart", "outbound"], default="N/A")
            )

        arrival = first_present(
            opt,
            [
                "arrival_time",
                "arrive",
                "arrival",
                "arrive_time",
                "outbound_arrival_time",
                "arrival_local_time",
            ],
            default="",
        )
        if arrival == "":
            arrival = (
                first_present(timing, ["arrival", "arrive", "arrival_time"], default="")
                or first_present(schedule, ["arrival", "arrive", "arrival_time"], default="")
                or first_present(times, ["arrival", "arrive", "inbound"], default="N/A")
            )
        if departure in {"", "N/A"} or arrival in {"", "N/A"}:
            fallback_departure, fallback_arrival = extract_times_from_text(opt)
            if departure in {"", "N/A"}:
                departure = fallback_departure
            if arrival in {"", "N/A"}:
                arrival = fallback_arrival

        row_link = normalize_url(
            opt.get("link")
            or opt.get("url")
            or opt.get("source_url")
            or opt.get("booking_url")
            or default_source
        )
        row_source = (
            opt.get("source")
            or opt.get("provider")
            or opt.get("site")
            or opt.get("ota")
            or opt.get("booking_site")
            or (urlparse(row_link).netloc if row_link else "")
            or default_source_domain
            or "N/A"
        )
        co2 = (
            opt.get("co2")
            or opt.get("co2e")
            or opt.get("co2_kg")
            or opt.get("emissions")
            or opt.get("carbon")
            or opt.get("carbon_kg")
            or "N/A"
        )
        price = (
            opt.get("price")
            or opt.get("price_usd")
            or opt.get("price_inr")
            or opt.get("fare")
            or opt.get("total_price")
            or "N/A"
        )
        rows.append(
            {
                "Rank": opt.get("rank", i),
                "Airline": opt.get("airline", "N/A"),
                "Departure": departure,
                "Arrival": arrival,
                "Duration": opt.get("duration", "N/A"),
                "Stops": opt.get("stops", "N/A"),
                "Price": price,
                "CO2": co2,
                "Source": row_source,
                "Link": row_link if row_link else None,
            }
        )

    return pd.DataFrame(rows)


provider = os.getenv("LLM_PROVIDER", "zai").strip().lower() or "zai"
if provider not in {"zai", "openrouter"}:
    provider = "zai"

model = os.getenv("LLM_MODEL", "glm-5-turbo").strip() or "glm-5-turbo"
api_key = os.getenv("ZAI_API_KEY", "") if provider == "zai" else os.getenv("OPENROUTER_API_KEY", "")
headless = os.getenv("HEADLESS", "true").lower() == "true"
max_steps = int(os.getenv("MAX_STEPS", "10"))

st.subheader("Trip Request")
origin = st.text_input("Origin", value="SFO")
destination = st.text_input("Destination", value="JFK")
depart_date = st.date_input("Depart date")
return_date = st.date_input("Return date")
adults = st.number_input("Adults", min_value=1, max_value=9, value=1)
natural_request = st.text_area(
    "Optional natural language request",
    value="Find the cheapest reasonable flight options and summarize the best ones.",
    height=120,
)

user_query = (
    f"Find flight options from {origin} to {destination} for {adults} adult(s). "
    f"Departure date: {depart_date}. Return date: {return_date}. "
    f"User preference: {natural_request}"
)

run = st.button("Run browser agent", type="primary", use_container_width=True)

if run:
    if not api_key:
        st.error("Please enter an API key in the sidebar.")
        st.stop()

    llm = LLMClient(provider=provider, api_key=api_key, model=model)

    event_box = st.container(border=True)
    result_box = st.container(border=True)

    all_events = []

    with managed_browser(headless=headless) as browser:
        agent = BrowserAgent(llm=llm, tool_runner=make_tool_runner(browser), max_steps=max_steps)

        for event in agent.stream(user_query):
            all_events.append(event)
            with event_box:
                if event["type"] == "status":
                    st.write(f"**Step {event['step']}** — {event['content']}")
                elif event["type"] == "tool_call":
                    with st.expander(f"Step {event['step']} • Tool call: {event['tool']}", expanded=False):
                        st.json(event["arguments"])
                elif event["type"] == "tool_result":
                    with st.expander(f"Step {event['step']} • Tool result: {event['tool']}", expanded=False):
                        st.json(event["result"])
                elif event["type"] == "final":
                    st.success("Agent finished.")

    final_event = next((e for e in reversed(all_events) if e["type"] == "final"), None)
    final_text = final_event["content"] if final_event else ""

    with result_box:
        st.subheader("Final Answer")
        parsed = parse_final_json(final_text)
        if parsed:
            st.markdown(render_final_markdown(parsed))
            options_df = build_options_dataframe(parsed)
            if not options_df.empty:
                st.subheader("Top options table")
                st.dataframe(
                    options_df,
                    use_container_width=True,
                    column_config={
                        "Link": st.column_config.LinkColumn("Link", display_text="Open source"),
                    },
                )
        else:
            st.markdown(final_text)
