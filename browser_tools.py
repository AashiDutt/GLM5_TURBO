from __future__ import annotations

import re
import time
from typing import Any, Dict, List
from urllib.parse import quote_plus

import requests
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

class BrowserTools:
    def __init__(self, headless: bool = True) -> None:
        self.playwright = sync_playwright().start()
        self.browser = self.playwright.chromium.launch(headless=headless)
        self.context = self.browser.new_context(viewport={"width": 1440, "height": 1100})
        self.page = self.context.new_page()
        self.current_links: List[Dict[str, str]] = []

    def close(self) -> None:
        try:
            self.context.close()
            self.browser.close()
            self.playwright.stop()
        except Exception:
            pass

    def search_web(self, query: str, max_results: int = 8) -> Dict[str, Any]:
        url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(url, headers=headers, timeout=30)
        resp.raise_for_status()
        html = resp.text
        results = []
        for match in re.finditer(
            r'<a[^>]*class="result__a"[^>]*href="(?P<href>[^"]+)"[^>]*>(?P<title>.*?)</a>',
            html,
            flags=re.IGNORECASE | re.DOTALL,
        ):
            title = re.sub(r"<.*?>", "", match.group("title")).strip()
            href = match.group("href")
            results.append({"title": title, "url": href})
            if len(results) >= max_results:
                break

        self.current_links = results
        return {"query": query, "results": results}

    def open_url(self, url: str) -> Dict[str, Any]:
        self.page.goto(url, wait_until="domcontentloaded", timeout=45000)
        self.page.wait_for_timeout(1200)
        return self._page_snapshot()

    def open_search_result(self, index: int) -> Dict[str, Any]:
        if index < 0 or index >= len(self.current_links):
            return {"error": f"index {index} out of range", "available": len(self.current_links)}
        target = self.current_links[index]
        return self.open_url(target["url"])

    def click(self, selector: str) -> Dict[str, Any]:
        try:
            self.page.locator(selector).first.click(timeout=15000)
            self.page.wait_for_timeout(1200)
            return self._page_snapshot()
        except Exception as exc:
            return {"error": f"click failed: {exc}", **self._safe_basic_state()}

    def type_text(self, selector: str, text: str, press_enter: bool = False) -> Dict[str, Any]:
        try:
            locator = self.page.locator(selector).first
            locator.fill(text, timeout=15000)
            if press_enter:
                locator.press("Enter")
                self.page.wait_for_timeout(1500)
            return self._page_snapshot()
        except Exception as exc:
            return {"error": f"type_text failed: {exc}", **self._safe_basic_state()}

    def wait_for_text(self, text: str, timeout_ms: int = 15000) -> Dict[str, Any]:
        try:
            self.page.get_by_text(text).first.wait_for(timeout=timeout_ms)
            return self._page_snapshot()
        except PlaywrightTimeoutError:
            return {"error": f"Timed out waiting for text: {text}", **self._safe_basic_state()}

    def extract_page(self, max_chars: int = 7000, link_limit: int = 20) -> Dict[str, Any]:
        snapshot = self._page_snapshot(max_chars=max_chars)
        snapshot["links"] = self._collect_links(limit=link_limit)
        self.current_links = snapshot["links"]
        return snapshot

    def extract_flight_cards(self, max_cards: int = 12) -> Dict[str, Any]:
        text = self.page.locator("body").inner_text(timeout=10000)
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        money_pattern = re.compile(r"(?:\$|USD\s?)(\d{2,5})")
        time_pattern = re.compile(r"\b\d{1,2}:\d{2}\s?(?:AM|PM|am|pm)?\b")
        duration_pattern = re.compile(r"\b\d{1,2}\s?h\s?\d{0,2}\s?m?\b|\b\d{1,2}\s?hr\s?\d{0,2}\s?min?\b", re.I)
        stop_pattern = re.compile(r"nonstop|1 stop|2 stops|3 stops", re.I)
        cards: List[Dict[str, Any]] = []
        window_size = 6
        for i in range(len(lines)):
            window = lines[i : i + window_size]
            joined = " | ".join(window)
            price_match = money_pattern.search(joined)
            if not price_match:
                continue
            times = time_pattern.findall(joined)
            duration = duration_pattern.search(joined)
            stops = stop_pattern.search(joined)
            if not times:
                continue

            card = {
                "snippet": joined[:350],
                "price_usd": int(price_match.group(1)),
                "times": times[:2],
                "duration": duration.group(0) if duration else None,
                "stops": stops.group(0) if stops else None,
            }
            if card not in cards:
                cards.append(card)
            if len(cards) >= max_cards:
                break

        return {
            "url": self.page.url,
            "title": self.page.title(),
            "cards": cards,
            "raw_excerpt": text[:5000],
        }

    def _page_snapshot(self, max_chars: int = 5000) -> Dict[str, Any]:
        title = self.page.title()
        url = self.page.url
        text = self.page.locator("body").inner_text(timeout=15000)
        return {
            "title": title,
            "url": url,
            "text": text[:max_chars],
        }

    def _collect_links(self, limit: int = 20) -> List[Dict[str, str]]:
        links: List[Dict[str, str]] = []
        try:
            anchors = self.page.locator("a")
            count = min(anchors.count(), limit)
            for i in range(count):
                a = anchors.nth(i)
                text = a.inner_text(timeout=5000).strip()
                href = a.get_attribute("href", timeout=5000)
                if href and text:
                    links.append({"text": text[:120], "url": href})
        except Exception:
            pass
        return links

    def _safe_basic_state(self) -> Dict[str, Any]:
        try:
            return {"title": self.page.title(), "url": self.page.url}
        except Exception:
            return {"title": "", "url": ""}
