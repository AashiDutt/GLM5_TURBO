# GLM-5-Turbo Real-Time Browser Agent Demo

A small end-to-end demo that uses:

- **GLM-5-Turbo** for tool-using reasoning
- **Playwright** for live browser control
- **Streamlit** for the UI

The app accepts a flight request, lets the model browse/search a few travel pages, extracts candidate options, and returns a JSON summary.

## What this demo is good for

- showing that GLM-5-Turbo can drive a tool loop
- experimenting with search -> browse -> extract -> summarize workflows
- building a base for broader browser agents

## What this demo is *not*

- a production fare engine
- guaranteed to work on every travel site
- a replacement for official flights APIs

Flight websites can be dynamic, rate-limited, or bot-protected. For a real product, keep the agent for orchestration and use deterministic site adapters or licensed APIs for final pricing.

## Install

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium
cp .env.example .env
```

## Run

```bash
streamlit run app.py
```

## Provider options

### 1) Direct Z.AI

Put this in `.env`:

```env
PROVIDER=zai
ZAI_API_KEY=your_key
ZAI_MODEL=glm-5-turbo
```

### 2) OpenRouter

```env
PROVIDER=openrouter
OPENROUTER_API_KEY=your_key
OPENROUTER_MODEL=z-ai/glm-5-turbo
```

## Project layout

- `app.py` — Streamlit UI
- `agent.py` — agent loop and tool schema
- `browser_tools.py` — Playwright + search helpers
- `llm_client.py` — direct Z.AI / OpenRouter HTTP client

## Extensions worth adding

- site-specific adapters for Google Flights / Kayak / Skyscanner
- nonstop-only, baggage, preferred-airline filters
- screenshot capture for debugging
- session memory and saved searches
- hotel search using the same tool loop
