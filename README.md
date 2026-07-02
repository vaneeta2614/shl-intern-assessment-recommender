# SHL Assessment Recommender — take-home submission

A conversational agent that turns a vague hiring need into a grounded shortlist of
SHL Individual Test Solutions, exposed as a stateless FastAPI service (`GET /health`,
`POST /chat`).

## Architecture in one paragraph

Every `/chat` call runs two small LLM calls against a locally-computed, catalog-grounded
context: a **router** call classifies the turn (clarify / recommend / refine / compare /
off_topic / injection) and extracts a search query from the *whole* conversation; a
**generator** call then produces the reply and shortlist using only the catalog items a
TF-IDF search actually retrieved. Every `name`/`url` pair the model outputs is re-validated
against the real scraped catalog before it's returned — anything that doesn't match exactly
is dropped. This means hallucinated assessments can be filtered but never invented into the
response, and retrieval is deterministic and cheap (no embedding API needed).

## Project layout

```
app/
  main.py        FastAPI app (/health, /chat)
  agent.py        two-call orchestration + validation
  prompts.py      router & generator system prompts
  retrieval.py    catalog loader + TF-IDF search
  models.py       pydantic request/response schema
scraper.py         scrapes shl.com's Individual Test Solutions catalog -> data/catalog.json
data/catalog_seed.json   small curated fallback so the app runs even before you scrape
eval_traces.py      replay harness mirroring the assignment's grading methodology
test_behavior_probes.py  offline tests for schema/refusal/hallucination behavior
Dockerfile, render.yaml  deployment
```

## Cost: everything here is free

- **Hosting**: Render's free web-service tier — no card required.
- **LLM**: the agent defaults to **Groq** (`LLM_PROVIDER=groq`), which has a genuinely free
  API tier (fast Llama 3.3 70B, no card needed): grab a key at https://console.groq.com/keys.
  **Gemini** (`LLM_PROVIDER=gemini`) is a second free option via
  https://aistudio.google.com/apikey. Anthropic's Claude (`LLM_PROVIDER=anthropic`) is also
  supported in `app/agent.py` if you'd rather pay for higher quality, but it's not free — it's
  off by default for that reason.
- **Retrieval**: TF-IDF via scikit-learn, runs locally, no API calls at all.

So the only account you need to create is a free Groq (or Gemini) account for an API key —
everything else costs $0.

## Run locally

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 1. Build the real catalog (needs open internet; the assignment's own scraping target)
python scraper.py                # writes data/catalog.json (~350-400 Individual Test Solutions)
#    (without this step the app still runs, using the 12-item data/catalog_seed.json)

export LLM_PROVIDER=groq
export GROQ_API_KEY=gsk_...       # free key from https://console.groq.com/keys
uvicorn app.main:app --reload
```

`GET http://localhost:8000/health` → `{"status": "ok"}`
`POST http://localhost:8000/chat` → see the assignment's request/response example; this
service's output matches that schema exactly.

## Tests

```bash
python -m pytest test_behavior_probes.py -v      # offline, mocked LLM, checks hard-eval-style behavior
python eval_traces.py --traces-dir traces         # online, real LLM, needs the 10 public traces unzipped into ./traces
```

## Deploying (Render, free tier)

1. Push this repo to GitHub.
2. On Render: **New → Blueprint**, point at the repo (it will read `render.yaml`).
3. Set the `GROQ_API_KEY` env var in the Render dashboard (marked `sync: false` so it's not
   committed) — get a free key at https://console.groq.com/keys, no card needed.
4. First deploy: the Dockerfile will use `data/catalog_seed.json` unless you build with
   `--build-arg RUN_SCRAPE=1`, which runs `scraper.py` during the image build so the full
   live catalog is baked in. Render's build environment has open internet access, so this
   works even though my own sandbox couldn't reach shl.com to scrape it directly.
5. Confirm both `https://<your-app>.onrender.com/health` and `.../chat` respond, then submit
   that base URL.

Free-tier Render services spin down when idle — the assignment explicitly allows up to 2
minutes for the first `/health` call to wake the service, which this plan relies on.

## Design choices & trade-offs (see APPROACH.md for the full write-up)

- **TF-IDF over embeddings**: zero external dependency/cost, deterministic, fast enough for
  a few-hundred-row catalog recomputed once at startup.
- **Two LLM calls, not one**: separating "what does the user want" (router) from "answer
  using only these retrieved items" (generator) keeps the generator's prompt short and
  focused, and lets me retry/guard each stage independently.
- **Hard validation layer**: the generator is instructed not to hallucinate, but instructions
  alone aren't a guarantee — every recommendation is checked against the real catalog by
  exact name+URL match before being returned, and if everything gets filtered out the reply
  is softened rather than left implying a shortlist that doesn't exist.
- **Fail-safe defaults**: any LLM/network error degrades to a valid, schema-compliant
  clarifying response rather than a 500 or malformed JSON, since the hard evals fail the
  whole submission on a schema violation.
