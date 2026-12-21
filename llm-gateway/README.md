# LLM Gateway: Semantic Caching, Model Routing and Cost Tracking

A FastAPI gateway that sits in front of LLM providers and cuts cost and latency without hiding quality loss:

1. **Semantic cache** (Redis-backed): exact match, then embedding similarity, then a **guard** that rejects near-duplicates whose
   numbers or names differ (a question can be 95% similar and still have a different answer).
2. **Complexity router**: a small TF-IDF + logistic regression model sends simple queries to a cheap model and multi-step ones to a strong model.
3. **Cost tracking**: per-request tokens, cost, latency and route; per-key budgets (HTTP 429 when exceeded); `/stats` and Prometheus `/metrics`.
4. **Fallback**: if one provider fails, the request goes to the other tier.

## How it is measured
`python -m gateway.evaluate` replays the **same 150-query traffic** through four setups and checks every answer against a known gold answer:

| Setup | What it shows |
|---|---|
| baseline: all strong | the cost of always using the big model |
| router only | savings from routing |
| cache only | savings from caching |
| gateway: cache + router | both together |

Traffic: 55 simple queries (capitals, arithmetic, unit conversion, chemical symbols), 35 multi-step word problems, 40 paraphrases and
10 exact repeats of earlier queries (cache should hit) and 10 near-misses (same wording, one entity or number changed; cache must **not** hit).
Gold answers are generated and independently re-verified in the tests.

Other things measured: cache threshold sweep on a separate validation traffic set (hit recall vs wrong hits, guard on and off), router accuracy
on wordings it was not trained on, and a sensitivity table showing how savings change with the share of repeated traffic.

## Run it
Smoke test and unit tests (no GPU; simulated providers, so these numbers only test the logic):
```
pip install -r requirements-ci.txt
python -m pytest -q tests
python -m gateway.evaluate --backend sim
```
Real evaluation (GPU): open `notebooks/gateway_colab.ipynb` on Colab or Kaggle with a T4. It runs Qwen2.5-0.5B-Instruct (cheap) and
Qwen2.5-3B-Instruct (strong) with `all-MiniLM-L6-v2` embeddings, and `python -m gateway.report results/results.json` prints the tables below.

Service with Redis: `docker compose up --build`, then
```
curl -X POST localhost:8000/v1/complete -H 'content-type: application/json' -H 'X-API-Key: demo' -d '{"prompt":"What is the capital of France?"}'
curl localhost:8000/stats ; curl localhost:8000/metrics
```
Backends: `GATEWAY_BACKEND=sim` (demo), `hf` (local models), `openai` (any OpenAI-compatible API; set `CHEAP_MODEL`, `STRONG_MODEL`, `OPENAI_API_KEY`, optional `OPENAI_BASE_URL`; update the prices in `gateway/costs.py`).

## Results
Paste the output of `python -m gateway.report results/results.json` here after your GPU run.

## Honest limitations
- **Cost is estimated** for local models: token counts multiplied by a configured rate card (`gateway/costs.py`). With an API backend it uses the same card, so enter real prices.
- **Savings depend on the traffic mix**, mainly the share of repeated questions; the sensitivity table shows this. Real traffic will differ from this synthetic set.
- **Router labels come from the task type** (lookup vs multi-step), and the router trains on a few wordings and is tested on others. Real routing needs labels from real quality outcomes.
- **The guard covers numbers and capitalised names only.** Differences in lowercase entities can still produce a wrong cache hit; the `wrong cache hits` column counts them.
- Cache similarity search is a numpy scan held in memory and mirrored to Redis; for millions of entries use a vector index (for example RediSearch).
