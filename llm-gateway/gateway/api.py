"""FastAPI gateway. Env: GATEWAY_BACKEND=sim|hf|openai, REDIS_URL, CACHE_THRESHOLD, GATEWAY_BUDGETS='{"key":0.5}'.
  uvicorn gateway.api:app"""
import json, os
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from .cache import SemanticCache, MemoryBackend, RedisBackend
from .costs import CostTracker, BudgetExceeded
from .data import router_training_set
from .gateway import Gateway
from .providers import SimulatedProvider
from .router import ComplexityRouter


class Req(BaseModel):
    prompt: str
    max_tokens: int = 160


def default_embed():
    from sklearn.feature_extraction.text import HashingVectorizer
    v = HashingVectorizer(n_features=256, alternate_sign=False, norm="l2", stop_words="english")
    return lambda texts: v.transform(texts).toarray().tolist()


def build_gateway():
    backend = os.getenv("GATEWAY_BACKEND", "sim")
    if backend == "hf":
        from sentence_transformers import SentenceTransformer
        from .providers import HFProvider
        st = SentenceTransformer(os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
        embed = lambda t: st.encode(t, normalize_embeddings=True).tolist()
        cheap, strong = HFProvider(os.getenv("CHEAP_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")), HFProvider(os.getenv("STRONG_MODEL", "Qwen/Qwen2.5-3B-Instruct"))
    elif backend == "openai":
        from .providers import OpenAICompatProvider
        embed = default_embed(); cheap, strong = OpenAICompatProvider(os.environ["CHEAP_MODEL"]), OpenAICompatProvider(os.environ["STRONG_MODEL"])
    else:
        embed = default_embed(); cheap, strong = SimulatedProvider("cheap"), SimulatedProvider("strong")
    store = MemoryBackend()
    if os.getenv("REDIS_URL"):
        import redis; store = RedisBackend(redis.Redis.from_url(os.environ["REDIS_URL"]))
    cache = SemanticCache(embed, store, threshold=float(os.getenv("CACHE_THRESHOLD", "0.85")))
    router = ComplexityRouter().fit(*router_training_set())
    return Gateway(cheap, strong, cache, router, CostTracker(budgets=json.loads(os.getenv("GATEWAY_BUDGETS", "{}"))))


def create_app(gw=None):
    app = FastAPI(title="LLM Gateway"); app.state.gw = gw or build_gateway()

    @app.get("/health")
    def health(): return {"status": "ok"}

    @app.post("/v1/complete")
    def complete(body: Req, x_api_key: str = Header(default="anon")):
        try: return app.state.gw.complete(body.prompt, x_api_key, body.max_tokens)
        except BudgetExceeded as e: raise HTTPException(429, str(e))

    @app.get("/stats")
    def stats(): return app.state.gw.tracker.summary()

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics(): return app.state.gw.tracker.prometheus()
    return app


app = create_app() if os.getenv("GATEWAY_EAGER", "1") == "1" else None
