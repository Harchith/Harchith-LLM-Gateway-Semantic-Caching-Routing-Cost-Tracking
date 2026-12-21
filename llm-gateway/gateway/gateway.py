import time
from .costs import CostTracker


class Gateway:
    """cheap/strong: providers. cache: SemanticCache or None. router: ComplexityRouter or None (None => always strong)."""
    def __init__(self, cheap, strong, cache=None, router=None, tracker=None):
        self.p = {"cheap": cheap, "strong": strong}; self.cache, self.router = cache, router
        self.tracker = tracker or CostTracker()

    def complete(self, prompt, api_key="anon", max_tokens=160):
        t0 = time.perf_counter(); self.tracker.check_budget(api_key)
        if self.cache is not None:
            h = self.cache.lookup(prompt)
            if h["hit"]:
                lat = time.perf_counter() - t0
                self.tracker.record(api_key, "cache", 0, 0, lat, True, "cache", h["similarity"])
                return dict(answer=h["answer"], route="cache", cache_hit=True, similarity=h["similarity"], reason=h["reason"], cost=0.0, latency_s=lat)
        tier = self.router.route(prompt) if self.router else "strong"
        try:
            out = self.p[tier].generate(prompt, max_tokens)
        except Exception:                                   # provider failure: fall back to the other tier
            tier = "strong" if tier == "cheap" else "cheap"; out = self.p[tier].generate(prompt, max_tokens)
        if self.cache is not None and out["text"]: self.cache.store(prompt, out["text"], tier)
        lat = time.perf_counter() - t0
        rec = self.tracker.record(api_key, tier, out["tokens_in"], out["tokens_out"], lat, False, self.p[tier].name)
        return dict(answer=out["text"], route=tier, cache_hit=False, similarity=None, reason="", cost=rec["cost"], latency_s=lat,
                    tokens_in=out["tokens_in"], tokens_out=out["tokens_out"])
