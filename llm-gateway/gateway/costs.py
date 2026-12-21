import statistics, threading, time
from dataclasses import dataclass, field

# Illustrative rate card (USD per 1K tokens). Local models are not billed, so cost is ESTIMATED from token counts
# at a configured price ratio. Replace with your provider's real prices when using API providers.
DEFAULT_RATES = {"cheap": dict(inp=0.00015, out=0.0006), "strong": dict(inp=0.0025, out=0.010)}


class BudgetExceeded(Exception):
    pass


@dataclass
class CostTracker:
    rates: dict = field(default_factory=lambda: dict(DEFAULT_RATES))
    budgets: dict = field(default_factory=dict)       # api_key -> max USD
    records: list = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def cost(self, tier, t_in, t_out):
        r = self.rates[tier]; return t_in / 1000 * r["inp"] + t_out / 1000 * r["out"]

    def spent(self, key):
        return sum(r["cost"] for r in self.records if r["key"] == key)

    def check_budget(self, key):
        if key in self.budgets and self.spent(key) >= self.budgets[key]:
            raise BudgetExceeded(f"budget of ${self.budgets[key]:.4f} reached for {key}")

    def record(self, key, tier, t_in, t_out, latency, cache_hit, model="", sim=None):
        c = 0.0 if cache_hit else self.cost(tier, t_in, t_out)
        rec = dict(ts=time.time(), key=key, tier=tier, model=model, tokens_in=t_in, tokens_out=t_out, cost=c, latency_s=latency,
                   cache_hit=cache_hit, similarity=sim)
        with self._lock: self.records.append(rec)
        return rec

    def summary(self):
        r = self.records
        if not r: return dict(requests=0)
        lat = sorted(x["latency_s"] for x in r)
        by = {}
        for x in r:
            k = "cache" if x["cache_hit"] else x["tier"]; d = by.setdefault(k, dict(requests=0, cost=0.0)); d["requests"] += 1; d["cost"] += x["cost"]
        return dict(requests=len(r), total_cost=sum(x["cost"] for x in r), cache_hit_rate=sum(x["cache_hit"] for x in r) / len(r),
                    median_latency_s=statistics.median(lat), p95_latency_s=lat[int(0.95 * (len(lat) - 1))], by_route=by)

    def prometheus(self):
        s = self.summary()
        if not s["requests"]: return ""
        out = [f"gateway_requests_total {s['requests']}", f"gateway_cost_usd_total {s['total_cost']:.8f}",
               f"gateway_cache_hit_rate {s['cache_hit_rate']:.4f}", f"gateway_latency_p95_seconds {s['p95_latency_s']:.4f}"]
        out += [f'gateway_route_requests{{route="{k}"}} {v["requests"]}' for k, v in s["by_route"].items()]
        return "\n".join(out) + "\n"
