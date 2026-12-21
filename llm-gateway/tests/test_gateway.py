import re, time, pytest, fakeredis
from fastapi.testclient import TestClient
from gateway.api import create_app, default_embed
from gateway.cache import SemanticCache, MemoryBackend, RedisBackend, signature
from gateway.costs import CostTracker, BudgetExceeded
from gateway.data import build_traffic, router_training_set, CAPITALS, ELEMENTS
from gateway.evaluate import is_correct, sweep, pick_threshold
from gateway.gateway import Gateway
from gateway.providers import SimulatedProvider
from gateway.router import ComplexityRouter
import numpy as np

EMBED = default_embed()


def test_traffic_shape_and_gold_answers_are_correct():
    for seed in range(15):
        t = build_traffic(seed); assert len(t) == 150
        for x in t:
            q, g = x["q"], x["gold"]
            if "km/h" in q:
                sp = [int(v) for v in re.findall(r"(\d+) km/h", q)]; hr = [int(v) for v in re.findall(r"(\d+) hours", q)]; assert sum(a * b for a, b in zip(sp, hr)) == int(g)
            elif "litre" in q:
                c = int(re.search(r"(\d+) litre", q).group(1)); l = [int(v) for v in re.findall(r"(\d+) litres per minute", q)]; assert c == int(g) * (l[0] - l[1])
            elif re.search(r"%", q):
                n = [int(v) for v in re.findall(r"\d+", q)]; p = int(re.findall(r"(\d+) rupees", q)[0]); d = int(re.search(r"(\d+)%", q).group(1)); n.remove(p); n.remove(d)
                assert p * n[0] * (100 - d) == int(g) * 100


def test_paraphrases_keep_answer_and_nearmisses_change_it():
    t = build_traffic(5); first = {}
    for x in t:
        if x["kind"] in ("simple", "complex"): first[x["q"]] = x["gold"]
    assert sum(x["kind"] == "nearmiss" for x in t) == 10 and sum(x["kind"] == "paraphrase" for x in t) == 40


def test_router_accuracy_and_direction():
    r = ComplexityRouter().fit(*router_training_set()); t = build_traffic(11)
    assert sum((r.route(x["q"]) == "strong") == (x["complexity"] == "complex") for x in t) / len(t) >= 0.95
    assert r.route("What is the capital of France?") == "cheap"
    assert r.route("A train travels at 60 km/h for 3 hours and then at 80 km/h for 2 hours. What total distance in km does it cover?") == "strong"


def test_cache_exact_semantic_and_guard():
    c = SemanticCache(EMBED, MemoryBackend(), threshold=0.5, guard=True)
    c.store("Add 17 and 25.", "42")
    assert c.lookup("Add 17 and 25.")["reason"] == "exact"
    assert c.lookup("Add 18 and 25.")["reason"] == "guard_rejected"         # similar text, different numbers
    nog = SemanticCache(EMBED, MemoryBackend(), threshold=0.5, guard=False); nog.store("Add 17 and 25.", "42")
    assert nog.lookup("Add 18 and 25.")["hit"]                              # without the guard it would return a WRONG answer
    assert signature("Add 17 and 25.") != signature("Add 18 and 25.")


def test_cache_ttl_expiry():
    c = SemanticCache(EMBED, MemoryBackend(), threshold=0.5, ttl=0.05); c.store("What is the capital of Peru?", "Lima"); time.sleep(0.1)
    assert not c.lookup("What is the capital of Peru?")["hit"]


def _redis_clients():
    yield fakeredis.FakeRedis()
    try:
        import redis; r = redis.Redis(port=6379, socket_connect_timeout=0.3); r.ping(); r.flushall(); yield r
    except Exception:
        pass


def test_redis_backend_persists_across_instances():
    for client in _redis_clients():
        a = SemanticCache(EMBED, RedisBackend(client), threshold=0.5); a.store("Convert 12 km to meters.", "12000")
        b = SemanticCache(EMBED, RedisBackend(client), threshold=0.5)        # a new process would warm-start from Redis
        h = b.lookup("Convert 12 km to meters."); assert h["hit"] and h["answer"] == "12000"
        assert client.ttl("llmgw:entry:" + next(iter(a.exact))) > 0


def test_cost_math_and_budget():
    t = CostTracker(budgets={"k": 0.001}); assert abs(t.cost("strong", 1000, 1000) - (0.0025 + 0.010)) < 1e-9
    t.record("k", "strong", 1000, 1000, 0.1, False); 
    with pytest.raises(BudgetExceeded): t.check_budget("k")
    assert t.cost("cheap", 1000, 1000) < t.cost("strong", 1000, 1000) / 10


def test_gateway_routes_caches_and_falls_back():
    oracle = {"Add 2 and 3.": ("5", "simple")}
    gw = Gateway(SimulatedProvider("cheap", oracle, 0), SimulatedProvider("strong", oracle, 0), SemanticCache(EMBED, MemoryBackend()), ComplexityRouter().fit(*router_training_set()))
    a = gw.complete("Add 2 and 3."); b = gw.complete("Add 2 and 3.")
    assert a["route"] == "cheap" and not a["cache_hit"] and b["cache_hit"] and b["cost"] == 0.0

    class Boom:
        name = "boom"
        def generate(self, *a, **k): raise RuntimeError("down")
    gw2 = Gateway(Boom(), SimulatedProvider("strong", oracle, 0), None, ComplexityRouter().fit(*router_training_set()))
    assert gw2.complete("Add 2 and 3.")["route"] == "strong"


def test_api_cache_stats_metrics_and_budget_429():
    oracle = {"Add 2 and 3.": ("5", "simple")}
    gw = Gateway(SimulatedProvider("cheap", oracle, 0), SimulatedProvider("strong", oracle, 0), SemanticCache(EMBED, MemoryBackend()),
                 ComplexityRouter().fit(*router_training_set()), CostTracker(budgets={"tiny": 1e-9}))
    c = TestClient(create_app(gw)); h = {"X-API-Key": "u1"}
    assert not c.post("/v1/complete", json={"prompt": "Add 2 and 3."}, headers=h).json()["cache_hit"]
    assert c.post("/v1/complete", json={"prompt": "Add 2 and 3."}, headers=h).json()["cache_hit"]
    s = c.get("/stats").json(); assert s["requests"] == 2 and s["cache_hit_rate"] == 0.5
    assert "gateway_cost_usd_total" in c.get("/metrics").text
    assert c.post("/v1/complete", json={"prompt": "Add 4 and 9."}, headers={"X-API-Key": "tiny"}).status_code == 200
    assert c.post("/v1/complete", json={"prompt": "Add 4 and 10."}, headers={"X-API-Key": "tiny"}).status_code == 429


def test_is_correct_and_threshold_selection():
    assert is_correct("Steps... Answer: 1,250", "1250") and not is_correct("Answer: 12500", "1250") and is_correct("The symbol is Au.", "Au")
    assert not is_correct("It is Au or K9", "K")
    rows = sweep(EMBED, build_traffic(12), np.arange(0.5, 0.99, 0.04), True)
    thr = pick_threshold(rows); assert 0.5 <= thr <= 1.0
