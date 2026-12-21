"""Measures the gateway against an all-strong-model baseline on the same 150-query traffic.
  python -m gateway.evaluate --backend sim     # CI smoke test (simulated providers: numbers NOT reportable)
  python -m gateway.evaluate --backend hf --sensitivity   # real run on a GPU (Colab / Kaggle T4)"""
import argparse, base64, io, json, os, re, statistics
import numpy as np
from .api import default_embed
from .cache import SemanticCache, MemoryBackend
from .costs import CostTracker
from .data import build_traffic, router_training_set
from .gateway import Gateway
from .providers import SimulatedProvider
from .router import ComplexityRouter


def is_correct(ans, gold):
    a = ans.replace(",", ""); m = re.findall(r"answer:\s*([^\n]+)", a, re.I); target = m[-1] if m else a
    flags = re.I if len(gold) > 2 else 0
    return re.search(rf"(?<![\w.]){re.escape(gold)}(?![\w])", target, flags) is not None


def sweep(embed, traffic, thresholds, guard):
    """Cache-only logic test with oracle answers: how many paraphrases/repeats hit, and how many WRONG hits."""
    out = []
    for t in thresholds:
        c = SemanticCache(embed, MemoryBackend(), threshold=t, guard=guard); good = false = false_near = 0
        for x in traffic:
            h = c.lookup(x["q"])
            if h["hit"]:
                if h["answer"] == x["gold"]: good += x["kind"] in ("paraphrase", "repeat")
                else: false += 1; false_near += x["kind"] == "nearmiss"
            else: c.store(x["q"], x["gold"])
        der = sum(x["kind"] in ("paraphrase", "repeat") for x in traffic)
        out.append(dict(threshold=float(t), hit_recall=good / der, false_hits=false, false_hit_rate=false / len(traffic)))
    return out


def pick_threshold(rows, margin=0.02):
    ok = [r for r in rows if r["false_hits"] == 0]
    if not ok: return rows[-1]["threshold"]
    best = max(r["hit_recall"] for r in ok)
    return round(min(r["threshold"] for r in ok if r["hit_recall"] == best) + margin, 3)


def run(name, gw, traffic):
    rows = []
    for x in traffic:
        r = gw.complete(x["q"], api_key=name)
        rows.append(dict(config=name, q=x["q"], gold=x["gold"], kind=x["kind"], complexity=x["complexity"], answer=r["answer"], route=r["route"],
                         cache_hit=r["cache_hit"], similarity=r["similarity"], cost=r["cost"], latency_s=r["latency_s"], correct=is_correct(r["answer"], x["gold"])))
    return rows


def summarize(rows):
    lat = sorted(r["latency_s"] for r in rows); n = len(rows)
    acc = lambda sel: (sum(r["correct"] for r in sel) / len(sel)) if sel else None
    der = [r for r in rows if r["kind"] in ("paraphrase", "repeat")]; near = [r for r in rows if r["kind"] == "nearmiss"]
    routes = {}
    for r in rows: routes[r["route"]] = routes.get(r["route"], 0) + 1
    return dict(n=n, total_cost=sum(r["cost"] for r in rows), cost_per_query=sum(r["cost"] for r in rows) / n,
                median_latency_s=statistics.median(lat), p95_latency_s=lat[int(0.95 * (n - 1))], mean_latency_s=statistics.mean(lat),
                accuracy=acc(rows), accuracy_simple=acc([r for r in rows if r["complexity"] == "simple"]),
                accuracy_complex=acc([r for r in rows if r["complexity"] == "complex"]),
                cache_hit_rate=sum(r["cache_hit"] for r in rows) / n, repeat_hit_rate=(sum(r["cache_hit"] for r in der) / len(der)) if der else None,
                wrong_cache_hits=sum(r["cache_hit"] and not r["correct"] for r in rows), nearmiss_cache_hits=sum(r["cache_hit"] for r in near),
                routes=routes)


def make_providers(a, traffics):
    if a.backend == "hf":
        from sentence_transformers import SentenceTransformer
        from .providers import HFProvider
        st = SentenceTransformer(a.embed_model); embed = lambda t: st.encode(t, normalize_embeddings=True).tolist()
        cheap, strong = HFProvider(a.cheap_model), HFProvider(a.strong_model)
        for p in (cheap, strong): p.generate("Say hello.", 8); p.generate("What is 2 + 2?", 16)       # warm-up: keep model load out of latency
        return embed, cheap, strong
    oracle = {x["q"]: (x["gold"], x["complexity"]) for t in traffics for x in t}
    return default_embed(), SimulatedProvider("cheap", oracle), SimulatedProvider("strong", oracle)


def build(embed, cheap, strong, router, cache_on, router_on, thr):
    cache = SemanticCache(embed, MemoryBackend(), threshold=thr, guard=True) if cache_on else None
    return Gateway(cheap, strong, cache, router if router_on else None, CostTracker())


def dashboard(res, sw_on, sw_off, out, note):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    names = list(res["configs"]); fig, ax = plt.subplots(1, 4, figsize=(17, 3.8)); lab = [n.split(":")[0] for n in names]
    for a, k, t in zip(ax[:3], ["total_cost", "median_latency_s", "accuracy"], ["Total cost (USD, estimated)", "Median latency (s)", "Accuracy"]):
        a.bar(lab, [res["configs"][n][k] for n in names]); a.set_title(t, fontsize=10); a.tick_params(axis="x", labelsize=8)
    th = [r["threshold"] for r in sw_on]
    ax[3].plot(th, [r["hit_recall"] for r in sw_on], label="hit recall (guard on)"); ax[3].plot(th, [r["false_hit_rate"] for r in sw_on], label="false hits (guard on)")
    ax[3].plot(th, [r["false_hit_rate"] for r in sw_off], "--", label="false hits (guard off)"); ax[3].set_title("Cache threshold sweep (validation)", fontsize=10); ax[3].legend(fontsize=7)
    plt.tight_layout(); b = io.BytesIO(); plt.savefig(b, format="png", dpi=110); plt.close()
    rows = "".join(f"<tr><td>{n}</td><td>${s['total_cost']:.4f}</td><td>{s['median_latency_s']:.3f}s</td><td>{s['p95_latency_s']:.3f}s</td><td>{s['accuracy']:.0%}</td>"
                   f"<td>{s['cache_hit_rate']:.0%}</td><td>{s['wrong_cache_hits']}</td><td>{s['routes']}</td></tr>" for n, s in res["configs"].items())
    html = (f"<html><body style='font-family:sans-serif;max-width:1150px;margin:2em auto'><h2>LLM Gateway evaluation</h2><p>{note}</p>"
            f"<img src='data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}' width='100%'><table border=1 cellpadding=6 style='border-collapse:collapse'>"
            "<tr><th>config</th><th>cost</th><th>median</th><th>p95</th><th>accuracy</th><th>cache hits</th><th>wrong hits</th><th>routes</th></tr>" + rows + "</table></body></html>")
    open(os.path.join(out, "dashboard.html"), "w", encoding="utf-8").write(html)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="sim", choices=["sim", "hf"]); ap.add_argument("--out", default="results")
    ap.add_argument("--cheap-model", default="Qwen/Qwen2.5-0.5B-Instruct"); ap.add_argument("--strong-model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2"); ap.add_argument("--threshold", default="auto")
    ap.add_argument("--sensitivity", action="store_true"); ap.add_argument("--seed-test", type=int, default=11); ap.add_argument("--seed-val", type=int, default=12)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    test, val = build_traffic(a.seed_test), build_traffic(a.seed_val)
    mixes = [(0, 0, 0), (20, 5, 5), (40, 10, 10), (80, 20, 10)] if a.sensitivity else []
    sens_traffic = [build_traffic(a.seed_test + 100 + i, 55, 35, *m) for i, m in enumerate(mixes)]
    embed, cheap, strong = make_providers(a, [test, val] + sens_traffic)
    router = ComplexityRouter().fit(*router_training_set())
    r_acc = sum((router.route(x["q"]) == "strong") == (x["complexity"] == "complex") for x in test) / len(test)
    grid = np.arange(0.50, 0.99, 0.02); sw_on, sw_off = sweep(embed, val, grid, True), sweep(embed, val, grid, False)
    thr = pick_threshold(sw_on) if a.threshold == "auto" else float(a.threshold)
    cfgs = {"baseline: all strong": (False, False), "router only": (False, True), "cache only": (True, False), "gateway: cache + router": (True, True)}
    res = dict(configs={}, router_accuracy=r_acc, threshold=thr, sweep_guard_on=sw_on, sweep_guard_off=sw_off, models=dict(cheap=cheap.name, strong=strong.name)); allrows = []
    for name, (c, r) in cfgs.items():
        rows = run(name, build(embed, cheap, strong, router, c, r, thr), test); allrows += rows; res["configs"][name] = summarize(rows)
    b, g = res["configs"]["baseline: all strong"], res["configs"]["gateway: cache + router"]
    res["headline"] = dict(cost_reduction=1 - g["total_cost"] / b["total_cost"], median_latency_reduction=1 - g["median_latency_s"] / b["median_latency_s"],
                           accuracy_change=g["accuracy"] - b["accuracy"])
    res["sensitivity"] = []
    for m, tr in zip(mixes, sens_traffic):
        bb = summarize(run("b", build(embed, cheap, strong, router, False, False, thr), tr)); gg = summarize(run("g", build(embed, cheap, strong, router, True, True, thr), tr))
        res["sensitivity"].append(dict(paraphrases=m[0], repeats=m[1], nearmiss=m[2], queries=len(tr), cost_reduction=1 - gg["total_cost"] / bb["total_cost"],
                                       latency_reduction=1 - gg["median_latency_s"] / bb["median_latency_s"], accuracy_baseline=bb["accuracy"], accuracy_gateway=gg["accuracy"]))
    note = (f"Cheap: {cheap.name}; strong: {strong.name}; embeddings: {a.embed_model}. Cost is ESTIMATED from token counts at a configured rate card (local models are not billed)."
            if a.backend == "hf" else "SMOKE TEST with simulated providers: these numbers test the pipeline logic and are NOT reportable results.")
    res["note"] = note; json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=2)
    with open(os.path.join(a.out, "responses.jsonl"), "w", encoding="utf-8") as f:
        for r in allrows: f.write(json.dumps(r) + "\n")
    dashboard(res, sw_on, sw_off, a.out, note)
    print(note); print(f"router accuracy {r_acc:.2f} | cache threshold {thr}")
    for n, s in res["configs"].items():
        print(f"{n:26s} cost ${s['total_cost']:.4f} | median {s['median_latency_s']:.3f}s p95 {s['p95_latency_s']:.3f}s | acc {s['accuracy']:.2f} (simple {s['accuracy_simple']:.2f}, complex {s['accuracy_complex']:.2f}) | hits {s['cache_hit_rate']:.2f} wrong {s['wrong_cache_hits']} | {s['routes']}")
    h = res["headline"]; print(f"HEADLINE cost -{h['cost_reduction']:.0%}, median latency -{h['median_latency_reduction']:.0%}, accuracy {h['accuracy_change']:+.1%}")


if __name__ == "__main__":
    main()
