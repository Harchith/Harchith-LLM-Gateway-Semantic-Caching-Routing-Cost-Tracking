"""Print results as Markdown for the README: python -m gateway.report results/results.json"""
import json, sys
d = json.load(open(sys.argv[1])); print(f"_{d['note']}_\n")
print("| Config | Total cost | Median latency | p95 latency | Accuracy | Cache hits | Wrong cache hits |\n|---|---|---|---|---|---|---|")
for n, s in d["configs"].items():
    print(f"| {n} | ${s['total_cost']:.4f} | {s['median_latency_s']:.2f}s | {s['p95_latency_s']:.2f}s | {s['accuracy']:.0%} | {s['cache_hit_rate']:.0%} | {s['wrong_cache_hits']} |")
h = d["headline"]
print(f"\nGateway vs all-strong baseline: cost {-h['cost_reduction']:+.0%}, median latency {-h['median_latency_reduction']:+.0%}, accuracy {h['accuracy_change']:+.1%}. "
      f"Router accuracy {d['router_accuracy']:.0%}; cache threshold {d['threshold']}.")
if d.get("sensitivity"):
    print("\n| Paraphrases | Repeats | Near-misses | Queries | Cost reduction | Median latency reduction | Accuracy (baseline / gateway) |\n|---|---|---|---|---|---|---|")
    for s in d["sensitivity"]:
        print(f"| {s['paraphrases']} | {s['repeats']} | {s['nearmiss']} | {s['queries']} | {s['cost_reduction']:.0%} | {s['latency_reduction']:.0%} | {s['accuracy_baseline']:.0%} / {s['accuracy_gateway']:.0%} |")
