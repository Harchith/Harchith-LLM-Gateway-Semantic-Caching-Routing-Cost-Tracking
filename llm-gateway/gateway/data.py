"""Synthetic but checkable traffic. Every query has a gold answer so quality is measured, not assumed.
simple  = lookups and one-step arithmetic a small model can do.   complex = multi-step word problems.
Derived traffic: paraphrases and exact repeats (cache should hit) and near-misses (look alike, different answer: must NOT hit)."""
import random

CAPITALS = {"France": "Paris", "Japan": "Tokyo", "Italy": "Rome", "Spain": "Madrid", "Portugal": "Lisbon", "Germany": "Berlin", "Egypt": "Cairo",
            "Kenya": "Nairobi", "Peru": "Lima", "Chile": "Santiago", "Canada": "Ottawa", "Norway": "Oslo", "Sweden": "Stockholm", "Poland": "Warsaw",
            "Greece": "Athens", "Turkey": "Ankara", "Thailand": "Bangkok", "Vietnam": "Hanoi", "Cuba": "Havana", "Austria": "Vienna",
            "Ireland": "Dublin", "Finland": "Helsinki", "Hungary": "Budapest", "Morocco": "Rabat", "Argentina": "Buenos Aires",
            "Nepal": "Kathmandu", "Iran": "Tehran", "Ghana": "Accra", "Cambodia": "Phnom Penh", "Denmark": "Copenhagen"}
ELEMENTS = {"gold": "Au", "silver": "Ag", "iron": "Fe", "sodium": "Na", "potassium": "K", "copper": "Cu", "lead": "Pb", "tin": "Sn",
            "mercury": "Hg", "helium": "He", "neon": "Ne", "zinc": "Zn", "carbon": "C", "oxygen": "O", "nitrogen": "N"}
ITEMS = ["pencils", "notebooks", "erasers", "markers", "folders", "staplers", "batteries", "bottles"]

CAP_T = ["What is the capital of {x}?", "Name the capital city of {x}.", "Which city is the capital of {x}?", "{x}'s capital city is called what?"]
SUM_T = ["What is {a} + {b}?", "Add {a} and {b}.", "Compute the sum of {a} and {b}.", "{a} plus {b} equals what?"]
KM_T = ["How many meters are in {k} kilometers?", "Convert {k} km to meters.", "{k} kilometers is how many meters?", "Express {k} km in meters."]
EL_T = ["What is the chemical symbol for {x}?", "Give the chemical symbol of {x}.", "Which symbol represents {x} in the periodic table?", "The element {x} has what chemical symbol?"]
DISC_T = ["A shop sells {item} at {p} rupees each. Riya buys {n} of them and gets a {d}% discount on the total. How many rupees does she pay?",
          "Riya purchases {n} {item}, each costing {p} rupees, and receives {d}% off the total bill. What amount in rupees does she pay?",
          "{item} cost {p} rupees apiece. If Riya buys {n} and the whole bill is reduced by {d}%, how many rupees does she pay?",
          "After a {d}% discount on the total, how many rupees does Riya pay for {n} {item} priced at {p} rupees each?"]
TRAIN_T = ["A train travels at {s1} km/h for {t1} hours and then at {s2} km/h for {t2} hours. What total distance in km does it cover?",
           "A train runs {t1} hours at {s1} km/h, then {t2} hours at {s2} km/h. How many kilometers in total?",
           "Covering {t1} hours at {s1} km/h followed by {t2} hours at {s2} km/h, what is the total distance in km?",
           "What is the total distance in km of a journey of {t1} hours at {s1} km/h plus {t2} hours at {s2} km/h?"]
TANK_T = ["A tank holds {c} litres. It is filled at {r} litres per minute but leaks {l} litres per minute. How many minutes to fill it from empty?",
          "A {c} litre tank fills at {r} litres per minute while leaking {l} litres per minute. How many minutes until it is full from empty?",
          "Water enters a {c} litre empty tank at {r} litres per minute and leaks out at {l} litres per minute. In how many minutes is it full?",
          "How many minutes does it take to fill an empty {c} litre tank at {r} litres per minute with a leak of {l} litres per minute?"]


def _simple(rng, v):
    kind = rng.choice(["cap", "cap", "sum", "km", "el"])
    if kind == "cap":
        x = rng.choice(list(CAPITALS)); return dict(task=("cap", x), q=CAP_T[v].format(x=x), gold=CAPITALS[x])
    if kind == "sum":
        a, b = rng.randint(11, 99), rng.randint(11, 99); return dict(task=("sum", a, b), q=SUM_T[v].format(a=a, b=b), gold=str(a + b))
    if kind == "km":
        k = rng.randint(2, 40); return dict(task=("km", k), q=KM_T[v].format(k=k), gold=str(k * 1000))
    x = rng.choice(list(ELEMENTS)); return dict(task=("el", x), q=EL_T[v].format(x=x), gold=ELEMENTS[x])


def _complex(rng, v):
    kind = rng.choice(["disc", "train", "tank"])
    if kind == "disc":
        while True:
            p, n, d = rng.choice([10, 12, 15, 20, 25, 40]), rng.choice([5, 8, 10, 20]), rng.choice([10, 20, 25, 50])
            if p * n * (100 - d) % 100 == 0: break
        it = rng.choice(ITEMS)
        return dict(task=("disc", p, n, d, it), q=DISC_T[v].format(item=it, p=p, n=n, d=d), gold=str(p * n * (100 - d) // 100))
    if kind == "train":
        s1, t1, s2, t2 = rng.randint(40, 90), rng.randint(2, 5), rng.randint(50, 110), rng.randint(2, 6)
        return dict(task=("train", s1, t1, s2, t2), q=TRAIN_T[v].format(s1=s1, t1=t1, s2=s2, t2=t2), gold=str(s1 * t1 + s2 * t2))
    l = rng.choice([2, 3, 4, 5]); r = l + rng.choice([2, 3, 5, 7]); m = rng.choice([4, 6, 8, 10, 12])
    return dict(task=("tank", r - l, l, r, m), q=TANK_T[v].format(c=(r - l) * m, r=r, l=l), gold=str(m))


def rephrase(item, rng):
    """Another wording of the same task (same answer)."""
    t = item["task"]; v = rng.randint(0, 3)
    if t[0] == "cap": return dict(item, q=CAP_T[v].format(x=t[1]))
    if t[0] == "sum": return dict(item, q=SUM_T[v].format(a=t[1], b=t[2]))
    if t[0] == "km": return dict(item, q=KM_T[v].format(k=t[1]))
    if t[0] == "el": return dict(item, q=EL_T[v].format(x=t[1]))
    if t[0] == "disc": return dict(item, q=DISC_T[v].format(p=t[1], n=t[2], d=t[3], item=t[4]))
    if t[0] == "train": return dict(item, q=TRAIN_T[v].format(s1=t[1], t1=t[2], s2=t[3], t2=t[4]))
    return dict(item, q=TANK_T[v].format(c=t[1] * t[4], r=t[3], l=t[2]))


def near_miss(item, rng):
    """Same phrasing, one entity/number changed, DIFFERENT answer. A semantic cache must not return the cached answer."""
    t = item["task"]; v = rng.randint(0, 3)
    if t[0] == "cap":
        x = rng.choice([c for c in CAPITALS if c != t[1]]); return dict(task=("cap", x), q=CAP_T[v].format(x=x), gold=CAPITALS[x])
    if t[0] == "sum":
        a = t[1] + rng.choice([1, 2, 10]); return dict(task=("sum", a, t[2]), q=SUM_T[v].format(a=a, b=t[2]), gold=str(a + t[2]))
    if t[0] == "km":
        k = t[1] + rng.choice([1, 2, 3]); return dict(task=("km", k), q=KM_T[v].format(k=k), gold=str(k * 1000))
    if t[0] == "el":
        x = rng.choice([e for e in ELEMENTS if e != t[1]]); return dict(task=("el", x), q=EL_T[v].format(x=x), gold=ELEMENTS[x])
    if t[0] == "disc":
        n = next(n for n in range(t[2] + 1, t[2] + 40) if t[1] * n * (100 - t[3]) % 100 == 0)
        return dict(task=("disc", t[1], n, t[3], t[4]), q=DISC_T[v].format(item=t[4], p=t[1], n=n, d=t[3]), gold=str(t[1] * n * (100 - t[3]) // 100))
    if t[0] == "train":
        s1 = t[1] + 5; return dict(task=("train", s1, t[2], t[3], t[4]), q=TRAIN_T[v].format(s1=s1, t1=t[2], s2=t[3], t2=t[4]), gold=str(s1 * t[2] + t[3] * t[4]))
    m = t[4] + 2; return dict(task=("tank", t[1], t[2], t[3], m), q=TANK_T[v].format(c=t[1] * m, r=t[3], l=t[2]), gold=str(m))


def build_traffic(seed, n_simple=55, n_complex=35, n_para=40, n_repeat=10, n_near=10):
    """Returns a list of dicts: q, gold, kind in {simple, complex, paraphrase, repeat, nearmiss}, complexity in {simple, complex}."""
    rng = random.Random(seed); uniq, seen = [], set()
    def draw(fn, n, label):
        while sum(1 for u in uniq if u["label"] == label) < n:
            it = fn(rng, rng.randint(0, 3))
            if it["task"] in seen: continue
            seen.add(it["task"]); uniq.append(dict(it, label=label, kind=label, complexity=label))
    draw(_simple, n_simple, "simple"); draw(_complex, n_complex, "complex"); rng.shuffle(uniq)
    events = [(float(i), u) for i, u in enumerate(uniq)]
    def derive(n, fn, kind):
        for _ in range(n):
            o = rng.randrange(len(uniq)); d = fn(uniq[o], rng)
            events.append((o + rng.uniform(2, 60), dict(d, kind=kind, complexity=uniq[o]["complexity"], label=uniq[o]["label"])))
    derive(n_para, rephrase, "paraphrase"); derive(n_repeat, lambda it, r: dict(it), "repeat"); derive(n_near, near_miss, "nearmiss")
    events.sort(key=lambda e: e[0])
    return [dict(q=e["q"], gold=e["gold"], kind=e["kind"], complexity=e["complexity"]) for _, e in events]


def router_training_set(seed=1234, n=400):
    """Router training data: only the FIRST TWO wordings of each template and different random values than the test
    traffic, so evaluation uses wordings the router has not seen."""
    rng = random.Random(seed); X, y = [], []
    for _ in range(n):
        X.append(_simple(rng, rng.randint(0, 1))["q"]); y.append(0)
        X.append(_complex(rng, rng.randint(0, 1))["q"]); y.append(1)
    return X, y
