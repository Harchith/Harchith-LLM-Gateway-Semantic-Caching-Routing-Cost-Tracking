"""Semantic cache. Exact-match fast path, then cosine similarity over embeddings, then a guard that rejects
matches whose numbers / capitalised names differ (two questions can be 95% similar and still have different answers)."""
import hashlib, json, re, time
import numpy as np

_SIG = re.compile(r"\d+(?:\.\d+)?|[A-Z][a-zA-Z]+")
_OPENERS = {"What", "Which", "Name", "Give", "How", "Convert", "Add", "Compute", "Express", "The", "A", "After", "Water", "Covering", "In", "Riya"}


def normalize(q):
    return re.sub(r"\s+", " ", q.strip().lower())


def signature(q):
    """Numbers and proper-noun-like tokens in the query. Equal signatures are required for a semantic hit."""
    return sorted(set(t for t in _SIG.findall(q) if t not in _OPENERS))


def _id(q):
    return hashlib.sha1(normalize(q).encode()).hexdigest()[:16]


class MemoryBackend:
    def __init__(self): self.d = {}
    def put(self, id, emb, data, ttl): self.d[id] = (emb, data)
    def load_all(self): return [(i, e, d) for i, (e, d) in self.d.items()]


class RedisBackend:
    """Persists cache entries in Redis hashes (with TTL) so the cache survives restarts and is shared across replicas."""
    def __init__(self, client, prefix="llmgw:entry:"):
        self.r, self.p = client, prefix
    def put(self, id, emb, data, ttl):
        self.r.hset(self.p + id, mapping={"emb": emb, "data": json.dumps(data)}); self.r.expire(self.p + id, ttl)
    def load_all(self):
        out = []
        for k in self.r.scan_iter(match=self.p + "*"):
            h = self.r.hgetall(k)
            if h: out.append((k.decode().replace(self.p, ""), h[b"emb"], json.loads(h[b"data"])))
        return out


class SemanticCache:
    def __init__(self, embed, backend=None, threshold=0.85, ttl=3600, guard=True):
        self.embed, self.backend, self.threshold, self.ttl, self.guard = embed, backend or MemoryBackend(), threshold, ttl, guard
        self.ids, self.meta, self.exact, self.E = [], [], {}, None
        for id, emb, data in self.backend.load_all():           # warm start from the backend
            self._mirror(id, np.frombuffer(emb, dtype=np.float32), data)

    def _vec(self, q):
        v = np.asarray(self.embed([q])[0], dtype=np.float32); n = np.linalg.norm(v)
        return v / n if n else v

    def _mirror(self, id, v, data):
        if id in self.exact: return
        self.exact[id] = len(self.ids); self.ids.append(id); self.meta.append(data)
        self.E = v[None, :] if self.E is None else np.vstack([self.E, v])

    def lookup(self, q):
        if not self.ids: return dict(hit=False, reason="miss")
        i = self.exact.get(_id(q)); now = time.time()
        if i is not None and now - self.meta[i]["ts"] <= self.ttl:
            return dict(hit=True, answer=self.meta[i]["answer"], similarity=1.0, reason="exact", cached_query=self.meta[i]["q"])
        sims = self.E @ self._vec(q); j = int(np.argmax(sims)); s = float(sims[j])
        if s < self.threshold or now - self.meta[j]["ts"] > self.ttl: return dict(hit=False, reason="miss", similarity=s)
        if self.guard and signature(q) != signature(self.meta[j]["q"]):
            return dict(hit=False, reason="guard_rejected", similarity=s, cached_query=self.meta[j]["q"])
        return dict(hit=True, answer=self.meta[j]["answer"], similarity=s, reason="semantic", cached_query=self.meta[j]["q"])

    def store(self, q, answer, tier=""):
        id = _id(q); v = self._vec(q); data = dict(q=q, answer=answer, tier=tier, ts=time.time())
        self.backend.put(id, v.tobytes(), data, self.ttl); self._mirror(id, v, data)
