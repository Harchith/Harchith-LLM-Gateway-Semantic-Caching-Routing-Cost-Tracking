"""LLM providers. HFProvider runs a local model (GPU); OpenAICompatProvider calls any OpenAI-compatible API;
SimulatedProvider is for CI and demos only (its quality/latency are assumptions, never reported)."""
import os, re, time

SYSTEM = "Answer concisely. For word problems show brief steps, then finish with 'Answer: <value>'."


class HFProvider:
    def __init__(self, model_id, max_new_tokens=160):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name, self.max_new = model_id, max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32, device_map="auto")

    def generate(self, prompt, max_tokens=None):
        import torch
        ids = self.tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                                           add_generation_prompt=True, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=max_tokens or self.max_new, do_sample=False)
        new = out[0][ids.shape[1]:]
        return dict(text=self.tok.decode(new, skip_special_tokens=True).strip(), tokens_in=int(ids.shape[1]), tokens_out=int(len(new)))


class OpenAICompatProvider:
    """Any OpenAI-compatible chat endpoint (OpenAI, Groq, Together, vLLM...). Usage tokens come from the response."""
    def __init__(self, model, base_url=None, api_key=None):
        self.name, self.url = model, (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.key = api_key or os.getenv("OPENAI_API_KEY", "")

    def generate(self, prompt, max_tokens=160):
        import httpx
        r = httpx.post(f"{self.url}/chat/completions", headers={"Authorization": f"Bearer {self.key}"}, timeout=60,
                       json=dict(model=self.name, max_tokens=max_tokens, temperature=0,
                                 messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]))
        r.raise_for_status(); j = r.json()
        return dict(text=j["choices"][0]["message"]["content"].strip(), tokens_in=j["usage"]["prompt_tokens"], tokens_out=j["usage"]["completion_tokens"])


class SimulatedProvider:
    """Deterministic stand-in. `oracle` maps query -> (gold, complexity). The cheap tier fails complex queries and
    is slower per token on the strong tier. Used only to test pipeline logic."""
    def __init__(self, tier, oracle=None, latency=None):
        self.name, self.tier, self.oracle = f"sim-{tier}", tier, oracle or {}
        self.latency = latency if latency is not None else (0.004 if tier == "cheap" else 0.02)

    def generate(self, prompt, max_tokens=None):
        time.sleep(self.latency)
        gold, cx = self.oracle.get(prompt, (None, "simple"))
        if gold is None: text = f"[simulated {self.tier}] {prompt[:40]}"
        elif self.tier == "cheap" and cx == "complex": text = "Answer: 0"
        else: text = f"Answer: {gold}"
        return dict(text=text, tokens_in=int(len(prompt.split()) * 1.4) + 30, tokens_out=int(len(text.split()) * 1.4) + 5 + (60 if cx == "complex" else 0))
