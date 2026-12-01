"""model_ref.py: an independent NumPy reference for the glass seat's model (the Llama family, as SmolLM2 uses it).

Two forward passes that must agree:
  hf_forward    the Hugging Face layout and convention (rotary position by "rotate half")
  gguf_forward  the GGUF layout that llama.cpp's converter writes (query and key rows permuted) and llama.cpp's
                convention (rotary position on adjacent pairs), which is what agora-glass implements in Rust.
If the permutation below is the converter's, the two give the same logits; the test checks that they do.

SmolLM2-135M's shapes are taken from its published config (30 layers, width 576, 9 query heads, 3 key-value heads,
head size 64, feed-forward 1536, vocabulary 49152, rope base 100000, RMS epsilon 1e-5, tied embeddings), as quoted by
several copies of the file; confirm against the official config.json once huggingface.co is reachable.
"""
import numpy as np

SMOLLM2_135M = dict(layers=30, width=576, heads=9, kv_heads=3, head_dim=64, ffn=1536, vocab=49152, rope_base=100000.0, eps=1e-5, context=8192)
TINY = dict(layers=2, width=64, heads=4, kv_heads=2, head_dim=16, ffn=128, vocab=None, rope_base=10000.0, eps=1e-5, context=256)

def random_weights(cfg, seed, embed_scale=0.1):
    """Hugging Face layout, float32, scaled so activations stay ordinary in size. A small embedding scale keeps the
    layers in charge of the prediction (at 0.5 a random model only ever repeats the token it was just given)."""
    r = np.random.default_rng(seed); d, hd, H, K, F, V = cfg["width"], cfg["head_dim"], cfg["heads"], cfg["kv_heads"], cfg["ffn"], cfg["vocab"]
    g = lambda *s: (r.standard_normal(s) / np.sqrt(s[-1])).astype(np.float32)
    w = {"embed": (r.standard_normal((V, d)) * embed_scale).astype(np.float32), "norm": (1 + 0.1 * r.standard_normal(d)).astype(np.float32)}
    for l in range(cfg["layers"]):
        w[f"{l}.ln1"] = (1 + 0.1 * r.standard_normal(d)).astype(np.float32); w[f"{l}.ln2"] = (1 + 0.1 * r.standard_normal(d)).astype(np.float32)
        w[f"{l}.q"], w[f"{l}.k"], w[f"{l}.v"], w[f"{l}.o"] = g(H * hd, d), g(K * hd, d), g(K * hd, d), g(d, H * hd)
        w[f"{l}.gate"], w[f"{l}.up"], w[f"{l}.down"] = g(F, d), g(F, d), g(d, F)
    return w

def permute(w, n_head):
    """llama.cpp's converter: within each head, the rows of the first and second halves become adjacent pairs."""
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)

def to_gguf_layout(w, cfg):
    out = dict(w)
    for l in range(cfg["layers"]):
        out[f"{l}.q"] = permute(w[f"{l}.q"], cfg["heads"]); out[f"{l}.k"] = permute(w[f"{l}.k"], cfg["kv_heads"])
    return out

def rms(x, w, eps): return x / np.sqrt(np.mean(x * x) + eps) * w

def rope_half(x, p, base):
    hd = x.shape[-1]; i = np.arange(hd // 2); ang = p * base ** (-2 * i / hd); c, s = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., :hd // 2], x[..., hd // 2:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)

def rope_pairs(x, p, base):
    hd = x.shape[-1]; i = np.arange(hd // 2); ang = p * base ** (-2 * i / hd); c, s = np.cos(ang), np.sin(ang)
    x0, x1 = x[..., 0::2], x[..., 1::2]; y = np.empty_like(x)
    y[..., 0::2] = x0 * c - x1 * s; y[..., 1::2] = x0 * s + x1 * c
    return y

def forward(w, cfg, ids, rope, trace=None):
    """Logits for every position (float64), with a causal key-value cache. trace, if given, collects per-layer data."""
    d, hd, H, K = cfg["width"], cfg["head_dim"], cfg["heads"], cfg["kv_heads"]; G = H // K
    W = {k: v.astype(np.float64) for k, v in w.items()}
    kc = [[] for _ in range(cfg["layers"])]; vc = [[] for _ in range(cfg["layers"])]; out = []
    for p, t in enumerate(ids):
        x = W["embed"][t].copy(); tl = []
        for l in range(cfg["layers"]):
            h = rms(x, W[f"{l}.ln1"], cfg["eps"])
            q = (W[f"{l}.q"] @ h).reshape(H, hd); k = (W[f"{l}.k"] @ h).reshape(K, hd); v = (W[f"{l}.v"] @ h).reshape(K, hd)
            q = rope(q, p, cfg["rope_base"]); k = rope(k, p, cfg["rope_base"])
            kc[l].append(k); vc[l].append(v); Ks = np.stack(kc[l]); Vs = np.stack(vc[l])
            att = np.empty((H, hd)); probs = []
            for hh in range(H):
                s = Ks[:, hh // G, :] @ q[hh] / np.sqrt(hd); e = np.exp(s - s.max()); pr = e / e.sum(); probs.append(pr)
                att[hh] = pr @ Vs[:, hh // G, :]
            x_mid = x + W[f"{l}.o"] @ att.reshape(-1)
            h2 = rms(x_mid, W[f"{l}.ln2"], cfg["eps"]); g = W[f"{l}.gate"] @ h2; u = W[f"{l}.up"] @ h2
            act = g / (1 + np.exp(-g)) * u
            x_new = x_mid + W[f"{l}.down"] @ act
            if trace is not None: tl.append({"attn": [pr.tolist() for pr in probs], "resid": float(np.linalg.norm(x_new)), "delta": float(np.linalg.norm(x_new - x)), "x": x_new.tolist()})
            x = x_new
        out.append(W["embed"] @ rms(x, W["norm"], cfg["eps"]))
        if trace is not None: trace.append(tl)
    return np.stack(out)

def hf_forward(w, cfg, ids): return forward(w, cfg, ids, rope_half)
def gguf_forward(w_gguf, cfg, ids, trace=None): return forward(w_gguf, cfg, ids, rope_pairs, trace)
