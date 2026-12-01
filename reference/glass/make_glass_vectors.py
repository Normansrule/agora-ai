"""make_glass_vectors.py: writes the glass seat's test files and the answers agora-glass must reproduce.

Run from the repository root:  python3 reference/glass/make_glass_vectors.py
Needs numpy, gguf (0.17.1), tokenizers (0.23.3). Writes tests/vectors/glass/:

  tiny-f32.gguf, tiny-f16.gguf, tiny-q8_0.gguf   a 2-layer Llama-family model with random weights and a small
                                                  byte-level BPE vocabulary, in llama.cpp's layout (the same
                                                  tensor names and metadata keys a SmolLM2 GGUF uses)
  tokenizer.json                                  the same tokenizer in Hugging Face's format
  gguf.json        what a reader must find in each file: metadata, tensor names, types, shapes, offsets
  tokens.json      text -> token ids, and ids -> text, for awkward strings
  forward.json     for each file: top-5 logits at every position, all logits at the last, a greedy
                   continuation, attention at the last position, residual sizes, and the logit lens
  quants.json      blocks of every quantization agora-glass reads, with the values they decode to

Every weight is random and labeled so; nothing here is a real model's number.
"""
import json, os, sys
import numpy as np
import gguf
from gguf import GGMLQuantizationType as T
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders

sys.path.insert(0, os.path.dirname(__file__))
import model_ref as M

OUT = os.path.join("tests", "vectors", "glass")
os.makedirs(OUT, exist_ok=True)
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]

CORPUS = """A council of models answers one question. Each seat writes a draft, reads the others without names,
and ranks them. The answer with the most points wins; a tie goes to the head-to-head count.
Seats may quote each other, and every quote is checked against the text it claims to come from.
The glass seat is small enough to open: its layers, heads, and the words it nearly chose are all visible.
Numbers like 1, 22, 333, and 2026 are split into single digits. Don't, can't, we'll, it's, they've.
Lines break here.
  Two spaces, then three   spaces, then a tab\tand an end.""".split("\n")

def train_tokenizer():
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True),
                                                 pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)])
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=420, special_tokens=SPECIAL, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(CORPUS * 4, tr)
    return tok

def merges_of(tok):
    m = json.loads(tok.to_str())["model"]["merges"]
    return [x if isinstance(x, str) else " ".join(x) for x in m]

def write_gguf(path, w_gguf, cfg, tok, kind):
    vocab = tok.get_vocab(); inv = sorted(vocab.items(), key=lambda kv: kv[1]); tokens = [t for t, _ in inv]
    assert [i for _, i in inv] == list(range(len(tokens)))
    wr = gguf.GGUFWriter(path, "llama")
    wr.add_name("agora-test-tiny (random weights)"); wr.add_block_count(cfg["layers"]); wr.add_context_length(cfg["context"])
    wr.add_embedding_length(cfg["width"]); wr.add_feed_forward_length(cfg["ffn"]); wr.add_head_count(cfg["heads"])
    wr.add_head_count_kv(cfg["kv_heads"]); wr.add_rope_freq_base(cfg["rope_base"]); wr.add_layer_norm_rms_eps(cfg["eps"])
    wr.add_rope_dimension_count(cfg["head_dim"]); wr.add_vocab_size(len(tokens))
    wr.add_tokenizer_model("gpt2"); wr.add_tokenizer_pre("smollm"); wr.add_token_list(tokens)
    wr.add_token_types([3 if t in SPECIAL else 1 for t in tokens]); wr.add_token_merges(merges_of(tok))
    wr.add_bos_token_id(vocab["<|im_start|>"]); wr.add_eos_token_id(vocab["<|im_end|>"])
    wr.add_chat_template("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    names = {"embed": "token_embd.weight", "norm": "output_norm.weight"}
    per = {"ln1": "attn_norm", "ln2": "ffn_norm", "q": "attn_q", "k": "attn_k", "v": "attn_v", "o": "attn_output",
           "gate": "ffn_gate", "up": "ffn_up", "down": "ffn_down"}
    decoded = {}
    for key in ["embed"] + [f"{l}.{p}" for l in range(cfg["layers"]) for p in per] + ["norm"]:
        a = w_gguf[key]
        name = names.get(key) or f"blk.{key.split('.')[0]}.{per[key.split('.')[1]]}.weight"
        if a.ndim == 1 or kind == "f32":
            wr.add_tensor(name, a.astype(np.float32)); decoded[key] = a.astype(np.float32)
        elif kind == "f16":
            h = a.astype(np.float16); wr.add_tensor(name, h); decoded[key] = h.astype(np.float32)
        else:
            q = gguf.quants.quantize(a.astype(np.float32), T.Q8_0); wr.add_tensor(name, q, raw_dtype=T.Q8_0)
            decoded[key] = gguf.quants.dequantize(q, T.Q8_0).astype(np.float32)
    wr.write_header_to_file(); wr.write_kv_data_to_file(); wr.write_tensors_to_file(); wr.close()
    return decoded

def describe(path):
    r = gguf.GGUFReader(path); meta = {}
    for f in r.fields.values():
        if f.name.startswith("GGUF.") or f.name in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type"):
            continue
        v = f.contents(); meta[f.name] = v if not isinstance(v, (np.generic,)) else v.item()
    return {"file": os.path.basename(path), "bytes": os.path.getsize(path), "version": 3,
            "tensor_count": len(r.tensors), "data_start": int(r.data_offset), "metadata": meta,
            "token_count": len(r.fields["tokenizer.ggml.tokens"].data), "merge_count": len(r.fields["tokenizer.ggml.merges"].data),
            "tensors": [{"name": t.name, "type": int(t.tensor_type), "dims": [int(x) for x in t.shape], "offset": int(t.data_offset) - int(r.data_offset), "bytes": int(t.n_bytes)} for t in r.tensors]}

def topk(v, k): i = np.argsort(-v, kind="stable")[:k]; return {"ids": i.tolist(), "logits": [float(v[j]) for j in i]}

def run_forward(w, cfg, ids, tok, steps=6):
    trace = []; logits = M.gguf_forward(w, cfg, ids, trace)
    last = trace[-1]; W64 = {k: v.astype(np.float64) for k, v in w.items()}
    lens = []
    for l, layer in enumerate(last):
        v = W64["embed"] @ M.rms(np.array(layer["x"]), W64["norm"], cfg["eps"]); lens.append(topk(v, 3))
    seq = list(ids); greedy = []
    for _ in range(steps):
        nxt = int(np.argmax(M.gguf_forward(w, cfg, seq)[-1])); greedy.append(nxt); seq.append(nxt)
    return {"top5": [topk(row, 5) for row in logits], "last_logits": [float(x) for x in logits[-1]],
            "greedy": greedy, "greedy_text": tok.decode(greedy, skip_special_tokens=False),
            "attention_last": [layer["attn"] for layer in last], "resid_norm_last": [layer["resid"] for layer in last],
            "delta_norm_last": [layer["delta"] for layer in last], "lens_last": lens}

def quant_vectors(rng):
    cases = []
    def f16b(x): return np.array([x], dtype=np.float16).view(np.uint8)
    for qt in (T.Q8_0, T.Q4_0):
        data = (rng.standard_normal(64) * 0.7).astype(np.float32)
        q = gguf.quants.quantize(data.reshape(1, -1), qt)
        cases.append({"type": qt.name, "type_id": int(qt), "bytes": q.reshape(-1).tolist(), "values": gguf.quants.dequantize(q, qt).reshape(-1).astype(float).tolist()})
    layouts = {T.Q2_K: [(80, 0.03), (82, 0.01)], T.Q3_K: [(108, 0.02)], T.Q4_K: [(0, 0.02), (2, 0.01)],
               T.Q5_K: [(0, 0.02), (2, 0.01)], T.Q6_K: [(208, 0.015)]}
    for qt, scales in layouts.items():
        bs, size = gguf.GGML_QUANT_SIZES[qt]; blocks = []
        for _ in range(2):
            b = rng.integers(0, 256, size, dtype=np.uint8)
            for off, val in scales: b[off:off + 2] = f16b(val * (0.5 + rng.random()))
            blocks.append(b)
        raw = np.concatenate(blocks).reshape(1, -1)
        vals = gguf.quants.dequantize(raw, qt).reshape(-1)
        assert vals.size == 2 * bs and np.all(np.isfinite(vals))
        cases.append({"type": qt.name, "type_id": int(qt), "bytes": raw.reshape(-1).tolist(), "values": vals.astype(float).tolist()})
    f = (rng.standard_normal(8) * 3).astype(np.float32)
    cases.append({"type": "F16", "type_id": 1, "bytes": f.astype(np.float16).view(np.uint8).tolist(), "values": f.astype(np.float16).astype(float).tolist()})
    cases.append({"type": "BF16", "type_id": 30, "bytes": gguf.quants.quantize(f.reshape(1, -1), T.BF16).reshape(-1).tolist(),
                  "values": gguf.quants.dequantize(gguf.quants.quantize(f.reshape(1, -1), T.BF16), T.BF16).reshape(-1).astype(float).tolist()})
    return cases

def main():
    tok = train_tokenizer(); tok.save(os.path.join(OUT, "tokenizer.json"))
    cfg = dict(M.TINY); cfg["vocab"] = tok.get_vocab_size()
    w_hf = M.random_weights(cfg, 2026); w = M.to_gguf_layout(w_hf, cfg)
    texts = ["Hello council", "The glass seat ranks B first.", "Numbers: 1, 22, 333, 2026!", "don't can't we'll it's they've",
             "two  spaces   three\ttab\nnewline\n\n", "  leading and trailing  ", "émigré naïve café", "数字 and 🙂 emoji",
             "<|im_start|>user\nWhich answer is best?<|im_end|>\n<|im_start|>assistant\n", "a<|im_end|>b", "", " ", "\n", "x² ½ ٣٤ Ⅷ 10x"]
    tokens = [{"text": s, "ids": tok.encode(s).ids, "decoded": tok.decode(tok.encode(s).ids, skip_special_tokens=False)} for s in texts]
    for t in tokens: assert t["decoded"] == t["text"], t
    json.dump({"vocab_size": cfg["vocab"], "special": {s: tok.token_to_id(s) for s in SPECIAL}, "cases": tokens},
              open(os.path.join(OUT, "tokens.json"), "w"), ensure_ascii=False, indent=1)
    prompt = tok.encode(texts[8]).ids
    described, forward = [], {"config": cfg, "ids": prompt, "note": "random weights; reference in float64",
                              "tolerance": {"logits_abs": 1e-4, "attention_abs": 1e-5, "norm_rel": 1e-5}, "files": {}}
    for kind in ("f32", "f16", "q8_0"):
        path = os.path.join(OUT, f"tiny-{kind}.gguf"); dec = write_gguf(path, w, cfg, tok, kind)
        described.append(describe(path)); forward["files"][os.path.basename(path)] = run_forward(dec, cfg, prompt, tok)
    hf = M.hf_forward(w_hf, cfg, prompt); gg = M.gguf_forward(w, cfg, prompt)
    forward["hf_layout_check"] = {"max_abs_difference": float(np.abs(hf - gg).max())}
    assert forward["hf_layout_check"]["max_abs_difference"] < 1e-9
    json.dump(described, open(os.path.join(OUT, "gguf.json"), "w"), indent=1, default=str)
    json.dump(forward, open(os.path.join(OUT, "forward.json"), "w"))
    json.dump(quant_vectors(np.random.default_rng(7)), open(os.path.join(OUT, "quants.json"), "w"))
    print("vocab", cfg["vocab"], "prompt tokens", len(prompt), "files", [d["file"] + f" {d['bytes']}" for d in described])
    for k, v in forward["files"].items(): print(k, "greedy", v["greedy"], repr(v["greedy_text"]), "lens", [x["ids"] for x in v["lens_last"]])

if __name__ == "__main__":
    main()
