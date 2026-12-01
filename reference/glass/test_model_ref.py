"""Checks the reference itself: python3 reference/glass/test_model_ref.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import model_ref as M

cfg = dict(M.TINY); cfg["vocab"] = 300
w = M.random_weights(cfg, 1); ids = [1, 5, 9, 200, 17, 3, 250, 42]
hf = M.hf_forward(w, cfg, ids)
gg = M.gguf_forward(M.to_gguf_layout(w, cfg), cfg, ids)
assert np.abs(hf - gg).max() < 1e-9, "the converter's permutation and the paired rotation should cancel"
wrong = M.forward(w, cfg, ids, M.rope_pairs)
assert np.abs(hf - wrong).max() > 1e-2, "without the permutation the two conventions must disagree"
# causal: a later token cannot change an earlier position's logits
a = M.gguf_forward(M.to_gguf_layout(w, cfg), cfg, ids[:5]); assert np.abs(a - gg[:5]).max() < 1e-12
# attention rows are probabilities
tr = []; M.gguf_forward(M.to_gguf_layout(w, cfg), cfg, ids, tr)
for pos, layers in enumerate(tr):
    for layer in layers:
        for row in layer["attn"]: assert len(row) == pos + 1 and abs(sum(row) - 1) < 1e-12
print("model_ref: 4 checks passed")
