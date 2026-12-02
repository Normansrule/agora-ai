# Reference code and test answers

Agora AI's Rust code is checked against answers written by independent code in this folder, not against itself.

| Folder | What it checks | Writes |
|---|---|---|
| `vote_ref.py`, `make_vectors.py` | the shuffle, reading ballots and critiques, checking quotes, counting the vote (`agora-core`) | `tests/vectors/*.json` |
| `mulberry32.mjs` | the shuffle's random numbers, in the published JavaScript form | used by `make_vectors.py` |
| `glass/model_ref.py` | the glass seat's forward pass, in NumPy, in both weight layouts | used by `make_glass_vectors.py` |
| `glass/make_glass_vectors.py` | GGUF reading, number formats, the tokenizer, and the forward pass (`agora-glass`) | `tests/vectors/glass/` |

To regenerate (Python 3.10 or later, with `numpy`, `gguf==0.17.1`, and `tokenizers==0.23.3`):

```sh
python3 reference/make_vectors.py
python3 reference/glass/test_model_ref.py
python3 reference/glass/make_glass_vectors.py
```

The scripts are deterministic. On another processor the last bits of some NumPy results can differ, so CI checks a
fresh run with `reference/compare_vectors.py`, which allows real numbers to differ by one part in 10^9 and nothing else. The test models in
`tests/vectors/glass/` have random weights; no number in them comes from a real model.
