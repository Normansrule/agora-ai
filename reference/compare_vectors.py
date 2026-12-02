"""compare_vectors.py OLD NEW: do the regenerated vectors (NEW) match the committed ones (OLD)?

Text, integers, and booleans must match exactly and binary files byte for byte. Real numbers must match to one part
in 10^9: NumPy's sums run in a different order on different processors, so the last bits of a float64 can differ
between the machine that wrote the vectors and the one checking them, while the Rust tests (whose tolerances are
1e-4 and wider) are unaffected. Prints the first differences and exits 1 if there are any.
"""
import json, math, os, sys

def walk(a, b, path, out):
    if len(out) >= 20:
        return
    if isinstance(a, bool) or isinstance(b, bool):
        if a is not b:
            out.append(f"{path}: {a!r} then {b!r}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            if a != b:
                out.append(f"{path}: {a} then {b}")
        elif not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12):
            out.append(f"{path}: {a!r} then {b!r}")
    elif isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}.{k}: only in {'the new' if k in b else 'the committed'} vectors")
            else:
                walk(a[k], b[k], f"{path}.{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: {len(a)} items then {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}[{i}]", out)
    elif a != b:
        out.append(f"{path}: {a!r} then {b!r}")

def main(old, new):
    out = []
    names = set()
    for base in (old, new):
        for root, _, files in os.walk(base):
            for f in files:
                names.add(os.path.relpath(os.path.join(root, f), base))
    for rel in sorted(names):
        p, q = os.path.join(old, rel), os.path.join(new, rel)
        if not os.path.exists(p) or not os.path.exists(q):
            out.append(f"{rel}: only in {'the new' if os.path.exists(q) else 'the committed'} vectors")
        elif rel.endswith(".json"):
            walk(json.load(open(p, encoding="utf-8")), json.load(open(q, encoding="utf-8")), rel, out)
        elif open(p, "rb").read() != open(q, "rb").read():
            out.append(f"{rel}: the bytes differ")
    for line in out[:20]:
        print(line)
    print(f"{len(names)} files compared: " + ("they match" if not out else f"{len(out)}{'+' if len(out) >= 20 else ''} differences"))
    return 1 if out else 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
