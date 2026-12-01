"""vote_ref.py: the reference for Agora AI's vote, written from the design and independent of the Rust code.

The Rust crate `agora-core` must give exactly these results; `make_vectors.py` writes them to tests/vectors/ for it.
Everything here is plain Python with no dependencies, so the rules can be read in one sitting.
"""
import json, re

# ---- the seeded shuffle: mulberry32, then Fisher-Yates from the end -----------------------------------------
def mulberry32(seed):
    a = seed & 0xFFFFFFFF
    def nxt():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = a
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t = (t ^ ((t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0
    return nxt

def permute(n, seed):
    r = mulberry32(seed); p = list(range(n))
    for i in range(n - 1, 0, -1):
        j = int(r() * (i + 1)); p[i], p[j] = p[j], p[i]
    return p

# ---- reading a ballot -----------------------------------------------------------------------------------------
LETTER = re.compile(r"^\s*(?:answer\s+)?([A-Za-z])\s*[.)]?\s*$", re.I)

def letter_of(x, letters):
    if not isinstance(x, str): return None
    m = LETTER.match(x)
    if not m: return None
    L = m.group(1).upper()
    return L if L in letters else None

def json_blocks_from_end(text):
    """Every balanced {...} that parses as a JSON object, last first. Braces inside JSON strings do not count."""
    out = []
    for start in range(len(text) - 1, -1, -1):
        if text[start] != "{": continue
        depth, i, in_str, esc = 0, start, False, False
        while i < len(text):
            c = text[i]
            if in_str:
                if esc: esc = False
                elif c == "\\": esc = True
                elif c == '"': in_str = False
            else:
                if c == '"': in_str = True
                elif c == "{": depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0: break
            i += 1
        if depth != 0 or i >= len(text): continue
        try: obj = json.loads(text[start:i + 1])
        except ValueError: continue
        if isinstance(obj, dict): out.append(obj)
    return out

def clean_ranking(items, letters, own):
    seen, out = set(), []
    for x in items:
        L = letter_of(x, letters)
        if L is None or L == own or L in seen: continue
        seen.add(L); out.append(L)
    return out

RANK_LINE = re.compile(r"(?im)^\s*ranking\s*[:=]\s*(.+?)\s*$")

def parse_ballot(text, letters, own):
    """{"ranking": [...]} in the last JSON block that has one, else the last 'RANKING: B, A' line. None if nothing valid."""
    for obj in json_blocks_from_end(text):
        if isinstance(obj.get("ranking"), list):
            r = clean_ranking(obj["ranking"], letters, own)
            return r if r else None
    lines = RANK_LINE.findall(text)
    if lines:
        toks = [t for t in re.split(r"[,>\s]+", lines[-1]) if t]
        r = clean_ranking(toks, letters, own)
        return r if r else None
    return None

STANCE = {"agree": "agree", "agrees": "agree", "support": "agree", "object": "object", "objects": "object", "disagree": "object", "disagrees": "object"}

def parse_critique(text, letters, own):
    """{"stances": [{"answer": "A", "stance": "agree|object", "point": "...", "quote": "..."}]} in the last JSON block that has one."""
    for obj in json_blocks_from_end(text):
        if isinstance(obj.get("stances"), list):
            out, seen = [], set()
            for s in obj["stances"]:
                if not isinstance(s, dict): continue
                L = letter_of(s.get("answer", s.get("letter")), letters)
                st = STANCE.get(str(s.get("stance", "")).strip().lower())
                if L is None or L == own or L in seen or st is None: continue
                seen.add(L)
                out.append({"letter": L, "stance": st, "point": str(s.get("point", ""))[:500], "quote": str(s.get("quote", ""))[:500]})
            return out
    return []

# ---- checking a quote --------------------------------------------------------------------------------------
FOLD = {"‘": "'", "’": "'", "‚": "'", "‛": "'", "“": '"', "”": '"', "„": '"', "‟": '"',
        "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-", "−": "-"}

def normalize_with_map(s):
    """Fold quotes and dashes, lower-case ASCII letters only, and collapse each run of whitespace to one space.
    Returns the normalized string and, for each of its characters, the index of the original character it came from."""
    out, idx, prev_space = [], [], False
    for i, ch in enumerate(s):
        c = FOLD.get(ch, ch)
        if c.isspace():
            if prev_space or not out: prev_space = True; continue
            out.append(" "); idx.append(i); prev_space = True; continue
        prev_space = False
        out.append(c.lower() if "A" <= c <= "Z" else c); idx.append(i)
    while out and out[-1] == " ": out.pop(); idx.pop()
    return "".join(out), idx

def find_quote(answer, quote):
    """Where the quote sits in the answer, in characters of the original answer (end exclusive), or found=False."""
    a, amap = normalize_with_map(answer); q, _ = normalize_with_map(quote)
    if not q: return {"found": False, "start": None, "end": None}
    k = a.find(q)
    if k < 0: return {"found": False, "start": None, "end": None}
    return {"found": True, "start": amap[k], "end": amap[k + len(q) - 1] + 1}

# ---- counting ------------------------------------------------------------------------------------------------
def borda(ballots, letters, own_of):
    """ballots: [{"seat", "ranking" or "abstained"}]; own_of: seat -> its answer's letter (or None).
    On a ballot that may rank m letters (all but the voter's own), place i (from 0) earns m - i points, so the first
    earns m and the last possible place 1; an unranked letter earns 0. (Plain Borda gives the last place 0, which with only
    two answers gives every answer 0 points; this form keeps "ranked last" above "not ranked" and works for two."""
    pts = {L: 0 for L in letters}; firsts = {L: 0 for L in letters}
    for b in ballots:
        r = b.get("ranking")
        if b.get("abstained") or not r: continue
        m = len([L for L in letters if L != own_of.get(b["seat"])])
        for i, L in enumerate(r):
            pts[L] += m - i
        firsts[r[0]] += 1
    return pts, firsts

def head_to_head(ballots, own_of, a, b):
    """+1 if more eligible voters put a above b, -1 if more put b above a, 0 if even. A ranked letter beats an unranked one."""
    na = nb = 0
    for bal in ballots:
        r = bal.get("ranking")
        if bal.get("abstained") or not r: continue
        own = own_of.get(bal["seat"])
        if own in (a, b): continue
        ia = r.index(a) if a in r else None; ib = r.index(b) if b in r else None
        if ia is None and ib is None: continue
        if ib is None or (ia is not None and ia < ib): na += 1
        else: nb += 1
    return (na > nb) - (na < nb)

def tally(ballots, letters, own_of):
    pts, firsts = borda(ballots, letters, own_of)
    order = sorted(letters, key=lambda L: (-pts[L], L))
    top = [L for L in letters if pts[L] == pts[order[0]]] if letters else []
    winner, tied = None, []
    if len(top) == 1: winner = top[0]
    else:
        score = {L: sum(1 for M in top if M != L and head_to_head(ballots, own_of, L, M) > 0) for L in top}
        best = max(score.values()); lead = [L for L in top if score[L] == best]
        if len(lead) == 1: winner = lead[0]
        else: tied = sorted(lead)
    if winner: order = [winner] + [L for L in order if L != winner]
    return {"points": pts, "firsts": firsts, "order": order, "winner": winner, "tied": tied}

def vote_flags(ballots, critiques, own_of):
    """mutual-first: two voters each put the other's answer first. against-critique: a voter put first an answer its own critique objected to."""
    first = {b["seat"]: b["ranking"][0] for b in ballots if not b.get("abstained") and b.get("ranking")}
    seat_of = {L: s for s, L in own_of.items() if L}
    flags = []
    seats = sorted(first)
    for i, s in enumerate(seats):
        for t in seats[i + 1:]:
            if own_of.get(t) and own_of.get(s) and first[s] == own_of[t] and first[t] == own_of[s]:
                flags.append({"kind": "mutual-first", "seats": [s, t], "letters": [own_of[s], own_of[t]]})
    for s in seats:
        for st in critiques.get(s, []):
            if st["letter"] == first[s] and st["stance"] == "object":
                flags.append({"kind": "against-critique", "seats": [s], "letters": [first[s]]})
    return flags
