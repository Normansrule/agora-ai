"""make_vectors.py: writes tests/vectors/{shuffle,ballots,critiques,quotes,count}.json from vote_ref.py.
Hand-written cases carry the expected answer worked out by hand; the script checks the reference against them
before writing, so a wrong reference cannot write wrong vectors. Random cases widen the net."""
import json, os, random, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import vote_ref as V
OUT = os.path.join(HERE, "..", "tests", "vectors"); os.makedirs(OUT, exist_ok=True)
def w(name, obj): json.dump(obj, open(os.path.join(OUT, name), "w"), indent=1, ensure_ascii=False); print("wrote", name, len(obj["cases"]))

# shuffle: the Python generator must equal the published JavaScript one, draw for draw
js = json.loads(subprocess.check_output(["node", os.path.join(HERE, "mulberry32.mjs"), "dump"]))
cases = []
for c in js:
    r = V.mulberry32(c["seed"]); draws = [r() for _ in range(6)]
    assert draws == c["draws"], ("mulberry32 differs from the JavaScript form", c["seed"])
    assert V.permute(8, c["seed"]) == c["perm8"]
    cases.append({"seed": c["seed"], "draws": draws, "perm8": c["perm8"]})
for n in range(1, 9):
    for seed in (7, 99, 2026):
        cases.append({"seed": seed, "n": n, "perm": V.permute(n, seed)})
w("shuffle.json", {"about": "mulberry32 draws and Fisher-Yates permutations (from the end); checked against the published JavaScript form", "cases": cases})

# ballots
L3 = ["A", "B", "C"]; L5 = ["A", "B", "C", "D", "E"]
hand = [
 ('{"ranking":["C","A"]}', L3, "B", ["C", "A"]),
 ('Here is my vote.\n{"ranking": ["B", "A", "C"], "why": "B is clearest"}', L3, "B", ["A", "C"]),
 ('{"ranking":["a","answer c"]}', L3, "B", ["A", "C"]),
 ('{"ranking":["Z","C","C","A"]}', L3, "B", ["C", "A"]),
 ('{"ranking":["B"]}', L3, "B", None),
 ('I like C best, then A', L3, "B", None),
 ('RANKING: c, a', L3, "B", ["C", "A"]),
 ('ranking = D > A > E', L5, "B", ["D", "A", "E"]),
 ('Ranking: A, C\nOn reflection:\nRANKING: C, A', L3, "B", ["C", "A"]),
 ('{"ranking":["A"]} and then {"note":"{not json"} {"ranking":["C"]}', L3, "B", ["C"]),
 ('{"why":"a } brace in a string", "ranking":["C","A"]}', L3, "B", ["C", "A"]),
 ('garbage {{{ ]]]', L3, "B", None),
 ('', L3, "B", None),
 ('{"ranking": "C, A"}', L3, "B", None),
]
cases = []
for text, letters, own, want in hand:
    got = V.parse_ballot(text, letters, own); assert got == want, (text, got, want)
    cases.append({"text": text, "letters": letters, "own": own, "ranking": got, "hand": True})
rnd = random.Random(29)
for _ in range(150):
    letters = L5[:rnd.randint(2, 5)]; own = rnd.choice(letters + [None])
    items = [rnd.choice(letters + ["Z", "answer " + rnd.choice(letters).lower(), " " + rnd.choice(letters) + ".", 3]) for _ in range(rnd.randint(0, 6))]
    style = rnd.random()
    if style < 0.5: text = "Thoughts first.\n" + json.dumps({"ranking": items, "why": "x"})
    elif style < 0.8: text = "RANKING: " + ", ".join(str(i) for i in items)
    else: text = "no ballot here " + str(items)
    cases.append({"text": text, "letters": letters, "own": own, "ranking": V.parse_ballot(text, letters, own)})
w("ballots.json", {"about": "parse_ballot(text, letters, own): the last JSON block with a ranking, else the last RANKING line; own letter, unknown letters, and repeats dropped; null if nothing valid", "cases": cases})

# critiques
hand = [
 ('{"stances":[{"answer":"A","stance":"agree","point":"clear","quote":"the sky"},{"answer":"C","stance":"disagree","point":"wrong year","quote":"in 1999"}]}', L3, "B",
  [{"letter": "A", "stance": "agree", "point": "clear", "quote": "the sky"}, {"letter": "C", "stance": "object", "point": "wrong year", "quote": "in 1999"}]),
 ('{"stances":[{"answer":"B","stance":"agree"},{"answer":"A","stance":"maybe"}]}', L3, "B", []),
 ('no json', L3, "B", []),
]
cases = []
for text, letters, own, want in hand:
    got = V.parse_critique(text, letters, own); assert got == want, (text, got, want)
    cases.append({"text": text, "letters": letters, "own": own, "stances": got, "hand": True})
w("critiques.json", {"about": "parse_critique(text, letters, own): the last JSON block with stances; stance words folded to agree/object; own and unknown letters dropped", "cases": cases})

# quotes
hand = [
 ("The sky is “blue”.", 'sky is "blue"', {"found": True, "start": 4, "end": 17}),
 ("Water boils at 100 °C at sea level.", "boils at 100 °C", {"found": True, "start": 6, "end": 21}),
 ("Line one.\n\n   Line   two.", "one. line two", {"found": True, "start": 5, "end": 24}),
 ("Rome — the capital.", "Rome - the capital", {"found": True, "start": 0, "end": 18}),
 ("Nothing here.", "something else", {"found": False, "start": None, "end": None}),
 ("Anything.", "   ", {"found": False, "start": None, "end": None}),
 ("Café au lait \U0001F375 is good.", "au lait \U0001F375", {"found": True, "start": 5, "end": 14}),
]
cases = []
for a, q, want in hand:
    got = V.find_quote(a, q); assert got == want, (a, q, got, want)
    cases.append({"answer": a, "quote": q, **got, "hand": True})
w("quotes.json", {"about": "find_quote(answer, quote): curly quotes and dashes folded, ASCII letters lower-cased, whitespace runs collapsed; start and end (exclusive) count Unicode characters of the original answer", "cases": cases})

# counting
def case(ballots, letters, own_of, critiques=None):
    t = V.tally(ballots, letters, own_of)
    return {"letters": letters, "own_of": own_of, "ballots": ballots, "critiques": critiques or {}, **t, "flags": V.vote_flags(ballots, critiques or {}, own_of)}
cases = []
c = case([{"seat": "s1", "ranking": ["B", "C"]}, {"seat": "s2", "ranking": ["A", "C"]}, {"seat": "s3", "ranking": ["A", "B"]}], L3, {"s1": "A", "s2": "B", "s3": "C"})
# s1 and s2 each put the other first, which the flags must say
# By hand: A gets 2 (s2) + 2 (s3) = 4; B gets 2 (s1) + 1 (s3) = 3; C gets 1 (s1) + 1 (s2) = 2.
assert c["points"] == {"A": 4, "B": 3, "C": 2} and c["winner"] == "A" and c["flags"] == [{"kind": "mutual-first", "seats": ["s1", "s2"], "letters": ["A", "B"]}], c; c["hand"] = True; cases.append(c)
# a two-way tie on points settled head to head. s4 and s5 are judge seats with no answer of their own.
# By hand: B gets 2 (s1) + 2 (s3) + 1 (s4) + 2 (s5) = 7; C gets 2 (s2) + 2 (s4) + 3 (s5) = 7; A gets 3 (s4) + 1 (s5) = 4.
# Head to head, only s1, s4, s5 may weigh B against C: s1 puts B above the unranked C, s4 and s5 put C above B, so C wins 2-1.
c = case([{"seat": "s1", "ranking": ["B"]}, {"seat": "s2", "ranking": ["C"]}, {"seat": "s3", "ranking": ["B"]}, {"seat": "s4", "ranking": ["A", "C", "B"]}, {"seat": "s5", "ranking": ["C", "B", "A"]}],
         L3, {"s1": "A", "s2": "B", "s3": "C", "s4": None, "s5": None})
assert c["points"] == {"A": 4, "B": 7, "C": 7} and c["winner"] == "C" and c["tied"] == [] and c["order"][0] == "C", c; c["hand"] = True; cases.append(c)
# a tie nobody can separate
c = case([{"seat": "s1", "ranking": ["B"]}, {"seat": "s2", "ranking": ["A"]}], ["A", "B"], {"s1": "A", "s2": "B"})
# each voter may rank one answer, so first place earns 1; neither may weigh A against B (each owns one)
assert c["points"] == {"A": 1, "B": 1} and c["winner"] is None and c["tied"] == ["A", "B"], c; c["hand"] = True; cases.append(c)
# vote trading and a ballot that contradicts its own critique; an abstention counts for nothing
c = case([{"seat": "s1", "ranking": ["B", "C"]}, {"seat": "s2", "ranking": ["A", "C"]}, {"seat": "s3", "abstained": True}], L3, {"s1": "A", "s2": "B", "s3": "C"},
         {"s1": [{"letter": "B", "stance": "object", "point": "", "quote": ""}]})
assert {"kind": "mutual-first", "seats": ["s1", "s2"], "letters": ["A", "B"]} in c["flags"] and {"kind": "against-critique", "seats": ["s1"], "letters": ["B"]} in c["flags"], c
assert c["firsts"] == {"A": 1, "B": 1, "C": 0}; c["hand"] = True; cases.append(c)
for k in range(200):
    n = rnd.randint(2, 6); letters = [chr(65 + i) for i in range(n)]; seats = ["s%d" % (i + 1) for i in range(n)]
    perm = V.permute(n, k); own_of = {seats[i]: letters[perm[i]] for i in range(n)}
    ballots, crit = [], {}
    for s in seats:
        if rnd.random() < 0.15: ballots.append({"seat": s, "abstained": True}); continue
        pool = [L for L in letters if L != own_of[s]]; rnd.shuffle(pool)
        ballots.append({"seat": s, "ranking": pool[:rnd.randint(1, len(pool))]})
        crit[s] = [{"letter": L, "stance": rnd.choice(["agree", "object"]), "point": "", "quote": ""} for L in pool]
    cases.append(case(ballots, letters, own_of, crit))
w("count.json", {"about": "tally (Borda, first of m earns m, last 1, unranked 0; ties by head-to-head wins within the tied group; still tied -> winner null, tied listed) and vote_flags", "cases": cases})
