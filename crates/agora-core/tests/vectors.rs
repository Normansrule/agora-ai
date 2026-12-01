//! Holds agora-core to the vectors written by `reference/make_vectors.py` from the Python reference.

use std::collections::HashMap;

use agora_core::count::{borda, OwnOf};
use agora_core::*;
use serde_json::Value;

fn load(name: &str) -> Vec<Value> {
    let path = format!("{}/../../tests/vectors/{name}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let v: Value = serde_json::from_str(&text).unwrap();
    v["cases"].as_array().unwrap().clone()
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect()
}

#[test]
fn shuffle_matches_the_reference() {
    for c in load("shuffle.json") {
        let seed = c["seed"].as_u64().unwrap() as u32;
        if let Some(draws) = c.get("draws") {
            let mut r = Mulberry32::new(seed);
            for d in draws.as_array().unwrap() {
                // Exact equality is right here: every draw is an integer over 2^32, which a double holds exactly.
                // It needs serde_json's float_roundtrip feature (set in the workspace Cargo.toml); without it,
                // serde_json may read 0.9810509674716741 as the neighboring double 0.981050967471674.
                assert_eq!(r.next_f64(), d.as_f64().unwrap(), "seed {seed}");
            }
            let want: Vec<usize> = c["perm8"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(permute(8, seed), want, "seed {seed}");
        } else {
            let n = c["n"].as_u64().unwrap() as usize;
            let want: Vec<usize> = c["perm"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(permute(n, seed), want, "n {n} seed {seed}");
        }
    }
}

#[test]
fn ballots_match_the_reference() {
    let cases = load("ballots.json");
    assert!(cases.len() > 100);
    for c in cases {
        let letters = strings(&c["letters"]);
        let own = c["own"].as_str();
        let want = if c["ranking"].is_null() { None } else { Some(strings(&c["ranking"])) };
        assert_eq!(parse_ballot(c["text"].as_str().unwrap(), &letters, own), want, "{}", c["text"]);
    }
}

#[test]
fn critiques_match_the_reference() {
    for c in load("critiques.json") {
        let letters = strings(&c["letters"]);
        let want: Vec<Stance> = serde_json::from_value(c["stances"].clone()).unwrap();
        assert_eq!(parse_critique(c["text"].as_str().unwrap(), &letters, c["own"].as_str()), want, "{}", c["text"]);
    }
}

#[test]
fn quotes_match_the_reference() {
    for c in load("quotes.json") {
        let got = find_quote(c["answer"].as_str().unwrap(), c["quote"].as_str().unwrap());
        let want = QuoteMatch {
            found: c["found"].as_bool().unwrap(),
            start: c["start"].as_u64().map(|x| x as usize),
            end: c["end"].as_u64().map(|x| x as usize),
        };
        assert_eq!(got, want, "{:?} in {:?}", c["quote"], c["answer"]);
    }
}

#[test]
fn counting_matches_the_reference() {
    let cases = load("count.json");
    assert!(cases.len() > 200);
    for (k, c) in cases.iter().enumerate() {
        let letters = strings(&c["letters"]);
        let own_of: OwnOf = c["own_of"].as_object().unwrap().iter().map(|(s, l)| (s.clone(), l.as_str().map(String::from))).collect();
        let ballots: Vec<Ballot> = serde_json::from_value(c["ballots"].clone()).unwrap();
        let critiques: HashMap<String, Vec<Stance>> = serde_json::from_value(c["critiques"].clone()).unwrap();
        let t = tally(&ballots, &letters, &own_of);
        let (points, firsts) = borda(&ballots, &letters, &own_of);
        assert_eq!(serde_json::to_value(&t.points).unwrap(), c["points"], "case {k} points");
        assert_eq!(points, t.points);
        assert_eq!(serde_json::to_value(&firsts).unwrap(), c["firsts"], "case {k} firsts");
        assert_eq!(t.order, strings(&c["order"]), "case {k} order");
        assert_eq!(t.winner.as_deref(), c["winner"].as_str(), "case {k} winner");
        assert_eq!(t.tied, strings(&c["tied"]), "case {k} tied");
        let flags: Vec<Flag> = serde_json::from_value(c["flags"].clone()).unwrap();
        assert_eq!(vote_flags(&ballots, &critiques, &own_of), flags, "case {k} flags");
    }
}
