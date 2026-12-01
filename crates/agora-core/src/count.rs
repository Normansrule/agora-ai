//! Counting the vote, and the two flags that make vote trading visible.
//!
//! Borda count: on a ballot that may rank m answers (every answer but the voter's own), first place earns m
//! points, the next m - 1, down to 1; an answer left off the ballot earns 0. Ties on points are settled by
//! head-to-head wins within the tied group; if that still ties, there is no single winner and the verdict
//! merges the tied answers. Flags are shown to the reader and never change the result.

use std::collections::{BTreeMap, HashMap};

use crate::ballot::{Stance, StanceKind};

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Ballot {
    pub seat: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ranking: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub abstained: bool,
}

impl Ballot {
    fn ranked(&self) -> Option<&[String]> {
        match &self.ranking {
            Some(r) if !self.abstained && !r.is_empty() => Some(r),
            _ => None,
        }
    }
}

/// seat -> the letter of that seat's own answer (None for a seat with no answer of its own).
pub type OwnOf = HashMap<String, Option<String>>;

fn own<'a>(own_of: &'a OwnOf, seat: &str) -> Option<&'a str> {
    own_of.get(seat).and_then(|o| o.as_deref())
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Tally {
    pub points: BTreeMap<String, i64>,
    pub firsts: BTreeMap<String, i64>,
    pub order: Vec<String>,
    pub winner: Option<String>,
    pub tied: Vec<String>,
}

pub fn borda(ballots: &[Ballot], letters: &[String], own_of: &OwnOf) -> (BTreeMap<String, i64>, BTreeMap<String, i64>) {
    let mut pts: BTreeMap<String, i64> = letters.iter().map(|l| (l.clone(), 0)).collect();
    let mut firsts = pts.clone();
    for b in ballots {
        let Some(r) = b.ranked() else { continue };
        let mine = own(own_of, &b.seat);
        let m = letters.iter().filter(|l| Some(l.as_str()) != mine).count() as i64;
        for (i, l) in r.iter().enumerate() {
            *pts.entry(l.clone()).or_insert(0) += m - i as i64;
        }
        *firsts.entry(r[0].clone()).or_insert(0) += 1;
    }
    (pts, firsts)
}

/// +1 if more eligible voters put `a` above `b`, -1 if more put `b` above `a`, 0 if even. A voter who wrote `a`
/// or `b` does not weigh in. A ranked letter beats an unranked one.
pub fn head_to_head(ballots: &[Ballot], own_of: &OwnOf, a: &str, b: &str) -> i32 {
    let (mut na, mut nb) = (0, 0);
    for bal in ballots {
        let Some(r) = bal.ranked() else { continue };
        let mine = own(own_of, &bal.seat);
        if mine == Some(a) || mine == Some(b) {
            continue;
        }
        let ia = r.iter().position(|x| x == a);
        let ib = r.iter().position(|x| x == b);
        match (ia, ib) {
            (None, None) => {}
            (Some(_), None) => na += 1,
            (Some(x), Some(y)) if x < y => na += 1,
            _ => nb += 1,
        }
    }
    (na > nb) as i32 - (na < nb) as i32
}

pub fn tally(ballots: &[Ballot], letters: &[String], own_of: &OwnOf) -> Tally {
    let (points, firsts) = borda(ballots, letters, own_of);
    let mut order: Vec<String> = letters.to_vec();
    order.sort_by(|x, y| points[y].cmp(&points[x]).then_with(|| x.cmp(y)));
    let (mut winner, mut tied) = (None, Vec::new());
    if let Some(lead) = order.first() {
        let best = points[lead];
        let top: Vec<&String> = letters.iter().filter(|l| points[*l] == best).collect();
        if top.len() == 1 {
            winner = Some(top[0].clone());
        } else {
            let score: Vec<usize> = top
                .iter()
                .map(|l| top.iter().filter(|m| *m != l && head_to_head(ballots, own_of, l, m) > 0).count())
                .collect();
            let hi = *score.iter().max().unwrap_or(&0);
            let mut lead: Vec<String> = top.iter().zip(&score).filter(|(_, s)| **s == hi).map(|(l, _)| (*l).clone()).collect();
            if lead.len() == 1 {
                winner = lead.pop();
            } else {
                lead.sort();
                tied = lead;
            }
        }
    }
    if let Some(w) = &winner {
        order.retain(|l| l != w);
        order.insert(0, w.clone());
    }
    Tally { points, firsts, order, winner, tied }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FlagKind {
    MutualFirst,
    AgainstCritique,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Flag {
    pub kind: FlagKind,
    pub seats: Vec<String>,
    pub letters: Vec<String>,
}

/// Mutual first places (two voters each put the other's answer first), then ballots that put first an answer
/// their own critique objected to.
pub fn vote_flags(ballots: &[Ballot], critiques: &HashMap<String, Vec<Stance>>, own_of: &OwnOf) -> Vec<Flag> {
    let first: BTreeMap<&str, &str> = ballots.iter().filter_map(|b| b.ranked().map(|r| (b.seat.as_str(), r[0].as_str()))).collect();
    let seats: Vec<&str> = first.keys().copied().collect();
    let mut flags = Vec::new();
    for (i, s) in seats.iter().enumerate() {
        for t in &seats[i + 1..] {
            if let (Some(os), Some(ot)) = (own(own_of, s), own(own_of, t)) {
                if first[s] == ot && first[t] == os {
                    flags.push(Flag { kind: FlagKind::MutualFirst, seats: vec![s.to_string(), t.to_string()], letters: vec![os.to_string(), ot.to_string()] });
                }
            }
        }
    }
    for s in &seats {
        for st in critiques.get(*s).map(Vec::as_slice).unwrap_or(&[]) {
            if st.letter == first[s] && st.stance == StanceKind::Object {
                flags.push(Flag { kind: FlagKind::AgainstCritique, seats: vec![s.to_string()], letters: vec![first[s].to_string()] });
            }
        }
    }
    flags
}
