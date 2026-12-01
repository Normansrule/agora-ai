//! Reading what a member wrote: its ballot and its critique.
//!
//! Small models wrap their answers in chatter, so the reader is lenient: it takes the last JSON object that has
//! the field it wants (braces inside JSON strings do not count), and for ballots it also accepts a line such as
//! `RANKING: B, A`. A member's own letter, letters that are not on the ballot, and repeats are dropped.

use serde_json::Value;

/// A single letter, optionally written "Answer B", "B.", or "B)". Case does not matter.
pub fn letter_of(x: &Value, letters: &[String]) -> Option<String> {
    let s = x.as_str()?;
    letter_of_str(s, letters)
}

fn letter_of_str(s: &str, letters: &[String]) -> Option<String> {
    let mut s = s.trim();
    if s.to_ascii_lowercase().starts_with("answer") {
        let rest = &s[6..];
        if rest.starts_with(char::is_whitespace) {
            s = rest.trim_start();
        }
    }
    let mut chars = s.chars();
    let c = chars.next()?;
    if !c.is_ascii_alphabetic() {
        return None;
    }
    let tail: String = chars.collect();
    let tail = tail.trim();
    if !(tail.is_empty() || tail == "." || tail == ")") {
        return None;
    }
    let up = c.to_ascii_uppercase().to_string();
    letters.contains(&up).then_some(up)
}

/// Every balanced `{...}` in `text` that parses as a JSON object, the last one first.
pub fn json_objects_from_end(text: &str) -> Vec<serde_json::Map<String, Value>> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    for start in (0..b.len()).rev() {
        if b[start] != b'{' {
            continue;
        }
        let (mut depth, mut in_str, mut esc) = (0i64, false, false);
        let mut end = None;
        for (i, &c) in b.iter().enumerate().skip(start) {
            if in_str {
                if esc {
                    esc = false;
                } else if c == b'\\' {
                    esc = true;
                } else if c == b'"' {
                    in_str = false;
                }
            } else if c == b'"' {
                in_str = true;
            } else if c == b'{' {
                depth += 1;
            } else if c == b'}' {
                depth -= 1;
                if depth == 0 {
                    end = Some(i);
                    break;
                }
            }
        }
        let Some(end) = end else { continue };
        if let Ok(Value::Object(m)) = serde_json::from_str::<Value>(&text[start..=end]) {
            out.push(m);
        }
    }
    out
}

fn clean_ranking(items: impl Iterator<Item = Option<String>>, own: Option<&str>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for l in items.flatten() {
        if Some(l.as_str()) == own || out.contains(&l) {
            continue;
        }
        out.push(l);
    }
    out
}

/// The ranking in `text`, or `None` when nothing valid can be read.
pub fn parse_ballot(text: &str, letters: &[String], own: Option<&str>) -> Option<Vec<String>> {
    for obj in json_objects_from_end(text) {
        if let Some(Value::Array(items)) = obj.get("ranking") {
            let r = clean_ranking(items.iter().map(|x| letter_of(x, letters)), own);
            return (!r.is_empty()).then_some(r);
        }
    }
    let mut last: Option<&str> = None;
    for line in text.split('\n') {
        let t = line.trim_start();
        if t.len() >= 7 && t.is_char_boundary(7) && t[..7].eq_ignore_ascii_case("ranking") {
            let rest = t[7..].trim_start();
            // a ranking line needs at least one character after its colon, as the reference's pattern does
            if (rest.starts_with(':') || rest.starts_with('=')) && rest.len() > 1 {
                last = Some(&rest[1..]);
            }
        }
    }
    let line = last?;
    let toks = line
        .split(|c: char| c == ',' || c == '>' || c.is_whitespace())
        .filter(|t| !t.is_empty())
        .map(|t| letter_of_str(t, letters));
    let r = clean_ranking(toks, own);
    (!r.is_empty()).then_some(r)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StanceKind {
    Agree,
    Object,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Stance {
    pub letter: String,
    pub stance: StanceKind,
    pub point: String,
    pub quote: String,
}

fn stance_kind(v: Option<&Value>) -> Option<StanceKind> {
    let s = v?.as_str()?.trim().to_lowercase();
    match s.as_str() {
        "agree" | "agrees" | "support" => Some(StanceKind::Agree),
        "object" | "objects" | "disagree" | "disagrees" => Some(StanceKind::Object),
        _ => None,
    }
}

fn text_field(v: Option<&Value>) -> String {
    let s = match v {
        None => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
    };
    s.chars().take(500).collect()
}

/// The stances in a critique: one per answer, own and unknown letters dropped, stance words folded.
pub fn parse_critique(text: &str, letters: &[String], own: Option<&str>) -> Vec<Stance> {
    for obj in json_objects_from_end(text) {
        if let Some(Value::Array(items)) = obj.get("stances") {
            let mut out: Vec<Stance> = Vec::new();
            for s in items {
                let Value::Object(s) = s else { continue };
                let who = s.get("answer").or_else(|| s.get("letter"));
                let Some(l) = who.and_then(|x| letter_of(x, letters)) else { continue };
                let Some(kind) = stance_kind(s.get("stance")) else { continue };
                if Some(l.as_str()) == own || out.iter().any(|o| o.letter == l) {
                    continue;
                }
                out.push(Stance { letter: l, stance: kind, point: text_field(s.get("point")), quote: text_field(s.get("quote")) });
            }
            return out;
        }
    }
    Vec::new()
}
