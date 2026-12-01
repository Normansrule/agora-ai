//! A word-level difference between two texts, for showing what the winner's revision changed.
//!
//! Words are compared without their trailing whitespace. `Same` pieces carry the new text's spelling of the
//! whitespace, so the `Same` and `Add` pieces, put together in order, give the new text exactly.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", content = "text", rename_all = "lowercase")]
pub enum DiffOp {
    Same(String),
    Add(String),
    Cut(String),
}

/// Above this many cells the comparison table would be too large; the diff becomes one cut and one addition.
const MAX_CELLS: usize = 4_000_000;

/// Splits text into words, each carrying the whitespace after it (leading whitespace is a piece of its own).
pub fn words(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut in_space = false;
    for (i, c) in s.char_indices() {
        let sp = c.is_whitespace();
        if !sp && in_space && i > start {
            out.push(&s[start..i]);
            start = i;
        }
        in_space = sp;
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

fn push(out: &mut Vec<DiffOp>, op: DiffOp) {
    if let Some(last) = out.last_mut() {
        match (last, &op) {
            (DiffOp::Same(a), DiffOp::Same(b)) | (DiffOp::Add(a), DiffOp::Add(b)) | (DiffOp::Cut(a), DiffOp::Cut(b)) => {
                a.push_str(b);
                return;
            }
            _ => {}
        }
    }
    out.push(op);
}

pub fn diff_words(old: &str, new: &str) -> Vec<DiffOp> {
    let (x, y) = (words(old), words(new));
    let (n, m) = (x.len(), y.len());
    let mut out = Vec::new();
    if (n + 1).saturating_mul(m + 1) > MAX_CELLS {
        if !old.is_empty() {
            out.push(DiffOp::Cut(old.to_string()));
        }
        if !new.is_empty() {
            out.push(DiffOp::Add(new.to_string()));
        }
        return out;
    }
    let w = m + 1;
    let mut t = vec![0u32; (n + 1) * w];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            t[i * w + j] = if x[i].trim_end() == y[j].trim_end() { t[(i + 1) * w + j + 1] + 1 } else { t[(i + 1) * w + j].max(t[i * w + j + 1]) };
        }
    }
    let (mut i, mut j) = (0, 0);
    while i < n && j < m {
        if x[i].trim_end() == y[j].trim_end() {
            push(&mut out, DiffOp::Same(y[j].to_string()));
            i += 1;
            j += 1;
        } else if t[(i + 1) * w + j] >= t[i * w + j + 1] {
            push(&mut out, DiffOp::Cut(x[i].to_string()));
            i += 1;
        } else {
            push(&mut out, DiffOp::Add(y[j].to_string()));
            j += 1;
        }
    }
    for s in &x[i..] {
        push(&mut out, DiffOp::Cut(s.to_string()));
    }
    for s in &y[j..] {
        push(&mut out, DiffOp::Add(s.to_string()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rebuild_new(d: &[DiffOp]) -> String {
        d.iter().filter_map(|o| match o { DiffOp::Same(s) | DiffOp::Add(s) => Some(s.as_str()), DiffOp::Cut(_) => None }).collect()
    }

    #[test]
    fn words_keep_every_character() {
        for s in ["", " ", "  a b", "one two\nthree\t four ", "émigré naïve"] {
            assert_eq!(words(s).concat(), s);
        }
        assert_eq!(words("  a b"), vec!["  ", "a ", "b"]);
    }

    #[test]
    fn the_new_text_can_be_rebuilt() {
        let old = "The sky turns red at sunset because light crosses more air.";
        let new = "The sky turns orange and red at sunset, because light crosses more air.";
        let d = diff_words(old, new);
        assert_eq!(rebuild_new(&d), new);
        assert!(d.iter().any(|o| matches!(o, DiffOp::Add(s) if s.contains("orange"))));
        assert!(d.iter().any(|o| matches!(o, DiffOp::Cut(s) if s.contains("sunset "))));
    }

    #[test]
    fn identical_texts_are_one_same_piece() {
        assert_eq!(diff_words("a b c", "a b c"), vec![DiffOp::Same("a b c".into())]);
        assert_eq!(diff_words("", "x"), vec![DiffOp::Add("x".into())]);
        assert_eq!(diff_words("x", ""), vec![DiffOp::Cut("x".into())]);
    }
}
