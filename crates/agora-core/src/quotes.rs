//! Checking that a critic's quote is really in the answer it criticizes, before the quote is highlighted.
//!
//! Both texts are normalized the same way: curly quotes and dashes folded to their plain forms, ASCII letters
//! lower-cased, and every run of whitespace made one space. Positions are counted in Unicode characters of the
//! original answer, end exclusive.

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct QuoteMatch {
    pub found: bool,
    pub start: Option<usize>,
    pub end: Option<usize>,
}

fn fold(c: char) -> char {
    match c {
        '\u{2018}' | '\u{2019}' | '\u{201a}' | '\u{201b}' => '\'',
        '\u{201c}' | '\u{201d}' | '\u{201e}' | '\u{201f}' => '"',
        '\u{2010}'..='\u{2015}' | '\u{2212}' => '-',
        _ => c,
    }
}

/// The normalized characters and, for each, the index of the original character it came from.
fn normalize(s: &str) -> (Vec<char>, Vec<usize>) {
    let (mut out, mut idx) = (Vec::new(), Vec::new());
    let mut prev_space = false;
    for (i, ch) in s.chars().enumerate() {
        let c = fold(ch);
        if c.is_whitespace() {
            if prev_space || out.is_empty() {
                prev_space = true;
                continue;
            }
            out.push(' ');
            idx.push(i);
            prev_space = true;
            continue;
        }
        prev_space = false;
        out.push(c.to_ascii_lowercase());
        idx.push(i);
    }
    while out.last() == Some(&' ') {
        out.pop();
        idx.pop();
    }
    (out, idx)
}

pub fn find_quote(answer: &str, quote: &str) -> QuoteMatch {
    let none = QuoteMatch { found: false, start: None, end: None };
    let (a, amap) = normalize(answer);
    let (q, _) = normalize(quote);
    if q.is_empty() || q.len() > a.len() {
        return none;
    }
    for k in 0..=(a.len() - q.len()) {
        if a[k..k + q.len()] == q[..] {
            return QuoteMatch { found: true, start: Some(amap[k]), end: Some(amap[k + q.len() - 1] + 1) };
        }
    }
    none
}
