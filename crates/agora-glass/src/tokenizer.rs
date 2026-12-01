//! Byte-level BPE, the tokenizer SmolLM2 and GPT-2 use, read from a GGUF file's `tokenizer.ggml.*` keys.
//!
//! Encoding runs in four steps, each one the app can show:
//! 1. split out special tokens such as `<|im_start|>` (they are never broken up);
//! 2. pre-tokenize: for the `smollm` pre-tokenizer every numeric character stands alone, then GPT-2's pattern splits
//!    words, numbers, punctuation, and runs of whitespace;
//! 3. write each piece's UTF-8 bytes as GPT-2's printable stand-in characters;
//! 4. merge adjacent symbols, always the pair with the best (lowest) merge rank, leftmost first, until none merges.
//!
//! `tests/vectors/glass/tokens.json` holds what Hugging Face's `tokenizers` produces for the same definition.

use std::collections::HashMap;

use regex::Regex;

use crate::gguf::{Gguf, GgufError, Value};

/// GGUF's token types.
pub const NORMAL: i32 = 1;
pub const UNKNOWN: i32 = 2;
pub const CONTROL: i32 = 3;
pub const USER_DEFINED: i32 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTokenizer {
    /// GPT-2's pattern only.
    Gpt2,
    /// Each numeric character on its own, then GPT-2's pattern (SmolLM and SmolLM2).
    SmolLm,
}

#[derive(Debug, Clone)]
pub struct Tokenizer {
    tokens: Vec<String>,
    types: Vec<i32>,
    vocab: HashMap<String, u32>,
    ranks: HashMap<(String, String), u32>,
    /// Special tokens, longest first so a longer one wins over a prefix of it.
    special: Vec<(String, u32)>,
    pre: PreTokenizer,
    split: Regex,
    byte_char: [char; 256],
    char_byte: HashMap<char, u8>,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
}

/// One piece of the pre-tokenized text and the tokens it became, for the tokenizer view.
#[derive(Debug, Clone, PartialEq)]
pub struct Piece {
    pub text: String,
    pub special: bool,
    pub ids: Vec<u32>,
}

/// GPT-2's map from bytes to printable characters: the printable Latin-1 bytes stand for themselves and the rest
/// are moved up past 255, in order.
fn bytes_to_chars() -> [char; 256] {
    let mut out = ['\0'; 256];
    let mut next = 256u32;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let c = if printable {
            b
        } else {
            next += 1;
            next - 1
        };
        out[b as usize] = char::from_u32(c).expect("all of these are valid scalar values");
    }
    out
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Self, GgufError> {
        let model = g.get("tokenizer.ggml.model").and_then(Value::as_str).unwrap_or("");
        if model != "gpt2" {
            return Err(GgufError::Unsupported(format!("tokenizer model {model:?} (only byte-level BPE, \"gpt2\", is)")));
        }
        let pre = match g.get("tokenizer.ggml.pre").and_then(Value::as_str).unwrap_or("default") {
            "smollm" => PreTokenizer::SmolLm,
            "gpt2" | "default" => PreTokenizer::Gpt2,
            other => return Err(GgufError::Unsupported(format!("pre-tokenizer {other:?}"))),
        };
        let strings = |key: &str| -> Result<Vec<String>, GgufError> {
            g.get(key)
                .and_then(Value::as_array)
                .ok_or_else(|| GgufError::Missing(key.to_string()))?
                .iter()
                .map(|v| v.as_str().map(str::to_string).ok_or_else(|| GgufError::Missing(key.to_string())))
                .collect()
        };
        let tokens = strings("tokenizer.ggml.tokens")?;
        let merges = strings("tokenizer.ggml.merges")?;
        let types: Vec<i32> = match g.get("tokenizer.ggml.token_type").and_then(Value::as_array) {
            Some(a) => a.iter().map(|v| v.as_i64().unwrap_or(NORMAL as i64) as i32).collect(),
            None => vec![NORMAL; tokens.len()],
        };
        let id = |key: &str| g.get(key).and_then(Value::as_u64).map(|v| v as u32);
        Self::new(tokens, types, &merges, pre, id("tokenizer.ggml.bos_token_id"), id("tokenizer.ggml.eos_token_id"))
    }

    pub fn new(tokens: Vec<String>, types: Vec<i32>, merges: &[String], pre: PreTokenizer, bos: Option<u32>, eos: Option<u32>) -> Result<Self, GgufError> {
        if types.len() != tokens.len() {
            return Err(GgufError::Shape("tokenizer.ggml.token_type".into()));
        }
        let vocab: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let mut ranks = HashMap::with_capacity(merges.len());
        for (r, m) in merges.iter().enumerate() {
            let (a, b) = m.split_once(' ').ok_or_else(|| GgufError::Unsupported(format!("merge {m:?}")))?;
            ranks.entry((a.to_string(), b.to_string())).or_insert(r as u32);
        }
        let mut special: Vec<(String, u32)> = Vec::new();
        for (i, (t, &ty)) in tokens.iter().zip(types.iter()).enumerate() {
            if (ty == CONTROL || ty == USER_DEFINED) && !t.is_empty() {
                special.push((t.clone(), i as u32));
            }
        }
        special.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        let split = Regex::new(r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+").expect("the pattern is fixed");
        let byte_char = bytes_to_chars();
        let char_byte = byte_char.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        Ok(Tokenizer { tokens, types, vocab, ranks, special, pre, split, byte_char, char_byte, bos, eos })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }
    pub fn token_to_id(&self, t: &str) -> Option<u32> {
        self.vocab.get(t).copied()
    }
    pub fn is_special(&self, id: u32) -> bool {
        matches!(self.types.get(id as usize), Some(&CONTROL) | Some(&USER_DEFINED))
    }

    /// Text to token ids.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.pieces(text).into_iter().flat_map(|p| p.ids).collect()
    }

    /// Text to pieces, each with its token ids, so the app can show how the text was cut.
    pub fn pieces(&self, text: &str) -> Vec<Piece> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            match self.next_special(rest) {
                Some((at, tok, id)) => {
                    self.plain(&rest[..at], &mut out);
                    out.push(Piece { text: tok.to_string(), special: true, ids: vec![id] });
                    rest = &rest[at + tok.len()..];
                }
                None => {
                    self.plain(rest, &mut out);
                    rest = "";
                }
            }
        }
        out
    }

    /// The earliest special token in `s`; at the same position the longest wins.
    fn next_special<'s>(&'s self, s: &str) -> Option<(usize, &'s str, u32)> {
        let mut best: Option<(usize, &str, u32)> = None;
        for (tok, id) in &self.special {
            if let Some(at) = s.find(tok.as_str()) {
                let better = match best {
                    None => true,
                    Some((b, bt, _)) => at < b || (at == b && tok.len() > bt.len()),
                };
                if better {
                    best = Some((at, tok.as_str(), *id));
                }
            }
        }
        best
    }

    fn plain(&self, s: &str, out: &mut Vec<Piece>) {
        if s.is_empty() {
            return;
        }
        let mut chunks: Vec<&str> = Vec::new();
        if self.pre == PreTokenizer::SmolLm {
            let mut start = 0;
            for (i, c) in s.char_indices() {
                if c.is_numeric() {
                    if start < i {
                        chunks.push(&s[start..i]);
                    }
                    chunks.push(&s[i..i + c.len_utf8()]);
                    start = i + c.len_utf8();
                }
            }
            if start < s.len() {
                chunks.push(&s[start..]);
            }
        } else {
            chunks.push(s);
        }
        for chunk in chunks {
            for word in self.gpt2_split(chunk) {
                out.push(Piece { text: word.to_string(), special: false, ids: self.bpe(word) });
            }
        }
    }

    /// GPT-2's pattern, whose `\s+(?!\S)` alternative the regex crate cannot express: a run of whitespace that is
    /// followed by something else gives up its last character to what follows.
    fn gpt2_split<'s>(&self, s: &'s str) -> Vec<&'s str> {
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < s.len() {
            let m = self.split.find(&s[pos..]).expect("every character matches some alternative");
            debug_assert_eq!(m.start(), 0);
            let mut end = pos + m.end();
            let piece = &s[pos..end];
            if piece.chars().all(char::is_whitespace) && end < s.len() {
                let n = piece.chars().count();
                if n > 1 {
                    let last = piece.chars().last().expect("not empty");
                    end -= last.len_utf8();
                }
            }
            out.push(&s[pos..end]);
            pos = end;
        }
        out
    }

    fn bpe(&self, word: &str) -> Vec<u32> {
        let mut syms: Vec<String> = word.bytes().map(|b| self.byte_char[b as usize].to_string()).collect();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&r) = self.ranks.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if best.is_none_or(|(br, _)| r < br) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", syms[i], syms[i + 1]);
            syms[i] = merged;
            syms.remove(i + 1);
        }
        let mut ids = Vec::with_capacity(syms.len());
        for s in syms {
            match self.vocab.get(&s) {
                Some(&id) => ids.push(id),
                // A symbol with no entry falls back to its single characters, each of which is in a byte-level vocab.
                None => ids.extend(s.chars().filter_map(|c| self.vocab.get(&c.to_string()).copied())),
            }
        }
        ids
    }

    /// Token ids to text. Special tokens are written as they are; bytes that are not valid UTF-8 become U+FFFD.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut out = String::new();
        let mut bytes = Vec::new();
        for &id in ids {
            let Some(tok) = self.tokens.get(id as usize) else { continue };
            if self.is_special(id) {
                out.push_str(&String::from_utf8_lossy(&bytes));
                bytes.clear();
                out.push_str(tok);
            } else {
                bytes.extend(tok.chars().filter_map(|c| self.char_byte.get(&c).copied()));
            }
        }
        out.push_str(&String::from_utf8_lossy(&bytes));
        out
    }

    /// How one token looks on screen: its text with spaces and line breaks made visible.
    pub fn display(&self, id: u32) -> String {
        if self.is_special(id) {
            return self.tokens.get(id as usize).cloned().unwrap_or_default();
        }
        let text = self.decode(&[id]);
        text.replace(' ', "\u{2423}").replace('\n', "\u{21b5}").replace('\t', "\u{21e5}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_map_is_a_bijection() {
        let m = bytes_to_chars();
        let mut seen = std::collections::HashSet::new();
        for c in m {
            assert!(seen.insert(c));
        }
        assert_eq!(m[b'A' as usize], 'A');
        assert_eq!(m[b' ' as usize], '\u{120}'); // the "G with a dot" that marks a leading space
        assert_eq!(m[b'\n' as usize], '\u{10a}');
    }
}
