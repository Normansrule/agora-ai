//! Talking to the glass seat: ChatML prompts, and generation that reports every step it takes.

use serde::Serialize;

use crate::model::{LayerTrace, Model, StepError, TraceLevel};
use crate::sample::{softmax, top_logits, Candidate, Sampler};
use crate::tokenizer::Tokenizer;

/// ChatML, the conversation format SmolLM2-Instruct was trained on, ending where the assistant's reply begins.
pub fn chatml(turns: &[(&str, &str)]) -> String {
    let mut s = String::new();
    for (role, content) in turns {
        s.push_str("<|im_start|>");
        s.push_str(role);
        s.push('\n');
        s.push_str(content);
        s.push_str("<|im_end|>\n");
    }
    s.push_str("<|im_start|>assistant\n");
    s
}

/// One generated token, with what the app draws for it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GenStep {
    pub pos: usize,
    pub token: u32,
    /// The token as text (spaces and line breaks made visible).
    pub shown: String,
    /// The text this step added to the reply (empty while a character is split across tokens).
    pub text: String,
    /// The chosen token's probability under the model's own distribution (temperature 1).
    pub prob: f32,
    /// The five most likely tokens, with their probabilities, before sampling.
    pub candidates: Vec<Candidate>,
    /// Each layer's trace at this step, when asked for.
    pub layers: Vec<LayerTrace>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Stop {
    EndToken,
    MaxTokens,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Generation {
    pub prompt_tokens: usize,
    pub ids: Vec<u32>,
    pub text: String,
    pub stop: Stop,
}

fn candidates(logits: &[f32], k: usize) -> Vec<Candidate> {
    let probs = softmax(logits, 1.0);
    top_logits(logits, k).into_iter().map(|(id, logit)| Candidate { id, logit, prob: probs[id as usize] }).collect()
}

/// Reads `prompt`, then writes up to `max_tokens` tokens, calling `on_step` for each. Stops at the end-of-turn token.
pub fn generate(
    model: &Model,
    tok: &Tokenizer,
    prompt: &str,
    max_tokens: usize,
    sampler: &mut Sampler,
    level: TraceLevel,
    on_step: &mut dyn FnMut(&GenStep),
) -> Result<Generation, StepError> {
    let ids = tok.encode(prompt);
    if ids.is_empty() {
        return Ok(Generation { prompt_tokens: 0, ids: Vec::new(), text: String::new(), stop: Stop::MaxTokens });
    }
    let stops: Vec<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|t| tok.token_to_id(t)).chain(tok.eos).collect();
    let mut s = model.session();
    let mut logits = Vec::new();
    let mut layers = Vec::new();
    for (i, &id) in ids.iter().enumerate() {
        let lv = if i + 1 == ids.len() { level } else { TraceLevel::Off };
        let st = s.step(id, lv)?;
        logits = st.logits;
        layers = st.layers;
    }
    let mut out: Vec<u32> = Vec::new();
    let mut said = String::new();
    let mut stop = Stop::MaxTokens;
    for _ in 0..max_tokens {
        let probs = softmax(&logits, 1.0);
        let (next, _) = sampler.pick(&logits);
        if stops.contains(&next) {
            stop = Stop::EndToken;
            break;
        }
        out.push(next);
        let all = tok.decode(&out);
        let text = if all.starts_with(&said) && !all.ends_with('\u{fffd}') { all[said.len()..].to_string() } else { String::new() };
        if !text.is_empty() {
            said = all;
        }
        on_step(&GenStep {
            pos: s.pos(),
            token: next,
            shown: tok.display(next),
            text,
            prob: probs[next as usize],
            candidates: candidates(&logits, 5),
            layers: std::mem::take(&mut layers),
        });
        let st = s.step(next, level)?;
        logits = st.logits;
        layers = st.layers;
    }
    Ok(Generation { prompt_tokens: ids.len(), text: tok.decode(&out), ids: out, stop })
}
