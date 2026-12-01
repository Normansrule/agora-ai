//! A model's shape, for the architecture view: the stack of layers, what each holds, and how big it is.
//!
//! GGUF metadata and Ollama's `/api/show` (`model_info`, plus `tensors` when asked for verbose output) use the same
//! key names, `<architecture>.<field>`, so one reader serves both: [`Skeleton::from_gguf`] for the glass seat and
//! [`Skeleton::from_keys`] for any seat Ollama serves.

use serde::Serialize;

use crate::gguf::{Gguf, Value};
use crate::quant;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TensorRow {
    pub name: String,
    pub shape: Vec<u64>,
    pub kind: String,
    pub layer: Option<usize>,
    pub role: &'static str,
    pub parameters: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Skeleton {
    pub architecture: String,
    pub name: Option<String>,
    pub layers: Option<u64>,
    pub width: Option<u64>,
    pub heads: Option<u64>,
    pub kv_heads: Option<u64>,
    pub head_dim: Option<u64>,
    pub ffn: Option<u64>,
    pub vocab: Option<u64>,
    pub context: Option<u64>,
    pub rope_base: Option<f64>,
    /// Mixture-of-experts models: experts per layer, and how many each token uses.
    pub experts: Option<u64>,
    pub experts_used: Option<u64>,
    /// Summed from the tensors when they are known.
    pub parameters: Option<u64>,
    pub tensors: Vec<TensorRow>,
}

/// What a tensor does, from its GGUF name.
pub fn role_of(name: &str) -> (&'static str, Option<usize>) {
    let layer = name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|n| n.parse().ok());
    let part = match layer {
        Some(_) => name.splitn(3, '.').nth(2).unwrap_or(""),
        None => name,
    };
    let role = match part.trim_end_matches(".weight").trim_end_matches(".bias") {
        "token_embd" => "embedding",
        "output_norm" => "final norm",
        "output" => "output layer",
        "attn_norm" => "attention norm",
        "attn_q" => "attention: queries",
        "attn_k" => "attention: keys",
        "attn_v" => "attention: values",
        "attn_qkv" => "attention: queries, keys, values",
        "attn_output" => "attention: output",
        "attn_q_norm" | "attn_k_norm" => "attention: query and key norms",
        "ffn_norm" | "post_attention_norm" => "feed-forward norm",
        "ffn_gate" => "feed-forward: gate",
        "ffn_up" => "feed-forward: up",
        "ffn_down" => "feed-forward: down",
        "ffn_gate_inp" => "router",
        "ffn_gate_exps" | "ffn_up_exps" | "ffn_down_exps" => "experts",
        "ffn_gate_shexp" | "ffn_up_shexp" | "ffn_down_shexp" => "shared expert",
        _ => "other",
    };
    (role, layer)
}

impl Skeleton {
    /// `num(field)` looks up `<architecture>.<field>`; `tensors` lists (name, shape, type name).
    pub fn from_keys(architecture: &str, name: Option<String>, num: impl Fn(&str) -> Option<f64>, tensors: Vec<(String, Vec<u64>, String)>) -> Skeleton {
        let u = |f: &str| num(f).filter(|v| *v >= 0.0).map(|v| v as u64);
        let width = u("embedding_length");
        let heads = u("attention.head_count");
        let rows: Vec<TensorRow> = tensors
            .into_iter()
            .map(|(name, shape, kind)| {
                let (role, layer) = role_of(&name);
                let parameters = shape.iter().product();
                TensorRow { name, shape, kind, layer, role, parameters }
            })
            .collect();
        let parameters = if rows.is_empty() { None } else { Some(rows.iter().map(|r| r.parameters).sum()) };
        Skeleton {
            architecture: architecture.to_string(),
            name,
            layers: u("block_count"),
            width,
            heads,
            kv_heads: u("attention.head_count_kv").or(heads),
            head_dim: u("attention.key_length").or_else(|| Some(width? / heads.filter(|&h| h > 0)?)),
            ffn: u("feed_forward_length"),
            vocab: u("vocab_size"),
            context: u("context_length"),
            rope_base: num("rope.freq_base"),
            experts: u("expert_count"),
            experts_used: u("expert_used_count"),
            parameters,
            tensors: rows,
        }
    }

    pub fn from_gguf(g: &Gguf) -> Skeleton {
        let arch = g.architecture().unwrap_or("unknown").to_string();
        let name = g.get("general.name").and_then(Value::as_str).map(str::to_string);
        let tensors = g.tensors.iter().map(|t| (t.name.clone(), t.dims.clone(), quant::kind_name(t.kind).to_string())).collect();
        let mut s = Skeleton::from_keys(&arch, name, |f| g.arch_key(f).and_then(Value::as_f64), tensors);
        if s.vocab.is_none() {
            s.vocab = g.get("tokenizer.ggml.tokens").and_then(Value::as_array).map(|a| a.len() as u64);
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roles_from_names() {
        assert_eq!(role_of("blk.12.attn_q.weight"), ("attention: queries", Some(12)));
        assert_eq!(role_of("token_embd.weight"), ("embedding", None));
        assert_eq!(role_of("blk.3.ffn_down_exps.weight"), ("experts", Some(3)));
    }
}
