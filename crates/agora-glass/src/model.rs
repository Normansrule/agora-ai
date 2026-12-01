//! The forward pass of a Llama-family model (the shape SmolLM2 has), one token at a time, with a trace.
//!
//! The arithmetic follows `reference/glass/model_ref.py`, an independent NumPy version: RMS norm, grouped-query
//! attention with rotary positions on adjacent pairs (llama.cpp's convention, which is why GGUF converters permute
//! the query and key rows), a SwiGLU feed-forward block, and an output layer that may share the embedding's weights.

use serde::Serialize;

use crate::gguf::{self, Gguf, GgufError, Value};
use crate::quant;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Config {
    pub architecture: String,
    pub layers: usize,
    pub width: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub context: usize,
    pub rope_base: f32,
    pub eps: f32,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self, GgufError> {
        let arch = g.architecture().ok_or_else(|| GgufError::Missing("general.architecture".into()))?.to_string();
        if arch != "llama" {
            return Err(GgufError::Unsupported(format!("architecture {arch:?} in the glass seat (it runs \"llama\", the family SmolLM2 belongs to)")));
        }
        let n = |s: &str| g.require_u64(s).map(|v| v as usize);
        let width = n("embedding_length")?;
        let heads = n("attention.head_count")?;
        let kv_heads = g.arch_key("attention.head_count_kv").and_then(Value::as_u64).map(|v| v as usize).unwrap_or(heads);
        let head_dim = g.arch_key("attention.key_length").and_then(Value::as_u64).map(|v| v as usize).unwrap_or(width / heads.max(1));
        let vocab = match g.get("tokenizer.ggml.tokens").and_then(Value::as_array) {
            Some(t) => t.len(),
            None => g.tensor("token_embd.weight").and_then(|t| t.dims.get(1)).copied().unwrap_or(0) as usize,
        };
        let cfg = Config {
            architecture: arch,
            layers: n("block_count")?,
            width,
            heads,
            kv_heads,
            head_dim,
            ffn: n("feed_forward_length")?,
            vocab,
            context: n("context_length")?,
            rope_base: g.arch_key("rope.freq_base").and_then(Value::as_f64).unwrap_or(10000.0) as f32,
            eps: g.arch_key("attention.layer_norm_rms_epsilon").and_then(Value::as_f64).unwrap_or(1e-5) as f32,
        };
        if cfg.heads == 0 || cfg.kv_heads == 0 || cfg.heads % cfg.kv_heads != 0 || cfg.head_dim % 2 != 0 || cfg.vocab == 0 {
            return Err(GgufError::Unsupported(format!("this model's shape ({cfg:?})")));
        }
        Ok(cfg)
    }
}

/// A weight matrix: dense f32 for the float formats, raw blocks for the quantized ones (decoded row by row).
#[derive(Debug, Clone)]
pub struct Tensor {
    pub kind: u32,
    pub rows: usize,
    pub cols: usize,
    dense: Vec<f32>,
    raw: Vec<u8>,
    row_bytes: usize,
}

impl Tensor {
    fn load(g: &Gguf, file: &[u8], name: &str, rows: usize, cols: usize) -> Result<Self, GgufError> {
        let info = g.tensor(name).ok_or_else(|| GgufError::Missing(format!("tensor {name}")))?;
        let want: Vec<u64> = if rows == 1 { vec![cols as u64] } else { vec![cols as u64, rows as u64] };
        if info.dims != want {
            return Err(GgufError::Shape(format!("{name}: {:?}, expected {:?}", info.dims, want)));
        }
        let bytes = g.tensor_bytes(file, name)?;
        let (block, size) = quant::block_info(info.kind).ok_or(GgufError::UnsupportedType(info.kind))?;
        let row_bytes = cols / block * size;
        let mut t = Tensor { kind: info.kind, rows, cols, dense: Vec::new(), raw: Vec::new(), row_bytes };
        if matches!(info.kind, quant::F32 | quant::F16 | quant::BF16) {
            t.dense = vec![0.0; rows * cols];
            quant::dequantize(info.kind, bytes, &mut t.dense).map_err(|_| GgufError::Shape(name.into()))?;
        } else {
            t.raw = bytes.to_vec();
        }
        Ok(t)
    }

    pub fn row(&self, r: usize, out: &mut [f32]) {
        if self.dense.is_empty() {
            let b = &self.raw[r * self.row_bytes..(r + 1) * self.row_bytes];
            quant::dequantize(self.kind, b, out).expect("row sizes were checked at load");
        } else {
            out.copy_from_slice(&self.dense[r * self.cols..(r + 1) * self.cols]);
        }
    }

    /// out = W x
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        if !self.dense.is_empty() {
            for (r, o) in out.iter_mut().enumerate() {
                *o = dot(&self.dense[r * self.cols..(r + 1) * self.cols], x);
            }
        } else if self.kind == quant::Q8_0 {
            for (r, o) in out.iter_mut().enumerate() {
                let b = &self.raw[r * self.row_bytes..(r + 1) * self.row_bytes];
                let mut sum = 0f32;
                for (blk, xs) in b.chunks_exact(34).zip(x.chunks_exact(32)) {
                    let d = quant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let mut s = 0f32;
                    for i in 0..32 {
                        s += (blk[2 + i] as i8) as f32 * d * xs[i];
                    }
                    sum += s;
                }
                *o = sum;
            }
        } else {
            let mut scratch = vec![0f32; self.cols];
            for (r, o) in out.iter_mut().enumerate() {
                self.row(r, &mut scratch);
                *o = dot(&scratch, x);
            }
        }
    }

    pub fn bytes(&self) -> usize {
        if self.dense.is_empty() { self.raw.len() } else { self.dense.len() * 4 }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn rms(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / x.len() as f64;
    let k = 1.0 / (ms + eps as f64).sqrt();
    x.iter().zip(w).map(|(&v, &g)| ((v as f64) * k) as f32 * g).collect()
}

fn norm(x: &[f32]) -> f32 {
    x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt() as f32
}

/// Rotary position on adjacent pairs (x[2i], x[2i+1]) of every head.
fn rope(x: &mut [f32], heads: usize, hd: usize, pos: usize, base: f32) {
    for i in 0..hd / 2 {
        let ang = pos as f64 * (base as f64).powf(-2.0 * i as f64 / hd as f64);
        let (s, c) = (ang.sin() as f32, ang.cos() as f32);
        for h in 0..heads {
            let (a, b) = (x[h * hd + 2 * i], x[h * hd + 2 * i + 1]);
            x[h * hd + 2 * i] = a * c - b * s;
            x[h * hd + 2 * i + 1] = a * s + b * c;
        }
    }
}

#[derive(Debug, Clone)]
struct Layer {
    ln1: Vec<f32>,
    ln2: Vec<f32>,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
}

#[derive(Debug, Clone)]
pub struct Model {
    pub cfg: Config,
    embed: Tensor,
    output: Option<Tensor>,
    norm: Vec<f32>,
    layers: Vec<Layer>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceLevel {
    /// Logits only.
    Off,
    /// Attention of every head and the size of every layer's change.
    Summary,
    /// Summary plus each layer's running sum, which the logit lens needs.
    Full,
}

/// What one layer did at one step.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LayerTrace {
    /// For each query head, its attention over positions 0..=pos (each row sums to 1).
    pub attention: Vec<Vec<f32>>,
    /// Size of the attention block's addition to the running sum.
    pub attn_norm: f32,
    /// Size of the feed-forward block's addition.
    pub mlp_norm: f32,
    /// Size of the running sum after this layer, and of this layer's whole change to it.
    pub resid_norm: f32,
    pub delta_norm: f32,
    /// The running sum after this layer, at TraceLevel::Full.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resid: Option<Vec<f32>>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StepTrace {
    pub token: u32,
    pub pos: usize,
    pub logits: Vec<f32>,
    pub layers: Vec<LayerTrace>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum StepError {
    ContextFull(usize),
    UnknownToken(u32),
}

impl std::fmt::Display for StepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StepError::ContextFull(n) => write!(f, "the model's context of {n} tokens is full"),
            StepError::UnknownToken(t) => write!(f, "token {t} is outside the vocabulary"),
        }
    }
}

impl std::error::Error for StepError {}

impl Model {
    /// Parses a whole GGUF file and loads the model in it.
    pub fn load(file: &[u8]) -> Result<(Model, Gguf), GgufError> {
        let g = gguf::parse(file)?;
        let m = Model::from_gguf(&g, file)?;
        Ok((m, g))
    }

    pub fn from_gguf(g: &Gguf, file: &[u8]) -> Result<Model, GgufError> {
        let c = Config::from_gguf(g)?;
        let (d, hd) = (c.width, c.head_dim);
        let t = |name: &str, rows: usize, cols: usize| Tensor::load(g, file, name, rows, cols);
        let v1 = |name: &str| -> Result<Vec<f32>, GgufError> {
            let x = Tensor::load(g, file, name, 1, d)?;
            let mut out = vec![0f32; d];
            x.row(0, &mut out);
            Ok(out)
        };
        let mut layers = Vec::with_capacity(c.layers);
        for l in 0..c.layers {
            let p = |s: &str| format!("blk.{l}.{s}.weight");
            layers.push(Layer {
                ln1: v1(&p("attn_norm"))?,
                ln2: v1(&p("ffn_norm"))?,
                q: t(&p("attn_q"), c.heads * hd, d)?,
                k: t(&p("attn_k"), c.kv_heads * hd, d)?,
                v: t(&p("attn_v"), c.kv_heads * hd, d)?,
                o: t(&p("attn_output"), d, c.heads * hd)?,
                gate: t(&p("ffn_gate"), c.ffn, d)?,
                up: t(&p("ffn_up"), c.ffn, d)?,
                down: t(&p("ffn_down"), d, c.ffn)?,
            });
        }
        let output = if g.tensor("output.weight").is_some() { Some(t("output.weight", c.vocab, d)?) } else { None };
        Ok(Model { embed: t("token_embd.weight", c.vocab, d)?, output, norm: v1("output_norm.weight")?, layers, cfg: c })
    }

    pub fn session(&self) -> Session<'_> {
        Session { m: self, k: vec![Vec::new(); self.cfg.layers], v: vec![Vec::new(); self.cfg.layers], tokens: Vec::new() }
    }

    /// Whether the output layer reuses the embedding (true for SmolLM2).
    pub fn tied(&self) -> bool {
        self.output.is_none()
    }

    /// Final norm, then the output layer: a running sum to one logit per token.
    pub fn unembed(&self, x: &[f32]) -> Vec<f32> {
        let h = rms(x, &self.norm, self.cfg.eps);
        let mut out = vec![0f32; self.cfg.vocab];
        self.output.as_ref().unwrap_or(&self.embed).matvec(&h, &mut out);
        out
    }

    /// The logit lens: what the model would say if it stopped after a given layer. Returns the k best tokens.
    pub fn lens(&self, resid: &[f32], k: usize) -> Vec<(u32, f32)> {
        crate::sample::top_logits(&self.unembed(resid), k)
    }

    /// Bytes the weights take in memory.
    pub fn weight_bytes(&self) -> usize {
        let l: usize = self.layers.iter().map(|l| l.q.bytes() + l.k.bytes() + l.v.bytes() + l.o.bytes() + l.gate.bytes() + l.up.bytes() + l.down.bytes() + 8 * self.cfg.width).sum();
        l + self.embed.bytes() + self.output.as_ref().map_or(0, Tensor::bytes) + 4 * self.cfg.width
    }
}

/// A conversation in progress: the tokens so far and each layer's cached keys and values.
#[derive(Debug, Clone)]
pub struct Session<'m> {
    m: &'m Model,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    pub tokens: Vec<u32>,
}

impl<'m> Session<'m> {
    pub fn pos(&self) -> usize {
        self.tokens.len()
    }

    /// Forgets everything after the first `n` tokens.
    pub fn rewind(&mut self, n: usize) {
        let n = n.min(self.tokens.len());
        let kv = self.m.cfg.kv_heads * self.m.cfg.head_dim;
        self.tokens.truncate(n);
        for l in 0..self.m.cfg.layers {
            self.k[l].truncate(n * kv);
            self.v[l].truncate(n * kv);
        }
    }

    /// Feeds one token and returns the next token's logits, with as much of the inside as `level` asks for.
    pub fn step(&mut self, token: u32, level: TraceLevel) -> Result<StepTrace, StepError> {
        let m = self.m;
        let c = &m.cfg;
        if token as usize >= c.vocab {
            return Err(StepError::UnknownToken(token));
        }
        let pos = self.tokens.len();
        if pos >= c.context {
            return Err(StepError::ContextFull(c.context));
        }
        let (d, hd, h, kvh) = (c.width, c.head_dim, c.heads, c.kv_heads);
        let group = h / kvh;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut x = vec![0f32; d];
        m.embed.row(token as usize, &mut x);
        let mut traces = Vec::new();
        let (mut q, mut k, mut v) = (vec![0f32; h * hd], vec![0f32; kvh * hd], vec![0f32; kvh * hd]);
        let mut att = vec![0f32; h * hd];
        let (mut ao, mut g, mut u, mut mo) = (vec![0f32; d], vec![0f32; c.ffn], vec![0f32; c.ffn], vec![0f32; d]);
        for (l, layer) in m.layers.iter().enumerate() {
            let x_in = if level == TraceLevel::Off { Vec::new() } else { x.clone() };
            let hn = rms(&x, &layer.ln1, c.eps);
            layer.q.matvec(&hn, &mut q);
            layer.k.matvec(&hn, &mut k);
            layer.v.matvec(&hn, &mut v);
            rope(&mut q, h, hd, pos, c.rope_base);
            rope(&mut k, kvh, hd, pos, c.rope_base);
            self.k[l].extend_from_slice(&k);
            self.v[l].extend_from_slice(&v);
            let (kc, vc) = (&self.k[l], &self.v[l]);
            let n = pos + 1;
            let mut probs_all = Vec::new();
            for head in 0..h {
                let kvg = head / group;
                let qh = &q[head * hd..(head + 1) * hd];
                let mut s: Vec<f32> = (0..n).map(|t| dot(&kc[(t * kvh + kvg) * hd..(t * kvh + kvg + 1) * hd], qh) * scale).collect();
                let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0f32;
                for e in s.iter_mut() {
                    *e = (*e - mx).exp();
                    sum += *e;
                }
                for e in s.iter_mut() {
                    *e /= sum;
                }
                let out = &mut att[head * hd..(head + 1) * hd];
                out.iter_mut().for_each(|o| *o = 0.0);
                for (t, &p) in s.iter().enumerate() {
                    let vt = &vc[(t * kvh + kvg) * hd..(t * kvh + kvg + 1) * hd];
                    for (o, &vv) in out.iter_mut().zip(vt) {
                        *o += p * vv;
                    }
                }
                if level != TraceLevel::Off {
                    probs_all.push(s);
                }
            }
            layer.o.matvec(&att, &mut ao);
            for (xi, a) in x.iter_mut().zip(&ao) {
                *xi += a;
            }
            let h2 = rms(&x, &layer.ln2, c.eps);
            layer.gate.matvec(&h2, &mut g);
            layer.up.matvec(&h2, &mut u);
            let act: Vec<f32> = g.iter().zip(&u).map(|(&gi, &ui)| gi / (1.0 + (-gi).exp()) * ui).collect();
            layer.down.matvec(&act, &mut mo);
            for (xi, a) in x.iter_mut().zip(&mo) {
                *xi += a;
            }
            if level != TraceLevel::Off {
                let delta: Vec<f32> = x.iter().zip(&x_in).map(|(a, b)| a - b).collect();
                traces.push(LayerTrace {
                    attention: probs_all,
                    attn_norm: norm(&ao),
                    mlp_norm: norm(&mo),
                    resid_norm: norm(&x),
                    delta_norm: norm(&delta),
                    resid: if level == TraceLevel::Full { Some(x.clone()) } else { None },
                });
            }
        }
        self.tokens.push(token);
        Ok(StepTrace { token, pos, logits: m.unembed(&x), layers: traces })
    }
}
