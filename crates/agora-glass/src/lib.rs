//! The glass seat: a model small enough to open.
//!
//! Agora AI's other seats are models served by Ollama, which shows their words but not their insides. The glass seat
//! is a Llama-family model (SmolLM2-135M-Instruct by default) that this crate runs itself, from a GGUF file, so the
//! app can show each step as it happens: the tokens, the attention of every head, how much each layer changed the
//! running sum, and which words the model nearly chose at every layer (the logit lens).
//!
//! * [`gguf`] reads the file: its metadata and where each tensor's bytes are.
//! * [`quant`] decodes the number formats GGUF files use (F32, F16, BF16, Q8_0, Q4_0, and the K quants).
//! * [`tokenizer`] turns text into token ids and back (byte-level BPE, as SmolLM2 and GPT-2 use).
//! * [`model`] runs the forward pass, one token at a time, with a key-value cache and a trace of every layer.
//! * [`skeleton`] describes a model's shape for the architecture view, from GGUF metadata or from Ollama's.
//! * [`sample`] picks the next token and reports the candidates it chose among.
//! * [`chat`] formats a conversation as ChatML and generates a reply, step by step.
//!
//! Every behavior is checked against independent Python references in `reference/glass/` (see `tests/`).

pub mod chat;
pub mod gguf;
pub mod model;
pub mod quant;
pub mod sample;
pub mod skeleton;
pub mod tokenizer;

pub use chat::{chatml, generate, GenStep, Generation, Stop};
pub use gguf::{Gguf, GgufError, TensorInfo, Value};
pub use model::{Config, LayerTrace, Model, Session, StepTrace, TraceLevel};
pub use skeleton::Skeleton;
pub use tokenizer::Tokenizer;
