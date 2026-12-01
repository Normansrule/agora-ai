//! Agora AI's link to Ollama, the program that serves the council's models on this computer.
//!
//! * [`Client`] speaks Ollama's HTTP API (`/api/version`, `/api/tags`, `/api/show`, and `/api/chat` streamed with
//!   token log probabilities) and refuses to connect anywhere but this computer: nothing a council says leaves it.
//! * [`drive`] runs an [`agora_core::Council`] to the end through a client, reporting each streamed piece.
//!
//! Only the standard library and serde are used; there is no TLS because there is no remote host.

pub mod client;
pub mod drive;
pub mod http;

pub use client::{is_cloud_name, num_ctx_and_think, ChatOptions, ChatPiece, ChatStats, Client, ModelFacts, ModelTag, OllamaError, Planner, TokenProb};
pub use drive::{drive, drive_with, GlassRunner};
