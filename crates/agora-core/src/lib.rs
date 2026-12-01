//! The council of Agora AI: the deliberation, its record, and the rules it counts by.
//!
//! Every rule here is written down twice: once in this crate and once in the plain Python reference
//! (`reference/vote_ref.py`), which writes the test vectors in `tests/vectors/`. The tests in
//! `tests/vectors.rs` hold this crate to every one of them.

pub mod ballot;
pub mod council;
pub mod count;
pub mod diff;
pub mod prompts;
pub mod quotes;
pub mod shuffle;
pub mod transcript;

pub use ballot::{parse_ballot, parse_critique, Stance, StanceKind};
pub use count::{tally, vote_flags, Ballot, Flag, FlagKind, Tally};
pub use quotes::{find_quote, QuoteMatch};
pub use council::{Config, ConveneError, Council, Outcome, Request};
pub use shuffle::{permute, Mulberry32};
pub use transcript::{Depth, Event, Seat, Stage, Task, Transcript, Verdict};
