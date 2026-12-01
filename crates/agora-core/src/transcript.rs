//! The record of a deliberation: every step, in order, with the time it happened.
//!
//! The screens are drawn from this record, so a saved transcript replays exactly what was seen, and two runs
//! with the same seed and the same replies produce the same record.

use serde::{Deserialize, Serialize};

use crate::ballot::Stance;
use crate::count::{Flag, Tally};
use crate::diff::DiffOp;

pub const TRANSCRIPT_VERSION: u32 = 1;

/// How long the council talks: Quick (draft, vote), Full (one round of discussion and a revision), Deep (two).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Depth {
    Quick,
    Full,
    Deep,
}

impl Depth {
    pub fn rounds(self) -> usize {
        match self {
            Depth::Quick => 0,
            Depth::Full => 1,
            Depth::Deep => 2,
        }
    }
    pub fn revises(self) -> bool {
        self != Depth::Quick
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Stage {
    Convene,
    Draft,
    Shuffle,
    Discuss,
    Vote,
    Verdict,
    Done,
}

/// What a member is asked to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Task {
    Draft,
    Critique { round: usize },
    Ballot,
    Revise,
    Merge,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Seat {
    /// A short name for the seat, unique in the council (the screens show the model's name).
    pub id: String,
    /// The Ollama model name, or the glass seat's model file.
    pub model: String,
    /// True for the glass seat, which Agora runs itself.
    #[serde(default)]
    pub glass: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lettered {
    pub letter: String,
    pub seat: String,
}

/// A stance from a critique, with the result of checking its quote against the answer it names.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckedStance {
    pub stance: Stance,
    /// None when the stance quotes nothing.
    pub quote_found: Option<bool>,
    /// Where the quote sits in the answer, in characters, end exclusive.
    pub start: Option<usize>,
    pub end: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EndReason {
    Complete,
    TooFewAnswers,
    NoBallots,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Verdict {
    pub winner: Option<String>,
    pub winner_seat: Option<String>,
    /// Letters still tied after head-to-head (empty when there is a winner).
    pub tied: Vec<String>,
    /// The winning answer as voted (for a tie, the first tied answer).
    pub original: String,
    /// The answer the council gives: the revision or merge when there is one, otherwise the original.
    pub final_answer: String,
    pub revised: bool,
    pub merged: bool,
    pub diff: Vec<DiffOp>,
    /// Objections to the winner whose quoted words are still in the final answer.
    pub standing: Vec<CheckedStance>,
    pub strongest: Option<CheckedStance>,
    /// A plain sentence on how the verdict was reached.
    pub note: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case")]
pub enum Event {
    Convened { question: String, seats: Vec<Seat>, depth: Depth, seed: u32 },
    Stage { stage: Stage, round: usize },
    Asked { id: u64, seat: String, task: Task, attempt: u8 },
    Answered { id: u64, seat: String, task: Task, text: String, tokens: Option<u64>, ms: Option<u64> },
    Absent { id: u64, seat: String, task: Task, reason: String },
    Retry { seat: String, task: Task, reason: String },
    Shuffled { seed: u32, order: Vec<Lettered> },
    Critiqued { seat: String, round: usize, stances: Vec<CheckedStance>, read: bool },
    Voted { seat: String, ranking: Option<Vec<String>>, abstained: bool },
    Tallied { tally: Tally, flags: Vec<Flag>, ballots: usize, abstentions: usize },
    Verdict { verdict: Verdict },
    Ended { reason: EndReason },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Timed {
    pub at_ms: u64,
    pub event: Event,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Transcript {
    pub version: u32,
    pub events: Vec<Timed>,
}

impl Default for Transcript {
    fn default() -> Self {
        Transcript { version: TRANSCRIPT_VERSION, events: Vec::new() }
    }
}

impl Transcript {
    pub fn push(&mut self, at_ms: u64, event: Event) {
        self.events.push(Timed { at_ms, event });
    }
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("a transcript is always serializable")
    }
    pub fn from_json(s: &str) -> Result<Transcript, serde_json::Error> {
        serde_json::from_str(s)
    }
}
