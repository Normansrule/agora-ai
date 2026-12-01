//! The deliberation, as a state machine that does no input or output of its own.
//!
//! The council hands out [`Request`]s (which member, which messages) and is handed back each [`Outcome`] (the
//! reply, or why there was none). Whatever talks to the models (the desktop app's Ollama client, the website's
//! fetch, the glass seat, or a test script) drives it the same way, and the council writes every step into its
//! [`Transcript`]. The caller supplies the time with each call, so a replay is exact.
//!
//! ```text
//! Convene -> Draft -> Shuffle -> Discuss (0, 1, or 2 rounds) -> Vote -> Verdict -> Done
//! ```

use std::collections::{BTreeMap, HashMap};
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::ballot::{parse_ballot, parse_critique, Stance, StanceKind};
use crate::count::{tally, vote_flags, Ballot, OwnOf, Tally};
use crate::diff::diff_words;
use crate::prompts::{self, Fence, Message};
use crate::quotes::find_quote;
use crate::shuffle::permute;
use crate::transcript::{CheckedStance, Depth, EndReason, Event, Lettered, Seat, Stage, Task, Transcript, Verdict};

pub const MIN_SEATS: usize = 2;
/// Eight seats served by Ollama, plus the glass seat.
pub const MAX_SEATS: usize = 9;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Config {
    pub question: String,
    pub seats: Vec<Seat>,
    pub depth: Depth,
    pub seed: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConveneError {
    NoQuestion,
    TooFewSeats(usize),
    TooManySeats(usize),
    DuplicateSeat(String),
    MoreThanOneGlassSeat,
}

impl fmt::Display for ConveneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConveneError::NoQuestion => write!(f, "the council needs a question"),
            ConveneError::TooFewSeats(n) => write!(f, "a council needs at least {MIN_SEATS} members; it has {n}"),
            ConveneError::TooManySeats(n) => write!(f, "a council has at most {MAX_SEATS} members; it has {n}"),
            ConveneError::DuplicateSeat(s) => write!(f, "two seats are both named {s:?}"),
            ConveneError::MoreThanOneGlassSeat => write!(f, "there is only one glass seat"),
        }
    }
}

impl std::error::Error for ConveneError {}

/// One message to send to one member.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Request {
    pub id: u64,
    pub seat: String,
    pub model: String,
    pub glass: bool,
    pub task: Task,
    /// 1, or 2 for the single retry after a reply with no readable JSON block.
    pub attempt: u8,
    pub messages: Vec<Message>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Text { text: String, tokens: Option<u64>, ms: Option<u64> },
    Failed(String),
}

impl Outcome {
    pub fn text(s: impl Into<String>) -> Self {
        Outcome::Text { text: s.into(), tokens: None, ms: None }
    }
}

struct Pending {
    seat: String,
    task: Task,
    attempt: u8,
    messages: Vec<Message>,
}

pub struct Council {
    cfg: Config,
    fence: Fence,
    stage: Stage,
    round: usize,
    transcript: Transcript,
    next_id: u64,
    queue: Vec<Request>,
    pending: HashMap<u64, Pending>,
    drafts: BTreeMap<String, String>,
    order: Vec<Lettered>,
    /// For each round: seat -> (the critique's text, its checked stances).
    critiques: Vec<BTreeMap<String, (String, Vec<CheckedStance>)>>,
    ballots: Vec<Ballot>,
    tally: Option<Tally>,
    revision: Option<Result<String, String>>,
    verdict: Option<Verdict>,
}

/// The first entry of a ballot's ranking that is not a letter at all, such as a copied "<best>". A ballot like
/// that would otherwise count with the entry silently dropped, which is not the vote its author meant.
fn ranking_junk(text: &str, letters: &[String]) -> Option<String> {
    for obj in crate::ballot::json_objects_from_end(text) {
        if let Some(serde_json::Value::Array(items)) = obj.get("ranking") {
            return items.iter().find(|x| crate::ballot::letter_of(x, letters).is_none()).map(|x| match x {
                serde_json::Value::String(s) => s.clone(),
                other => other.to_string(),
            });
        }
    }
    None
}

/// A quote that only stands in for no quote: a model that copied "empty" or "<the exact words>" from the form.
fn is_placeholder(q: &str) -> bool {
    let t = q.trim().trim_matches('"').trim().to_ascii_lowercase();
    t.is_empty() || matches!(t.as_str(), "empty" | "none" | "n/a" | "na" | "null" | "nil" | "-") || (t.starts_with('<') && t.ends_with('>'))
}

fn letter(k: usize) -> String {
    char::from(b'A' + k as u8).to_string()
}

impl Council {
    pub fn new(cfg: Config, now_ms: u64) -> Result<Council, ConveneError> {
        if cfg.question.trim().is_empty() {
            return Err(ConveneError::NoQuestion);
        }
        let n = cfg.seats.len();
        if n < MIN_SEATS {
            return Err(ConveneError::TooFewSeats(n));
        }
        if n > MAX_SEATS {
            return Err(ConveneError::TooManySeats(n));
        }
        for (i, s) in cfg.seats.iter().enumerate() {
            if cfg.seats[..i].iter().any(|t| t.id == s.id) {
                return Err(ConveneError::DuplicateSeat(s.id.clone()));
            }
        }
        if cfg.seats.iter().filter(|s| s.glass).count() > 1 {
            return Err(ConveneError::MoreThanOneGlassSeat);
        }
        let mut c = Council {
            fence: Fence::new(cfg.seed),
            stage: Stage::Convene,
            round: 0,
            transcript: Transcript::default(),
            next_id: 1,
            queue: Vec::new(),
            pending: HashMap::new(),
            drafts: BTreeMap::new(),
            order: Vec::new(),
            critiques: Vec::new(),
            ballots: Vec::new(),
            tally: None,
            revision: None,
            verdict: None,
            cfg,
        };
        c.transcript.push(now_ms, Event::Convened { question: c.cfg.question.clone(), seats: c.cfg.seats.clone(), depth: c.cfg.depth, seed: c.cfg.seed });
        c.start_drafts(now_ms);
        Ok(c)
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }
    pub fn stage(&self) -> Stage {
        self.stage
    }
    pub fn round(&self) -> usize {
        self.round
    }
    pub fn is_done(&self) -> bool {
        self.stage == Stage::Done
    }
    pub fn transcript(&self) -> &Transcript {
        &self.transcript
    }
    /// Which letter is whose answer (empty before the shuffle).
    pub fn order(&self) -> &[Lettered] {
        &self.order
    }
    pub fn tally(&self) -> Option<&Tally> {
        self.tally.as_ref()
    }
    pub fn verdict(&self) -> Option<&Verdict> {
        self.verdict.as_ref()
    }
    /// How many requests are out and not yet answered.
    pub fn waiting(&self) -> usize {
        self.pending.len()
    }

    /// The requests to send now. Each is handed out once.
    pub fn take_requests(&mut self) -> Vec<Request> {
        std::mem::take(&mut self.queue)
    }

    pub fn letters(&self) -> Vec<String> {
        self.order.iter().map(|o| o.letter.clone()).collect()
    }
    pub fn own_letter(&self, seat: &str) -> Option<String> {
        self.order.iter().find(|o| o.seat == seat).map(|o| o.letter.clone())
    }
    pub fn seat_of(&self, letter: &str) -> Option<&str> {
        self.order.iter().find(|o| o.letter == letter).map(|o| o.seat.as_str())
    }
    pub fn answer_of(&self, letter: &str) -> Option<&str> {
        self.seat_of(letter).and_then(|s| self.drafts.get(s)).map(String::as_str)
    }
    /// (letter, answer) in letter order.
    pub fn lettered_answers(&self) -> Vec<(String, String)> {
        self.order.iter().filter_map(|o| self.drafts.get(&o.seat).map(|t| (o.letter.clone(), t.clone()))).collect()
    }

    fn seat_ids(&self) -> Vec<String> {
        self.cfg.seats.iter().map(|s| s.id.clone()).collect()
    }

    fn ask(&mut self, seat: &str, task: Task, attempt: u8, messages: Vec<Message>, now_ms: u64) {
        let id = self.next_id;
        self.next_id += 1;
        let (model, glass) = self.cfg.seats.iter().find(|s| s.id == seat).map(|s| (s.model.clone(), s.glass)).unwrap_or_default();
        self.queue.push(Request { id, seat: seat.to_string(), model, glass, task, attempt, messages: messages.clone() });
        self.pending.insert(id, Pending { seat: seat.to_string(), task, attempt, messages });
        self.transcript.push(now_ms, Event::Asked { id, seat: seat.to_string(), task, attempt });
    }

    /// Hands the council one reply (or the reason there is none). Unknown and repeated ids are ignored.
    pub fn deliver(&mut self, id: u64, outcome: Outcome, now_ms: u64) {
        let Some(p) = self.pending.remove(&id) else { return };
        match outcome {
            Outcome::Failed(reason) => {
                self.transcript.push(now_ms, Event::Absent { id, seat: p.seat.clone(), task: p.task, reason });
                self.on_absent(&p);
            }
            Outcome::Text { text, tokens, ms } => {
                self.transcript.push(now_ms, Event::Answered { id, seat: p.seat.clone(), task: p.task, text: text.clone(), tokens, ms });
                if !text.trim().is_empty() {
                    self.on_text(p, text, now_ms);
                } else if p.attempt == 1 {
                    let may: Vec<String> = self.letters().into_iter().filter(|l| Some(l.clone()) != self.own_letter(&p.seat)).collect();
                    let reminder = prompts::remind_empty(p.task, &may);
                    self.retry(p, text, reminder, "an empty reply", now_ms);
                } else {
                    self.transcript.push(now_ms, Event::Absent { id, seat: p.seat.clone(), task: p.task, reason: "an empty reply, twice".to_string() });
                    self.on_absent(&p);
                }
            }
        }
        if self.pending.is_empty() {
            self.advance(now_ms);
        }
    }

    fn on_absent(&mut self, p: &Pending) {
        match p.task {
            Task::Ballot => self.ballots.push(Ballot { seat: p.seat.clone(), ranking: None, abstained: true }),
            Task::Revise | Task::Merge => self.revision = Some(Err("no reply".to_string())),
            Task::Draft | Task::Critique { .. } => {}
        }
    }

    fn on_text(&mut self, p: Pending, text: String, now_ms: u64) {
        let letters = self.letters();
        let own = self.own_letter(&p.seat);
        match p.task {
            Task::Draft => {
                self.drafts.insert(p.seat.clone(), text);
            }
            Task::Critique { round } => {
                let stances = parse_critique(&text, &letters, own.as_deref());
                if stances.is_empty() && p.attempt == 1 {
                    self.retry(p, text, prompts::remind_critique(), "no stances could be read", now_ms);
                    return;
                }
                let read = !stances.is_empty();
                let checked = self.check(stances);
                if let Some(r) = self.critiques.get_mut(round - 1) {
                    r.insert(p.seat.clone(), (text, checked.clone()));
                }
                self.transcript.push(now_ms, Event::Critiqued { seat: p.seat, round, stances: checked, read });
            }
            Task::Ballot => {
                let ranking = parse_ballot(&text, &letters, own.as_deref());
                let junk = ranking_junk(&text, &letters);
                if (ranking.is_none() || junk.is_some()) && p.attempt == 1 {
                    let may: Vec<String> = letters.iter().filter(|l| Some(l.as_str()) != own.as_deref()).cloned().collect();
                    let (reminder, reason) = match junk {
                        Some(j) => (prompts::remind_ballot_junk(&j, &may), format!("the ranking lists {j:?}, which is not a letter")),
                        None => (prompts::remind_ballot(&may), "no ranking could be read".to_string()),
                    };
                    self.retry(p, text, reminder, &reason, now_ms);
                    return;
                }
                let abstained = ranking.is_none();
                self.ballots.push(Ballot { seat: p.seat.clone(), ranking: ranking.clone(), abstained });
                self.transcript.push(now_ms, Event::Voted { seat: p.seat, ranking, abstained });
            }
            Task::Revise | Task::Merge => {
                self.revision = Some(if text.trim().is_empty() { Err("an empty reply".to_string()) } else { Ok(text) });
            }
        }
    }

    fn retry(&mut self, p: Pending, text: String, reminder: Message, reason: &str, now_ms: u64) {
        self.transcript.push(now_ms, Event::Retry { seat: p.seat.clone(), task: p.task, reason: reason.to_string() });
        let mut messages = p.messages;
        messages.push(Message::assistant(text));
        messages.push(reminder);
        self.ask(&p.seat, p.task, 2, messages, now_ms);
    }

    fn check(&self, stances: Vec<Stance>) -> Vec<CheckedStance> {
        stances
            .into_iter()
            .map(|mut s| {
                if is_placeholder(&s.quote) {
                    s.quote = String::new();
                }
                if s.quote.trim().is_empty() {
                    return CheckedStance { stance: s, quote_found: None, start: None, end: None };
                }
                let m = self.answer_of(&s.letter).map(|a| find_quote(a, &s.quote));
                match m {
                    Some(m) => CheckedStance { quote_found: Some(m.found), start: m.start, end: m.end, stance: s },
                    None => CheckedStance { stance: s, quote_found: Some(false), start: None, end: None },
                }
            })
            .collect()
    }

    fn advance(&mut self, now_ms: u64) {
        match self.stage {
            Stage::Draft => {
                if self.drafts.len() < 2 {
                    self.end(EndReason::TooFewAnswers, now_ms);
                    return;
                }
                self.shuffle(now_ms);
                if self.cfg.depth.rounds() > 0 {
                    self.start_round(1, now_ms);
                } else {
                    self.start_vote(now_ms);
                }
            }
            Stage::Discuss => {
                if self.round < self.cfg.depth.rounds() {
                    self.start_round(self.round + 1, now_ms);
                } else {
                    self.start_vote(now_ms);
                }
            }
            Stage::Vote => self.count(now_ms),
            Stage::Verdict => self.finish_verdict(now_ms),
            Stage::Convene | Stage::Shuffle | Stage::Done => {}
        }
    }

    fn start_drafts(&mut self, now_ms: u64) {
        self.stage = Stage::Draft;
        self.transcript.push(now_ms, Event::Stage { stage: Stage::Draft, round: 0 });
        let msgs = prompts::draft(&self.cfg.question);
        for s in self.seat_ids() {
            self.ask(&s, Task::Draft, 1, msgs.clone(), now_ms);
        }
    }

    /// Letters go to answers in a seeded random order: letter k is the answer of the seat at position p[k] among
    /// the seats that answered, in seat order, where p is the shuffle's permutation.
    fn shuffle(&mut self, now_ms: u64) {
        self.stage = Stage::Shuffle;
        self.transcript.push(now_ms, Event::Stage { stage: Stage::Shuffle, round: 0 });
        let answered: Vec<String> = self.cfg.seats.iter().filter(|s| self.drafts.contains_key(&s.id)).map(|s| s.id.clone()).collect();
        let p = permute(answered.len(), self.cfg.seed);
        self.order = p.iter().enumerate().map(|(k, &i)| Lettered { letter: letter(k), seat: answered[i].clone() }).collect();
        self.transcript.push(now_ms, Event::Shuffled { seed: self.cfg.seed, order: self.order.clone() });
    }

    /// Every critique so far, labeled by the letter of its author's answer, in round and seat order.
    fn earlier(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for round in &self.critiques {
            for s in self.seat_ids() {
                if let Some((text, _)) = round.get(&s) {
                    let who = match self.own_letter(&s) {
                        Some(l) => format!("the author of answer {l}"),
                        None => "a member with no answer of its own".to_string(),
                    };
                    out.push((who, text.clone()));
                }
            }
        }
        out
    }

    fn start_round(&mut self, round: usize, now_ms: u64) {
        self.stage = Stage::Discuss;
        self.round = round;
        self.transcript.push(now_ms, Event::Stage { stage: Stage::Discuss, round });
        let answers = self.lettered_answers();
        let earlier = self.earlier();
        self.critiques.push(BTreeMap::new());
        for s in self.seat_ids() {
            let own = self.own_letter(&s);
            let msgs = prompts::critique(&self.cfg.question, &self.fence, &answers, own.as_deref(), &earlier);
            self.ask(&s, Task::Critique { round }, 1, msgs, now_ms);
        }
    }

    fn start_vote(&mut self, now_ms: u64) {
        self.stage = Stage::Vote;
        self.transcript.push(now_ms, Event::Stage { stage: Stage::Vote, round: 0 });
        let answers = self.lettered_answers();
        let earlier = self.earlier();
        for s in self.seat_ids() {
            let own = self.own_letter(&s);
            let msgs = prompts::ballot(&self.cfg.question, &self.fence, &answers, own.as_deref(), &earlier);
            self.ask(&s, Task::Ballot, 1, msgs, now_ms);
        }
    }

    fn own_of(&self) -> OwnOf {
        self.cfg.seats.iter().map(|s| (s.id.clone(), self.own_letter(&s.id))).collect()
    }

    /// Each seat's stances from the latest round in which it gave any.
    fn latest_stances(&self) -> HashMap<String, Vec<Stance>> {
        let mut out = HashMap::new();
        for round in &self.critiques {
            for (seat, (_, st)) in round {
                if !st.is_empty() {
                    out.insert(seat.clone(), st.iter().map(|c| c.stance.clone()).collect());
                }
            }
        }
        out
    }

    fn count(&mut self, now_ms: u64) {
        let letters = self.letters();
        let own_of = self.own_of();
        let t = tally(&self.ballots, &letters, &own_of);
        let flags = vote_flags(&self.ballots, &self.latest_stances(), &own_of);
        let cast = self.ballots.iter().filter(|b| !b.abstained && b.ranking.as_ref().is_some_and(|r| !r.is_empty())).count();
        let abstentions = self.ballots.len() - cast;
        self.transcript.push(now_ms, Event::Tallied { tally: t.clone(), flags, ballots: cast, abstentions });
        self.tally = Some(t);
        if cast == 0 {
            self.end(EndReason::NoBallots, now_ms);
            return;
        }
        self.start_verdict(now_ms);
    }

    /// Objections to the given letters, latest round first, then in seat order.
    fn objections_to(&self, targets: &[String]) -> Vec<CheckedStance> {
        let mut out = Vec::new();
        for round in self.critiques.iter().rev() {
            for s in self.seat_ids() {
                if let Some((_, st)) = round.get(&s) {
                    for c in st {
                        if c.stance.stance == StanceKind::Object && targets.contains(&c.stance.letter) {
                            out.push(c.clone());
                        }
                    }
                }
            }
        }
        out
    }

    fn start_verdict(&mut self, now_ms: u64) {
        self.stage = Stage::Verdict;
        self.transcript.push(now_ms, Event::Stage { stage: Stage::Verdict, round: 0 });
        let t = self.tally.clone().expect("the vote was counted");
        if !self.cfg.depth.revises() {
            self.finish_verdict(now_ms);
            return;
        }
        if let Some(w) = &t.winner {
            let (Some(seat), Some(answer)) = (self.seat_of(w).map(str::to_string), self.answer_of(w).map(str::to_string)) else {
                self.finish_verdict(now_ms);
                return;
            };
            let msgs = prompts::revise(&self.cfg.question, &self.fence, &answer, &self.objections_to(std::slice::from_ref(w)));
            self.ask(&seat, Task::Revise, 1, msgs, now_ms);
        } else if let Some(first) = t.tied.first() {
            let Some(seat) = self.seat_of(first).map(str::to_string) else {
                self.finish_verdict(now_ms);
                return;
            };
            let tied: Vec<(String, String)> = t.tied.iter().filter_map(|l| self.answer_of(l).map(|a| (l.clone(), a.to_string()))).collect();
            let msgs = prompts::merge(&self.cfg.question, &self.fence, &tied, &self.objections_to(&t.tied));
            self.ask(&seat, Task::Merge, 1, msgs, now_ms);
        } else {
            self.finish_verdict(now_ms);
        }
    }

    fn finish_verdict(&mut self, now_ms: u64) {
        let t = self.tally.clone().expect("the vote was counted");
        let base = t.winner.clone().or_else(|| t.tied.first().cloned());
        let original = base.as_deref().and_then(|l| self.answer_of(l)).unwrap_or("").to_string();
        let merging = t.winner.is_none() && t.tied.len() > 1;
        let (final_answer, changed, mut note) = match self.revision.take() {
            Some(Ok(text)) => {
                let how = if merging {
                    format!("Answers {} tied; the author of {} merged them.", t.tied.join(" and "), t.tied[0])
                } else {
                    format!("Answer {} won; its author revised it to meet the objections.", base.clone().unwrap_or_default())
                };
                (text, true, how)
            }
            Some(Err(why)) => (original.clone(), false, format!("The revision did not arrive ({why}); this is the answer as voted.")),
            None if merging => (original.clone(), false, format!("Answers {} tied; this is answer {} as voted.", t.tied.join(" and "), t.tied[0])),
            None => (original.clone(), false, format!("Answer {} won the vote.", base.clone().unwrap_or_default())),
        };
        let targets: Vec<String> = if merging { t.tied.clone() } else { base.iter().cloned().collect() };
        let standing: Vec<CheckedStance> = self
            .objections_to(&targets)
            .into_iter()
            .filter(|c| c.quote_found == Some(true) && find_quote(&final_answer, &c.stance.quote).found)
            .collect();
        if !standing.is_empty() {
            note.push_str(&format!(" {} objection(s) still quote words that are in the final answer.", standing.len()));
        }
        let verdict = Verdict {
            winner: t.winner.clone(),
            winner_seat: t.winner.as_deref().and_then(|w| self.seat_of(w)).map(str::to_string),
            tied: t.tied.clone(),
            diff: if changed { diff_words(&original, &final_answer) } else { Vec::new() },
            revised: changed && !merging,
            merged: changed && merging,
            strongest: standing.first().cloned(),
            standing,
            original,
            final_answer,
            note,
        };
        self.transcript.push(now_ms, Event::Verdict { verdict: verdict.clone() });
        self.verdict = Some(verdict);
        self.end(EndReason::Complete, now_ms);
    }

    fn end(&mut self, reason: EndReason, now_ms: u64) {
        self.stage = Stage::Done;
        self.queue.clear();
        self.pending.clear();
        self.transcript.push(now_ms, Event::Ended { reason });
    }
}
