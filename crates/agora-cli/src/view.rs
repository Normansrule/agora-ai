//! Drawing a deliberation in the terminal, from the council's own transcript.

use std::io::Write;

use agora_core::council::Request;
use agora_core::diff::DiffOp;
use agora_core::transcript::{EndReason, Event, Lettered, Seat, Stage, Task, Transcript, Verdict};
use agora_core::{FlagKind, StanceKind};

use crate::paint::Paint;

pub struct View {
    pub p: Paint,
    /// Replaying a saved transcript: answers come from the record instead of a live stream.
    pub replay: bool,
    seats: Vec<Seat>,
    order: Vec<Lettered>,
    shown: usize,
    at_line_start: bool,
    in_thought: bool,
}

fn out(s: &str) {
    let mut o = std::io::stdout().lock();
    let _ = o.write_all(s.as_bytes());
    let _ = o.flush();
}

pub fn task_words(t: Task) -> String {
    match t {
        Task::Draft => "drafting".into(),
        Task::Critique { round } => format!("critiquing (round {round})"),
        Task::Ballot => "voting".into(),
        Task::Revise => "revising the winning answer".into(),
        Task::Merge => "merging the tied answers".into(),
    }
}

impl View {
    pub fn new(p: Paint, replay: bool) -> Self {
        View { p, replay, seats: Vec::new(), order: Vec::new(), shown: 0, at_line_start: true, in_thought: false }
    }

    fn model_of(&self, seat: &str) -> String {
        self.seats.iter().find(|s| s.id == seat).map(|s| if s.glass { format!("{}, the glass seat", s.model) } else { s.model.clone() }).unwrap_or_default()
    }

    fn who(&self, seat: &str) -> String {
        format!("{} {}", self.p.bold(seat), self.p.dim(&format!("({})", self.model_of(seat))))
    }

    fn line(&mut self, s: &str) {
        if !self.at_line_start {
            out("\n");
        }
        out(s);
        out("\n");
        self.at_line_start = true;
    }

    /// The header for a live request, before its reply streams in.
    pub fn start_request(&mut self, r: &Request) {
        let again = if r.attempt > 1 { self.p.yellow(" (after a reminder)") } else { String::new() };
        let head = format!("  {} {} {}{}", self.p.cyan("▸"), self.who(&r.seat), self.p.dim(&task_words(r.task)), again);
        self.line(&head);
        out("      ");
        self.at_line_start = false;
    }

    /// A thinking model's reasoning before it answers, dimmed, and kept out of the answer.
    pub fn thinking(&mut self, text: &str) {
        if !self.in_thought {
            out(&self.p.dim("(thinking) "));
            self.in_thought = true;
        }
        out(&self.p.dim(&text.replace('\n', "\n      ")));
        self.at_line_start = false;
    }

    /// A streamed piece of a reply, shaded by how sure the model was.
    pub fn piece(&mut self, text: &str, prob: Option<f64>) {
        if self.in_thought {
            out("\n      ");
            self.in_thought = false;
        }
        let t = text.replace('\n', "\n      ");
        let s = match prob {
            Some(pr) => self.p.sure(&t, pr),
            None => t,
        };
        out(&s);
        self.at_line_start = false;
    }

    pub fn end_request(&mut self) {
        self.in_thought = false;
        if !self.at_line_start {
            out("\n");
            self.at_line_start = true;
        }
    }

    /// Prints every transcript event not printed yet.
    pub fn flush(&mut self, t: &Transcript) {
        while self.shown < t.events.len() {
            let e = t.events[self.shown].event.clone();
            self.shown += 1;
            self.event(&e);
        }
    }

    fn stage_title(stage: Stage, round: usize) -> Option<String> {
        Some(match stage {
            Stage::Draft => "1 · Draft: each member answers on its own".into(),
            Stage::Shuffle => "2 · Shuffle: the answers lose their authors".into(),
            Stage::Discuss => format!("3 · Discuss, round {round}: members read the others and object, quoting"),
            Stage::Vote => "4 · Vote: each member ranks the answers it did not write".into(),
            Stage::Verdict => "5 · Verdict".into(),
            Stage::Convene | Stage::Done => return None,
        })
    }

    fn event(&mut self, e: &Event) {
        match e {
            Event::Convened { question, seats, depth, seed } => {
                self.seats = seats.clone();
                self.line(&self.p.bold("Agora AI"));
                self.line(&format!("{} {}", self.p.dim("Question:"), question));
                let list: Vec<String> = seats.iter().map(|s| self.who(&s.id)).collect();
                self.line(&format!("{} {}", self.p.dim(&format!("Council of {}:", seats.len())), list.join(", ")));
                self.line(&self.p.dim(&format!("Depth: {depth:?}. Seed: {seed}.")));
            }
            Event::Stage { stage, round } => {
                if let Some(t) = Self::stage_title(*stage, *round) {
                    self.line("");
                    self.line(&self.p.magenta(&format!("── {t} ──")));
                }
            }
            Event::Asked { seat, task, attempt, .. } => {
                if self.replay {
                    let again = if *attempt > 1 { self.p.yellow(" (after a reminder)") } else { String::new() };
                    let head = format!("  {} {} {}{}", self.p.cyan("▸"), self.who(seat), self.p.dim(&task_words(*task)), again);
                    self.line(&head);
                }
            }
            Event::Answered { text, .. } => {
                if self.replay {
                    self.line(&format!("      {}", text.replace('\n', "\n      ")));
                }
            }
            Event::Absent { seat, task, reason, .. } => {
                let s = format!("  {} {} was absent while {}: {}", self.p.red("✗"), self.who(seat), task_words(*task), reason);
                self.line(&s);
            }
            Event::Retry { seat, reason, .. } => {
                let s = format!("  {} {}: {}; one reminder sent", self.p.yellow("↻"), self.who(seat), reason);
                self.line(&s);
            }
            Event::Shuffled { seed, order } => {
                self.order = order.clone();
                let letters: Vec<&str> = order.iter().map(|o| o.letter.as_str()).collect();
                self.line(&format!(
                    "  {} answers, lettered {} in an order drawn from seed {seed}. The members see only the letters; who wrote which is shown at the verdict.",
                    order.len(),
                    letters.join(", ")
                ));
            }
            Event::Critiqued { seat, stances, read, .. } => {
                if !read {
                    let s = format!("    {} {}", self.who(seat), self.p.dim("(no stances could be read)"));
                    self.line(&s);
                }
                for c in stances {
                    let kind = match c.stance.stance {
                        StanceKind::Agree => self.p.green("agrees with"),
                        StanceKind::Object => self.p.red("objects to"),
                    };
                    let quote = match c.quote_found {
                        None => String::new(),
                        Some(true) => format!(" {} {}", self.p.dim(&format!("“{}”", c.stance.quote)), self.p.green("✓ in the answer")),
                        Some(false) => format!(" {} {}", self.p.dim(&format!("“{}”", c.stance.quote)), self.p.red("✗ not in the answer")),
                    };
                    let s = format!("    {} {} {}: {}{}", self.p.bold(seat), kind, self.p.bold(&c.stance.letter), c.stance.point, quote);
                    self.line(&s);
                }
            }
            Event::Voted { seat, ranking, abstained } => {
                let s = match (ranking, abstained) {
                    (Some(r), false) => format!("    {} ranks {}", self.p.bold(seat), r.join(" > ")),
                    _ => format!("    {} {}", self.p.bold(seat), self.p.dim("abstained")),
                };
                self.line(&s);
            }
            Event::Tallied { tally, flags, ballots, abstentions } => {
                self.line(&format!("  {} ballots counted, {} abstained. Borda points (first of m earns m):", ballots, abstentions));
                let max = tally.points.values().copied().max().unwrap_or(1).max(1);
                for l in &tally.order {
                    let pts = tally.points.get(l).copied().unwrap_or(0);
                    let firsts = tally.firsts.get(l).copied().unwrap_or(0);
                    let s = format!("    {}  {} {:>3}  {}", self.p.bold(l), self.p.bar(pts as f64 / max as f64, 20), pts, self.p.dim(&format!("{firsts} first place(s)")));
                    self.line(&s);
                }
                for f in flags {
                    let s = match f.kind {
                        FlagKind::MutualFirst => format!("  {} {} and {} each put the other's answer first ({}). Shown, not applied.", self.p.yellow("⚑"), f.seats[0], f.seats[1], f.letters.join(" and ")),
                        FlagKind::AgainstCritique => format!("  {} {} ranked {} first after objecting to it. Shown, not applied.", self.p.yellow("⚑"), f.seats[0], f.letters[0]),
                    };
                    self.line(&s);
                }
            }
            Event::Verdict { verdict } => self.verdict(verdict),
            Event::Ended { reason } => match reason {
                EndReason::Complete => {}
                EndReason::TooFewAnswers => self.line(&self.p.red("Fewer than two members answered, so there was nothing to vote on.")),
                EndReason::NoBallots => self.line(&self.p.red("No member cast a ballot that could be read, so there is no verdict.")),
            },
        }
    }

    fn verdict(&mut self, v: &Verdict) {
        match (&v.winner, v.tied.is_empty()) {
            (Some(w), _) => {
                let s = format!("  {} {} wins, written by {}.", self.p.green("★"), self.p.bold(&format!("Answer {w}")), self.who(v.winner_seat.as_deref().unwrap_or("?")));
                self.line(&s);
            }
            (None, false) => self.line(&format!("  {} Answers {} tied.", self.p.yellow("="), v.tied.join(" and "))),
            (None, true) => {}
        }
        self.line(&format!("  {}", v.note));
        let reveal: Vec<String> = self.order.iter().map(|o| format!("{} = {}", o.letter, self.who(&o.seat))).collect();
        if !reveal.is_empty() {
            self.line(&format!("  {} {}", self.p.dim("Who wrote what:"), reveal.join(", ")));
        }
        let kept: usize = v.diff.iter().map(|op| if let DiffOp::Same(t) = op { t.chars().count() } else { 0 }).sum();
        let total = v.final_answer.chars().count().max(1);
        if !v.diff.is_empty() && kept * 10 < total * 4 {
            // a word-by-word diff of a full rewrite is unreadable; show the answer as voted instead
            self.line(&format!("  The revision rewrote most of the answer (kept {}% of its text). The answer as voted was:", kept * 100 / total));
            self.line(&self.p.dim(&format!("      {}", v.original.replace('\n', "\n      "))));
        } else if !v.diff.is_empty() {
            self.line(&self.p.dim("  What the revision changed (added in green, cut in red):"));
            let mut s = String::from("      ");
            for op in &v.diff {
                let piece = match op {
                    DiffOp::Same(t) => t.clone(),
                    DiffOp::Add(t) => if self.p.on { self.p.green(t) } else { format!("[+{t}+]") },
                    DiffOp::Cut(t) => if self.p.on { self.p.red(t) } else { format!("[-{t}-]") },
                };
                s.push_str(&piece.replace('\n', "\n      "));
            }
            self.line(&s);
        }
        for c in &v.standing {
            let s = format!("  {} Still standing against {}: {} “{}”", self.p.yellow("!"), c.stance.letter, c.stance.point, c.stance.quote);
            self.line(&s);
        }
        self.line("");
        self.line(&self.p.bold("The council's answer:"));
        self.line(&v.final_answer);
    }
}
