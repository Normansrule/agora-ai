//! The deliberation, driven by scripted members: every stage, every depth, and the ways a member can fail.

use agora_core::council::{Config, ConveneError, Council, Outcome, Request};
use agora_core::transcript::{Depth, EndReason, Event, Lettered, Seat, Stage, Task, Transcript};
use agora_core::FlagKind;

fn seats(ids: &[&str]) -> Vec<Seat> {
    ids.iter().map(|id| Seat { id: id.to_string(), model: format!("test-{id}:1b"), glass: false }).collect()
}

fn config(ids: &[&str], depth: Depth) -> Config {
    Config { question: "Why is the sky blue?".into(), seats: seats(ids), depth, seed: 2026 }
}

/// Runs a council to the end. `member` sees each request and the letter-to-seat order so far.
fn run(cfg: Config, mut member: impl FnMut(&Request, &[Lettered]) -> Outcome) -> Council {
    let mut c = Council::new(cfg, 0).expect("convenes");
    let mut t = 0;
    for _ in 0..40 {
        if c.is_done() {
            return c;
        }
        let reqs = c.take_requests();
        assert!(!reqs.is_empty(), "the council stalled at {:?} with {} waiting", c.stage(), c.waiting());
        for r in reqs {
            t += 10;
            let order = c.order().to_vec();
            let o = member(&r, &order);
            c.deliver(r.id, o, t);
        }
    }
    panic!("the council did not finish");
}

const A: &str = "Blue light scatters more than red light, so the sky looks blue at noon.";
const B: &str = "Sunlight scatters off air molecules, and shorter wavelengths scatter most, so the sky looks blue. At sunset the light crosses more air and the sky turns red.";
const C: &str = "The sky reflects the ocean, which is why it is blue.";
const B_REVISED: &str = "Sunlight scatters off air molecules, and shorter wavelengths scatter most, so the sky looks blue. At sunset the light crosses more air, so mostly reds and oranges reach you.";

fn letter_of(order: &[Lettered], seat: &str) -> String {
    order.iter().find(|o| o.seat == seat).map(|o| o.letter.clone()).expect("seat has a letter")
}

/// a, b, and c behave; everyone thinks b's answer is best, c's answer is wrong, and a misquotes b once.
/// Seats that are not in the council (or have no answer) are left out of stances and rankings.
fn good_member(r: &Request, order: &[Lettered]) -> Outcome {
    let l = |s: &str| order.iter().find(|o| o.seat == s).map(|o| o.letter.clone());
    match r.task {
        Task::Draft => Outcome::text(match r.seat.as_str() { "a" => A, "b" => B, _ => C }),
        Task::Critique { .. } => {
            let mut st = Vec::new();
            if r.seat != "c" {
                if let Some(lc) = l("c") {
                    st.push(format!(r#"{{"answer":"{lc}","stance":"object","point":"The sky does not reflect the ocean.","quote":"reflects the ocean"}}"#));
                }
            }
            if r.seat == "a" {
                if let Some(lb) = l("b") {
                    st.push(format!(r#"{{"answer":"{lb}","stance":"object","point":"Misquoted on purpose.","quote":"the moon is cheese"}}"#));
                }
            }
            if r.seat == "c" {
                if let Some(lb) = l("b") {
                    st.push(format!(r#"{{"answer":"{lb}","stance":"object","point":"Sunsets are not only red.","quote":"the sky turns red"}}"#));
                }
                if let Some(la) = l("a") {
                    st.push(format!(r#"{{"answer":"{la}","stance":"agree","point":"Fine.","quote":""}}"#));
                }
            }
            Outcome::text(format!("My reading.\n{{\"stances\":[{}]}}", st.join(",")))
        }
        Task::Ballot => {
            let want: [&str; 2] = match r.seat.as_str() {
                "a" => ["b", "c"],
                "b" => ["a", "c"],
                _ => ["b", "a"],
            };
            let ranking: Vec<String> = want.iter().filter_map(|s| l(s)).collect();
            Outcome::text(format!("Reasons.\n{{\"ranking\": {:?}}}", ranking))
        }
        Task::Revise => Outcome::text(B_REVISED),
        Task::Merge => Outcome::text("merged"),
    }
}

fn stages(t: &Transcript) -> Vec<(Stage, usize)> {
    t.events.iter().filter_map(|e| match &e.event { Event::Stage { stage, round } => Some((*stage, *round)), _ => None }).collect()
}

#[test]
fn a_full_council_drafts_discusses_votes_and_revises() {
    let c = run(config(&["a", "b", "c"], Depth::Full), good_member);
    let t = c.transcript();
    assert_eq!(stages(t), vec![(Stage::Draft, 0), (Stage::Shuffle, 0), (Stage::Discuss, 1), (Stage::Vote, 0), (Stage::Verdict, 0)]);
    let v = c.verdict().expect("a verdict");
    assert_eq!(v.winner_seat.as_deref(), Some("b"));
    assert!(v.revised && !v.merged);
    assert_eq!(v.original, B);
    assert_eq!(v.final_answer, B_REVISED);
    assert!(!v.diff.is_empty());
    assert!(v.standing.is_empty(), "the revision removed the words c objected to");
    assert!(matches!(t.events.last().map(|e| &e.event), Some(Event::Ended { reason: EndReason::Complete })));
    // a's misquote was checked and marked not found; c's objection to b was found where it is
    let a_crit = t.events.iter().find_map(|e| match &e.event { Event::Critiqued { seat, stances, .. } if seat == "a" => Some(stances.clone()), _ => None }).unwrap();
    assert!(a_crit.iter().any(|s| s.stance.quote == "the moon is cheese" && s.quote_found == Some(false)));
    let c_crit = t.events.iter().find_map(|e| match &e.event { Event::Critiqued { seat, stances, .. } if seat == "c" => Some(stances.clone()), _ => None }).unwrap();
    let red = c_crit.iter().find(|s| s.stance.quote == "the sky turns red").unwrap();
    assert_eq!(red.quote_found, Some(true));
    let (s, e) = (red.start.unwrap(), red.end.unwrap());
    assert_eq!(B.chars().skip(s).take(e - s).collect::<String>(), "the sky turns red");
    // b is first on two ballots out of three
    let tally = c.tally().unwrap();
    let lb = c.own_letter("b").unwrap();
    assert_eq!(tally.winner.as_deref(), Some(lb.as_str()));
    assert_eq!(tally.firsts[&lb], 2);
}

#[test]
fn the_revision_prompt_carries_the_objections_and_the_fence() {
    let mut seen = None;
    run(config(&["a", "b", "c"], Depth::Full), |r, o| {
        if r.task == Task::Revise {
            seen = Some(r.messages.clone());
        }
        good_member(r, o)
    });
    let m = seen.expect("the winner was asked to revise");
    let user = &m[1].content;
    assert!(user.contains("Revise your answer"));
    assert!(user.contains("Sunsets are not only red."));
    assert!(user.contains("the sky turns red"));
}

#[test]
fn a_quick_council_skips_discussion_and_revision() {
    let mut asked = Vec::new();
    let c = run(config(&["a", "b", "c"], Depth::Quick), |r, o| {
        asked.push(r.task);
        good_member(r, o)
    });
    assert!(asked.iter().all(|t| matches!(t, Task::Draft | Task::Ballot)));
    let v = c.verdict().unwrap();
    assert!(!v.revised);
    assert_eq!(v.final_answer, v.original);
    assert_eq!(stages(c.transcript()), vec![(Stage::Draft, 0), (Stage::Shuffle, 0), (Stage::Vote, 0), (Stage::Verdict, 0)]);
}

#[test]
fn a_deep_council_shows_round_one_to_round_two() {
    let mut round2 = Vec::new();
    let c = run(config(&["a", "b", "c"], Depth::Deep), |r, o| {
        if r.task == (Task::Critique { round: 2 }) {
            round2.push(r.messages[1].content.clone());
        }
        good_member(r, o)
    });
    assert_eq!(stages(c.transcript()).iter().filter(|(s, _)| *s == Stage::Discuss).count(), 2);
    assert_eq!(round2.len(), 3);
    assert!(round2.iter().all(|u| u.contains("the author of answer") && u.contains("reflects the ocean")));
}

#[test]
fn an_absent_member_still_votes_on_every_answer() {
    let mut ballot_prompt = String::new();
    let c = run(config(&["a", "b", "c"], Depth::Full), |r, o| {
        if r.seat == "c" && r.task == Task::Draft {
            return Outcome::Failed("timed out".into());
        }
        if r.seat == "c" && r.task == Task::Ballot {
            ballot_prompt = r.messages[1].content.clone();
            let l = |s: &str| letter_of(o, s);
            return Outcome::text(format!("{{\"ranking\": [\"{}\", \"{}\"]}}", l("b"), l("a")));
        }
        good_member(r, o)
    });
    assert_eq!(c.order().len(), 2);
    assert!(ballot_prompt.contains("Letters you may rank: A, B"));
    assert!(ballot_prompt.contains("no answer of your own"));
    assert!(c.transcript().events.iter().any(|e| matches!(&e.event, Event::Absent { seat, task: Task::Draft, .. } if seat == "c")));
    assert_eq!(c.verdict().unwrap().winner_seat.as_deref(), Some("b"));
}

#[test]
fn one_answer_is_not_enough_for_a_vote() {
    let c = run(config(&["a", "b"], Depth::Full), |r, o| {
        if r.seat == "b" {
            return Outcome::text("   ");
        }
        good_member(r, o)
    });
    assert!(c.verdict().is_none());
    assert!(matches!(c.transcript().events.last().map(|e| &e.event), Some(Event::Ended { reason: EndReason::TooFewAnswers })));
}

#[test]
fn a_missing_json_block_gets_one_reminder_then_an_abstention() {
    let mut second_tries = Vec::new();
    let c = run(config(&["a", "b", "c"], Depth::Quick), |r, o| {
        if r.task == Task::Ballot && r.attempt == 2 {
            second_tries.push((r.seat.clone(), r.messages.last().unwrap().content.clone()));
        }
        match (r.seat.as_str(), r.task, r.attempt) {
            ("a", Task::Ballot, 1) => Outcome::text("They are all good."),
            ("c", Task::Ballot, _) => Outcome::text("I would rather not choose."),
            _ => good_member(r, o),
        }
    });
    assert_eq!(second_tries.len(), 2);
    assert!(second_tries.iter().all(|(_, m)| m.contains("\"ranking\"")));
    let t = c.transcript();
    assert_eq!(t.events.iter().filter(|e| matches!(e.event, Event::Retry { .. })).count(), 2);
    let voted: Vec<(String, bool)> = t.events.iter().filter_map(|e| match &e.event { Event::Voted { seat, abstained, .. } => Some((seat.clone(), *abstained)), _ => None }).collect();
    assert!(voted.contains(&("a".to_string(), false)), "a answered the reminder");
    assert!(voted.contains(&("c".to_string(), true)), "c abstained after the reminder");
    let abst = t.events.iter().find_map(|e| match &e.event { Event::Tallied { abstentions, .. } => Some(*abstentions), _ => None });
    assert_eq!(abst, Some(1));
}

#[test]
fn an_empty_reply_gets_one_reminder() {
    let mut tries = 0;
    let c = run(config(&["a", "b", "c"], Depth::Full), |r, o| {
        if r.task == Task::Revise {
            tries += 1;
            if r.attempt == 1 {
                return Outcome::text("");
            }
            assert!(r.messages.last().unwrap().content.contains("Revise your answer"));
        }
        good_member(r, o)
    });
    assert_eq!(tries, 2);
    let v = c.verdict().unwrap();
    assert!(v.revised, "the reminder brought the revision");
    assert!(c.transcript().events.iter().any(|e| matches!(&e.event, Event::Retry { reason, task: Task::Revise, .. } if reason == "an empty reply")));
}

#[test]
fn a_ranking_with_a_copied_placeholder_is_asked_again() {
    // llama3.2 did this in a real council: it wrote that B was best, then copied "<best>" from the form
    let mut retried = String::new();
    let c = run(config(&["a", "b", "c"], Depth::Quick), |r, o| {
        if r.task == Task::Ballot && r.seat == "c" {
            let lb = o.iter().find(|x| x.seat == "b").unwrap().letter.clone();
            let la = o.iter().find(|x| x.seat == "a").unwrap().letter.clone();
            if r.attempt == 1 {
                return Outcome::text(format!("B is best.\n{{\"ranking\": [\"<best>\", \"{la}\"]}}"));
            }
            retried = r.messages.last().unwrap().content.clone();
            return Outcome::text(format!("{{\"ranking\": [\"{lb}\", \"{la}\"]}}"));
        }
        good_member(r, o)
    });
    assert!(retried.contains("\"<best>\", which is not one of the letters") && retried.contains("Letters you may rank:"), "{retried}");
    let voted = c.transcript().events.iter().find_map(|e| match &e.event { Event::Voted { seat, ranking, .. } if seat == "c" => ranking.clone(), _ => None }).unwrap();
    assert_eq!(voted.len(), 2, "the second ballot counted in full");
}

#[test]
fn a_placeholder_quote_counts_as_no_quote() {
    let c = run(config(&["a", "b", "c"], Depth::Full), |r, o| {
        if matches!(r.task, Task::Critique { .. }) && r.seat == "a" {
            let lb = o.iter().find(|x| x.seat == "b").unwrap().letter.clone();
            let lc = o.iter().find(|x| x.seat == "c").unwrap().letter.clone();
            return Outcome::text(format!(
                r#"{{"stances":[{{"answer":"{lb}","stance":"object","point":"Vague.","quote":"empty"}},{{"answer":"{lc}","stance":"object","point":"Wrong.","quote":"<the exact words you dispute>"}}]}}"#
            ));
        }
        good_member(r, o)
    });
    let st = c.transcript().events.iter().find_map(|e| match &e.event { Event::Critiqued { seat, stances, .. } if seat == "a" => Some(stances.clone()), _ => None }).unwrap();
    assert_eq!(st.len(), 2);
    assert!(st.iter().all(|s| s.stance.quote.is_empty() && s.quote_found.is_none()));
}

#[test]
fn a_tie_is_merged_by_the_author_of_the_first_tied_answer_and_flagged() {
    let mut merger = None;
    let c = run(config(&["a", "b"], Depth::Full), |r, o| {
        let l = |s: &str| letter_of(o, s);
        match r.task {
            Task::Ballot => Outcome::text(format!("{{\"ranking\": [\"{}\"]}}", l(if r.seat == "a" { "b" } else { "a" }))),
            Task::Merge => {
                merger = Some(r.seat.clone());
                Outcome::text("A merged answer about scattering.")
            }
            _ => good_member(r, o),
        }
    });
    let v = c.verdict().unwrap();
    assert_eq!(v.tied, vec!["A".to_string(), "B".to_string()]);
    assert!(v.merged && !v.revised);
    assert_eq!(merger.as_deref(), c.order().iter().find(|x| x.letter == "A").map(|x| x.seat.as_str()));
    let flags = c.transcript().events.iter().find_map(|e| match &e.event { Event::Tallied { flags, .. } => Some(flags.clone()), _ => None }).unwrap();
    assert!(flags.iter().any(|f| f.kind == FlagKind::MutualFirst));
}

#[test]
fn nobody_voting_ends_without_a_verdict() {
    let c = run(config(&["a", "b"], Depth::Quick), |r, o| if r.task == Task::Ballot { Outcome::Failed("unloaded".into()) } else { good_member(r, o) });
    assert!(c.verdict().is_none());
    assert!(matches!(c.transcript().events.last().map(|e| &e.event), Some(Event::Ended { reason: EndReason::NoBallots })));
}

#[test]
fn the_same_seed_and_replies_give_the_same_record() {
    let a = run(config(&["a", "b", "c"], Depth::Full), good_member).transcript().to_json();
    let b = run(config(&["a", "b", "c"], Depth::Full), good_member).transcript().to_json();
    assert_eq!(a, b);
    let back = Transcript::from_json(&a).unwrap();
    assert_eq!(back.to_json(), a, "a saved transcript reads back unchanged");
}

#[test]
fn repeated_and_unknown_replies_are_ignored() {
    let mut c = Council::new(config(&["a", "b"], Depth::Quick), 0).unwrap();
    let reqs = c.take_requests();
    c.deliver(reqs[0].id, Outcome::text(A), 1);
    c.deliver(reqs[0].id, Outcome::text("again"), 2);
    c.deliver(999, Outcome::text("who?"), 3);
    assert_eq!(c.stage(), Stage::Draft);
    assert_eq!(c.waiting(), 1);
}

#[test]
fn a_council_needs_a_question_and_two_to_nine_distinct_seats() {
    let mut cfg = config(&["a", "b"], Depth::Full);
    cfg.question = "  ".into();
    assert_eq!(Council::new(cfg, 0).err(), Some(ConveneError::NoQuestion));
    assert_eq!(Council::new(config(&["a"], Depth::Full), 0).err(), Some(ConveneError::TooFewSeats(1)));
    let ten: Vec<String> = (0..10).map(|i| format!("s{i}")).collect();
    let ten: Vec<&str> = ten.iter().map(String::as_str).collect();
    assert_eq!(Council::new(config(&ten, Depth::Full), 0).err(), Some(ConveneError::TooManySeats(10)));
    assert_eq!(Council::new(config(&["a", "a"], Depth::Full), 0).err(), Some(ConveneError::DuplicateSeat("a".into())));
}
