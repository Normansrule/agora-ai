//! The client against the Rust fake Ollama, and a whole council run through it.

use agora_testkit as fake;

use std::time::Duration;

use agora_core::prompts::Message;
use agora_core::{Config, Council, Depth, Event, Seat};
use agora_ollama::{drive, ChatOptions, ChatPiece, Client, OllamaError, Planner};

fn client() -> Client {
    Client::new(&fake::start(true).url).unwrap()
}

#[test]
fn version_and_installed_models() {
    let c = client();
    assert_eq!(c.version().unwrap(), "0.0.0-fake");
    let tags = c.tags().unwrap();
    assert_eq!(tags.len(), 8);
    let alpha = tags.iter().find(|t| t.name == "test-alpha:2b").unwrap();
    assert_eq!(alpha.quantization.as_deref(), Some("Q8_0"));
    assert_eq!(alpha.parameter_size.as_deref(), Some("2B"));
}

#[test]
fn show_gives_the_shape_under_gguf_key_names() {
    let c = client();
    let s = c.show("test-gamma:moe", true).unwrap();
    assert_eq!(s["model_info"]["general.architecture"], "qwen3moe");
    assert_eq!(s["model_info"]["qwen3moe.expert_count"], 8);
    assert_eq!(s["tensors"].as_array().unwrap().len(), 1 + 3);
    assert_eq!(c.show("no-such:model", false), Err(OllamaError::ModelMissing("no-such:model".into())));
}

#[test]
fn a_model_file_is_found_through_ollama() {
    let f = fake::start(true);
    let c = Client::new(&f.url).unwrap();
    assert_eq!(c.model_file(fake::GLASS_MODEL).unwrap(), f.blob);
    assert!(matches!(c.model_file("test-alpha:2b"), Err(OllamaError::Json(_))), "the fake gives no modelfile for the others");
}

#[test]
fn a_chat_streams_word_by_word_with_log_probabilities() {
    let c = client();
    let mut pieces: Vec<ChatPiece> = Vec::new();
    let stats = c.chat("test-alpha:2b", &[Message::user("Why is the sky blue?")], &ChatOptions::default(), &mut |p: &ChatPiece| pieces.push(p.clone())).unwrap();
    assert!(stats.text.starts_with("This is the answer from test-alpha:2b."));
    assert_eq!(stats.tokens, Some(pieces.len() as u64));
    assert_eq!(pieces.iter().map(|p| p.text.as_str()).collect::<String>(), stats.text);
    assert!(pieces.iter().all(|p| p.tokens.len() == 1 && p.tokens[0].top.len() == 5));
    assert!(pieces.iter().all(|p| p.tokens[0].logprob <= 0.0));
}

#[test]
fn a_thinking_model_thinks_apart_from_its_answer() {
    let c = client();
    let facts = c.model_facts("test-thinker:1b").unwrap();
    assert!(facts.thinks);
    assert_eq!(facts.context, Some(40960));
    assert!(!c.model_facts("test-alpha:2b").unwrap().thinks);
    let msgs = [Message::user("Why is the sky blue?")];
    let opts = Planner::new().options_for(&c, "test-thinker:1b", &msgs, &ChatOptions::default());
    assert_eq!(opts.think, Some(true));
    let mut thought = String::new();
    let stats = c.chat("test-thinker:1b", &msgs, &opts, &mut |p: &ChatPiece| thought.push_str(&p.thinking)).unwrap();
    assert_eq!(thought, "Let me weigh the letters before I answer.");
    assert_eq!(stats.thinking, thought);
    assert!(stats.text.starts_with("This is the answer from test-thinker:1b."), "the answer carries no thinking");
    // asking a model that cannot think to think is an error, so the planner never does
    let wrong = ChatOptions { think: Some(true), ..ChatOptions::default() };
    assert!(matches!(c.chat("test-alpha:2b", &msgs, &wrong, &mut |_| {}), Err(OllamaError::Http { status: 400, .. })));
    assert_eq!(Planner::new().options_for(&c, "test-alpha:2b", &msgs, &ChatOptions::default()).think, None);
}

#[test]
fn without_log_probabilities_the_pieces_carry_text_only() {
    let c = client();
    let opts = ChatOptions { logprobs: false, ..ChatOptions::default() };
    let mut n = 0;
    c.chat("test-beta:4b", &[Message::user("hi")], &opts, &mut |p: &ChatPiece| {
        assert!(p.tokens.is_empty());
        n += 1;
    })
    .unwrap();
    assert!(n > 5);
}

#[test]
fn each_failure_has_its_own_name() {
    let c = client();
    let none = &mut |_: &ChatPiece| {};
    let msgs = [Message::user("hi")];
    assert!(matches!(c.chat("test-error:1b", &msgs, &ChatOptions::default(), none), Err(OllamaError::Http { status: 500, .. })));
    assert_eq!(c.chat("missing:1b", &msgs, &ChatOptions::default(), none), Err(OllamaError::ModelMissing("missing:1b".into())));
    let mut slow = c.clone();
    slow.read_timeout = Duration::from_millis(300);
    assert_eq!(slow.chat("test-timeout:1b", &msgs, &ChatOptions::default(), none), Err(OllamaError::Timeout));
    // nothing listening: take a free port and let it go
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let gone = Client::new(&format!("http://127.0.0.1:{port}")).unwrap();
    assert_eq!(gone.version(), Err(OllamaError::NotRunning));
}

fn council_of_three(seed: u32) -> Council {
    let seats = ["test-alpha:2b", "test-beta:4b", "test-badballot:1b"]
        .iter()
        .enumerate()
        .map(|(i, m)| Seat { id: format!("seat{}", i + 1), model: m.to_string(), glass: false })
        .collect();
    Council::new(Config { question: "Why is the sky blue?".into(), seats, depth: Depth::Full, seed }, 0).unwrap()
}

// The expected winners below come from reference/vote_ref.py: with these fake models the alpha seat ranks its
// letters in order, the beta seat in reverse, and the bad-ballot seat abstains. Seed 1 letters the seats
// C, B, A (seat1, seat2, seat3), so A (seat3) wins outright; seed 7 letters them C, A, B, and A and C tie.

#[test]
fn a_whole_council_runs_through_ollama() {
    let c = client();
    let mut council = council_of_three(1);
    let mut pieces = 0;
    drive(&c, &mut council, &ChatOptions::default(), &mut |_, _| pieces += 1);
    assert!(council.is_done());
    let v = council.verdict().expect("a verdict");
    assert_eq!(v.winner.as_deref(), Some("A"));
    assert_eq!(v.winner_seat.as_deref(), Some("seat3"));
    assert!(v.revised, "the winner revised its answer");
    assert!(v.final_answer.starts_with("Revised by test-badballot:1b"));
    assert!(pieces > 50);
    let t = council.transcript();
    // the bad ballot got one reminder, then counted as an abstention
    assert!(t.events.iter().any(|e| matches!(&e.event, Event::Retry { seat, .. } if seat == "seat3")));
    assert!(t.events.iter().any(|e| matches!(&e.event, Event::Voted { seat, abstained: true, .. } if seat == "seat3")));
    // every critique was read, two stances each
    let critiques: Vec<_> = t.events.iter().filter_map(|e| match &e.event { Event::Critiqued { stances, read, .. } => Some((stances.len(), *read)), _ => None }).collect();
    assert_eq!(critiques.len(), 3);
    assert!(critiques.iter().all(|(n, read)| *n == 2 && *read));
}

#[test]
fn a_tied_council_merges_through_ollama() {
    let c = client();
    let mut council = council_of_three(7);
    drive(&c, &mut council, &ChatOptions::default(), &mut |_, _| {});
    let v = council.verdict().expect("a verdict");
    assert_eq!(v.winner, None);
    assert_eq!(v.tied, vec!["A".to_string(), "C".to_string()]);
    assert!(v.merged);
    assert!(v.final_answer.starts_with("Revised by test-beta:4b"), "the author of A (seat2, beta) merged");
}
