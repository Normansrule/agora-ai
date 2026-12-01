//! The `agora` command against the fake Ollama.

use std::process::{Command, Output};

use agora_core::transcript::{EndReason, Event, Transcript};
use agora_glass::{gguf, Tokenizer};
use agora_testkit as fake;

fn agora(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_agora")).args(args).env_remove("NO_COLOR").output().expect("the agora binary runs")
}

fn text(o: &Output) -> (String, String) {
    (String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
}

#[test]
fn models_lists_what_ollama_has() {
    let f = fake::start(true);
    let o = agora(&["models", "--url", &f.url, "--no-color"]);
    let (out, err) = text(&o);
    assert!(o.status.success(), "{err}");
    assert!(out.contains("0.0.0-fake"));
    assert!(out.contains("test-alpha:2b") && out.contains("Q8_0"));
}

#[test]
fn ask_runs_a_council_and_saves_its_transcript() {
    let f = fake::start(true);
    let file = std::env::temp_dir().join(format!("agora-cli-test-{}.json", std::process::id()));
    let file_s = file.to_string_lossy().into_owned();
    let o = agora(&[
        "ask", "--url", &f.url, "--models", "test-alpha:2b,test-beta:4b,test-badballot:1b", "--seed", "1", "--no-color", "--out", &file_s, "Why", "is", "the", "sky", "blue?",
    ]);
    let (out, err) = text(&o);
    assert!(o.status.success(), "stdout:\n{out}\nstderr:\n{err}");
    for want in ["Question: Why is the sky blue?", "1 · Draft", "3 · Discuss, round 1", "4 · Vote", "5 · Verdict", "one reminder sent", "abstained", "Answer A wins", "Who wrote what:", "The council's answer:", "Revised by test-badballot:1b"] {
        assert!(out.contains(want), "missing {want:?} in:\n{out}");
    }
    let t = Transcript::from_json(&std::fs::read_to_string(&file).unwrap()).unwrap();
    assert!(matches!(t.events.last().map(|e| &e.event), Some(Event::Ended { reason: EndReason::Complete })));
    let _ = std::fs::remove_file(&file);

    // and the saved transcript replays
    let file2 = std::env::temp_dir().join(format!("agora-cli-replay-{}.json", std::process::id()));
    std::fs::write(&file2, t.to_json()).unwrap();
    let r = agora(&["replay", &file2.to_string_lossy(), "--no-color"]);
    let (rout, rerr) = text(&r);
    assert!(r.status.success(), "{rerr}");
    assert!(rout.contains("5 · Verdict") && rout.contains("This is the answer from test-alpha:2b"));
    let _ = std::fs::remove_file(&file2);
}

#[test]
fn a_thinking_model_shows_its_thinking_apart_from_its_answer() {
    let f = fake::start(true);
    let o = agora(&["ask", "--url", &f.url, "--models", "test-thinker:1b,test-alpha:2b", "--depth", "quick", "--seed", "4", "--no-color", "Why?"]);
    let (out, err) = text(&o);
    assert!(o.status.success(), "stdout:\n{out}\nstderr:\n{err}");
    assert!(out.contains("(thinking) Let me weigh the letters before I answer."), "{out}");
    assert!(out.contains("This is the answer from test-thinker:1b."), "{out}");
}

#[test]
fn a_missing_model_is_named_with_the_fix() {
    let f = fake::start(true);
    let o = agora(&["ask", "--url", &f.url, "--models", "test-alpha:2b,nope:1b", "--no-color", "Why?"]);
    let (_, err) = text(&o);
    assert_eq!(o.status.code(), Some(1));
    assert!(err.contains("ollama pull nope:1b"), "{err}");
}

#[test]
fn a_cloud_model_is_refused_before_anything_is_sent() {
    let f = fake::start(true);
    let o = agora(&["ask", "--url", &f.url, "--models", "test-alpha:2b,glm-4.6:cloud", "--no-color", "Why?"]);
    let (out, err) = text(&o);
    assert_eq!(o.status.code(), Some(1));
    assert!(err.contains("cloud models") && err.contains("local models only"), "{err}");
    assert!(!out.contains("1 · Draft"));
}

#[test]
fn ollama_not_running_is_explained() {
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let o = agora(&["models", "--url", &format!("http://127.0.0.1:{port}")]);
    let (_, err) = text(&o);
    assert_eq!(o.status.code(), Some(1));
    assert!(err.contains("Ollama is not running"), "{err}");
}

#[test]
fn a_remote_address_is_refused() {
    let o = agora(&["models", "--url", "http://example.com:11434"]);
    let (_, err) = text(&o);
    assert_eq!(o.status.code(), Some(1));
    assert!(err.contains("only talks to Ollama on this computer"), "{err}");
}

#[test]
fn the_glass_seat_joins_a_council_through_ollamas_model_file() {
    // The tiny test model has a 256-token context. With this question the drafting prompt alone is 292 of its
    // tokens (counted with tests/vectors/glass/tokenizer.json), so it is marked absent at once; what this checks is
    // that the file is found through Ollama, loaded, asked, and its failure handled.
    let f = fake::start(true);
    let q = "Why is the sky blue, and why does it turn red and orange at sunset when the light crosses more air?";
    let o = agora(&["ask", "--url", &f.url, "--models", "test-alpha:2b,test-beta:4b", "--glass", fake::GLASS_MODEL, "--depth", "quick", "--seed", "3", "--no-color", q]);
    let (out, err) = text(&o);
    assert!(o.status.success(), "stdout:\n{out}\nstderr:\n{err}");
    assert!(out.contains("the glass seat"), "{out}");
    assert!(out.contains("was absent while drafting") && out.contains("context"), "{out}");
    assert!(out.contains("The council's answer:"));
}

#[test]
fn glass_shows_tokens_candidates_attention_and_the_lens() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/vectors/glass/tiny-q8_0.gguf");
    let o = agora(&["glass", "--file", path, "--prompt", "Which answer is best?", "--tokens", "6", "--greedy", "--lens", "--no-color"]);
    let (out, err) = text(&o);
    assert!(o.status.success(), "stdout:\n{out}\nstderr:\n{err}");
    assert!(out.contains("2 layers, width 64, 4 query heads sharing 2 key-value heads"), "{out}");
    assert!(out.contains("Tokens in: 27 tokens"), "{out}");
    assert!(out.contains("lens: L0 ") && out.contains(" → L1 "), "{out}");
    assert!(out.contains("looks back hardest at token"), "{out}");
    // the six greedy tokens of tests/vectors/glass/forward.json, as the tokenizer shows them
    let bytes = std::fs::read(path).unwrap();
    let tok = Tokenizer::from_gguf(&gguf::parse(&bytes).unwrap()).unwrap();
    let fw: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/vectors/glass/forward.json")).unwrap()).unwrap();
    for id in fw["files"]["tiny-q8_0.gguf"]["greedy"].as_array().unwrap() {
        let shown = tok.display(id.as_u64().unwrap() as u32);
        assert!(out.contains(&shown), "missing token {shown:?}");
    }
    assert!(out.contains("6 tokens; stopped at the token limit"));
}

#[test]
fn bad_usage_says_how() {
    let o = agora(&["frobnicate"]);
    assert_eq!(o.status.code(), Some(2));
    let o = agora(&["ask", "--depth"]);
    assert_eq!(o.status.code(), Some(2));
    let o = agora(&["--help"]);
    assert!(o.status.success());
    assert!(text(&o).0.contains("agora ask --models"));
}
