//! `agora`: Agora AI in a terminal.
//!
//! ```text
//! agora models                                  the models Ollama has installed
//! agora ask --models a,b,c [options] QUESTION   convene a council and watch it deliberate
//! agora glass MODEL | --file PATH [options]     open the glass seat: tokens, candidates, attention, logit lens
//! agora replay FILE                             replay a saved transcript
//! ```

mod paint;
mod view;

use std::collections::{HashMap, HashSet};
use std::io::IsTerminal;
use std::process::ExitCode;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use agora_core::council::{Config, Council, Outcome, Request};
use agora_core::prompts::Role;
use agora_core::transcript::{Depth, Seat, Transcript};
use agora_glass::sample::Sampler;
use agora_glass::{chatml, generate, GenStep, Model, Tokenizer, TraceLevel};
use agora_ollama::{is_cloud_name, ChatOptions, ChatPiece, Client, OllamaError, Planner, TokenProb};

use crate::paint::Paint;
use crate::view::View;

const USAGE: &str = "Agora AI: a council of local AI models that answer, discuss, and vote.

Usage:
  agora models [--url URL]
  agora ask --models MODEL,MODEL[,...] [--depth quick|full|deep] [--seed N]
            [--glass MODEL | --glass-file PATH] [--out FILE] [--url URL] QUESTION
  agora glass MODEL | --file PATH [--prompt TEXT] [--tokens N] [--greedy] [--lens]
  agora replay FILE

Options:
  --url URL        where Ollama listens (default http://127.0.0.1:11434; only this computer is allowed)
  --models LIST    two to eight installed models, separated by commas
  --depth D        quick (draft, vote), full (one round of discussion and a revision; the default), deep (two rounds)
  --seed N         the seed for the shuffle, so a run can be repeated
  --glass MODEL    add the glass seat, running this Ollama model's file inside Agora (for example smollm2:135m)
  --glass-file P   add the glass seat from a GGUF file
  --out FILE       save the transcript as JSON
  --tokens N       how many tokens the glass seat may write (default 200; in a council 300)
  --greedy         always take the most likely token
  --lens           show the logit lens: the best guess after every layer (slower)
  --no-color       plain text
";

struct Args {
    cmd: String,
    flags: HashMap<String, String>,
    switches: HashSet<String>,
    rest: Vec<String>,
}

const VALUE_FLAGS: &[&str] = &["--url", "--models", "--depth", "--seed", "--glass", "--glass-file", "--out", "--tokens", "--prompt", "--file", "--temperature"];
const SWITCHES: &[&str] = &["--no-color", "--greedy", "--lens", "--help", "-h"];

fn parse(argv: &[String]) -> Result<Args, String> {
    let mut a = Args { cmd: String::new(), flags: HashMap::new(), switches: HashSet::new(), rest: Vec::new() };
    let mut i = 0;
    while i < argv.len() {
        let s = &argv[i];
        if let Some((k, v)) = s.split_once('=').filter(|(k, _)| VALUE_FLAGS.contains(k)) {
            a.flags.insert(k.to_string(), v.to_string());
        } else if VALUE_FLAGS.contains(&s.as_str()) {
            let v = argv.get(i + 1).ok_or_else(|| format!("{s} needs a value"))?;
            a.flags.insert(s.clone(), v.clone());
            i += 1;
        } else if SWITCHES.contains(&s.as_str()) {
            a.switches.insert(s.clone());
        } else if s.starts_with("--") {
            return Err(format!("unknown option {s}"));
        } else if a.cmd.is_empty() {
            a.cmd = s.clone();
        } else {
            a.rest.push(s.clone());
        }
        i += 1;
    }
    Ok(a)
}

fn paint(a: &Args) -> Paint {
    Paint { on: !a.switches.contains("--no-color") && std::env::var_os("NO_COLOR").is_none() && std::io::stdout().is_terminal() }
}

fn client(a: &Args) -> Result<Client, String> {
    Client::new(a.flags.get("--url").map(String::as_str).unwrap_or(Client::DEFAULT_URL)).map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let a = match parse(&argv) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("agora: {e}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    if a.switches.contains("--help") || a.switches.contains("-h") || a.cmd.is_empty() || a.cmd == "help" {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let result = match a.cmd.as_str() {
        "models" => models(&a),
        "ask" => ask(&a),
        "glass" => glass(&a),
        "replay" => replay(&a),
        other => {
            eprintln!("agora: there is no command {other:?}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("agora: {e}");
            ExitCode::from(1)
        }
    }
}

fn models(a: &Args) -> Result<(), String> {
    let c = client(a)?;
    let p = paint(a);
    let version = c.version().map_err(|e| e.to_string())?;
    let tags = c.tags().map_err(|e| e.to_string())?;
    println!("{} {}", p.bold("Ollama"), p.dim(&format!("{version} at {}", c.url())));
    if tags.is_empty() {
        println!("No models are installed. Install one with `ollama pull MODEL`, for example `ollama pull smollm2:135m`.");
    }
    for t in tags {
        let gb = t.size as f64 / 1e9;
        println!(
            "  {:<32} {:>7.2} GB  {}",
            t.name,
            gb,
            p.dim(&[t.family, t.parameter_size, t.quantization].into_iter().flatten().collect::<Vec<_>>().join(", "))
        );
    }
    Ok(())
}

fn role(r: Role) -> &'static str {
    match r {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
    }
}

struct Glass {
    name: String,
    model: Model,
    tok: Tokenizer,
}

fn load_glass(path: &std::path::Path, name: String) -> Result<Glass, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("could not read {}: {e}", path.display()))?;
    let (model, g) = Model::load(&bytes).map_err(|e| format!("the glass seat cannot run {}: {e}", path.display()))?;
    let tok = Tokenizer::from_gguf(&g).map_err(|e| format!("the glass seat cannot read the tokenizer in {}: {e}", path.display()))?;
    Ok(Glass { name, model, tok })
}

fn resolve_glass(a: &Args, c: Option<&Client>, model_flag: &str, file_flag: &str) -> Result<Option<Glass>, String> {
    if let Some(f) = a.flags.get(file_flag) {
        let path = std::path::PathBuf::from(f);
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| f.clone());
        return load_glass(&path, name).map(Some);
    }
    if let Some(m) = a.flags.get(model_flag) {
        let c = c.ok_or("no Ollama client")?;
        let path = c.model_file(m).map_err(|e| e.to_string())?;
        return load_glass(&path, m.clone()).map(Some);
    }
    Ok(None)
}

fn seed_of(a: &Args) -> Result<u32, String> {
    match a.flags.get("--seed") {
        Some(s) => s.parse().map_err(|_| format!("--seed must be a whole number from 0 to 4294967295, not {s:?}")),
        None => Ok(SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.subsec_nanos() ^ d.as_secs() as u32).unwrap_or(1)),
    }
}

fn glass_reply(gl: &Glass, r: &Request, max_tokens: usize, seed: u32, piece: &mut dyn FnMut(&ChatPiece)) -> Outcome {
    let turns: Vec<(&str, &str)> = r.messages.iter().map(|m| (role(m.role), m.content.as_str())).collect();
    let prompt = chatml(&turns);
    let mut sampler = Sampler::new(0.7, 40, 0.95, seed ^ (r.id as u32).wrapping_mul(0x9E37_79B9));
    let t0 = Instant::now();
    let mut on_step = |s: &GenStep| {
        let top = s.candidates.iter().map(|c| (gl.tok.display(c.id), (c.prob as f64).ln())).collect();
        piece(&ChatPiece { text: s.text.clone(), tokens: vec![TokenProb { token: s.shown.clone(), logprob: (s.prob as f64).ln(), top }], ..ChatPiece::default() });
    };
    match generate(&gl.model, &gl.tok, &prompt, max_tokens, &mut sampler, TraceLevel::Off, &mut on_step) {
        Ok(g) => Outcome::Text { text: g.text, tokens: Some(g.ids.len() as u64), ms: Some(t0.elapsed().as_millis() as u64) },
        Err(e) => Outcome::Failed(format!("the glass seat stopped: {e}")),
    }
}

fn ask(a: &Args) -> Result<(), String> {
    let question = a.rest.join(" ");
    if question.trim().is_empty() {
        return Err("ask needs a question, for example: agora ask --models llama3.2,qwen3 \"Why is the sky blue?\"".into());
    }
    let c = client(a)?;
    c.version().map_err(|e| e.to_string())?;
    let installed: Vec<String> = c.tags().map_err(|e| e.to_string())?.into_iter().map(|t| t.name).collect();
    let wanted: Vec<String> = a.flags.get("--models").map(|s| s.split(',').map(|m| m.trim().to_string()).filter(|m| !m.is_empty()).collect()).unwrap_or_default();
    if wanted.is_empty() {
        return Err("ask needs --models with two or more installed models; `agora models` lists them".into());
    }
    let mut seats = Vec::new();
    for m in &wanted {
        if is_cloud_name(m) {
            return Err(format!(
                "{m} is one of Ollama's cloud models: it runs on Ollama's servers, so the council's words would leave this computer. Agora seats local models only."
            ));
        }
        let found = installed.iter().find(|i| *i == m || i.strip_suffix(":latest") == Some(m.as_str()));
        let Some(name) = found else {
            return Err(OllamaError::ModelMissing(m.clone()).to_string());
        };
        let mut id = m.split(':').next().unwrap_or(m).to_string();
        let mut k = 2;
        while seats.iter().any(|s: &Seat| s.id == id) {
            id = format!("{}#{k}", m.split(':').next().unwrap_or(m));
            k += 1;
        }
        seats.push(Seat { id, model: name.clone(), glass: false });
    }
    let gl = resolve_glass(a, Some(&c), "--glass", "--glass-file")?;
    if let Some(g) = &gl {
        seats.push(Seat { id: "glass".into(), model: g.name.clone(), glass: true });
    }
    let depth = match a.flags.get("--depth").map(String::as_str).unwrap_or("full") {
        "quick" => Depth::Quick,
        "full" => Depth::Full,
        "deep" => Depth::Deep,
        d => return Err(format!("--depth is quick, full, or deep, not {d:?}")),
    };
    let seed = seed_of(a)?;
    let max_glass: usize = a.flags.get("--tokens").and_then(|t| t.parse().ok()).unwrap_or(300);
    let mut council = Council::new(Config { question, seats, depth, seed }, 0).map_err(|e| e.to_string())?;
    let mut view = View::new(paint(a), false);
    let opts = ChatOptions::default();
    let mut planner = Planner::new();
    let start = Instant::now();
    view.flush(council.transcript());
    while !council.is_done() {
        let reqs = council.take_requests();
        if reqs.is_empty() {
            break;
        }
        for r in reqs {
            view.start_request(&r);
            let t0 = Instant::now();
            let mut on_piece = |p: &ChatPiece| {
                if !p.thinking.is_empty() {
                    view.thinking(&p.thinking);
                }
                if !p.text.is_empty() {
                    view.piece(&p.text, p.tokens.first().map(|t| t.logprob.exp()));
                }
            };
            let outcome = if r.glass {
                match &gl {
                    Some(g) => glass_reply(g, &r, max_glass, seed, &mut on_piece),
                    None => Outcome::Failed("the glass seat is not loaded".into()),
                }
            } else {
                let o = planner.options_for(&c, &r.model, &r.messages, &opts);
                match c.chat(&r.model, &r.messages, &o, &mut on_piece) {
                    Ok(s) => Outcome::Text { text: s.text, tokens: s.tokens, ms: Some(t0.elapsed().as_millis() as u64) },
                    Err(e) => Outcome::Failed(e.to_string()),
                }
            };
            view.end_request();
            council.deliver(r.id, outcome, start.elapsed().as_millis() as u64);
            view.flush(council.transcript());
        }
    }
    if let Some(path) = a.flags.get("--out") {
        std::fs::write(path, council.transcript().to_json()).map_err(|e| format!("could not save the transcript to {path}: {e}"))?;
        println!("\nTranscript saved to {path}.");
    }
    Ok(())
}

fn glass(a: &Args) -> Result<(), String> {
    let p = paint(a);
    let gl = if a.flags.contains_key("--file") {
        resolve_glass(a, None, "", "--file")?
    } else {
        let m = a.rest.first().ok_or("glass needs a model name or --file PATH")?;
        let c = client(a)?;
        let path = c.model_file(m).map_err(|e| e.to_string())?;
        Some(load_glass(&path, m.clone())?)
    }
    .ok_or("glass needs a model")?;
    let bytes_note = format!("{:.1} MB of weights in memory", gl.model.weight_bytes() as f64 / 1e6);
    let c = &gl.model.cfg;
    println!("{} {}", p.bold("The glass seat:"), gl.name);
    println!(
        "  {} layers, width {}, {} query heads sharing {} key-value heads (head size {}), feed-forward {}, vocabulary {}, context {}, rope base {}",
        c.layers, c.width, c.heads, c.kv_heads, c.head_dim, c.ffn, c.vocab, c.context, c.rope_base
    );
    println!("  {}{}", p.dim(&bytes_note), p.dim(if gl.model.tied() { "; the output layer reuses the embedding" } else { "" }));
    let text = a.flags.get("--prompt").cloned().unwrap_or_else(|| "Why is the sky blue? Answer in one sentence.".to_string());
    let prompt = chatml(&[("user", text.as_str())]);
    let pieces = gl.tok.pieces(&prompt);
    let mut all_ids: Vec<u32> = pieces.iter().flat_map(|x| x.ids.clone()).collect();
    println!("\n{} {} tokens", p.bold("Tokens in:"), all_ids.len());
    let shown: Vec<String> = all_ids.iter().map(|&id| format!("[{}]", gl.tok.display(id))).collect();
    println!("  {}", p.dim(&shown.join(" ")));
    let lens = a.switches.contains("--lens");
    let greedy = a.switches.contains("--greedy");
    let max: usize = a.flags.get("--tokens").and_then(|t| t.parse().ok()).unwrap_or(200);
    let temp: f32 = a.flags.get("--temperature").and_then(|t| t.parse().ok()).unwrap_or(0.7);
    let mut sampler = if greedy { Sampler::greedy() } else { Sampler::new(temp, 40, 0.95, seed_of(a)?) };
    println!("\n{}", p.bold("Writing, one token at a time (bar: the model's probability for the token it took):"));
    let model = &gl.model;
    let tok = &gl.tok;
    let mut on_step = |s: &GenStep| {
        let cands: Vec<String> = s.candidates.iter().map(|c| format!("{} {:.0}%", tok.display(c.id), c.prob * 100.0)).collect();
        println!("  {:>5}  {:<14} {} {:>5.1}%   {}", s.pos, tok.display(s.token), p.bar(s.prob as f64, 12), s.prob * 100.0, p.dim(&cands.join(" · ")));
        if let Some(last) = s.layers.last() {
            let n = last.attention.first().map_or(0, Vec::len);
            if n > 0 {
                let mut avg = vec![0f32; n];
                for head in &last.attention {
                    for (a, &v) in avg.iter_mut().zip(head) {
                        *a += v / last.attention.len() as f32;
                    }
                }
                let (best, w) = avg.iter().enumerate().fold((0, 0f32), |acc, (i, &v)| if v > acc.1 { (i, v) } else { acc });
                if let Some(&id) = all_ids.get(best) {
                    println!("         {}", p.dim(&format!("last layer looks back hardest at token {best} [{}], {:.0}% of its attention", tok.display(id), w * 100.0)));
                }
            }
        }
        if lens {
            let row: Vec<String> = s.layers.iter().enumerate().filter_map(|(l, t)| t.resid.as_ref().map(|r| (l, r))).map(|(l, r)| format!("L{l} {}", tok.display(model.lens(r, 1)[0].0))).collect();
            if !row.is_empty() {
                println!("         {}", p.dim(&format!("lens: {}", row.join(" → "))));
            }
        }
        all_ids.push(s.token);
    };
    let level = if lens { TraceLevel::Full } else { TraceLevel::Summary };
    let g = generate(model, tok, &prompt, max, &mut sampler, level, &mut on_step).map_err(|e| e.to_string())?;
    println!("\n{} {}", p.bold("Reply:"), g.text);
    println!("{}", p.dim(&format!("{} tokens; stopped at {}", g.ids.len(), if g.stop == agora_glass::Stop::EndToken { "the end-of-turn token" } else { "the token limit" })));
    Ok(())
}

fn replay(a: &Args) -> Result<(), String> {
    let f = a.rest.first().ok_or("replay needs a transcript file")?;
    let s = std::fs::read_to_string(f).map_err(|e| format!("could not read {f}: {e}"))?;
    let t = Transcript::from_json(&s).map_err(|e| format!("{f} is not an Agora transcript: {e}"))?;
    let mut v = View::new(paint(a), true);
    v.flush(&t);
    Ok(())
}
