//! Ollama's API, as Agora uses it.

use std::fmt;
use std::io::{self, BufRead};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::time::Duration;

use agora_core::prompts::Message;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::http;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OllamaError {
    BadUrl(String),
    /// Agora only talks to Ollama on this computer.
    NotLocal(String),
    /// Nothing is listening: Ollama is not running.
    NotRunning,
    /// No reply within the time allowed.
    Timeout,
    ModelMissing(String),
    Http { status: u16, message: String },
    /// Ollama reported an error partway through a reply.
    Stream(String),
    Io(String),
    Json(String),
}

impl fmt::Display for OllamaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OllamaError::BadUrl(u) => write!(f, "{u:?} is not an address Agora can use; it expects one like http://127.0.0.1:11434"),
            OllamaError::NotLocal(h) => write!(f, "Agora only talks to Ollama on this computer, and {h} is not this computer"),
            OllamaError::NotRunning => write!(f, "Ollama is not running. Open the Ollama app, or run `ollama serve` in a terminal, then try again"),
            OllamaError::Timeout => write!(f, "Ollama did not reply in time; a large model may still be loading"),
            OllamaError::ModelMissing(m) => write!(f, "Ollama does not have the model {m}. Run `ollama pull {m}` to download it"),
            OllamaError::Http { status, message } => write!(f, "Ollama answered with an error ({status}): {message}"),
            OllamaError::Stream(m) => write!(f, "Ollama stopped partway through a reply: {m}"),
            OllamaError::Io(m) => write!(f, "the connection to Ollama failed: {m}"),
            OllamaError::Json(m) => write!(f, "Ollama's reply could not be read: {m}"),
        }
    }
}

impl std::error::Error for OllamaError {}

fn io_error(e: io::Error) -> OllamaError {
    match e.kind() {
        io::ErrorKind::ConnectionRefused => OllamaError::NotRunning,
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => OllamaError::Timeout,
        _ => OllamaError::Io(e.to_string()),
    }
}

/// A model Ollama has installed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelTag {
    pub name: String,
    pub size: u64,
    pub family: Option<String>,
    pub parameter_size: Option<String>,
    pub quantization: Option<String>,
}

impl ModelTag {
    /// Ollama's cloud models (names ending in `:cloud` or `-cloud`) run on Ollama's servers, not this computer.
    pub fn is_cloud(&self) -> bool {
        is_cloud_name(&self.name)
    }
}

/// True for an Ollama cloud model's name. A council never seats one: its words would leave this computer.
pub fn is_cloud_name(name: &str) -> bool {
    let tag = name.rsplit_once(':').map(|(_, t)| t).unwrap_or("");
    tag == "cloud" || tag.ends_with("-cloud") || name.ends_with("-cloud")
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChatOptions {
    pub temperature: Option<f32>,
    pub seed: Option<i64>,
    /// Ask for each token's log probability, and this many alternatives (0 to 20).
    pub logprobs: bool,
    pub top_logprobs: u8,
    /// How long Ollama keeps the model loaded afterward, such as "5m".
    pub keep_alive: Option<String>,
    /// For a model that can think before answering: ask it to, and stream the thinking separately from the answer.
    /// Leave it None for other models (Ollama refuses `think` for a model that cannot).
    pub think: Option<bool>,
    /// The context window to load the model with, in tokens. Too small, and Ollama cuts the start of the prompt.
    pub num_ctx: Option<u32>,
}

impl Default for ChatOptions {
    fn default() -> Self {
        ChatOptions { temperature: None, seed: None, logprobs: true, top_logprobs: 5, keep_alive: None, think: None, num_ctx: None }
    }
}

/// What Agora needs to know about a model before asking it anything.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFacts {
    /// The longest context the model was trained for (`<architecture>.context_length`).
    pub context: Option<u64>,
    /// Whether Ollama lists "thinking" among its capabilities.
    pub thinks: bool,
}

/// Chooses each request's options from the model's facts and the prompt's size, asking Ollama once per model.
#[derive(Debug, Default)]
pub struct Planner {
    facts: std::collections::HashMap<String, ModelFacts>,
}

impl Planner {
    pub fn new() -> Self {
        Planner::default()
    }

    pub fn facts(&mut self, client: &Client, model: &str) -> ModelFacts {
        if let Some(f) = self.facts.get(model) {
            return f.clone();
        }
        let f = client.model_facts(model).unwrap_or_default();
        self.facts.insert(model.to_string(), f.clone());
        f
    }

    /// The base options plus `think` for a thinking model and a context window that holds the prompt, the
    /// thinking, and the reply: about a token per three characters of prompt, 2,048 tokens for the reply (8,192
    /// when the model thinks first), rounded up to a multiple of 1,024, at least 8,192, and no more than the model
    /// was trained for (32,768 when that is unknown).
    pub fn options_for(&mut self, client: &Client, model: &str, messages: &[Message], base: &ChatOptions) -> ChatOptions {
        let f = self.facts(client, model);
        let chars: usize = messages.iter().map(|m| m.content.chars().count()).sum();
        num_ctx_and_think(&f, chars, base)
    }
}

/// The arithmetic of [`Planner::options_for`], on its own so it can be tested without Ollama.
pub fn num_ctx_and_think(f: &ModelFacts, prompt_chars: usize, base: &ChatOptions) -> ChatOptions {
    let reply = if f.thinks { 8192 } else { 2048 };
    let want = (prompt_chars / 3 + reply) as u64;
    let rounded = want.div_ceil(1024) * 1024;
    let cap = f.context.unwrap_or(32768).max(2048);
    let n = rounded.max(8192).min(cap);
    let mut o = base.clone();
    o.num_ctx = Some(n as u32);
    if f.thinks && o.think.is_none() {
        o.think = Some(true);
    }
    o
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TokenProb {
    pub token: String,
    pub logprob: f64,
    #[serde(default)]
    pub top: Vec<(String, f64)>,
}

/// One streamed piece of a reply: answer text, or thinking (a thinking model's reasoning before it answers).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ChatPiece {
    pub text: String,
    #[serde(default)]
    pub thinking: String,
    pub tokens: Vec<TokenProb>,
}

/// The whole reply and Ollama's numbers about it (durations in nanoseconds, as Ollama reports them).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ChatStats {
    pub text: String,
    /// The model's thinking, kept apart from its answer.
    #[serde(default)]
    pub thinking: String,
    pub done_reason: Option<String>,
    pub prompt_tokens: Option<u64>,
    pub tokens: Option<u64>,
    pub total_ns: Option<u64>,
    pub load_ns: Option<u64>,
    pub prompt_ns: Option<u64>,
    pub eval_ns: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct Client {
    addr: SocketAddr,
    host: String,
    pub connect_timeout: Duration,
    /// The longest wait for any single read. The first token can wait on a model loading from disk.
    pub read_timeout: Duration,
}

impl Client {
    pub const DEFAULT_URL: &'static str = "http://127.0.0.1:11434";

    /// `url` must be `http://` and name this computer: `127.0.0.1`, `localhost`, or `[::1]`, with an optional port.
    pub fn new(url: &str) -> Result<Client, OllamaError> {
        let rest = url.trim().strip_prefix("http://").ok_or_else(|| OllamaError::BadUrl(url.to_string()))?;
        let hostport = rest.split('/').next().unwrap_or("");
        if !rest[hostport.len()..].trim_matches('/').is_empty() || hostport.contains('@') {
            return Err(OllamaError::BadUrl(url.to_string()));
        }
        let (host, port) = if let Some(v6) = hostport.strip_prefix('[') {
            let (h, after) = v6.split_once(']').ok_or_else(|| OllamaError::BadUrl(url.to_string()))?;
            (h.to_string(), after.strip_prefix(':').unwrap_or(""))
        } else {
            match hostport.split_once(':') {
                Some((h, p)) => (h.to_string(), p),
                None => (hostport.to_string(), ""),
            }
        };
        let port: u16 = if port.is_empty() { 11434 } else { port.parse().map_err(|_| OllamaError::BadUrl(url.to_string()))? };
        let ip: IpAddr = match host.to_ascii_lowercase().as_str() {
            "127.0.0.1" | "localhost" => IpAddr::V4(Ipv4Addr::LOCALHOST),
            "::1" => IpAddr::V6(Ipv6Addr::LOCALHOST),
            "" => return Err(OllamaError::BadUrl(url.to_string())),
            other => return Err(OllamaError::NotLocal(other.to_string())),
        };
        let host_header = match ip {
            IpAddr::V4(_) => format!("127.0.0.1:{port}"),
            IpAddr::V6(_) => format!("[::1]:{port}"),
        };
        Ok(Client { addr: SocketAddr::new(ip, port), host: host_header, connect_timeout: Duration::from_secs(3), read_timeout: Duration::from_secs(300) })
    }

    pub fn url(&self) -> String {
        format!("http://{}", self.host)
    }

    fn send(&self, method: &str, path: &str, body: Option<&Value>) -> Result<http::Response, OllamaError> {
        let bytes = body.map(|b| serde_json::to_vec(b).expect("a JSON value serializes"));
        http::request(self.addr, &self.host, method, path, bytes.as_deref(), self.connect_timeout, self.read_timeout).map_err(io_error)
    }

    fn json(&self, method: &str, path: &str, body: Option<&Value>, model: Option<&str>) -> Result<Value, OllamaError> {
        let r = self.send(method, path, body)?;
        let status = r.status;
        let text = r.text(64 * 1024 * 1024).map_err(io_error)?;
        if status != 200 {
            return Err(error_of(status, &text, model));
        }
        serde_json::from_str(&text).map_err(|e| OllamaError::Json(e.to_string()))
    }

    /// Ollama's version, which also proves it is running.
    pub fn version(&self) -> Result<String, OllamaError> {
        let v = self.json("GET", "/api/version", None, None)?;
        v.get("version").and_then(Value::as_str).map(str::to_string).ok_or_else(|| OllamaError::Json("no version in the reply".into()))
    }

    /// The installed models.
    pub fn tags(&self) -> Result<Vec<ModelTag>, OllamaError> {
        let v = self.json("GET", "/api/tags", None, None)?;
        let models = v.get("models").and_then(Value::as_array).cloned().unwrap_or_default();
        Ok(models
            .iter()
            .filter_map(|m| {
                let name = m.get("name").or_else(|| m.get("model")).and_then(Value::as_str)?.to_string();
                let d = m.get("details");
                let s = |k: &str| d.and_then(|d| d.get(k)).and_then(Value::as_str).map(str::to_string);
                Some(ModelTag { size: m.get("size").and_then(Value::as_u64).unwrap_or(0), family: s("family"), parameter_size: s("parameter_size"), quantization: s("quantization_level"), name })
            })
            .collect())
    }

    /// A model's details: `model_info` (its shape, under GGUF's key names), and with `verbose`, its tensors.
    pub fn show(&self, model: &str, verbose: bool) -> Result<Value, OllamaError> {
        self.json("POST", "/api/show", Some(&json!({ "model": model, "verbose": verbose })), Some(model))
    }

    /// The model's trained context length and whether it can think, from `/api/show`.
    pub fn model_facts(&self, model: &str) -> Result<ModelFacts, OllamaError> {
        let v = self.show(model, false)?;
        let thinks = v.get("capabilities").and_then(Value::as_array).is_some_and(|a| a.iter().any(|c| c.as_str() == Some("thinking")));
        let context = v.get("model_info").and_then(Value::as_object).and_then(|m| m.iter().find(|(k, _)| k.ends_with(".context_length")).and_then(|(_, v)| v.as_u64()));
        Ok(ModelFacts { context, thinks })
    }

    /// Where Ollama keeps a model's GGUF file, read from the `FROM` line of the model's Modelfile. The glass seat
    /// runs that file itself. Only a path into Ollama's `blobs` folder is accepted.
    pub fn model_file(&self, model: &str) -> Result<std::path::PathBuf, OllamaError> {
        let v = self.show(model, false)?;
        let mf = v.get("modelfile").and_then(Value::as_str).ok_or_else(|| OllamaError::Json(format!("Ollama gave no Modelfile for {model}")))?;
        let from = mf
            .lines()
            .filter_map(|l| l.trim().strip_prefix("FROM "))
            .map(|p| p.trim().trim_matches('"'))
            .find(|p| p.contains("/blobs/sha256") || p.contains("\\blobs\\sha256"))
            .ok_or_else(|| OllamaError::Json(format!("the Modelfile for {model} does not point into Ollama's blobs folder")))?;
        let path = std::path::PathBuf::from(from);
        if !path.is_absolute() || !path.is_file() {
            return Err(OllamaError::Io(format!("the model file {} is not there", path.display())));
        }
        Ok(path)
    }

    /// Sends one chat and streams the reply, calling `on_piece` for each piece as it arrives.
    pub fn chat(&self, model: &str, messages: &[Message], opts: &ChatOptions, on_piece: &mut dyn FnMut(&ChatPiece)) -> Result<ChatStats, OllamaError> {
        let mut body = json!({ "model": model, "messages": messages, "stream": true });
        let mut options = serde_json::Map::new();
        if let Some(t) = opts.temperature {
            options.insert("temperature".into(), json!(t));
        }
        if let Some(s) = opts.seed {
            options.insert("seed".into(), json!(s));
        }
        if let Some(n) = opts.num_ctx {
            options.insert("num_ctx".into(), json!(n));
        }
        if !options.is_empty() {
            body["options"] = Value::Object(options);
        }
        if opts.logprobs {
            body["logprobs"] = json!(true);
            body["top_logprobs"] = json!(opts.top_logprobs.min(20));
        }
        if let Some(k) = &opts.keep_alive {
            body["keep_alive"] = json!(k);
        }
        if let Some(t) = opts.think {
            body["think"] = json!(t);
        }
        let r = self.send("POST", "/api/chat", Some(&body))?;
        if r.status != 200 {
            let status = r.status;
            let text = r.text(1024 * 1024).map_err(io_error)?;
            return Err(error_of(status, &text, Some(model)));
        }
        read_stream(r.body, on_piece)
    }
}

fn error_of(status: u16, text: &str, model: Option<&str>) -> OllamaError {
    let message = serde_json::from_str::<Value>(text)
        .ok()
        .and_then(|v| v.get("error").and_then(Value::as_str).map(str::to_string))
        .unwrap_or_else(|| text.chars().take(300).collect());
    match (status, model) {
        (404, Some(m)) => OllamaError::ModelMissing(m.to_string()),
        _ => OllamaError::Http { status, message },
    }
}

fn token_probs(v: Option<&Value>) -> Vec<TokenProb> {
    let Some(items) = v.and_then(Value::as_array) else { return Vec::new() };
    items
        .iter()
        .filter_map(|t| {
            let token = t.get("token")?.as_str()?.to_string();
            let logprob = t.get("logprob")?.as_f64()?;
            let top = t
                .get("top_logprobs")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(|x| Some((x.get("token")?.as_str()?.to_string(), x.get("logprob")?.as_f64()?))).collect())
                .unwrap_or_default();
            Some(TokenProb { token, logprob, top })
        })
        .collect()
}

/// Reads Ollama's newline-delimited JSON stream to its `done` line.
pub fn read_stream(mut body: Box<dyn BufRead + Send>, on_piece: &mut dyn FnMut(&ChatPiece)) -> Result<ChatStats, OllamaError> {
    let mut stats = ChatStats::default();
    let mut line = String::new();
    loop {
        line.clear();
        let n = body.read_line(&mut line).map_err(io_error)?;
        if n == 0 {
            return Err(OllamaError::Stream("the reply ended before Ollama said it was done".into()));
        }
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(l).map_err(|e| OllamaError::Json(e.to_string()))?;
        if let Some(e) = v.get("error").and_then(Value::as_str) {
            return Err(OllamaError::Stream(e.to_string()));
        }
        let text = v.pointer("/message/content").and_then(Value::as_str).unwrap_or("").to_string();
        let thinking = v.pointer("/message/thinking").and_then(Value::as_str).unwrap_or("").to_string();
        let tokens = token_probs(v.get("logprobs"));
        if !text.is_empty() || !thinking.is_empty() || !tokens.is_empty() {
            stats.text.push_str(&text);
            stats.thinking.push_str(&thinking);
            on_piece(&ChatPiece { text, thinking, tokens });
        }
        if v.get("done").and_then(Value::as_bool) == Some(true) {
            let u = |k: &str| v.get(k).and_then(Value::as_u64);
            stats.done_reason = v.get("done_reason").and_then(Value::as_str).map(str::to_string);
            stats.prompt_tokens = u("prompt_eval_count");
            stats.tokens = u("eval_count");
            stats.total_ns = u("total_duration");
            stats.load_ns = u("load_duration");
            stats.prompt_ns = u("prompt_eval_duration");
            stats.eval_ns = u("eval_duration");
            return Ok(stats);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_this_computer_is_allowed() {
        assert!(Client::new("http://127.0.0.1:11434").is_ok());
        assert!(Client::new("http://localhost").is_ok());
        assert!(Client::new("http://[::1]:8080").is_ok());
        assert_eq!(Client::new("http://localhost:11434/").unwrap().url(), "http://127.0.0.1:11434");
        assert!(matches!(Client::new("http://example.com:11434"), Err(OllamaError::NotLocal(_))));
        assert!(matches!(Client::new("http://192.168.1.20:11434"), Err(OllamaError::NotLocal(_))));
        assert!(matches!(Client::new("https://127.0.0.1:11434"), Err(OllamaError::BadUrl(_))));
        assert!(matches!(Client::new("http://user@127.0.0.1"), Err(OllamaError::BadUrl(_))));
        assert!(matches!(Client::new("http://127.0.0.1:99999"), Err(OllamaError::BadUrl(_))));
        assert!(matches!(Client::new("http://127.0.0.1/api"), Err(OllamaError::BadUrl(_))));
    }

    #[test]
    fn the_context_window_fits_the_prompt_and_the_thinking() {
        let base = ChatOptions::default();
        let plain = ModelFacts { context: Some(131072), thinks: false };
        assert_eq!(num_ctx_and_think(&plain, 300, &base).num_ctx, Some(8192), "never below 8,192");
        assert_eq!(num_ctx_and_think(&plain, 300, &base).think, None, "think is not sent to a model that cannot");
        assert_eq!(num_ctx_and_think(&plain, 30_000, &base).num_ctx, Some(12288), "10,000 + 2,048 rounds up to 12,288");
        let thinker = ModelFacts { context: Some(40960), thinks: true };
        let o = num_ctx_and_think(&thinker, 30_000, &base);
        assert_eq!(o.think, Some(true));
        assert_eq!(o.num_ctx, Some(18432), "10,000 + 8,192 rounds up to 18,432");
        let small = ModelFacts { context: Some(4096), thinks: false };
        assert_eq!(num_ctx_and_think(&small, 30_000, &base).num_ctx, Some(4096), "never past what the model was trained for");
    }

    #[test]
    fn thinking_is_streamed_apart_from_the_answer() {
        let raw = concat!(
            "{\"message\":{\"role\":\"assistant\",\"content\":\"\",\"thinking\":\"Let me see.\"},\"done\":false}\n",
            "{\"message\":{\"role\":\"assistant\",\"content\":\"Blue.\"},\"done\":false}\n",
            "{\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":true,\"done_reason\":\"stop\"}\n"
        );
        let mut pieces = Vec::new();
        let stats = read_stream(Box::new(std::io::Cursor::new(raw.as_bytes().to_vec())), &mut |p: &ChatPiece| pieces.push(p.clone())).unwrap();
        assert_eq!(stats.text, "Blue.");
        assert_eq!(stats.thinking, "Let me see.");
        assert_eq!(pieces[0].thinking, "Let me see.");
        assert!(pieces[0].text.is_empty());
    }

    #[test]
    fn cloud_models_are_recognized() {
        for n in ["glm-4.6:cloud", "gpt-oss:120b-cloud", "qwen3-coder:480b-cloud", "deepseek-v3.1:671b-cloud"] {
            assert!(is_cloud_name(n), "{n}");
        }
        for n in ["glm4:9b", "llama3.2:3b", "phi3.5:latest", "cloudy:7b", "smollm2:135m"] {
            assert!(!is_cloud_name(n), "{n}");
        }
    }

    #[test]
    fn a_stream_is_read_to_its_done_line() {
        let raw = concat!(
            "{\"message\":{\"role\":\"assistant\",\"content\":\"Hel\"},\"done\":false,\"logprobs\":[{\"token\":\"Hel\",\"logprob\":-0.1,\"top_logprobs\":[{\"token\":\"Hel\",\"logprob\":-0.1},{\"token\":\"Hi\",\"logprob\":-2.3}]}]}\n",
            "{\"message\":{\"role\":\"assistant\",\"content\":\"lo\"},\"done\":false}\n",
            "{\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":true,\"done_reason\":\"stop\",\"eval_count\":2,\"prompt_eval_count\":9,\"total_duration\":1000}\n"
        );
        let mut pieces = Vec::new();
        let stats = read_stream(Box::new(std::io::Cursor::new(raw.as_bytes().to_vec())), &mut |p: &ChatPiece| pieces.push(p.clone())).unwrap();
        assert_eq!(stats.text, "Hello");
        assert_eq!(stats.tokens, Some(2));
        assert_eq!(stats.done_reason.as_deref(), Some("stop"));
        assert_eq!(pieces.len(), 2);
        assert_eq!(pieces[0].tokens[0].top[1], ("Hi".to_string(), -2.3));
    }

    #[test]
    fn errors_and_cut_off_streams_are_reported() {
        let err = "{\"error\":\"model ran out of memory\"}\n";
        assert_eq!(read_stream(Box::new(std::io::Cursor::new(err.as_bytes().to_vec())), &mut |_| {}), Err(OllamaError::Stream("model ran out of memory".into())));
        let cut = "{\"message\":{\"content\":\"Hel\"},\"done\":false}\n";
        assert!(matches!(read_stream(Box::new(std::io::Cursor::new(cut.as_bytes().to_vec())), &mut |_| {}), Err(OllamaError::Stream(_))));
        assert_eq!(error_of(404, "{\"error\":\"model 'x' not found\"}", Some("x")), OllamaError::ModelMissing("x".into()));
    }
}
