//! Running a council through Ollama, one request at a time.

use std::time::Instant;

use agora_core::council::{Council, Outcome, Request};

use crate::client::{ChatOptions, ChatPiece, Client, Planner};

/// Answers the glass seat's requests: given a request and a place to report streamed pieces, returns the outcome.
pub type GlassRunner<'a> = &'a mut dyn FnMut(&Request, &mut dyn FnMut(&ChatPiece)) -> Outcome;

/// Sends each request the council hands out, delivers each reply, and stops when the council is done.
/// `on_piece` sees every streamed piece with the request it belongs to, for drawing the reply as it arrives.
/// Each request gets a context window that fits it, and thinking models are asked to think (see [`Planner`]).
/// Without a glass runner, the glass seat is marked absent.
pub fn drive(client: &Client, council: &mut Council, opts: &ChatOptions, on_piece: &mut dyn FnMut(&Request, &ChatPiece)) {
    drive_with(client, council, opts, None, on_piece)
}

pub fn drive_with(client: &Client, council: &mut Council, opts: &ChatOptions, mut glass: Option<GlassRunner<'_>>, on_piece: &mut dyn FnMut(&Request, &ChatPiece)) {
    let start = Instant::now();
    let now = || start.elapsed().as_millis() as u64;
    let mut planner = Planner::new();
    while !council.is_done() {
        let reqs = council.take_requests();
        if reqs.is_empty() {
            break;
        }
        for r in reqs {
            let t0 = Instant::now();
            let outcome = if r.glass {
                match glass.as_mut() {
                    Some(run) => run(&r, &mut |p| on_piece(&r, p)),
                    None => Outcome::Failed("the glass seat is not loaded".to_string()),
                }
            } else {
                let o = planner.options_for(client, &r.model, &r.messages, opts);
                match client.chat(&r.model, &r.messages, &o, &mut |p| on_piece(&r, p)) {
                    Ok(s) => Outcome::Text { text: s.text, tokens: s.tokens, ms: Some(t0.elapsed().as_millis() as u64) },
                    Err(e) => Outcome::Failed(e.to_string()),
                }
            };
            council.deliver(r.id, outcome, now());
        }
    }
}
