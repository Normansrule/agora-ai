// fake-ollama.mjs: a stand-in for Ollama's HTTP API, for tests only. It speaks the endpoints Agora AI uses
// (/api/version, /api/tags, /api/show, /api/chat streaming NDJSON with token log probabilities) and can be
// told to misbehave per model (slow to load, a bad ballot, no answer at all, an error). Its models are named
// test-* and their numbers are made up; see models.json.
//
// The field names of the logprobs entries (token, logprob, top_logprobs) follow Ollama's API reference for
// /api/chat; the first real run on the owner's Mac records a real chunk to confirm them (scripts/record).
//
//   node tools/fake-ollama/fake-ollama.mjs --port 11434 [--cors=off] [--no-logprobs]
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const MODELS = JSON.parse(fs.readFileSync(path.join(HERE, "models.json"), "utf8")).models;

function words(text) { return text.match(/\s*\S+/g) || []; }   // one "token" per word, with its leading space
function lpFor(i, tok) { let h = 0; for (const c of tok) h = (h * 31 + c.charCodeAt(0)) >>> 0; return -((h % 997) / 997) * 2.5 - (i % 3) * 0.05; }

/** What a test model says, by stage. The stage is read from the prompt the council sends. */
function script(name, m, messages) {
  const last = [...messages].reverse().find((x) => x.role === "user")?.content || "";
  const may = (last.match(/Letters you may rank:\s*([A-Z](?:\s*,\s*[A-Z])*)/) || [])[1];
  const letters = may ? may.split(/\s*,\s*/) : [];
  const ordered = m.order === "reverse" ? [...letters].reverse() : letters;
  if (/"ranking"/.test(last)) {
    if (m.badBallot) return "I think they are all good in their own ways, honestly.";
    return `I compared them carefully.\n{"ranking": ${JSON.stringify(ordered)}, "why": "${name} prefers clear answers"}`;
  }
  if (/"stances"/.test(last)) {
    const stances = ordered.map((L, i) => ({ answer: L, stance: i % 2 ? "object" : "agree", point: i % 2 ? "This overstates the case." : "This is clear and correct.", quote: "the" }));
    return `Here is my reading.\n${JSON.stringify({ stances })}`;
  }
  if (/Revise your answer/.test(last)) return `Revised by ${name}: the answer stands, and it now addresses the objection raised.`;
  return `This is the answer from ${name}. The sky looks blue because air scatters short wavelengths of sunlight more than long ones.`;
}

export function startFake({ port = 0, cors = true, logprobs = true } = {}) {
  const server = http.createServer(async (req, res) => {
    const hdr = { "Content-Type": "application/json" };
    if (cors) Object.assign(hdr, { "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "Content-Type", "Access-Control-Allow-Methods": "GET, POST, OPTIONS" });
    if (req.method === "OPTIONS") { res.writeHead(204, hdr); return res.end(); }
    const body = await new Promise((ok) => { let b = ""; req.on("data", (c) => (b += c)); req.on("end", () => ok(b)); });
    const json = (code, obj) => { res.writeHead(code, hdr); res.end(JSON.stringify(obj)); };
    let q = {}; try { q = body ? JSON.parse(body) : {}; } catch { return json(400, { error: "bad json" }); }
    if (req.url === "/api/version") return json(200, { version: "0.0.0-fake" });
    if (req.url === "/api/tags") return json(200, { models: Object.entries(MODELS).map(([name, m]) => ({ name, model: name, size: 1000000 * (m.info.block_count || 1), details: { family: m.arch, parameter_size: name.split(":")[1].toUpperCase(), quantization_level: m.quant } })) });
    const name = q.model || q.name, m = MODELS[name];
    if (req.url === "/api/show") {
      if (!m) return json(404, { error: `model '${name}' not found` });
      const model_info = { "general.architecture": m.arch, "general.parameter_count": 1000000 * (m.info.block_count || 1) };
      for (const [k, v] of Object.entries(m.info)) model_info[`${m.arch}.${k}`] = v;
      const out = { details: { family: m.arch, quantization_level: m.quant }, model_info, capabilities: m.thinks ? ["completion", "thinking"] : ["completion"] };
      if (q.verbose) {
        const d = m.info.embedding_length || 0, f = m.info.feed_forward_length || 0, kv = (m.info["attention.head_count_kv"] || m.info["attention.head_count"] || 1) * (d / (m.info["attention.head_count"] || 1));
        out.tensors = [{ name: "token_embd.weight", type: m.quant, shape: [d, m.info.vocab_size || 0] }];
        for (let i = 0; i < (m.info.block_count || 0); i++) out.tensors.push(
          { name: `blk.${i}.attn_q.weight`, type: m.quant, shape: [d, d] }, { name: `blk.${i}.attn_k.weight`, type: m.quant, shape: [d, kv] },
          { name: `blk.${i}.attn_v.weight`, type: m.quant, shape: [d, kv] }, { name: `blk.${i}.attn_output.weight`, type: m.quant, shape: [d, d] },
          { name: `blk.${i}.ffn_gate.weight`, type: m.quant, shape: [d, f] }, { name: `blk.${i}.ffn_up.weight`, type: m.quant, shape: [d, f] }, { name: `blk.${i}.ffn_down.weight`, type: m.quant, shape: [f, d] });
      }
      return json(200, out);
    }
    if (req.url === "/api/chat") {
      if (!m) return json(404, { error: `model '${name}' not found` });
      if (m.error500) return json(500, { error: "the test model failed on purpose" });
      if (q.think !== undefined && !m.thinks) return json(400, { error: `"${name}" does not support thinking` });
      if (m.timeout) { res.writeHead(200, { ...hdr, "Content-Type": "application/x-ndjson" }); res.flushHeaders(); return; }   // headers, then silence
      const toks = words(script(name, m, q.messages || []));
      const want = logprobs && q.logprobs, k = Math.min(20, q.top_logprobs || 0);
      const stream = q.stream !== false, t0 = Date.now();
      if (m.loadMs) await new Promise((r) => setTimeout(r, m.loadMs));
      const loaded = Date.now();
      res.writeHead(200, { ...hdr, "Content-Type": stream ? "application/x-ndjson" : "application/json" });
      let all = "";
      if (stream && m.thinks && q.think === true) for (const t of words("Let me weigh the letters before I answer.")) res.write(JSON.stringify({ model: name, created_at: new Date().toISOString(), message: { role: "assistant", content: "", thinking: t }, done: false }) + "\n");
      for (let i = 0; i < toks.length; i++) {
        if (res.destroyed) return;
        if (m.tokenDelayMs) await new Promise((r) => setTimeout(r, m.tokenDelayMs));
        all += toks[i];
        if (!stream) continue;
        const chunk = { model: name, created_at: new Date().toISOString(), message: { role: "assistant", content: toks[i] }, done: false };
        if (want) { const lp = lpFor(i, toks[i]); chunk.logprobs = [{ token: toks[i], logprob: lp, top_logprobs: Array.from({ length: k }, (_, j) => ({ token: j === 0 ? toks[i] : `${toks[i].trim()}~${j}`, logprob: lp - j * 0.7 })) }]; }
        res.write(JSON.stringify(chunk) + "\n");
      }
      const ns = (ms) => Math.round(ms * 1e6), promptTokens = JSON.stringify(q.messages || []).split(/\s+/).length;
      const fin = { model: name, created_at: new Date().toISOString(), message: { role: "assistant", content: stream ? "" : all }, done: true, done_reason: "stop",
        total_duration: ns(Date.now() - t0), load_duration: ns(loaded - t0), prompt_eval_count: promptTokens, prompt_eval_duration: ns(1), eval_count: toks.length, eval_duration: ns(Date.now() - loaded) };
      res.end(JSON.stringify(fin) + (stream ? "\n" : ""));
      return;
    }
    json(404, { error: "not found" });
  });
  return new Promise((ok) => server.listen(port, "127.0.0.1", () => ok({ server, port: server.address().port, close: () => new Promise((r) => { server.closeAllConnections?.(); server.close(r); }) })));
}

if (process.argv[1] && fileURLToPath(import.meta.url) === path.resolve(process.argv[1])) {
  const arg = (k, d) => { const a = process.argv.find((x) => x.startsWith(`--${k}`)); return a ? (a.includes("=") ? a.split("=")[1] : true) : d; };
  const { port } = await startFake({ port: +(arg("port", 11434) === true ? 11434 : arg("port", 11434)), cors: arg("cors", "on") !== "off", logprobs: !arg("no-logprobs", false) });
  console.log(`fake Ollama on http://127.0.0.1:${port}`);
}
