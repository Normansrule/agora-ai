// node --test tools/fake-ollama/: the fake Ollama answers the way the council expects, and misbehaves on request.
import test from "node:test";
import assert from "node:assert/strict";
import { startFake } from "./fake-ollama.mjs";

async function chat(base, body) {
  const r = await fetch(base + "/api/chat", { method: "POST", body: JSON.stringify({ stream: true, ...body }) });
  const text = await r.text(); return { status: r.status, lines: text.trim().split("\n").filter(Boolean).map((l) => JSON.parse(l)) };
}

test("tags, show, and a streamed draft with five alternatives per token", async () => {
  const f = await startFake(); const base = `http://127.0.0.1:${f.port}`;
  try {
    const tags = await (await fetch(base + "/api/tags")).json();
    assert.ok(tags.models.length >= 7 && tags.models.every((m) => m.name.startsWith("test-")));
    const show = await (await fetch(base + "/api/show", { method: "POST", body: JSON.stringify({ model: "test-alpha:2b", verbose: true }) })).json();
    assert.equal(show.model_info["llama.block_count"], 4);
    assert.equal(show.model_info["general.architecture"], "llama");
    assert.equal(show.tensors.filter((t) => t.name.startsWith("blk.0.")).length, 7);
    const moe = await (await fetch(base + "/api/show", { method: "POST", body: JSON.stringify({ model: "test-gamma:moe" }) })).json();
    assert.equal(moe.model_info["qwen3moe.expert_count"], 8);
    const { lines } = await chat(base, { model: "test-alpha:2b", messages: [{ role: "user", content: "Why is the sky blue?" }], logprobs: true, top_logprobs: 5 });
    const toks = lines.filter((l) => !l.done), fin = lines.at(-1);
    assert.ok(toks.length >= 5); assert.equal(fin.done, true); assert.equal(fin.eval_count, toks.length);
    for (const t of toks) { assert.equal(t.logprobs.length, 1); assert.equal(t.logprobs[0].top_logprobs.length, 5); assert.equal(t.logprobs[0].token, t.message.content); }
  } finally { await f.close(); }
});

test("ballots: a valid ranking in each model's order, a bad one on request", async () => {
  const f = await startFake(); const base = `http://127.0.0.1:${f.port}`;
  try {
    const ask = 'Rank the answers.\nLetters you may rank: A, C, D\nReply with {"ranking": [...]}';
    const text = async (model) => (await chat(base, { model, messages: [{ role: "user", content: ask }] })).lines.filter((l) => !l.done).map((l) => l.message.content).join("");
    assert.match(await text("test-alpha:2b"), /\{"ranking": \["A","C","D"\]/);
    assert.match(await text("test-beta:4b"), /\{"ranking": \["D","C","A"\]/);
    assert.doesNotMatch(await text("test-badballot:1b"), /ranking/);
  } finally { await f.close(); }
});

test("misbehavior: no logprobs, a slow load, an error, a missing model, CORS off", async () => {
  const f = await startFake({ logprobs: false, cors: false }); const base = `http://127.0.0.1:${f.port}`;
  try {
    const plain = await chat(base, { model: "test-alpha:2b", messages: [{ role: "user", content: "hi" }], logprobs: true, top_logprobs: 5 });
    assert.ok(plain.lines.filter((l) => !l.done).every((l) => !("logprobs" in l)));
    const t0 = Date.now(); const slow = await chat(base, { model: "test-slowload:1b", messages: [{ role: "user", content: "hi" }] });
    assert.ok(Date.now() - t0 >= 1400 && slow.lines.at(-1).load_duration >= 1.4e9);
    assert.equal((await chat(base, { model: "test-error:1b", messages: [] })).status, 500);
    assert.equal((await fetch(base + "/api/show", { method: "POST", body: JSON.stringify({ model: "nope:1b" }) })).status, 404);
    const r = await fetch(base + "/api/tags"); assert.equal(r.headers.get("access-control-allow-origin"), null);
    // the timeout model sends its headers and then nothing: a reader waits until the caller gives up
    const ctl = new AbortController(); setTimeout(() => ctl.abort(), 300);
    const res = await fetch(base + "/api/chat", { method: "POST", body: JSON.stringify({ model: "test-timeout:1b", messages: [] }), signal: ctl.signal });
    assert.equal(res.status, 200); const reader = res.body.getReader();
    await assert.rejects(reader.read(), (e) => e.name === "AbortError");
  } finally { await f.close(); }
});
