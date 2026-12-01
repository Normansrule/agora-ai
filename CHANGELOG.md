# Changelog

## [0.1.0] - unreleased

The first public version: the council in a terminal.

- The deliberation (draft, shuffle, discuss, vote, verdict) at three depths, with reminders, absences, abstentions, ties, merges, and a transcript of every step.
- Borda counting with head-to-head tie breaks, and two vote-trading flags that are shown and never applied.
- A quote check on every objection, and a word-level diff of the winner's revision.
- The glass seat: a Llama-family model run by Agora itself from a GGUF file (F32, F16, BF16, Q8_0, Q4_0, Q2_K to Q6_K), with its tokens, candidates, attention, and logit lens.
- `agora models`, `agora ask`, `agora glass`, and `agora replay`.
- Ollama on this computer only; cloud models refused.
- Thinking models (those Ollama lists as able to think) are asked to think, and their thinking is shown dimmed and kept out of their answers. Each request gets a context window large enough for its prompt, so long discussions are not cut short.
- An empty reply gets one reminder before the member is marked absent, and a quote that only stands in for no quote ("empty", "<the exact words>") is treated as none.
