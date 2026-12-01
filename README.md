# Agora AI

**A council of AI models that answer a question together.** Each model on your computer writes its own answer. Then the answers lose their authors, the models read and criticize each other's work (quoting what they dispute), and they vote. The winner revises its answer to meet the objections. You watch every step as it happens.

One seat on the council is made of glass. Agora runs a small model there with its own code, so you can watch it think: every token it reads, the words it nearly chose, where its attention goes, and what it would have said after each of its layers.

Everything runs on your computer through [Ollama](https://ollama.com). Nothing a council says leaves it.

> **Status: 0.1.0, early.** The council runs in a terminal today, with the glass seat and every check described below. The desktop app with the full visuals (the council chamber, the vote, and the glass seat's layers drawn live) is the next milestone.

## Try it

You need [Rust](https://www.rust-lang.org/tools/install), [Ollama](https://ollama.com), and two or more models in Ollama.

```sh
git clone https://github.com/Normansrule/agora-ai.git
cd agora-ai
cargo run --release -p agora-cli -- models
cargo run --release -p agora-cli -- ask --models llama3.2:3b,glm4:9b,qwen2.5:7b "Why is the sky blue?"
```

To open the glass seat on its own:

```sh
ollama pull smollm2:135m
cargo run --release -p agora-cli -- glass smollm2:135m --lens --tokens 40
```

To seat it on the council, add `--glass smollm2:135m` to `ask`.

## The commands

| Command | What it does |
|---|---|
| `agora models` | Lists the models Ollama has installed. |
| `agora ask --models A,B[,...] QUESTION` | Convenes a council and shows it deliberate: each answer as it streams in (shaded where the model was unsure), each objection with a check of its quote, each ballot, the count, and the verdict with the revision's changes. `--depth quick`, `full` (the default), or `deep`. `--out FILE` saves the transcript. |
| `agora glass MODEL` | Runs a model inside Agora and shows each step: the tokens it reads, each token it writes with its probability and the five it nearly chose, the earlier token its last layer attends to most, and with `--lens` its best guess after every layer. |
| `agora replay FILE` | Replays a saved transcript. |

## How a council works

1. **Draft.** Each member answers the question on its own.
2. **Shuffle.** The answers lose their authors and get letters in an order drawn from a seed, so a run can be repeated.
3. **Discuss.** Each member reads the others' answers and writes a critique. When it disputes something, it quotes the words. Agora checks every quote against the answer it names before showing it, and marks a quote that is not there.
4. **Vote.** Each member ranks the answers it did not write.
5. **Verdict.** The answer with the most points wins, and its author revises it to meet the objections. Agora shows what changed, and any objection whose quoted words are still in the final answer.

**Counting.** A ballot that can rank *m* answers gives the first *m* points, the next *m − 1*, and so on down to 1. A tie is broken by head-to-head preference between the tied answers; if it still ties, the author of the first tied answer merges them.

**Guards against vote trading.** Authors are hidden and the order is shuffled. A member's own answer is left off its ballot. Every ballot is shown. Two patterns are flagged, shown, and never applied to the result: two members who each put the other's answer first, and a member that ranks first an answer its own critique objected to.

**When a member stumbles.** A reply that is empty, or lacks the short data block a critique or ballot needs, gets one reminder, then counts as an abstention. A member that times out or fails is marked absent, and the council goes on; a vote needs at least two answers.

**Thinking models.** A model that Ollama lists as able to think is asked to, and its thinking is shown dimmed, apart from its answer. Each request is sent with a context window large enough for its whole prompt.

**Other members' text is quoted, never obeyed.** Each answer reaches the other members inside markers that carry a tag drawn fresh for every run, and the tag is removed from anything quoted, so an answer cannot close its own quotation and speak as the council.

## Privacy

Agora talks only to Ollama on this computer. It refuses any other address, refuses Ollama's cloud models (their names end in `cloud`), and sends nothing anywhere else. The glass seat reads its model file straight from Ollama's model folder on your disk.

## How it is checked

Agora's rules are written twice: once in Rust, and once in plain Python or NumPy in `reference/`. The Python versions write the answers in `tests/vectors/`, and the Rust tests must reproduce them. That covers the shuffle, reading ballots and critiques, checking quotes, the count, reading GGUF model files, decoding their number formats, the tokenizer (checked against Hugging Face's `tokenizers`), and the glass seat's forward pass, layer by layer (checked against a NumPy model in two weight layouts). The council itself is tested with scripted members and with a stand-in for Ollama, end to end.

```sh
cargo test --workspace
```

## Layout

| Crate | What it holds |
|---|---|
| `crates/agora-core` | The council: the deliberation, its transcript, the prompts, the shuffle, ballots and critiques, the quote check, and the count. No input or output of its own. |
| `crates/agora-glass` | The glass seat: GGUF reader, number formats, tokenizer, the Llama-family forward pass with a trace of every layer, sampling, and generation. Standard library, serde, and a regex crate. |
| `crates/agora-ollama` | The link to Ollama: a small HTTP client that refuses any host but this computer, and a driver that runs a council through it. |
| `crates/agora-cli` | The `agora` command. |
| `crates/agora-testkit` | A stand-in for Ollama, for tests. |

## License

MIT. Made by Aleksander Norman.
