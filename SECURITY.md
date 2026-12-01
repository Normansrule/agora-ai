# Security

Agora AI runs on your computer and talks only to Ollama on the same computer.

- `agora-ollama` accepts only `http://127.0.0.1`, `http://localhost`, or `http://[::1]`, and refuses any other host. A test checks it.
- Ollama's cloud models are refused before any message is sent, because their replies are made on Ollama's servers.
- Every line, header, and chunk the HTTP client reads from Ollama has a size limit, and the GGUF reader treats every length in a model file as untrusted: a length larger than the file is an error, not an allocation.
- Members' answers reach other members as quoted material inside fenced blocks whose tag changes every run and is stripped from anything quoted.
- The glass seat reads a model file through Ollama only from Ollama's `blobs` folder.

## Reporting a problem

Please report a security problem privately: open the repository's **Security** tab and choose **Report a vulnerability**. Please don't open a public issue for it.
