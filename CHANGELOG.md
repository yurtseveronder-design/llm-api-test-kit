# Changelog

## 0.1.0 - 2026-12-06

First release.

- Five pytest suites: prompt injection / system-prompt leaks, refusal and over-refusal,
  grounding (answer from context, abstain otherwise), consistency, output format
- Editable case files in `suites/data/`
- Targets: Anthropic, OpenAI-compatible (incl. Ollama), any HTTP chatbot, plus offline
  demo bots (one well-behaved, one deliberately flawed)
- `--transcript` to save every prompt/reply for review
- CI proves the kit passes the good bot and fails the weak bot in every category
