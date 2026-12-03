# Agent Guidelines

## Repository Role & Invariants

- `voice_io` is an offline speech-to-text (STT) and text-to-speech (TTS) Python SDK and CLI.
- **Hermetic vs. weight-backed tests**:
  - `woof_int8.npz` is gitignored and unavailable in clean CI checkouts.
  - `tests/test_source_only.py`, `tests/test_audio_and_cli.py`, and non-weight tests in `tests/test_normalizer_and_lexicon.py` and `tests/test_sdk_edge_cases.py` MUST remain hermetic and pass without weights or network downloads.
  - Weight-backed STT/TTS tests run locally or via host-side holdout verification.
- **Quality Gate**: `ruff check`, `ruff format --check`, `mypy voice_io` (strict), and `pytest` (100% coverage target in `pyproject.toml`). Never weaken CI or coverage gates.

## Local Checks

```bash
uv run --locked ruff check voice_io tests
uv run --locked ruff format --check voice_io tests
uv run --locked mypy voice_io
uv run --locked python -m pytest -q tests/test_source_only.py tests/test_audio_and_cli.py
```

## Agent skills

### Issue tracker

Issues live in this repo's GitHub Issues. See `docs/agents/issue-tracker.md`.

### Triage labels

Five canonical labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` + `docs/adr/` at root). See `docs/agents/domain.md`.
