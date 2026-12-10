# Manabot Agent Context Ablation Eval

Reusable blinded evaluation harness for proving empirically which `AGENTS.md`,
`.lf/skills/`, `.lf/qa/`, and documentation files earn their context window.

## Design

- **Un-spoon-fed real tasks** (`tasks.py`): prompts describe only the
  engineering goal without hinting at hidden repo invariants (GPU defaults,
  Torch-free/package boundaries, public API contract, or style rules).
- **Hidden holdout probes** (`probes.py`, 60 pts): applied outside the
  agent's checkout after execution so the agent cannot reward-hack them.
- **Separate blinded judge** (`runner.py judge`, 40 pts): OpenAI `codex exec`
  grades shuffled, anonymized diffs (`cand_01..cand_N`) produced by Claude
  Code (`claude -p --model sonnet`) with branch names, SHAs, and condition
  labels stripped.
- **Transcript & leak audit** (`audit_transcript`): verifies zero external
  skill/MCP/path leaks and tracks exactly which docs/guides/skills were opened
  vs sitting unread on disk.
- **Pre-registered prune rule** (`preregistration.json`): drop the larger
  context set unless its pooled median beats the smaller set by at least
  `+2.0` points without regressing any task median by more than `1.0` point.

## Usage

```sh
uv run --no-sync python -m scripts.agent_eval.runner run --out /tmp/manabot-ablation --workers 3
uv run --no-sync python -m scripts.agent_eval.runner judge --out /tmp/manabot-ablation
uv run --no-sync python -m scripts.agent_eval.runner scorecard --out /tmp/manabot-ablation
```
