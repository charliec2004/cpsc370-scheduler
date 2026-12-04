# CPSC 370 Final Project: unit scheduling agent

This is a unit agent for the CPSC 370 provost (Protocol 1.0). It needs **Python 3.9+ only**: no pip installs and no API key.
Design details are in [agent_design.md](agent_design.md); test results are in [evaluation.json](evaluation.json).

## Integration day

```bash
./run.sh SENG http://<instructor-ip>:8370
```

Replace SENG with your unit code. On Windows, run `py student_kit/connect.py --unit SENG --team "Auctioneers" --agent agent.py --provost http://<instructor-ip>:8370` instead.
Keep the terminal open and the laptop awake. If you get disconnected, rerun the same command.

## Practice on your laptop

Requires Docker Desktop, running.

```bash
docker compose up     # terminal 1: dashboard at http://localhost:8370
./run.sh SENG         # terminal 2
```

Click **Start run** on the dashboard. Results land in `outputs/<run-id>/`; `metrics.json` is the Milestone 5 file.

## Optional `.env` (git-ignored)

Copy `.env.example` to `.env`, then set:
- `TEAM_NAME`: the name shown on the dashboard (default `Auctioneers`).
- `ANTHROPIC_API_KEY`: optional. When set, Claude writes the summaries and rejection explanations. Every scheduling decision is the same with or without it.

## Tests

Run `tests/run_tests.py` with Python. It covers 16 cases: the 12 real provost samples plus 4 hard ones (impossible capacity, missing feature, an instructor never available, and a proposal into a room that is too small). Each response goes through the provost's own interface checker, and every schedule and alternative is checked again against all hard constraints. The script writes `evaluation.json`.

| Metric | Result | Target |
|---|---|---|
| Interface compliance | 100% | 100% |
| Hard-constraint compliance | 100% | 100% |
| Task completion | 100% | ≥90% |
| Alternative validity | 100% | ≥90% |
| Repair changes (avg) | 3.7, same as the reference agent on all 7 repairs | lower is better |

**Live practice run** (`evidence/practice_run_metrics.json`): as SENG against the real provost container, all 412 university courses were scheduled. SENG scored 100% on interface, hard constraints and completion, with 0 violations, 0 silently dropped courses and 0 unnecessary repair changes.

## Layout

| Path | What |
|---|---|
| `agent.py` | `run_agent(request) -> dict`, the whole agent |
| `prompts/system.txt` | LLM system prompt (used only with a key) |
| `run.sh` | Connect to a provost |
| `student_kit/` | Course connector and interface checker (unchanged copies) |
| `docker-compose.yml`, `data/practice/` | Practice provost (copied from the course repo) |
| `tests/` | Test runner and sample requests |
