# CPSC 370 Final Project: Academic-Unit Scheduling Agent (COPA)

**Team:** Auctioneers · **Unit:** College of Performing Arts (`COPA`) · **Protocol:** 1.0 (Spec v1.1)

A fast, hybrid neuro-symbolic unit scheduling agent for the CPSC 370 provost orchestrator. Requires **Python 3.9+ only**—zero pip installs required; optional multi-provider LLM reasoning (Anthropic, OpenAI, Gemini, or local Ollama) uses the standard library.

- Detailed architecture, algorithms, and reflection: [agent_design.md](agent_design.md)
- Offline 24-case evaluation results: [evaluation.json](evaluation.json)
- Milestone 5 live practice metrics (COPA): [evidence/practice_run_metrics.json](evidence/practice_run_metrics.json)

## Integration Day (Connect to Instructor Provost)

```bash
./run.sh COPA http://<instructor-ip>:8370
```

Replace `COPA` if running for another unit code. On Windows:

```powershell
py student_kit/connect.py --unit COPA --team "Auctioneers" --agent agent.py --provost http://<instructor-ip>:8370
```

Keep the terminal open and the laptop awake until the instructor ends the run. If disconnected, rerun the same command.

## Practice Locally (Docker Provost)

Requires Docker Desktop running:

```bash
docker compose up         # terminal 1: dashboard at http://localhost:8370
./run.sh COPA             # terminal 2: connects our agent as COPA
```

Open `http://localhost:8370` and click **Start run**. Run outputs are written to `outputs/<run-id>/` (`metrics.json` is the Milestone 5 artifact). If port `8370` is busy, run `PROVOST_HOST_PORT=8371 docker compose up` and `./run.sh COPA http://localhost:8371`.

## Optional LLM Configuration (`.env`, git-ignored)

Copy `.env.example` to `.env` and configure any supported provider:

- `TEAM_NAME`: dashboard team name (default `Auctioneers`).
- `ANTHROPIC_API_KEY` (`claude-haiku-4-5`), `OPENAI_API_KEY` (`gpt-4o-mini`), `GEMINI_API_KEY` (`gemini-2.5-flash`), or `OLLAMA_HOST` (`llama3.2`).

When configured, the LLM reviews close soft-preference trade-offs among verified feasible candidates, evaluates borderline `evaluate_change` proposals, ranks verified alternatives, and authors dean/coordinator explanations. Every LLM output is strictly bounded by the deterministic hard-constraint checker (and a 12 s timeout), with automatic fallback to deterministic policies if no key is set or an API call fails.

## Tests & Benchmarks

```bash
python3 tests/run_tests.py
```

Runs **30 test cases** verified by both the provost's own interface checker (`student_kit/check_response.py`) and an **independent** hard-constraint checker, writing `evaluation.json`:

- `01–12`: All 12 official provost sample requests (`generate_schedule`, `evaluate_change`, `repair_schedule`, escalations).
- `13–15`: Impossible `generate_schedule` cases (capacity overflow, missing feature, always-unavailable instructor).
- `16–18`, `27`: Hard `evaluate_change` cases (room too small, cross-ID timeslot overlap `MWF-1000` vs `MW-1000`, cross-list rejection offering aligned partner-timeslot alternative, multi-violation diagnostics).
- `19–20`, `25–26`: Tight-packing CSP completeness, escalation repair requiring secondary displacement of a locked course, intra-unit cross-list alignment, and simultaneous multi-disruption cascade.
- `21–23`, `28`, `30`: COPA practice envelope (36 courses in **0.02 s**), full integration-day scale COPA (**216 courses in 25 rooms**, 0 unresolved in **0.13 s**), closing its busiest room (18 courses moved, **0 unnecessary changes**, in **0.03 s**), extreme **504 courses / 50 rooms** in **0.55 s** (0 unresolved), and all **11 Chapman colleges** (412 courses in **0.19 s**).
- `24`, `29`: Mocked LLM pipeline & anti-hallucination guardrail test, plus empty/malformed request safety.

| Metric | Offline Suite (30 cases) | Live COPA Practice Run | Spec Target |
|---|---:|---:|---:|
| Interface compliance | **100%** | **100%** | 100% |
| Hard-constraint compliance | **100%** | **100%** (0 violations) | 100% |
| Task completion | **100%** | **100%** (36/36) | ≥ 90% |
| Alternative validity | **100%** | **100%** local & global (step-mode stress test) | ≥ 90% |
| Repair stability (unnecessary changes) | **0** on all official 7 (avg 3.71 moves) | **0.0** | Lower is better |

## Repository Layout

| Path | Purpose |
|---|---|
| `agent.py` | `run_agent(request) -> dict`: clean Protocol 1.0 orchestration entrypoint |
| `solver.py` | Integer-indexed bitmask constraint engine, Lazy-MRV heap, augmenting-path solver & local search |
| `llm.py` | Optional multi-provider stdlib LLM helper (Anthropic, OpenAI, Gemini, or local Ollama) |
| `config/preferences.json` | Tunable soft-preference weights, solver budgets, and LLM timeouts |
| `prompts/` | Structured JSON prompts (`system.txt`, `generate_review.txt`, `evaluate_change.txt`, `repair_summary.txt`) |
| `requirements.txt` | Dependency note (Python 3.9+ standard library only) |
| `tests/` | 30-case test runner (`run_tests.py`), independent checker, and sample requests |
| `evaluation.json` | Quantitative evaluation metrics from the 30-case test suite |
| `evidence/practice_run_metrics.json` | Milestone 5 `metrics.json` from live COPA run against Docker provost |
| `data/` | Practice envelopes (`data/practice/`) and historical data provenance (`data/README.md`) |
| `student_kit/` | Unchanged course connector (`connect.py`) and interface checker (`check_response.py`) |
| `run.sh`, `docker-compose.yml` | One-command connector and local practice provost setup |
