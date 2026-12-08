# Data provenance & historical schedule policy

## `data/practice/`
Practice envelopes for all 11 Chapman academic units (`CES`, `CFMA`, `CHBS`, `CHSS`, `COPA`, `COS`, `SBE`, `SENG`, `SOC`, `SOL`, `SOP`) and `scenario.json`, copied unchanged from the course repository (`github.com/erikexpertai/cpsc370_agentic_final`).

## Historical schedule data (`Fall2026.csv` / `Spring2026.csv`)
The raw registrar exports contain real instructor names and are **not** committed to this repository or sent to external LLM APIs, in accordance with the Academic Integrity and External Services policy in Specification v1.1.

Instead, historical scheduling evidence reaches `agent.py` in two safe ways:
1. **Envelope-derived historical signals**: The provost's resource envelopes already encode historical Fall 2026 registrar meeting patterns in `courses[].preferred_times`, `faculty_constraints[].preferred_times`, and `rooms[].features`, with instructor identities pseudonymized (`FAC-xxxxxx`).
2. **COPA structural calibration (`config/preferences.json`)**: Aggregate analysis of the Fall 2026 COPA schedule (~214 schedulable in-person sections across 31 rooms, heavy concentration in studio spaces such as `OH-301` and `CPH-*`, and instructors teaching up to 6 sections) motivated our studio/specialized-feature preservation penalty, non-shared room preference, faculty teaching-day compactness term, and bitmask-accelerated augmenting-path solver.
