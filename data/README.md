# Data provenance & historical schedule policy

## `data/practice/`
Practice envelopes for all 11 Chapman academic units (`CES`, `CFMA`, `CHBS`, `CHSS`, `COPA`, `COS`, `SBE`, `SENG`, `SOC`, `SOL`, `SOP`) and `scenario.json`, copied unchanged from the course repository (`github.com/erikexpertai/cpsc370_agentic_final`).

## Historical schedule data (`Fall2026.csv` / `Spring2026.csv`)
The raw registrar exports contain real instructor names and are **not** committed to this repository or sent to external LLM APIs, in accordance with the Academic Integrity and External Services policy in Specification v1.1.

Instead, historical scheduling evidence reaches `agent.py` in two safe ways:
1. **Envelope-derived historical signals**: The provost's resource envelopes already encode historical Fall 2026 registrar meeting patterns in `courses[].preferred_times`, `faculty_constraints[].preferred_times`, and `rooms[].features`, with instructor identities pseudonymized (`FAC-xxxxxx`).
2. **CES structural calibration (`config/preferences.json`)**: Aggregate analysis of the Fall 2026 **CES** (Attallah College of Educational Studies) schedule (~93 schedulable in-person sections across 38 rooms, max enrollment 40, heavy shared-room reliance with 18 of 21 practice rooms shared and only 3 dedicated Reeves Hall rooms `RH-001`, `RH_120`, `RH_201`) motivated our unit-dedicated room bonus, specialized-feature preservation penalty (avoiding contention with engineering/science computer rooms like `BK-204`/`SC-129`), tight capacity fit (avoiding heavily contested 95-seat `AF-202`), and diversified `evaluate_change` alternatives.
