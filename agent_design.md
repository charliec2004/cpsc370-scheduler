# Agent Design: CPSC 370 Academic-Unit Scheduling Agent (COPA)

**Team:** Auctioneers  
**Assigned Unit:** College of Performing Arts (`COPA`)  
**Protocol:** CPSC 370 Provost Orchestrator Protocol 1.0 (Spec v1.1)

---

## 1. Executive Summary & Architectural Philosophy

Our agent uses a clean three-module **hybrid neuro-symbolic architecture** (`agent.py` for Protocol 1.0 orchestration, `solver.py` for the bitmask constraint engine & CSP solver, and `llm.py` for optional multi-provider LLM calls) built around the specification's central design principle: *hard constraints must be verified deterministically, while soft preferences, negotiation trade-offs, and explanations benefit from structured LLM judgment.*

Rather than asking an LLM to place dozens or hundreds of courses in free text—which routinely violates room capacities, misses cross-ID timeslot overlaps, or exceeds timeouts—our system cleanly separates responsibilities:

```
Coordinator Request (Protocol 1.0 JSON, full resource envelope)
        │
        ▼
┌─────────────────────────────────────────────────────────────────┐
│ 1. Envelope Parser & Bitmask Constraint Engine (Env, State)     │
│    • Exact day-and-clock overlap table across all timeslots     │
│    • Defensive idempotent application of all 6 disruption types │
│    • O(1) bitmask occupancy + pre-sorted valid room domains     │
└───────────────────────────────┬─────────────────────────────────┘
                                │
        ┌───────────────────────┼───────────────────────┐
        ▼                       ▼                       ▼
 generate_schedule        evaluate_change        repair_schedule
 • Dynamic MRV            • Parses conflict      • Phase A: 0-extra-move
 • Iterative-deepening      (room/inst/xlist)      solve around locked
   augmenting paths       • Blocks contested     • Phase B: minimum-
 • 1-move & 2-swap          resource in alts       displacement search
   local improvement      • Aligns cross-list      for escalations
        │                       │                       │
        └───────────────────────┼───────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│ 2. Substantive LLM Reasoning Layer (prompts/*.txt, stdlib HTTP) │
│    • Reviews close soft-preference trade-offs on verified opts  │
│    • Evaluates borderline negotiation moves & ranks alts        │
│    • Authors dean/coordinator-facing rationales & summaries     │
│    • Strictly timeout-bounded; supports Anthropic/OpenAI/       │
│      Gemini/Ollama; seamless deterministic fallback if offline  │
└───────────────────────────────┬─────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│ 3. Independent Final Verifier (State.verify_all)                │
│    • Re-checks every placement before returning JSON            │
│    • Guarantees zero avoidable violations & zero silent drops   │
└─────────────────────────────────────────────────────────────────┘
```

The entire runtime uses the **Python 3.9+ standard library only** (`requirements.txt` requires zero third-party installs), is **100% stateless** (always trusting the fresh resource envelope in each request), and loads `config/preferences.json` and `prompts/*.txt` relative to `Path(__file__).parent` so it works from any working directory under `student_kit/connect.py`.

---

## 2. Academic-Unit Model & Hard-Constraint Engine

### 2.1 College of Performing Arts (COPA) Domain Characteristics
Analysis of the practice envelope (`36` sections, `25` rooms, `29` canonical timeslots) and aggregate statistics of Chapman's Fall 2026 registrar schedule (`~214` schedulable in-person sections across `31` rooms in Dance, Music, and Theatre) revealed three defining COPA constraints:

1. **Scarce specialized `studio` spaces:** Roughly a third of COPA sections require `"studio"` rooms (`CPH-*`, `BH-100`, `OH-103`, `OH-204`, `OH-301`). If non-studio lecture sections are allowed to consume studio rooms purely for tighter seating capacity, Dance and ensemble sections become starved on full-scale runs.
2. **Low reliance on shared rooms:** In practice, 20 of COPA's 25 rooms have `"shared": false`, while `OH-301` and `AF-*`/`BK-*`/`ETC-103` are shared with other colleges. Actively preferring unit-dedicated rooms sharply reduces university-wide conflicts during provost negotiation.
3. **Multi-section faculty loads:** Individual COPA instructors teach up to 6 in-person sections in a full term, making instructor overlap checking and teaching-day compactness important.

### 2.2 Exact Hard Constraints (Protocol 1.0)
Every placement `(course_id, timeslot_id, room_id)` is checked against all hard constraints:

| Hard Constraint | Exact Enforcement in `Env` / `State` |
|---|---|
| Supplied resources | `timeslot_id` in `payload.timeslots`, `room_id` in `payload.rooms` |
| Room capacity | `room.capacity >= course.expected_enrollment` |
| Required room features | `set(course.required_features) <= set(room.features)` |
| Room availability | No overlap with `room.unavailable_times` (overlap semantics) |
| Faculty availability | No overlap with `faculty_constraints[].unavailable_times` (overlap semantics) |
| University blackouts | No overlap with any `global_constraints` or `disruptions` `blackout` window |
| Forbidden timeslots | Exact ID exclusion for `forbidden_timeslots` and `course_must_move` |
| Room exclusivity | At most one course per room across any overlapping timeslots |
| Instructor exclusivity | At most one course per instructor (`instructor_id` non-empty) across overlapping timeslots |
| Explicit course conflicts | Symmetric `conflicts_with` pairs never overlap in time |
| Intra-unit cross-list peers | If two courses in the same `cross_list_match` belong to our unit, they share the same timeslot |

**Critical distinction on overlap semantics:** Two timeslots conflict whenever they share at least one day (`M T W R F`) and their clock intervals intersect (`start_a < end_b and start_b < end_a`)—for example, `MWF-1000` (10:00–10:50) overlaps `MW-1000` (10:00–11:15). Overlap semantics apply to room double-booking, instructor double-booking, `conflicts_with`, `unavailable_times`, and `blackout`. By contrast, `forbidden_timeslots` / `course_must_move` uses **exact ID matching**, because the provost pins a cross-listed course to one timeslot by forbidding the other 28 IDs; applying overlap semantics to `forbidden_timeslots` could erroneously ban the sole pinned slot if an adjacent overlapping pattern appeared in the forbidden list.

**Defensive disruption handling:** Although Protocol 1.0 guarantees the request envelope already reflects disruptions, `Env.__init__` defensively and idempotently applies all six disruption types (`room_unavailable` with or without `timeslot_ids`, `room_capacity_change`, `faculty_unavailable`, `enrollment_change`, `blackout`, and `course_must_move`) to shallow-copied structures without mutating the incoming request.

### 2.3 Bitmask Acceleration, Exact Lazy-MRV Heap & Room-Score Decomposition
On a naive implementation scanning `placed` inside nested `(timeslot, room)` loops, complexity is $O(N^2 \cdot |T| \cdot |R|)$—taking ~40 seconds for 288 courses. We eliminate this bottleneck with three exact optimizations in `solver.py`:

1. **Dense integer bitmasks:** Timeslots (`0..T-1`) and rooms (`0..R-1`) are mapped to dense array indices. Because the canonical grid has ~29 timeslots, every overlap set `ov_mask[ti]`, instructor occupancy `inst_blocked[iid]`, and per-slot available room set `slot_room_free[ti]` (maintained with exact overlap refcounts) fits in a single Python `int`, making feasibility checks $O(1)$.
2. **Admissible lower-bound Lazy-MRV heap:** Rather than rescanning all $N$ remaining courses on every placement ($O(N^2)$), we maintain a `heapq` min-heap keyed by `free_count_at_push - cum_loss_at_push`, where `cum_loss` accumulates the maximum room-slot pairs each placement could possibly remove, and same-instructor / `conflicts_with` / cross-list neighbors refresh immediately. When popped, a course whose live `free_count - cum_loss` is $\le$ the heap's next lower bound is mathematically proven to be the exact global minimum-domain course—cutting `free_count` calls by ~50×.
3. **Additive room-score decomposition:** Because `score(c, t, r, state) = clip(slot_score[c][t] + room_score[c][r] + dynamic_bonus(c, t, state))` and `clip` is monotone, pre-sorting `valid_rooms_idx[cid]` by descending static `room_score` guarantees that at any timeslot `t`, the **first** free room in `valid_rooms_idx[cid]` is the exact global argmax over all rooms at `t`.

---

## 3. Soft Preferences & Scoring Model

Soft preference weights live in [`config/preferences.json`](config/preferences.json) and produce normalized `preference_score` values in `[0.0, 1.0]`:

| Component | Weight | Rationale |
|---|---:|---|
| Baseline | `+0.50` | Neutral starting point |
| Course `preferred_times` | `+0.30` | Preserves registrar historical meeting pattern |
| Cross-listed `preferred_times` bonus | `+0.06` | Best guess for matching partner unit's slot before negotiation |
| Faculty `preferred_times` | `+0.14` | Honors instructor teaching preferences |
| Course `avoid_times` | `-0.40` | Strongly avoids early-morning / dispreferred slots |
| Unit-dedicated room (`shared: false`) | `+0.06` | Minimizes cross-unit collisions during provost negotiation |
| Unneeded specialized feature | `-0.05` / feature | Preserves scarce COPA `studio` (or `lab`/`computer`) rooms for courses that require them |
| Tight capacity fit | `+0.03 / (1 + slack/12)` | Avoids wasting large auditoriums on small seminars |
| Faculty teaching-day compactness | `+0.02` (gap ≤ 90m) / `-0.02` (gap ≥ 210m) | Encourages compact instructor teaching days |
| Same program-level separation | `-0.015` | Soft tiebreaker separating same-subject, same-level courses (e.g., two `DANC-2xx` sections) |

---

## 4. Core Algorithms

### 4.1 `generate_schedule`
1. **Exact Lazy-MRV + Iterative-deepening augmenting paths:** Courses are placed in exact minimum-remaining-values order via the lower-bound min-heap. If a course reaches 0 directly free slots, `displace_place` searches for a chain of up to `depth = 1..4` blocking courses that can shift into free slots, bounded by a `0.35s` per-course cap so statically impossible courses fail fast.
2. **Conflict-directed fail-first restarts:** If any non-trivially-impossible course remains stuck, `solve_with_restarts` retries up to 3 times with stuck courses bubbled to the front, keeping the best schedule (fewest unresolved).
3. **Soft-preference local improvement:** Within a `0.35s` budget, `local_improve` checks 1-course improvements and 2-course swaps for courses sitting in `avoid_times` or off `preferred_times`, strictly improving total soft score while preserving hard feasibility.
4. **LLM review & independent verification:** See §5.

### 4.2 `evaluate_change`
1. **Conflict parsing:** `_parse_conflict_reason` parses all three provost conflict templates:
   - `shared room <R>: ... holds <T>/<R>` → blocks `(ov(T), R)` from alternatives.
   - `shared instructor <I>: ... holds <T>/<R>` → blocks `(ov(T), all rooms)` from alternatives.
   - `cross list mismatch ...: ... holds <T>/<R>` → marks partner's timeslot `T` as the priority alignment slot so alternatives keep the cross-list synchronized!
2. **Globally friendly alternative ranking:** Alternatives exclude both the course's current placement and the rejected proposal, never reuse the contested resource, and are prioritized by: (1) partner timeslot alignment for cross-lists, (2) non-avoid times, (3) `shared: false` rooms (maximizing university-wide global alternative validity), and (4) highest soft score.
3. **Decision rule:** Reject any hard-constraint violation (`impact_score` 0.90–0.95); reject feasible non-cross-list proposals landing in `avoid_times` when a non-avoid feasible alternative exists (`impact_score` 0.80); otherwise cooperate and accept (`impact_score = 1 - preference_score`).

### 4.3 `repair_schedule`
1. **Two-pass validation:** First isolate placements violating static constraints (so an invalid room never falsely evicts a valid course due to list order). Then lock static-valid courses (hardest-first if any mutual conflict exists in `current_schedule`).
2. **Phase A (Zero unnecessary changes):** Solve all invalidated/unscheduled `todo` courses via dynamic MRV + intra-`todo` displacement while keeping every `locked` course pinned. For each moved course, rank feasible options by `(same_timeslot_first, same_room_second, -score)` to prefer non-disruptive room swaps.
3. **Phase B (Minimum-displacement escalation recovery):** If any `todo` course still cannot fit (for example, a provost escalation `course_must_move` pinning a studio course into a timeslot whose studios are occupied by currently valid courses), unpin `locked` and run iterative-deepening displacement (`depth = 1 -> 2 -> 3`) to rescue the course with the **minimum possible number of secondary moves**.
4. **Exact diffing:** `changes` and `change_count` are computed directly by diffing the verified final schedule against `current_schedule`, ensuring 100% accounting accuracy.

---

## 5. Substantive LLM Role & Safety Guardrails

The LLM layer is driven by structured JSON prompts in [`prompts/`](prompts/) (`system.txt`, `generate_review.txt`, `evaluate_change.txt`, `repair_summary.txt`) and auto-detects `ANTHROPIC_API_KEY` (`claude-haiku-4-5`), `OPENAI_API_KEY` (`gpt-4o-mini`), `GEMINI_API_KEY` (`gemini-2.5-flash`), or local `OLLAMA_HOST` (`llama3.2`) over pure `urllib.request`:

- **`generate_schedule` (`generate_review.txt`):** Receives up to 8 courses that face close soft-preference trade-offs (multiple verified feasible options within `0.12` score) and may select preferred verified indices while authoring a concise dean-level summary.
- **`evaluate_change` (`evaluate_change.txt`):** Receives the conflict context, deterministic impact metrics, and verified alternatives; produces negotiation judgment, alternative ordering, and a specific human-readable rationale.
- **`repair_schedule` (`repair_summary.txt`):** Summarizes disruption impact, primary vs. secondary displacements, and any unresolved courses.

**Hard safety guardrails:**
1. The LLM **cannot** accept a proposal with a hard-constraint violation (locked to `"reject"`).
2. Every LLM course placement pick or alternative index is strictly bounds-checked and re-validated against `State.can_place` / `Env.check` before acceptance; hallucinated course IDs, rooms, or out-of-range indices are silently discarded.
3. Every call has a `12s` timeout (well inside the 60s/180s provost limits) and falls back cleanly to the deterministic engine if no key is configured or an API error occurs.

---

## 6. Use of Historical Schedule Data

We comply strictly with the Specification v1.1 Academic Integrity and External Services rules:
- **No PII / raw registrar exports distributed or sent to external APIs:** `Fall2026.csv` and `Spring2026.csv` contain real instructor names and are excluded from this repository and never transmitted to LLM APIs.
- **Runtime historical signal:** The provost envelopes already embed pseudonymized Fall 2026 registrar history in `courses[].preferred_times`, `faculty_constraints[].preferred_times`, and `rooms[].features`. Our scoring function weights these heavily (`+0.30` / `+0.14`) while treating them strictly as advisory soft preferences that never override hard constraints.
- **Design calibration:** Aggregate, non-identifying structural metrics from Fall 2026 COPA (~214 schedulable sections across 31 rooms, heavy `studio` concentration, max 6 sections/instructor) directly informed our studio-preservation penalty, non-shared room bonus, and bitmask solver architecture.

---

## 7. Evaluation, Iteration Evidence & Performance

### 7.1 Iteration Progress (v1 Baseline → v2 Bitmask → v3 Lazy-MRV & Modular)
| Benchmark / Capability | v1 Baseline (`greedy`) | v2 Bitmask MRV | v3 Lazy-MRV + Restarts |
|---|---:|---:|---:|
| COPA practice (36 courses, 25 rooms) | 0.11s | 0.024s | **0.020s** (0 unresolved, avg pref **0.953**) |
| Realistic integration-day COPA (216 courses in 25 rooms) | Untested | 0.650s | **0.130s** (**216/216 placed**, avg pref **0.909**) |
| Closing busiest room in 216-course COPA (18 courses) | Untested | 0.024s | **0.027s**, **18 changes (0 unnecessary)** |
| Extreme stress test (504 courses in 50 rooms) | > 100s timeout risk | 2.92s | **0.548s** (**504/504 placed**, 0 unresolved) |
| All 11 Chapman colleges combined (412 practice courses) | ~1.5s | ~1.3s | **0.194s** (**412/412 placed**, 0 violations) |
| Escalation repair requiring secondary displacement | Left pinned course unresolved | Rescues (0 unresolved) | Rescues with fail-first Phase A + depth-4 Phase B |
| Cross-list rejection & multi-violation diagnostics | Ignored partner slot; 1st error only | Aligned partner slot | Aligned partner slot + **all violations listed** + diversified alts |

### 7.2 Offline Test Suite (30 Cases, Independent Verifier)
`python3 tests/run_tests.py` verifies every response with `student_kit/check_response.py` and an **independent** hard-constraint checker (zero shared logic with `agent.py`/`solver.py`), writing [`evaluation.json`](evaluation.json):

| Metric | Result | Spec Target |
|---|---:|---:|
| Total test cases | 30 (10 generate, 8 evaluate, 10 repair, 1 LLM guardrail, 1 edge suite) | ≥ 12 (≥ 4 each) |
| Interface compliance | **100%** (30/30) | 100% |
| Hard-constraint compliance | **100%** (20/20 schedules) | 100% |
| Task completion | **100%** (30/30) | ≥ 90% |
| Alternative validity | **100%** | ≥ 90% |
| Avg repair changes (official 7 samples) | **3.71** (matches reference minimum on all 7) | Lower is better |

### 7.3 Live Provost Practice & Step-Mode Stress Runs (Milestone 5 — COPA)
Connected via `student_kit/connect.py --unit COPA --team Auctioneers` against the real `ghcr.io/erikexpertai/cpsc370-provost:latest` container:

1. **Standard full practice run** ([`evidence/practice_run_metrics.json`](evidence/practice_run_metrics.json)):
   - **University totals:** 412/412 courses scheduled, 0 unresolved, 0 open conflicts.
   - **COPA (live):** 36/36 scheduled, **100%** interface compliance, **100%** hard-constraint compliance (`violations: []`), **100%** task completion, **0.0** unnecessary repair changes, **0** concessions, **0.0s** agent compute time per request.
2. **Step-mode live stress test** (injecting an `avoid_times` proposal on `DANC-139-01`, a hard capacity violation on `MUS-307-01`, and a live studio closure `room_unavailable` on `CPH-101`):
   - **COPA (live):** 4/4 responses completed in `0.0s` each, **100%** interface compliance, **100%** hard-constraint compliance, **2/2** bad proposals rejected, **`alternative_validity_local_pct: 100.0%`**, **`alternative_validity_global_pct: 100.0%`** (every alternative offered was free university-wide across all 11 colleges!), and **0.0** unnecessary repair changes.

---

## 8. Limitations & Final Reflection

### Limitations
- Displacement search caps depth at 3 moves (`max_displacement_depth = 3`) and `0.35s` per stuck course to guarantee responsiveness under timeouts; pathological dense graphs requiring a 4+-step Kempe chain could remain unresolved (though none appeared even at 6× COPA density).
- Cross-unit visibility is bounded by Protocol 1.0: during `generate_schedule`, our agent cannot see other units' room choices or cross-list partner times, relying on `shared: false` preference and `preferred_times` to minimize conflicts before negotiation.
- Live external LLM calls depend on the team supplying an API key in `.env` (or running local Ollama); without one, the agent operates cleanly in deterministic mode.

### Final Reflection: Failure Modes Discovered and Addressed
1. **Cross-ID timeslot overlaps:** Our earliest prototype compared `timeslot_id` strings for conflicts and alternatives. Because `MWF-1000` (10:00–10:50) and `MW-1000` (10:00–11:15) have different IDs yet overlap on Monday and Wednesday, ID equality allowed double-bookings and invalid alternatives. Precomputing an exact day-and-clock overlap bitmask table (`ov_mask`) and verifying it with a dedicated cross-ID test (`17_evaluate_overlap_different_slot_ids`) eliminated this failure mode completely.
2. **Escalation locking in `repair_schedule`:** Locking every still-valid placement during repair gave 0 unnecessary changes on routine disruptions, but failed when a `course_must_move` escalation pinned a studio course to a timeslot whose studios were occupied by currently valid courses. Splitting repair into Phase A (locked, 0 extra changes) followed by Phase B (iterative-deepening minimum displacement, verified by `20_repair_escalation_displacement`) resolved this while preserving 0 unnecessary changes on all non-escalation repairs.
3. **Runtime mutation bug in LLM review:** Adding automated unit test `24_llm_guardrail_and_decision_pipeline` immediately caught a `RuntimeError: dictionary keys changed during iteration` caused by temporarily unplacing a course while iterating directly over `state.placed.items()`. Snapshot-iterating over `list(state.placed.items())` and wrapping optional LLM hooks in defensive exception guards prevented any LLM code path from ever failing a coordinator request.
