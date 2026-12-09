# Agent Design: CPSC 370 Academic-Unit Scheduling Agent (CES)

**Team:** Auctioneers  
**Assigned Unit:** Attallah College of Educational Studies (`CES`)  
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

### 2.1 Attallah College of Educational Studies (CES) Domain Characteristics
Analysis of the CES practice envelope (`36` sections, `21` rooms, `29` canonical timeslots) and aggregate statistics of Chapman's Fall 2026 registrar schedule (`~93` schedulable in-person sections across `38` rooms, max enrollment `40`, max `4` sections/instructor) revealed three defining CES scheduling dynamics:

1. **Heavy shared-room reliance (86% shared in practice):** Unlike units with large dedicated buildings, 18 of CES's 21 practice rooms are `"shared": true`, with only 3 dedicated Reeves Hall rooms (`RH-001` cap 24, `RH_120` cap 16, `RH_201` cap 10). Prioritizing non-shared rooms first keeps small CES sections completely insulated from cross-unit collisions, while tight-fit capacity and diversified alternatives minimize contention in shared rooms (`AF-206A/C`, `BK-204/209/210`, `SC-*`, `SH-*`).
2. **Avoiding high-contention campus magnets:** Shared rooms such as `AF-202` (95 seats, closed in Disruption 1) and computer labs (`BK-204`, `SC-129`, heavily used by Engineering/Science) are prime conflict hotspots. Our tight capacity fit (`tight_capacity_bonus`) and unneeded-feature penalty (`extra_feature_penalty`) naturally steer standard CES classes away from both—resulting in zero CES courses impacted when `AF-202` closes!
3. **Active negotiation readiness:** Because 86% of rooms are shared, CES reliably receives `evaluate_change` proposals during university-wide runs. Fast per-course `Env(..., only_courses={cid})` evaluation (~5 ms/req), full multi-violation diagnostics, and diversified non-shared-first alternatives give CES 100% local and 100% global alternative validity.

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
| Unneeded specialized feature | `-0.05` / feature | Keeps CES courses out of specialized rooms they do not need (for example, the shared `computer` rooms `BK-204` and `SC-129`), leaving them for courses that require them |
| Tight capacity fit | `+0.03 / (1 + slack/12)` | Avoids wasting large auditoriums on small seminars |
| Faculty teaching-day compactness | `+0.02` (gap ≤ 90m) / `-0.02` (gap ≥ 210m) | Encourages compact instructor teaching days |
| Same program-level separation | `-0.015` | Soft tiebreaker separating same-subject, same-level courses (e.g., two `LEAD-3xx` sections) |

---

## 4. Core Algorithms

### 4.1 `generate_schedule`
1. **Exact Lazy-MRV + $O(N)$ BFS Augmenting Paths + Multi-Blocker DFS:** Courses are placed in exact minimum-remaining-values order via the lower-bound min-heap. If a course reaches 0 directly free slots, `bfs_augment_place` runs an $O(N)$ BFS shortest single-blocker Kempe-chain search (solving chains of depth 2, 5, 12, 16+ in 1–3 ms with atomic `can_place` verification so chain moves can never self-interfere), falling back to recursive multi-blocker `displace_place` (`depth = 2..4`) only when multiple simultaneous blockers must shift.
2. **Instructor-saturation fast-skip & conflict-directed fail-first restarts:** Instructors proven saturated across a slot-mask are cached so impossible overload courses fail in < 0.1 ms instead of burning search budgets. For any non-trivially stuck course, `solve_with_restarts` retries up to 3 times with stuck courses bubbled to the front.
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
3. **Phase B (Minimum-displacement escalation recovery):** If any `todo` course still cannot fit (for example, a provost escalation `course_must_move` pinning a course that needs a specialized room into a timeslot whose matching rooms are occupied by currently valid courses), unpin `locked` and run iterative-deepening displacement (`depth = 1 -> 2 -> 3`) to rescue the course with the **minimum possible number of secondary moves**.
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
- **Design calibration:** Aggregate, non-identifying structural metrics from the Fall 2026 CES schedule (~93 schedulable in-person sections across 38 rooms, max enrollment 40, and heavy shared-room reliance, with 18 of 21 practice rooms shared and only 3 dedicated rooms `RH-001`, `RH_120`, `RH_201`) directly informed our unit-dedicated room bonus, specialized-feature preservation penalty, tight capacity fit, and diversified `evaluate_change` alternatives (see [`data/README.md`](data/README.md)).

---

## 7. Evaluation, Iteration Evidence & Performance

### 7.1 Iteration Progress & 160+ Adversarial Simulation Gauntlet
| Benchmark / Simulation Family | v1 Baseline | v3 Lazy-MRV | v4 Final (+ BFS Kempe & Fast-Skip) |
|---|---:|---:|---:|
| Real Fall 2026 scale (214 courses / 31 rooms + 4 cascade disruptions) | Untested | 185 ms | **48.9 ms** gen, **19–24 ms** repairs, **0 unres** |
| 40 planted 90–100% tight CSPs (known 0-unresolved) | Untested | avg 282 ms / max 2.57 s | **40/40 solved 100%**, avg **51.2 ms** / max **322 ms** |
| Kempe escalation chains (depths 2, 4, 6, 8, 12, 16) | Fails depth ≥ 2 | Fails depth ≥ 6 | **All solved up to depth 16** in **0.8–3.0 ms** |
| 50 `evaluate_change` fuzz cases (shared room/inst/xlist) | Untested | 16.8 ms/req | **50/50 passed**, 68/68 alts valid, **4.99 ms/req** |
| Extreme scale (792 courses / 75 rooms) | Timeout risk | 1.36 s | **0.805 s** (**792/792 placed**, 0 viols) |
| Overloaded-professor impossibility stress (216 normal + 45 same-prof) | > 40 s | 5.19 s | **0.454 s** (**11.4× faster**), 0 normal unres |

### 7.2 Offline Test Suite (32 Cases, Independent Verifier)
`python3 tests/run_tests.py` verifies every response with `student_kit/check_response.py` and an **independent** hard-constraint checker (zero shared logic with `agent.py`/`solver.py`), writing [`evaluation.json`](evaluation.json):

| Metric | Result | Spec Target |
|---|---:|---:|
| Total test cases | 32 (11 generate, 8 evaluate, 11 repair, 1 LLM guardrail, 1 edge suite) | ≥ 12 (≥ 4 each) |
| Interface compliance | **100%** (32/32) | 100% |
| Hard-constraint compliance | **100%** (22/22 schedules) | 100% |
| Task completion | **100%** (32/32) | ≥ 90% |
| Alternative validity | **100%** | ≥ 90% |
| Avg repair changes (official 7 samples) | **3.71** (matches reference minimum on all 7) | Lower is better |

### 7.3 Live Provost Runs (Milestone 5 — CES, 4-Unit Live, & Step-Mode Stress)
Connected via `student_kit/connect.py --unit CES --team Auctioneers` against the real `ghcr.io/erikexpertai/cpsc370-provost:latest` container:

1. **Standard full practice run as CES** ([`evidence/practice_run_metrics.json`](evidence/practice_run_metrics.json)):
   - **University totals:** 412/412 courses scheduled, 0 unresolved, 0 open conflicts.
   - **CES (live):** 36/36 scheduled across 4 responses (`generate_schedule`, `evaluate_change`, 2× `repair_schedule`), **100%** interface compliance, **100%** hard-constraint compliance (`violations: []` on all 3 checks), **100%** task completion, **0.0** unnecessary repair changes, `accepted: 1`.
2. **Simultaneous 4-unit live run** (`CES`, `CHSS`, `SENG`, `COPA` all live against the same provost):
   - **University totals:** 412/412 scheduled, 0 open conflicts; **all 4 live units** achieved **100%** interface, **100%** hard constraints, **100%** completion, and **0.0** unnecessary repair changes.
3. **Step-mode live CES stress test** (injecting an `avoid_times` proposal on `CES-101-01`, a hard capacity violation on `CES-103-03` into 10-seat `RH_201`, and a live `RH-001` room closure):
   - **CES (live):** 5/5 responses completed in `0.0s` each, **100%** interface, **100%** hard constraints, `accepted: 1`, `rejected: 2`, **`alternative_validity_local_pct: 100.0%`**, **`alternative_validity_global_pct: 100.0%`**, and **0.0** unnecessary repair changes.

---

## 8. Limitations & Final Reflection

### Limitations
- Displacement search caps depth at 3 moves (`max_displacement_depth = 3`) and `0.35s` per stuck course to guarantee responsiveness under timeouts; pathological dense graphs requiring a 4+-step Kempe chain could remain unresolved (though none appeared even at 6× COPA density).
- Cross-unit visibility is bounded by Protocol 1.0: during `generate_schedule`, our agent cannot see other units' room choices or cross-list partner times, relying on `shared: false` preference and `preferred_times` to minimize conflicts before negotiation.
- Live external LLM calls depend on the team supplying an API key in `.env` (or running local Ollama); without one, the agent operates cleanly in deterministic mode.

### Final Reflection: Failure Modes Discovered and Addressed
1. **Cross-ID timeslot overlaps:** Our earliest prototype compared `timeslot_id` strings for conflicts and alternatives. Because `MWF-1000` (10:00–10:50) and `MW-1000` (10:00–11:15) have different IDs yet overlap on Monday and Wednesday, ID equality allowed double-bookings and invalid alternatives. Precomputing an exact day-and-clock overlap bitmask table (`ov_mask`) and verifying it with a dedicated cross-ID test (`17_evaluate_overlap_different_slot_ids`) eliminated this failure mode completely.
2. **Escalation locking in `repair_schedule`:** Locking every still-valid placement during repair gave 0 unnecessary changes on routine disruptions, but failed when a `course_must_move` escalation pinned a course that needs a specialized room to a timeslot whose matching rooms were occupied by currently valid courses. Splitting repair into Phase A (locked, 0 extra changes) followed by Phase B (iterative-deepening minimum displacement, verified by `20_repair_escalation_displacement`) resolved this while preserving 0 unnecessary changes on all non-escalation repairs.
3. **Runtime mutation bug in LLM review:** Adding automated unit test `24_llm_guardrail_and_decision_pipeline` immediately caught a `RuntimeError: dictionary keys changed during iteration` caused by temporarily unplacing a course while iterating directly over `state.placed.items()`. Snapshot-iterating over `list(state.placed.items())` and wrapping optional LLM hooks in defensive exception guards prevented any LLM code path from ever failing a coordinator request.
