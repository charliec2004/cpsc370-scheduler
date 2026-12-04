# Agent design

`agent.py` uses a deterministic constraint checker and greedy optimizer to make every placement decision. An optional LLM, prompted by `prompts/system.txt`, writes the explanations. The agent is one stateless file using only the standard library; every request carries the full envelope.

## Architecture

- **Hard-constraint checker (`Env`)**: checks that the timeslot and room are in the envelope, room capacity, required features, room and instructor `unavailable_times`, blackouts, `forbidden_timeslots` and `course_must_move`. It also checks room double-booking, instructor double-booking and `conflicts_with` pairs. Timeslots conflict by **day and clock overlap**, not by ID.
- **generate_schedule**: places courses greedily, hardest first (required features, then larger enrollment, then more conflicts). Each course gets its best-scoring feasible room and time. Courses with no feasible option go to `unresolved`, and the status becomes `partial`.
- **Preference score**: starts at 0.5. It adds +0.3 for a course preferred time and +0.15 for an instructor preferred time, and subtracts 0.4 for an avoid time. Small bonuses go to non-shared rooms and tight capacity fits. The result is clamped to [0, 1].
- **evaluate_change**: accepts a change if it is feasible. It rejects a change that breaks a hard constraint, or one that lands in the course's `avoid_times` when a better option exists (cross-list alignments are never rejected for preference). A rejection returns up to 3 feasible alternatives. Alternatives never reuse the course's current placement or the resource another unit holds, as named in `reason`.
- **repair_schedule**: keeps every placement that is still valid. Only invalid courses move, trying the same time in another room first, then the same room at another time, then anything feasible.
- **LLM role**: when `ANTHROPIC_API_KEY` is set, Claude (`claude-haiku-5-5`, which `ANTHROPIC_MODEL` overrides) writes the schedule summary and the explanation for hard-constraint rejections. Every decision comes from the deterministic checker, so the LLM can never introduce a violation. Without a key, or if a call fails, template text is used.
- **Historical data**: the Fall/Spring 2026 CSVs are not used directly. The envelope's `preferred_times` are already derived from the registrar history, so they carry the historical signal.

## Limitations and final reflection

- The greedy scheduler does no backtracking. It can leave a course unresolved even when a full reshuffle would fit it.
- Cross-listed partner times are invisible during generation. We rely on the provost to align them through `evaluate_change` or `course_must_move`.
- **Failure mode found:** the first idea for alternatives compared timeslot IDs. `MWF-1000` and `MW-1000` overlap but have different IDs, so ID comparison would offer infeasible alternatives and allow double bookings. The checker therefore precomputes a real day-and-time overlap table and uses it for every room, instructor and conflict check.
