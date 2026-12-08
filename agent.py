"""CPSC 370 academic-unit scheduling agent entrypoint (Protocol 1.0).

Clean high-level orchestration:
- `solver.py` handles bitmask hard constraints, Lazy-MRV + augmenting-path
  placement, fail-first restarts, and soft-preference local search.
- `llm.py` handles optional multi-provider LLM calls (Anthropic, OpenAI,
  Gemini, or local Ollama) with strict deterministic guardrails.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import llm
from solver import Env, State, bfs_augment_place, displace_place, local_improve, solve_with_restarts

HERE = Path(__file__).parent

_DEFAULT_CONFIG: dict[str, Any] = {
    "weights": {
        "base": 0.50,
        "course_preferred_time": 0.30,
        "cross_list_preferred_bonus": 0.06,
        "faculty_preferred_time": 0.14,
        "avoid_time_penalty": -0.40,
        "non_shared_room_bonus": 0.06,
        "extra_feature_penalty": -0.05,
        "tight_capacity_bonus": 0.03,
        "capacity_slack_scale": 12.0,
        "faculty_compact_bonus": 0.02,
        "faculty_large_gap_penalty": -0.02,
        "same_program_level_conflict_penalty": -0.015,
    },
    "solver": {
        "max_displacement_depth": 4,
        "displacement_branch_limit": 24,
        "max_restarts": 3,
        "local_search_seconds": 0.35,
        "repair_search_seconds": 3.0,
        "generate_search_seconds": 5.0,
        "max_alternatives": 4,
    },
    "llm": {"timeout_seconds": 12, "max_review_courses": 8},
}


def _load_config() -> dict[str, Any]:
    cfg = json.loads(json.dumps(_DEFAULT_CONFIG))
    path = HERE / "config" / "preferences.json"
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            for section in ("weights", "solver", "llm"):
                if isinstance(loaded.get(section), dict):
                    cfg[section].update(loaded[section])
        except Exception:
            pass
    return cfg


llm.load_dotenv()
CONFIG = _load_config()
PROMPT_SYSTEM = llm.load_prompt("system.txt", "You are a university scheduling agent. Return strict JSON.")
PROMPT_GENERATE_REVIEW = llm.load_prompt("generate_review.txt")
PROMPT_EVALUATE_CHANGE = llm.load_prompt("evaluate_change.txt")
PROMPT_REPAIR_SUMMARY = llm.load_prompt("repair_summary.txt")

# Exposed hooks for unit tests / mocking.
_detect_llm_provider = llm.detect_provider


def _llm_call_json(user_prompt: str, max_tokens: int = 350) -> dict[str, Any] | None:
    return llm.call_json(
        PROMPT_SYSTEM,
        user_prompt,
        max_tokens=max_tokens,
        timeout=CONFIG["llm"]["timeout_seconds"],
        provider_info=_detect_llm_provider(),
    )


# ---------------------------------------------------------------- helpers


def _unplaced_reason(env: Env, cid: str) -> str:
    c = env.courses[cid]
    if not env.valid_room_mask[cid]:
        if c["required_features"]:
            return f"No supplied room seats >= {c['expected_enrollment']} with required features {', '.join(c['required_features'])}."
        return f"No supplied room has capacity >= {c['expected_enrollment']}."
    if not env.valid_slot_mask[cid]:
        return "No supplied timeslot satisfies instructor availability, blackouts, and forbidden timeslots."
    return "No conflict-free room/time combination remains within the supplied resource envelope."


def _current(p: dict[str, Any]) -> dict[str, tuple[str, str]]:
    return {
        e["course_id"]: (e["timeslot_id"], e["room_id"])
        for e in (p.get("current_schedule") or [])
        if isinstance(e, dict) and "course_id" in e
    }


def _parse_conflict_reason(reason: str) -> tuple[str | None, str | None, str | None]:
    m = re.search(r"shared[\s_-]+(room|instructor)\s+\S+.*?holds\s+(\S+)/(\S+?)\.?\s*$", reason, re.I)
    if m:
        kind = m.group(1).lower()
        return kind, m.group(2), (m.group(3) if kind == "room" else None)
    m = re.search(r"cross[\s_-]+list[\s_-]+mismatch.*?holds\s+(\S+)/(\S+?)\.?\s*$", reason, re.I)
    if m:
        return "cross_list", m.group(1), m.group(2)
    return None, None, None


def _final_verify(env: Env, state: State, unresolved: list[dict[str, str]]) -> None:
    if not state.verify_all():
        return
    clean: dict[str, tuple[str, str]] = {}
    for cid, (ti, ri) in list(state.placed.items()):
        tid, rid = env.slot_ids[ti], env.room_ids[ri]
        if env.check(env.courses[cid], tid, rid, clean):
            state.unplace(cid)
            unresolved.append({"course_id": cid, "reason": "Removed after final hard-constraint verification."})
        else:
            clean[cid] = (tid, rid)


def _format_schedule(env: Env, state: State) -> list[dict[str, Any]]:
    return [
        {
            "course_id": cid,
            "timeslot_id": env.slot_ids[ti],
            "room_id": env.room_ids[ri],
            "rationale": env.rationale(cid, env.slot_ids[ti], env.room_ids[ri]),
            "preference_score": env.score_idx(cid, ti, ri, state),
        }
        for cid, (ti, ri) in state.placed.items()
    ]


# ---------------------------------------------------------------- Operation 1: generate_schedule


def _llm_review_schedule(env: Env, state: State, unresolved: list[dict[str, str]], request: dict[str, Any]) -> str | None:
    if not _detect_llm_provider() or not PROMPT_GENERATE_REVIEW:
        return None
    candidates: dict[str, list[dict[str, Any]]] = {}
    for cid, (cur_ti, cur_ri) in list(state.placed.items()):
        if len(candidates) >= CONFIG["llm"]["max_review_courses"]:
            break
        c, cur_tid = env.courses[cid], env.slot_ids[cur_ti]
        if cur_tid in c["preferred_times"] and cur_tid not in c["avoid_times"]:
            continue
        cur_s = env.score_idx(cid, cur_ti, cur_ri, state)
        state.unplace(cid)
        opts = state.free_options(cid, best_room_per_slot=True)
        state.place(cid, cur_ti, cur_ri)
        close = [o for o in opts[:3] if (cur_s - o[0]) <= 0.12]
        if len(close) >= 2:
            candidates[cid] = [
                {"index": i, "timeslot_id": env.slot_ids[ti], "room_id": env.room_ids[ri], "score": sc, "shared_room": env.room_shared[ri]}
                for i, (sc, ti, ri) in enumerate(close)
            ]

    scores = [env.score_idx(cid, ti, ri, state) for cid, (ti, ri) in state.placed.items()]
    facts = {
        "total_courses": len(env.courses),
        "scheduled": len(state.placed),
        "unresolved": [u["course_id"] for u in unresolved],
        "avg_preference_score": round(sum(scores) / len(scores), 3) if scores else 0.0,
        "shared_room_placements": sum(1 for _, (_, ri) in state.placed.items() if env.room_shared[ri]),
    }
    resp = _llm_call_json(
        PROMPT_GENERATE_REVIEW.format(
            unit=request.get("unit", ""), semester=request.get("semester", ""),
            facts_json=json.dumps(facts), candidates_json=json.dumps(candidates),
        )
    )
    if not resp:
        return None
    if isinstance(resp.get("picks"), dict):
        for cid, idx in resp["picks"].items():
            if cid in candidates and isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < len(candidates[cid]) and cid in state.placed:
                nt = env.slot_idx.get(candidates[cid][idx]["timeslot_id"])
                nr = env.room_idx.get(candidates[cid][idx]["room_id"])
                if nt is not None and nr is not None:
                    ot, orid = state.unplace(cid)
                    state.place(cid, nt, nr) if state.can_place(cid, nt, nr) else state.place(cid, ot, orid)
    summary = resp.get("summary")
    return summary.strip() if isinstance(summary, str) and summary.strip() else None


def generate(env: Env, p: dict[str, Any], request: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, str]], str]:
    deadline = time.monotonic() + CONFIG["solver"]["generate_search_seconds"]
    state, stuck = solve_with_restarts(env, {}, list(env.courses.keys()), set(), deadline, CONFIG["solver"])
    local_improve(state, time.monotonic() + CONFIG["solver"]["local_search_seconds"])

    unresolved = [{"course_id": cid, "reason": _unplaced_reason(env, cid)} for cid in stuck]
    try:
        llm_summary = _llm_review_schedule(env, state, unresolved, request)
    except Exception:
        llm_summary = None

    _final_verify(env, state, unresolved)
    schedule = _format_schedule(env, state)
    if llm_summary:
        summary = llm_summary
    else:
        avg_p = round(sum(e["preference_score"] for e in schedule) / len(schedule), 2) if schedule else 0.0
        summary = f"Scheduled {len(schedule)} of {len(env.courses)} courses with zero hard-constraint violations (avg preference score {avg_p})."
        if unresolved:
            summary += f" Unresolved: {', '.join(u['course_id'] for u in unresolved)}."
    return schedule, unresolved, summary


# ---------------------------------------------------------------- Operation 2: evaluate_change


def evaluate(env: Env, p: dict[str, Any], request: dict[str, Any]) -> dict[str, Any]:
    pc = p.get("proposed_change") or {}
    cid, tid, rid = pc.get("course_id", ""), pc.get("new_timeslot_id", ""), pc.get("new_room_id", "")
    c = env.courses.get(cid)
    if c is None:
        return {"decision": "reject", "reason": f"{cid} is not a course belonging to this academic unit.", "impact_score": 1.0, "alternatives": []}

    placed = _current(p)
    cur = placed.pop(cid, None)
    viols = env.all_violations(c, tid, rid, placed)
    problem = "; ".join(viols) if viols else None

    reason_text = p.get("reason") or ""
    kind, held_tid, held_rid = _parse_conflict_reason(reason_text)
    is_xl = (kind == "cross_list") or ("cross list" in reason_text.lower()) or ("cross_list" in reason_text.lower())

    if kind == "room" and held_tid and held_rid:
        env.extra_block.append((held_tid, held_rid))
        env.rebuild_static_tables()
    elif kind == "instructor" and held_tid:
        env.extra_block.append((held_tid, None))
        env.rebuild_static_tables()

    state = State(env)
    for oid, (ot, orid) in placed.items():
        if oid in env.courses and ot in env.slot_idx and orid in env.room_idx:
            state.place(oid, env.slot_idx[ot], env.room_idx[orid])

    exclude: set[tuple[int, int]] = set()
    pti, pri = env.slot_idx.get(tid), env.room_idx.get(rid)
    if pti is not None and pri is not None:
        exclude.add((pti, pri))
    if cur and cur[0] in env.slot_idx and cur[1] in env.room_idx:
        exclude.add((env.slot_idx[cur[0]], env.room_idx[cur[1]]))

    # Rank candidate alternatives: cross-list partner slot first, then non-avoid & non-shared & diverse timeslots.
    aligned = []
    if is_xl and held_tid and held_tid in env.slot_idx:
        aligned = state.free_options(cid, exclude=exclude, required_ti=env.slot_idx[held_tid])
        aligned.sort(key=lambda o: (env.room_shared[o[2]], -o[0], o[1], o[2]))
    avoid_set = set(c["avoid_times"])
    other = state.free_options(cid, exclude=exclude)
    other.sort(key=lambda o: (env.slot_ids[o[1]] in avoid_set, env.room_shared[o[2]], -o[0], o[1], o[2]))

    max_alts, verified, used_slots, seen = CONFIG["solver"]["max_alternatives"], [], set(), set()

    def _collect(pool: list[tuple[float, int, int]], unique_slot: bool) -> None:
        for sc, ti, ri in pool:
            if len(verified) >= max_alts:
                return
            if unique_slot and ti in used_slots:
                continue
            at, ar = env.slot_ids[ti], env.room_ids[ri]
            if (at, ar) not in seen and not env.check(c, at, ar, placed):
                verified.append((sc, at, ar))
                seen.add((at, ar))
                used_slots.add(ti)

    _collect(aligned, unique_slot=False)
    _collect(other, unique_slot=True)
    _collect(other, unique_slot=False)

    alternatives = [
        {
            "timeslot_id": at,
            "room_id": ar,
            "impact_score": round(max(0.0, min(1.0, 1.0 - sc)), 2),
            "reason": f"Satisfies all local hard constraints ({'unit-dedicated' if not env.rooms[ar].get('shared') else 'shared'} room); {env.rationale(cid, at, ar)[-1]}",
        }
        for sc, at, ar in verified
    ]

    in_avoid = tid in avoid_set
    if problem:
        decision, impact, why = "reject", (0.95 if not alternatives else 0.9), f"Hard constraint violated: {problem}."
    elif in_avoid and not is_xl and any(at not in avoid_set for _, at, _ in verified):
        decision, impact, why = "reject", 0.8, f"{tid} is in {cid}'s avoid_times (strongly dispreferred) and better feasible alternatives exist."
    else:
        prop_sc = env.score_idx(cid, pti, pri, state) if (pti is not None and pri is not None) else 0.5
        decision, impact, why = "accept", round(max(0.0, min(1.0, 1.0 - prop_sc)), 2), f"{tid}/{rid} satisfies all local hard constraints for {cid}."

    if _detect_llm_provider() and PROMPT_EVALUATE_CHANGE:
        try:
            facts = {
                "course_id": cid, "title": c.get("title", ""),
                "current_placement": {"timeslot_id": cur[0], "room_id": cur[1]} if cur else None,
                "proposed_change": {"timeslot_id": tid, "room_id": rid},
                "coordinator_reason": reason_text, "is_cross_list_mismatch": is_xl,
                "hard_violation": problem, "in_avoid_times": in_avoid,
                "deterministic_baseline": {"decision": decision, "impact_score": impact},
            }
            llm_resp = _llm_call_json(
                PROMPT_EVALUATE_CHANGE.format(
                    unit=request.get("unit", ""), semester=request.get("semester", ""),
                    facts_json=json.dumps(facts), alternatives_json=json.dumps([{"index": i, **a} for i, a in enumerate(alternatives)]),
                ),
                max_tokens=260,
            )
            if llm_resp:
                if problem is None and llm_resp.get("decision") in ("accept", "reject"):
                    if llm_resp["decision"] == "accept" or (alternatives and not is_xl):
                        decision = llm_resp["decision"]
                        if decision == "reject":
                            impact = max(impact, 0.7)
                if isinstance(llm_resp.get("reason"), str) and llm_resp["reason"].strip():
                    why = llm_resp["reason"].strip()
                if isinstance(llm_resp.get("alternative_order"), list) and alternatives:
                    used = set()
                    reordered = [alternatives[i] for i in llm_resp["alternative_order"] if isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(alternatives) and not (i in used or used.add(i))]
                    alternatives = reordered + [a for i, a in enumerate(alternatives) if i not in used]
        except Exception:
            pass

    return {"decision": decision, "reason": why, "impact_score": impact, "alternatives": alternatives if decision == "reject" else []}


# ---------------------------------------------------------------- Operation 3: repair_schedule


def repair(env: Env, p: dict[str, Any], request: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]], str]:
    old = _current(p)
    static_valid, todo, reasons = [], [], {}

    for cid, (tid, rid) in old.items():
        if cid not in env.courses:
            continue
        bad = env.static_ok(env.courses[cid], tid, rid)
        if bad:
            todo.append(cid)
            reasons[cid] = f"Original placement invalid: {bad}."
        else:
            static_valid.append(cid)

    static_valid.sort(key=lambda cid: env.static_diff[cid])
    probe, base_placed, locked = State(env), {}, set()
    for cid in static_valid:
        tid, rid = old[cid]
        ti, ri = env.slot_idx[tid], env.room_idx[rid]
        if probe.can_place(cid, ti, ri):
            probe.place(cid, ti, ri)
            base_placed[cid] = (ti, ri)
            locked.add(cid)
        else:
            todo.append(cid)
            reasons[cid] = f"Original placement conflicted: {env.check(env.courses[cid], tid, rid, probe.placed_str())}."

    for cid in env.courses:
        if cid not in old:
            todo.append(cid)
            reasons[cid] = "Course was not present in current_schedule."

    deadline = time.monotonic() + CONFIG["solver"]["repair_search_seconds"]
    prefer_old = {cid: (env.slot_idx[ot], env.room_idx[orid]) for cid, (ot, orid) in old.items() if cid in env.courses and ot in env.slot_idx and orid in env.room_idx}

    # Phase A: zero unnecessary changes (locked courses 100% pinned).
    state, still_stuck = solve_with_restarts(env, base_placed, todo, locked, deadline, CONFIG["solver"], prefer_old)

    # Phase B: minimum-displacement escalation recovery (BFS shortest chain of any length first, then multi-blocker DFS).
    unresolved_cids: list[str] = []
    for cid in still_stuck:
        if not env.valid_room_mask[cid] or not env.valid_slot_mask[cid]:
            unresolved_cids.append(cid)
            continue
        c_dead = min(deadline, time.monotonic() + 0.5)
        rescued = bfs_augment_place(state, cid, set(), c_dead, prefer_old)
        if not rescued:
            for d in range(2, CONFIG["solver"]["max_displacement_depth"] + 1):
                if time.monotonic() > c_dead:
                    break
                if displace_place(state, cid, d, set(), set(), c_dead, CONFIG["solver"]["displacement_branch_limit"], prefer_old):
                    rescued = True
                    break
        if not rescued:
            unresolved_cids.append(cid)

    unresolved = [{"course_id": cid, "reason": f"{reasons.get(cid, '')} {_unplaced_reason(env, cid)}".strip()} for cid in unresolved_cids]
    _final_verify(env, state, unresolved)

    changes = [
        {
            "course_id": cid,
            "old_timeslot_id": old.get(cid, ("", ""))[0],
            "old_room_id": old.get(cid, ("", ""))[1],
            "new_timeslot_id": env.slot_ids[ti],
            "new_room_id": env.room_ids[ri],
            "reason": reasons.get(cid, "Moved to free a resource required by a constrained/escalated course."),
        }
        for cid, (ti, ri) in state.placed.items()
        if (env.slot_ids[ti], env.room_ids[ri]) != old.get(cid, ("", ""))
    ]

    schedule = _format_schedule(env, state)
    secondary = max(0, len(changes) - (len(todo) - len(unresolved)))
    summary = (
        f"Repaired schedule after {len(p.get('disruptions') or [])} disruption(s): "
        f"{len(changes)} course(s) moved ({secondary} secondary displacement(s)), {len(unresolved)} unresolved."
    )
    if _detect_llm_provider() and PROMPT_REPAIR_SUMMARY:
        try:
            facts = {
                "disruptions": p.get("disruptions") or [], "total_courses": len(env.courses),
                "directly_invalidated": len(todo), "total_changes": len(changes),
                "secondary_displacements": secondary, "unresolved": [u["course_id"] for u in unresolved],
                "sample_changes": changes[:6],
            }
            llm_resp = _llm_call_json(
                PROMPT_REPAIR_SUMMARY.format(unit=request.get("unit", ""), semester=request.get("semester", ""), facts_json=json.dumps(facts)),
                max_tokens=200,
            )
            if llm_resp and isinstance(llm_resp.get("summary"), str) and llm_resp["summary"].strip():
                summary = llm_resp["summary"].strip()
        except Exception:
            pass
    return schedule, changes, unresolved, summary


# ---------------------------------------------------------------- entrypoint


def _envelope(req: dict[str, Any], status: str, result: dict[str, Any], warnings: list[str] | None = None, errors: list[str] | None = None) -> dict[str, Any]:
    return {
        "protocol_version": "1.0",
        "request_id": req.get("request_id", ""),
        "unit": req.get("unit", ""),
        "status": status,
        "result": result,
        "warnings": warnings or [],
        "errors": errors or [],
    }


def run_agent(request: dict) -> dict:
    """Process one Protocol 1.0 coordinator request and return a JSON-compatible dict."""
    try:
        if not isinstance(request, dict):
            return _envelope({}, "failed", {}, errors=["request must be a JSON object"])
        op, p = request.get("operation"), request.get("payload")
        if not isinstance(p, dict):
            return _envelope(request, "failed", {}, errors=["request.payload must be an object"])
        if op == "evaluate_change":
            pc = p.get("proposed_change")
            if not isinstance(pc, dict):
                return _envelope(request, "failed", {}, errors=["evaluate_change requires payload.proposed_change"])
            cid = pc.get("course_id", "")
            env = Env(p, CONFIG["weights"], only_courses={cid} if cid else None)
            return _envelope(request, "completed", evaluate(env, p, request))
        env = Env(p, CONFIG["weights"])
        if op == "generate_schedule":
            sched, unres, summary = generate(env, p, request)
            return _envelope(request, "partial" if unres else "completed", {"schedule": sched, "unresolved": unres, "summary": summary})
        if op == "repair_schedule":
            sched, ch, unres, summary = repair(env, p, request)
            return _envelope(request, "partial" if unres else "completed", {"schedule": sched, "changes": ch, "change_count": len(ch), "unresolved": unres, "summary": summary})
        return _envelope(request, "failed", {}, errors=[f"unknown operation {op!r}"])
    except Exception as e:
        return _envelope(request if isinstance(request, dict) else {}, "failed", {}, errors=[f"{type(e).__name__}: {e}"])
