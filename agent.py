"""Basic unit scheduling agent for the CPSC 370 provost (Protocol 1.0).

A deterministic greedy scheduler plus an exact hard-constraint checker does the
placement. If ANTHROPIC_API_KEY is set, Claude writes the human-readable
summary/decision explanation; otherwise a template summary is used.
Standard library only.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path

_SYSTEM = (Path(__file__).parent / "prompts" / "system.txt")
_SYSTEM = _SYSTEM.read_text() if _SYSTEM.exists() else ""

# ---------------------------------------------------------------- helpers


def _mins(hhmm):
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def _overlap(a, b):
    """a, b = (days, start, end). True if they share a day and times overlap."""
    return bool(a[0] & b[0]) and a[1] < b[2] and b[1] < a[2]


class Env:
    """Parsed resource envelope with hard-constraint checks."""

    def __init__(self, p):
        self.slots = {t["timeslot_id"]: (set(t["days"]), _mins(t["start"]), _mins(t["end"])) for t in p.get("timeslots", [])}
        self.rooms = {r["room_id"]: r for r in p.get("rooms", [])}
        self.courses = {c["course_id"]: c for c in p.get("courses", [])}
        self.fac = {f["instructor_id"]: f for f in p.get("faculty_constraints", [])}
        ids = list(self.slots)
        self.ov = {a: {b for b in ids if _overlap(self.slots[a], self.slots[b])} for a in ids}
        self.blackouts = []
        self.forbidden = {}
        for g in p.get("global_constraints", []):
            if g.get("type") == "blackout":
                self.blackouts.append((set(g["days"]), _mins(g["start"]), _mins(g["end"])))
            elif g.get("type") == "forbidden_timeslots":
                self.forbidden.setdefault(g["course_id"], set()).update(g.get("timeslot_ids", []))
        for d in p.get("disruptions", []):  # envelope should already reflect these; apply defensively
            if d.get("type") == "course_must_move":
                self.forbidden.setdefault(d["course_id"], set()).update(d.get("forbidden_timeslot_ids", []))
            elif d.get("type") == "blackout":
                self.blackouts.append((set(d["days"]), _mins(d["start"]), _mins(d["end"])))
        self.extra_block = []  # (timeslot_id, room_id or None) held by another unit

    def _hits(self, tid, ids):
        return any(t in self.ov[tid] for t in ids if t in self.slots) or any(
            t not in self.slots and t == tid for t in ids)

    def static_ok(self, c, tid, rid):
        """Constraints that don't depend on other placements. Returns reason or None."""
        if tid not in self.slots:
            return f"timeslot {tid} not supplied"
        room = self.rooms.get(rid)
        if room is None:
            return f"room {rid} not supplied"
        if room.get("capacity", 0) < c.get("expected_enrollment", 0):
            return f"{rid} seats {room.get('capacity')} < enrollment {c.get('expected_enrollment')}"
        missing = set(c.get("required_features", [])) - set(room.get("features", []))
        if missing:
            return f"{rid} lacks {', '.join(sorted(missing))}"
        if self._hits(tid, room.get("unavailable_times", [])):
            return f"{rid} unavailable at {tid}"
        f = self.fac.get(c.get("instructor_id"))
        if f and self._hits(tid, f.get("unavailable_times", [])):
            return f"instructor {c.get('instructor_id')} unavailable at {tid}"
        if any(_overlap(self.slots[tid], b) for b in self.blackouts):
            return f"{tid} overlaps a blackout"
        if tid in self.forbidden.get(c["course_id"], ()):
            return f"{tid} forbidden for {c['course_id']}"
        for t, r in self.extra_block:
            if t in self.slots and tid in self.ov[t] and (r is None or r == rid):
                return f"{r or 'resource'} held by another unit at {t}"
        return None

    def conflict(self, c, tid, rid, placed):
        """Check against other placements {course_id: (tid, rid)}. Returns reason or None."""
        cid = c["course_id"]
        for oid, (ot, orid) in placed.items():
            if oid == cid or ot not in self.slots or ot not in self.ov[tid]:
                continue
            if orid == rid:
                return f"{rid} already used by {oid} at {ot}"
            o = self.courses.get(oid, {})
            if c.get("instructor_id") and o.get("instructor_id") == c.get("instructor_id"):
                return f"instructor {c['instructor_id']} teaches {oid} at {ot}"
            if oid in c.get("conflicts_with", []) or cid in o.get("conflicts_with", []):
                return f"conflicts with {oid} at {ot}"
        return None

    def check(self, c, tid, rid, placed):
        return self.static_ok(c, tid, rid) or self.conflict(c, tid, rid, placed)

    def score(self, c, tid, rid):
        """Soft preference score in [0, 1]."""
        f = self.fac.get(c.get("instructor_id"), {})
        s = 0.5
        if tid in c.get("preferred_times", []):
            s += 0.3
        if tid in f.get("preferred_times", []):
            s += 0.15
        if tid in c.get("avoid_times", []):
            s -= 0.4
        room = self.rooms[rid]
        if not room.get("shared"):
            s += 0.03
        slack = room.get("capacity", 0) - c.get("expected_enrollment", 0)
        s += 0.02 / (1 + slack / 10)  # prefer tighter fit
        return round(max(0.0, min(1.0, s)), 2)

    def options(self, c, placed):
        out = []
        for tid in self.slots:
            for rid in self.rooms:
                if not self.check(c, tid, rid, placed):
                    out.append((self.score(c, tid, rid), tid, rid))
        out.sort(key=lambda x: -x[0])
        return out

    def rationale(self, c, tid, rid):
        room = self.rooms[rid]
        r = [f"{rid} seats {room.get('capacity')} >= enrollment {c.get('expected_enrollment')}."]
        if c.get("required_features"):
            r.append(f"{rid} provides {', '.join(c['required_features'])}.")
        if tid in c.get("preferred_times", []):
            r.append(f"{tid} is the course's preferred/historical time.")
        elif tid in self.fac.get(c.get("instructor_id"), {}).get("preferred_times", []):
            r.append(f"{tid} is preferred by the instructor.")
        elif tid in c.get("avoid_times", []):
            r.append(f"{tid} is a dispreferred time; chosen because better slots were taken.")
        else:
            r.append(f"{tid} is a neutral time with no hard conflicts.")
        return r

    def difficulty(self, c):
        return (-len(c.get("required_features", [])), -c.get("expected_enrollment", 0), -len(c.get("conflicts_with", [])))


# ---------------------------------------------------------------- LLM (optional)


def _llm(prompt, fallback):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return fallback
    try:
        body = {"model": os.environ.get("ANTHROPIC_MODEL", "claude-haiku-5-5"), "max_tokens": 200, "system": _SYSTEM,
                "messages": [{"role": "user", "content": prompt + "\nReply in at most two sentences, plain text."}]}
        req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=json.dumps(body).encode(),
                                     headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                                              "content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            text = json.loads(r.read())["content"][0]["text"].strip()
        return text or fallback
    except Exception:
        return fallback


# ---------------------------------------------------------------- operations


def _place(env, todo, placed):
    """Greedy: hardest first, best-scoring feasible option. Returns {cid: (score, tid, rid)}, unresolved."""
    chosen, unresolved = {}, []
    for c in sorted(todo, key=env.difficulty):
        opts = env.options(c, placed)
        if not opts:
            unresolved.append({"course_id": c["course_id"], "reason": "No supplied room/time satisfies all hard constraints."})
            continue
        s, tid, rid = opts[0]
        placed[c["course_id"]] = (tid, rid)
        chosen[c["course_id"]] = (s, tid, rid)
    return chosen, unresolved


def generate(env, p):
    placed = {}
    chosen, unresolved = _place(env, list(env.courses.values()), placed)
    schedule = [{"course_id": cid, "timeslot_id": t, "room_id": r,
                 "rationale": env.rationale(env.courses[cid], t, r), "preference_score": s}
                for cid, (s, t, r) in chosen.items()]
    base = f"Scheduled {len(schedule)} of {len(env.courses)} courses with no hard-constraint violations."
    if unresolved:
        base += f" Unresolved: {', '.join(u['course_id'] for u in unresolved)}."
    summary = _llm(f"Summarize this unit schedule outcome for a dean: {base}", base)
    return schedule, unresolved, summary


def _current(env, p):
    return {e["course_id"]: (e["timeslot_id"], e["room_id"]) for e in p.get("current_schedule", [])}


def evaluate(env, p):
    pc = p["proposed_change"]
    cid, tid, rid = pc["course_id"], pc["new_timeslot_id"], pc["new_room_id"]
    c = env.courses.get(cid)
    if c is None:
        return {"decision": "reject", "reason": f"{cid} is not a course of this unit.", "impact_score": 1.0, "alternatives": []}
    placed = _current(env, p)
    cur = placed.pop(cid, None)
    problem = env.check(c, tid, rid, placed)
    soft = tid in c.get("avoid_times", []) and "cross list" not in p.get("reason", "")

    # Resource held by another unit (named in the reason) must not be reused by alternatives.
    m = re.search(r"shared (room|instructor) \S+: .* holds (\S+)/(\S+?)\.?$", p.get("reason", ""))
    if m:
        env.extra_block.append((m.group(2), m.group(3) if m.group(1) == "room" else None))
    alts = [(s, t, r) for s, t, r in env.options(c, placed) if (t, r) != cur and (t, r) != (tid, rid)]
    alternatives = [{"timeslot_id": t, "room_id": r, "impact_score": round(1 - s, 2),
                     "reason": "Satisfies all local hard constraints; " + env.rationale(c, t, r)[-1]} for s, t, r in alts[:3]]

    if not problem and not (soft and alternatives):
        return {"decision": "accept", "reason": f"{tid}/{rid} satisfies all hard constraints for {cid}.",
                "impact_score": round(1 - env.score(c, tid, rid), 2), "alternatives": []}
    why = f"Hard constraint violated: {problem}." if problem else f"{tid} is in {cid}'s avoid_times (strongly dispreferred)."
    why = _llm(f"Explain to a university coordinator why moving {cid} to {tid}/{rid} is rejected: {why}", why) if problem else why
    return {"decision": "reject", "reason": why, "impact_score": 0.9 if problem else 0.7, "alternatives": alternatives}


def repair(env, p):
    old = _current(env, p)
    placed, todo = {}, []
    # Keep every existing placement that is still valid (minimal change).
    for cid, (tid, rid) in old.items():
        c = env.courses.get(cid)
        if c is None:
            continue
        if env.check(c, tid, rid, placed):
            todo.append(c)
        else:
            placed[cid] = (tid, rid)
    todo += [c for cid, c in env.courses.items() if cid not in old]
    changes, unresolved = [], []
    for c in sorted(todo, key=env.difficulty):
        cid = c["course_id"]
        why = env.check(c, *old[cid], placed) if cid in old else "previously unscheduled"
        opts = env.options(c, placed)
        if cid in old:  # prefer same time (room swap), then same room
            ot, orr = old[cid]
            opts.sort(key=lambda o: (o[1] != ot, o[2] != orr, -o[0]))
        if not opts:
            unresolved.append({"course_id": cid, "reason": f"No feasible placement: {why}."})
            continue
        _, tid, rid = opts[0]
        placed[cid] = (tid, rid)
        ot, orr = old.get(cid, ("", ""))
        changes.append({"course_id": cid, "old_timeslot_id": ot, "old_room_id": orr,
                        "new_timeslot_id": tid, "new_room_id": rid, "reason": f"Old placement invalid: {why}."})
    schedule = [{"course_id": cid, "timeslot_id": t, "room_id": r,
                 "rationale": env.rationale(env.courses[cid], t, r), "preference_score": env.score(env.courses[cid], t, r)}
                for cid, (t, r) in placed.items()]
    base = f"Repaired schedule: {len(changes)} course(s) moved, {len(unresolved)} unresolved."
    return schedule, changes, unresolved, base


def _env(request, status, result, warnings=None, errors=None):
    return {"protocol_version": "1.0", "request_id": request.get("request_id", ""), "unit": request.get("unit", ""),
            "status": status, "result": result, "warnings": warnings or [], "errors": errors or []}


def run_agent(request: dict) -> dict:
    try:
        op, p = request.get("operation"), request.get("payload") or {}
        env = Env(p)
        if op == "generate_schedule":
            s, u, summary = generate(env, p)
            return _env(request, "partial" if u else "completed", {"schedule": s, "unresolved": u, "summary": summary})
        if op == "evaluate_change":
            return _env(request, "completed", evaluate(env, p))
        if op == "repair_schedule":
            s, ch, u, summary = repair(env, p)
            return _env(request, "partial" if u else "completed",
                        {"schedule": s, "changes": ch, "change_count": len(ch), "unresolved": u, "summary": summary})
        return _env(request, "failed", {}, errors=[f"unknown operation {op!r}"])
    except Exception as e:  # never crash the connector
        return _env(request, "failed", {}, errors=[f"{type(e).__name__}: {e}"])
