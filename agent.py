"""Academic-unit scheduling agent for the CPSC 370 provost (Protocol 1.0).

Architecture:
- Bitmask-accelerated exact hard-constraint engine (`Env`, `State`) checking all
  Protocol 1.0 rules with true day-and-clock overlap semantics.
- Dynamic MRV (Minimum Remaining Values) + iterative-deepening augmenting-path
  displacement solver + soft-preference local improvement for `generate_schedule`.
- Zero-unnecessary-change first, then minimum-displacement escalation solver
  for `repair_schedule`.
- Conflict-aware negotiation and globally-friendly alternative ranking for
  `evaluate_change` (handling shared room, shared instructor, and cross-list
  mismatch conflicts).
- Substantive, timeout-bounded, multi-provider LLM reasoning layer (Anthropic,
  OpenAI, Gemini, or local Ollama) via Python standard library only. Every LLM
  pick is re-validated by the deterministic checker; without an API key or on
  any API error, deterministic policies and templates run seamlessly.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent

# ---------------------------------------------------------------- config & prompts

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
        "max_displacement_depth": 3,
        "displacement_branch_limit": 24,
        "local_search_seconds": 0.4,
        "repair_search_seconds": 3.0,
        "generate_search_seconds": 5.0,
        "max_alternatives": 4,
    },
    "llm": {
        "timeout_seconds": 12,
        "max_review_courses": 8,
    },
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


def _load_prompt(name: str, default: str = "") -> str:
    path = HERE / "prompts" / name
    try:
        return path.read_text(encoding="utf-8").strip() if path.exists() else default
    except Exception:
        return default


def _load_dotenv() -> None:
    """Load optional .env beside agent.py without overriding existing env vars."""
    env_path = HERE / ".env"
    if not env_path.exists():
        return
    try:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v
    except Exception:
        pass


_load_dotenv()
CONFIG = _load_config()
PROMPT_SYSTEM = _load_prompt(
    "system.txt",
    "You are a university academic-unit scheduling agent. Return strict valid JSON only.",
)
PROMPT_GENERATE_REVIEW = _load_prompt("generate_review.txt")
PROMPT_EVALUATE_CHANGE = _load_prompt("evaluate_change.txt")
PROMPT_REPAIR_SUMMARY = _load_prompt("repair_summary.txt")

# ---------------------------------------------------------------- helpers


def _bit_count(x: int) -> int:
    return x.bit_count() if hasattr(x, "bit_count") else bin(x).count("1")


def _mins(hhmm: str) -> int:
    h, m = hhmm.strip().split(":")
    return int(h) * 60 + int(m)


def _overlap(a: tuple[frozenset[str], int, int], b: tuple[frozenset[str], int, int]) -> bool:
    """a, b = (days, start_min, end_min). True iff shared day and overlapping clock interval."""
    return bool(a[0] & b[0]) and a[1] < b[2] and b[1] < a[2]


def _program_level(course_id: str) -> str:
    """Return e.g. 'DANC-2' or 'CPSC-3' for soft program-level separation."""
    m = re.match(r"^([A-Za-z]+)-(\d)", course_id or "")
    return f"{m.group(1).upper()}-{m.group(2)}" if m else ""


# ---------------------------------------------------------------- environment & hard constraints


class Env:
    """Parsed resource envelope with exact bitmask-accelerated hard-constraint checks."""

    def __init__(self, p: dict[str, Any], unit_name: str = ""):
        self.unit_name = unit_name
        self.weights = CONFIG["weights"]

        self.slots: dict[str, tuple[frozenset[str], int, int]] = {}
        for t in p.get("timeslots", []):
            tid = t["timeslot_id"]
            days = frozenset(str(d).strip().upper() for d in t.get("days", []))
            self.slots[tid] = (days, _mins(t["start"]), _mins(t["end"]))

        # Deep-copy mutable room, course, and faculty records so defensive disruption
        # application never mutates the caller's request dict.
        self.rooms: dict[str, dict[str, Any]] = {}
        for r in p.get("rooms", []):
            rc = dict(r)
            rc["features"] = list(r.get("features", []))
            rc["unavailable_times"] = list(r.get("unavailable_times", []))
            self.rooms[r["room_id"]] = rc

        self.courses: dict[str, dict[str, Any]] = {}
        for c in p.get("courses", []):
            cc = dict(c)
            cc["required_features"] = list(c.get("required_features", []))
            cc["preferred_times"] = list(c.get("preferred_times", []))
            cc["avoid_times"] = list(c.get("avoid_times", []))
            cc["conflicts_with"] = list(c.get("conflicts_with", []))
            self.courses[c["course_id"]] = cc

        self.fac: dict[str, dict[str, Any]] = {}
        for f in p.get("faculty_constraints", []):
            fc = dict(f)
            fc["unavailable_times"] = list(f.get("unavailable_times", []))
            fc["preferred_times"] = list(f.get("preferred_times", []))
            self.fac[f["instructor_id"]] = fc

        self.blackouts: list[tuple[frozenset[str], int, int]] = []
        self.forbidden: dict[str, set[str]] = {}
        self.cross_listed: set[str] = set()
        self.same_slot_peers: dict[str, set[str]] = {cid: set() for cid in self.courses}

        for g in p.get("global_constraints", []):
            gtype = g.get("type")
            if gtype == "blackout":
                days = frozenset(str(d).strip().upper() for d in g.get("days", []))
                self.blackouts.append((days, _mins(g["start"]), _mins(g["end"])))
            elif gtype == "forbidden_timeslots":
                self.forbidden.setdefault(g["course_id"], set()).update(g.get("timeslot_ids", []))
            elif gtype == "cross_list_match":
                local_ids = [
                    item["course_id"]
                    for item in g.get("courses", [])
                    if isinstance(item, dict) and item.get("course_id") in self.courses
                ]
                for cid in local_ids:
                    self.cross_listed.add(cid)
                if len(local_ids) >= 2:
                    for cid in local_ids:
                        self.same_slot_peers[cid].update(x for x in local_ids if x != cid)

        # Envelope should already reflect disruptions; apply all 6 types defensively (idempotent).
        self.disruption_reasons: dict[str, str] = {}
        for d in p.get("disruptions", []):
            dtype = d.get("type")
            if dtype == "room_unavailable":
                rid = d.get("room_id")
                tids = d.get("timeslot_ids")
                if tids:
                    if rid in self.rooms:
                        u = set(self.rooms[rid]["unavailable_times"])
                        u.update(tids)
                        self.rooms[rid]["unavailable_times"] = list(u)
                else:
                    self.rooms.pop(rid, None)
            elif dtype == "room_capacity_change":
                rid = d.get("room_id")
                if rid in self.rooms and "new_capacity" in d:
                    self.rooms[rid]["capacity"] = d["new_capacity"]
            elif dtype == "faculty_unavailable":
                iid = d.get("instructor_id")
                tids = d.get("timeslot_ids", [])
                if iid:
                    rec = self.fac.setdefault(iid, {"instructor_id": iid, "unavailable_times": [], "preferred_times": []})
                    u = set(rec["unavailable_times"])
                    u.update(tids)
                    rec["unavailable_times"] = list(u)
            elif dtype == "enrollment_change":
                cid = d.get("course_id")
                if cid in self.courses and "new_enrollment" in d:
                    self.courses[cid]["expected_enrollment"] = d["new_enrollment"]
            elif dtype == "blackout":
                days = frozenset(str(x).strip().upper() for x in d.get("days", []))
                b = (days, _mins(d["start"]), _mins(d["end"]))
                if b not in self.blackouts:
                    self.blackouts.append(b)
            elif dtype == "course_must_move":
                cid = d.get("course_id")
                if cid:
                    self.forbidden.setdefault(cid, set()).update(d.get("forbidden_timeslot_ids", []))

        # Extra external blocks used during evaluate_change to avoid contested resources.
        self.extra_block: list[tuple[str, str | None]] = []

        # Build bitmask indices.
        self.slot_ids: list[str] = list(self.slots.keys())
        self.slot_idx: dict[str, int] = {tid: i for i, tid in enumerate(self.slot_ids)}
        self.slot_bit: dict[str, int] = {tid: (1 << i) for i, tid in enumerate(self.slot_ids)}

        self.ov: dict[str, set[str]] = {}
        self.ov_mask: dict[str, int] = {}
        for a in self.slot_ids:
            sa = self.slots[a]
            ovs = {b for b in self.slot_ids if _overlap(sa, self.slots[b])}
            self.ov[a] = ovs
            mask = 0
            for b in ovs:
                mask |= self.slot_bit[b]
            self.ov_mask[a] = mask

        self.blackout_mask: int = 0
        for tid in self.slot_ids:
            if any(_overlap(self.slots[tid], b) for b in self.blackouts):
                self.blackout_mask |= self.slot_bit[tid]

        self.room_ids: list[str] = list(self.rooms.keys())
        self.room_idx: dict[str, int] = {rid: i for i, rid in enumerate(self.room_ids)}
        self.room_bit: dict[str, int] = {rid: (1 << i) for i, rid in enumerate(self.room_ids)}

        self.room_unavail_mask: dict[str, int] = {}
        self.room_unavail_raw: dict[str, set[str]] = {}
        for rid, r in self.rooms.items():
            raw = set(r.get("unavailable_times", []))
            self.room_unavail_raw[rid] = raw
            m = 0
            for t in raw:
                if t in self.ov_mask:
                    m |= self.ov_mask[t]
            self.room_unavail_mask[rid] = m

        self.fac_unavail_mask: dict[str, int] = {}
        self.fac_unavail_raw: dict[str, set[str]] = {}
        for iid, f in self.fac.items():
            raw = set(f.get("unavailable_times", []))
            self.fac_unavail_raw[iid] = raw
            m = 0
            for t in raw:
                if t in self.ov_mask:
                    m |= self.ov_mask[t]
            self.fac_unavail_mask[iid] = m

        self.forbidden_mask: dict[str, int] = {}
        for cid, tids in self.forbidden.items():
            m = 0
            for t in tids:
                if t in self.slot_bit:
                    m |= self.slot_bit[t]
            self.forbidden_mask[cid] = m

        # Symmetric conflicts_with adjacency list restricted to unit courses.
        self.conf_adj: dict[str, set[str]] = {cid: set() for cid in self.courses}
        for cid, c in self.courses.items():
            for oid in c.get("conflicts_with", []):
                if oid != cid and oid in self.courses:
                    self.conf_adj[cid].add(oid)
                    self.conf_adj[oid].add(cid)

        # Precompute per-course static domains and static base preference scores.
        self.course_prog_level: dict[str, str] = {cid: _program_level(cid) for cid in self.courses}
        self.valid_rooms: dict[str, list[str]] = {}
        self.valid_room_mask: dict[str, int] = {}
        self.valid_slots: dict[str, list[str]] = {}
        self.room_static_free_mask: dict[str, int] = {}
        self.rebuild_static_domains()

    def rebuild_static_domains(self) -> None:
        """Build/refresh static valid room & timeslot sets (called after extra_block changes)."""
        extra_inst_mask = 0
        extra_room_mask: dict[str, int] = {}
        for t, r in self.extra_block:
            if t in self.ov_mask:
                if r is None:
                    extra_inst_mask |= self.ov_mask[t]
                else:
                    extra_room_mask[r] = extra_room_mask.get(r, 0) | self.ov_mask[t]

        # Per timeslot, bitmask of rooms statically available at that timeslot.
        self.room_static_free_mask = {}
        for tid in self.slot_ids:
            tb = self.slot_bit[tid]
            rmask = 0
            for rid in self.room_ids:
                unavail = self.room_unavail_mask[rid] | extra_room_mask.get(rid, 0)
                if not (unavail & tb):
                    rmask |= self.room_bit[rid]
            self.room_static_free_mask[tid] = rmask

        self.valid_rooms = {}
        self.valid_room_mask = {}
        self.valid_slots = {}
        self._room_score_cache: dict[str, dict[str, float]] = {}
        w = self.weights
        for cid, c in self.courses.items():
            req_feats = set(c.get("required_features", []))
            enrl = c.get("expected_enrollment", 0)
            vrooms = []
            rmask = 0
            rscores: dict[str, float] = {}
            for rid, r in self.rooms.items():
                if r.get("capacity", 0) >= enrl and req_feats.issubset(r.get("features", [])):
                    vrooms.append(rid)
                    rmask |= self.room_bit[rid]
                    rs = (w["non_shared_room_bonus"] if not r.get("shared") else 0.0)
                    extra_feats = len(set(r.get("features", [])) - req_feats)
                    if extra_feats > 0:
                        rs += w["extra_feature_penalty"] * extra_feats
                    slack = max(0, r.get("capacity", 0) - enrl)
                    rs += w["tight_capacity_bonus"] / (1.0 + slack / max(1.0, w["capacity_slack_scale"]))
                    rscores[rid] = rs
            # Sort rooms by exact descending room score so the first free room at any timeslot
            # is mathematically guaranteed to maximize env.score(c, tid, rid, state).
            vrooms.sort(key=lambda rid: (-rscores[rid], rid))
            self.valid_rooms[cid] = vrooms
            self.valid_room_mask[cid] = rmask
            self._room_score_cache[cid] = rscores

            iid = c.get("instructor_id") or ""
            blocked_slots = (
                self.blackout_mask
                | self.forbidden_mask.get(cid, 0)
                | (self.fac_unavail_mask.get(iid, 0) if iid else 0)
                | extra_inst_mask
            )
            vslots = [tid for tid in self.slot_ids if not (blocked_slots & self.slot_bit[tid])]
            self.valid_slots[cid] = vslots

    def _hits(self, tid: str, ids: list[str] | set[str]) -> bool:
        ovs = self.ov.get(tid, ())
        return any((t in ovs) if t in self.slots else (t == tid) for t in ids)

    def static_ok(self, c: dict[str, Any], tid: str, rid: str) -> str | None:
        """Check all single-course static hard constraints. Returns violation reason or None."""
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
        if (self.room_unavail_mask.get(rid, 0) & self.slot_bit[tid]) or tid in self.room_unavail_raw.get(rid, ()):
            return f"{rid} unavailable at {tid}"
        iid = c.get("instructor_id")
        if iid and (
            (self.fac_unavail_mask.get(iid, 0) & self.slot_bit[tid]) or tid in self.fac_unavail_raw.get(iid, ())
        ):
            return f"instructor {iid} unavailable at {tid}"
        if self.blackout_mask & self.slot_bit[tid]:
            return f"{tid} overlaps a blackout"
        if tid in self.forbidden.get(c["course_id"], ()):
            return f"{tid} forbidden for {c['course_id']}"
        for t, r in self.extra_block:
            if t in self.slots and (self.ov_mask[t] & self.slot_bit[tid]) and (r is None or r == rid):
                return f"{r or 'instructor'} held by another unit at {t}"
        return None

    def conflict(
        self, c: dict[str, Any], tid: str, rid: str, placed: dict[str, tuple[str, str]]
    ) -> str | None:
        """Check against placed dict {course_id: (tid, rid)}. Returns reason or None."""
        cid = c["course_id"]
        if tid not in self.slots:
            return f"timeslot {tid} not supplied"
        ovm = self.ov_mask[tid]
        iid = c.get("instructor_id")
        peers = self.same_slot_peers.get(cid, ())
        for oid, (ot, orid) in placed.items():
            if oid == cid or ot not in self.slots:
                continue
            if oid in peers and ot != tid:
                return f"cross-listed peer {oid} is scheduled at {ot}, not {tid}"
            if not (self.slot_bit[ot] & ovm):
                continue
            if orid == rid:
                return f"{rid} already used by {oid} at {ot}"
            o = self.courses.get(oid, {})
            if iid and o.get("instructor_id") == iid:
                return f"instructor {iid} teaches {oid} at {ot}"
            if oid in self.conf_adj.get(cid, ()):
                return f"conflicts with {oid} at {ot}"
        return None

    def check(
        self, c: dict[str, Any], tid: str, rid: str, placed: dict[str, tuple[str, str]]
    ) -> str | None:
        return self.static_ok(c, tid, rid) or self.conflict(c, tid, rid, placed)

    def score(
        self,
        c: dict[str, Any],
        tid: str,
        rid: str,
        state: State | None = None,
    ) -> float:
        """Soft preference score in [0.0, 1.0]."""
        w = self.weights
        cid = c["course_id"]
        iid = c.get("instructor_id") or ""
        f = self.fac.get(iid, {}) if iid else {}
        s = w["base"]
        if tid in c.get("preferred_times", []):
            s += w["course_preferred_time"]
            if cid in self.cross_listed:
                s += w["cross_list_preferred_bonus"]
        if tid in f.get("preferred_times", []):
            s += w["faculty_preferred_time"]
        if tid in c.get("avoid_times", []):
            s += w["avoid_time_penalty"]
        room = self.rooms[rid]
        if not room.get("shared"):
            s += w["non_shared_room_bonus"]
        req_feats = set(c.get("required_features", []))
        extra_feats = len(set(room.get("features", [])) - req_feats)
        if extra_feats > 0:
            s += w["extra_feature_penalty"] * extra_feats
        slack = max(0, room.get("capacity", 0) - c.get("expected_enrollment", 0))
        s += w["tight_capacity_bonus"] / (1.0 + slack / max(1.0, w["capacity_slack_scale"]))

        if state is not None:
            # Soft faculty teaching-day compactness (avoid multi-hour idle gaps on the same day).
            if iid:
                other_slots = [ot for ot, oid in state.inst_occ.get(iid, ()) if oid != cid]
                if other_slots:
                    days, st, en = self.slots[tid]
                    best_gap = None
                    for ot in other_slots:
                        odays, ost, oen = self.slots[ot]
                        if days & odays:
                            gap = max(st - oen, ost - en, 0)
                            if best_gap is None or gap < best_gap:
                                best_gap = gap
                    if best_gap is not None:
                        if best_gap <= 90:
                            s += w["faculty_compact_bonus"]
                        elif best_gap >= 210:
                            s += w["faculty_large_gap_penalty"]
            # Soft program-level separation (avoid stacking same-subject same-level courses).
            pl = self.course_prog_level.get(cid)
            if pl:
                ovm = self.ov_mask[tid]
                for oid in state.prog_occ.get(pl, ()):
                    if oid != cid:
                        ot = state.placed[oid][0]
                        if self.slot_bit[ot] & ovm:
                            s += w["same_program_level_conflict_penalty"]
                            break

        return round(max(0.0, min(1.0, s)), 3)

    def rationale(self, c: dict[str, Any], tid: str, rid: str) -> list[str]:
        room = self.rooms[rid]
        r = [f"{rid} seats {room.get('capacity')} >= enrollment {c.get('expected_enrollment')}."]
        if c.get("required_features"):
            r.append(f"{rid} provides required {', '.join(c['required_features'])}.")
        elif not room.get("shared"):
            r.append(f"{rid} is a unit-dedicated (non-shared) room.")
        if tid in c.get("preferred_times", []):
            r.append(f"{tid} matches the course's preferred/historical time.")
        elif tid in self.fac.get(c.get("instructor_id") or "", {}).get("preferred_times", []):
            r.append(f"{tid} is preferred by the instructor.")
        elif tid in c.get("avoid_times", []):
            r.append(f"{tid} is a dispreferred time; chosen because higher-preference slots were full.")
        else:
            r.append(f"{tid} is a feasible neutral time with no hard conflicts.")
        return r

    def static_difficulty(self, c: dict[str, Any]) -> tuple[int, int, int, int, int, str]:
        cid = c["course_id"]
        dom = len(self.valid_slots.get(cid, ())) * len(self.valid_rooms.get(cid, ()))
        return (
            dom,
            -len(c.get("required_features", [])),
            0 if cid in self.cross_listed else 1,
            -c.get("expected_enrollment", 0),
            -len(self.conf_adj.get(cid, ())),
            cid,
        )


# ---------------------------------------------------------------- O(1) incremental state


class State:
    """Incremental bitmask-indexed assignment state supporting O(1) checks and instant undo."""

    def __init__(self, env: Env):
        self.env = env
        self.placed: dict[str, tuple[str, str]] = {}
        self.room_bits: dict[str, int] = {rid: 0 for rid in env.room_ids}
        self.inst_bits: dict[str, int] = {}
        self.room_occ: dict[str, list[tuple[str, str]]] = {rid: [] for rid in env.room_ids}
        self.inst_occ: dict[str, list[tuple[str, str]]] = {}
        self.prog_occ: dict[str, set[str]] = {}

        # Per-timeslot bitmask of rooms free (neither statically unavailable nor occupied at an overlapping slot).
        self.slot_room_free: dict[str, int] = dict(env.room_static_free_mask)
        # Refcount: how many placed courses occupy room `rid` at a slot overlapping `tid`.
        self._slot_room_ref: dict[str, dict[str, int]] = {tid: {} for tid in env.slot_ids}

    def place(self, cid: str, tid: str, rid: str) -> None:
        env = self.env
        sb = env.slot_bit[tid]
        rb = env.room_bit[rid]
        self.placed[cid] = (tid, rid)
        self.room_bits[rid] |= sb
        self.room_occ[rid].append((tid, cid))

        for t2 in env.ov[tid]:
            refs = self._slot_room_ref[t2]
            cnt = refs.get(rid, 0)
            if cnt == 0:
                self.slot_room_free[t2] &= ~rb
            refs[rid] = cnt + 1

        iid = env.courses[cid].get("instructor_id")
        if iid:
            self.inst_bits[iid] = self.inst_bits.get(iid, 0) | sb
            self.inst_occ.setdefault(iid, []).append((tid, cid))

        pl = env.course_prog_level.get(cid)
        if pl:
            self.prog_occ.setdefault(pl, set()).add(cid)

    def unplace(self, cid: str) -> tuple[str, str]:
        env = self.env
        tid, rid = self.placed.pop(cid)
        sb = env.slot_bit[tid]
        rb = env.room_bit[rid]
        self.room_bits[rid] ^= sb
        self.room_occ[rid].remove((tid, cid))

        for t2 in env.ov[tid]:
            refs = self._slot_room_ref[t2]
            cnt = refs[rid] - 1
            if cnt == 0:
                del refs[rid]
                if env.room_static_free_mask[t2] & rb:
                    self.slot_room_free[t2] |= rb
            else:
                refs[rid] = cnt

        iid = env.courses[cid].get("instructor_id")
        if iid:
            self.inst_bits[iid] ^= sb
            self.inst_occ[iid].remove((tid, cid))

        pl = env.course_prog_level.get(cid)
        if pl:
            self.prog_occ[pl].discard(cid)

        return tid, rid

    def can_place_slot(self, cid: str, tid: str) -> bool:
        """O(1) check whether timeslot `tid` is free of instructor, conflicts_with, and peer conflicts."""
        env = self.env
        ovm = env.ov_mask[tid]
        iid = env.courses[cid].get("instructor_id")
        if iid and (self.inst_bits.get(iid, 0) & ovm):
            return False
        for oid in env.conf_adj[cid]:
            if oid in self.placed and (env.slot_bit[self.placed[oid][0]] & ovm):
                return False
        for pid in env.same_slot_peers[cid]:
            if pid in self.placed and self.placed[pid][0] != tid:
                return False
        return True

    def can_place(self, cid: str, tid: str, rid: str) -> bool:
        env = self.env
        if not (self.slot_room_free.get(tid, 0) & env.room_bit.get(rid, 0)):
            return False
        return self.can_place_slot(cid, tid)

    def free_count(self, cid: str) -> int:
        """Exact count of feasible (tid, rid) pairs for `cid` in current state, using bitmasks."""
        env = self.env
        rmask = env.valid_room_mask[cid]
        if not rmask:
            return 0
        total = 0
        for tid in env.valid_slots[cid]:
            if not self.can_place_slot(cid, tid):
                continue
            avail = rmask & self.slot_room_free[tid]
            if avail:
                total += _bit_count(avail)
        return total

    def free_options(
        self,
        cid: str,
        exclude: set[tuple[str, str]] | None = None,
        required_tid: str | None = None,
        prefer_old: tuple[str, str] | None = None,
        best_room_per_slot: bool = False,
    ) -> list[tuple[float, str, str]]:
        """Feasible (score, tid, rid) pairs for `cid`, sorted best-first.

        When `best_room_per_slot=True`, picks only the highest-scoring free room at each
        timeslot (plus `prefer_old`'s room if free), which is exact for single-course
        placement and orders of magnitude faster on large room pools.
        """
        env = self.env
        c = env.courses[cid]
        rmask = env.valid_room_mask[cid]
        if not rmask:
            return []
        slots = [required_tid] if (required_tid and required_tid in env.valid_slots[cid]) else env.valid_slots[cid]
        out: list[tuple[float, str, str]] = []
        old_room = prefer_old[1] if prefer_old is not None else None
        for tid in slots:
            if not self.can_place_slot(cid, tid):
                continue
            avail = rmask & self.slot_room_free[tid]
            if not avail:
                continue
            if best_room_per_slot:
                picked = None
                for rid in env.valid_rooms[cid]:
                    if not (avail & env.room_bit[rid]):
                        continue
                    if exclude and (tid, rid) in exclude:
                        continue
                    picked = rid
                    break
                if picked is not None:
                    out.append((env.score(c, tid, picked, self), tid, picked))
                if (
                    old_room is not None
                    and old_room != picked
                    and (avail & env.room_bit.get(old_room, 0))
                    and not (exclude and (tid, old_room) in exclude)
                ):
                    out.append((env.score(c, tid, old_room, self), tid, old_room))
            else:
                for rid in env.valid_rooms[cid]:
                    if not (avail & env.room_bit[rid]):
                        continue
                    if exclude and (tid, rid) in exclude:
                        continue
                    out.append((env.score(c, tid, rid, self), tid, rid))
        if prefer_old is not None:
            ot, orr = prefer_old
            out.sort(key=lambda o: (o[1] != ot, o[2] != orr, -o[0], o[1], o[2]))
        else:
            out.sort(key=lambda o: (-o[0], o[1], o[2]))
        return out

    def blockers(self, cid: str, tid: str, rid: str) -> set[str]:
        """Exact set of currently placed courses that conflict with placing `cid` at `(tid, rid)`."""
        env = self.env
        ovm = env.ov_mask[tid]
        out: set[str] = set()
        if self.room_bits[rid] & ovm:
            for ot, oid in self.room_occ[rid]:
                if env.slot_bit[ot] & ovm:
                    out.add(oid)
        iid = env.courses[cid].get("instructor_id")
        if iid and (self.inst_bits.get(iid, 0) & ovm):
            for ot, oid in self.inst_occ.get(iid, ()):
                if env.slot_bit[ot] & ovm:
                    out.add(oid)
        for oid in env.conf_adj[cid]:
            if oid in self.placed and (env.slot_bit[self.placed[oid][0]] & ovm):
                out.add(oid)
        for pid in env.same_slot_peers[cid]:
            if pid in self.placed and self.placed[pid][0] != tid:
                out.add(pid)
        return out

    def verify_all(self) -> list[str]:
        """Independent full verification of the current assignment against Env.check."""
        env = self.env
        issues: list[str] = []
        seen: dict[str, tuple[str, str]] = {}
        for cid, (tid, rid) in self.placed.items():
            c = env.courses.get(cid)
            if c is None:
                issues.append(f"unknown course {cid}")
                continue
            bad = env.check(c, tid, rid, seen)
            if bad:
                issues.append(f"{cid}: {bad}")
            seen[cid] = (tid, rid)
        return issues


# ---------------------------------------------------------------- augmenting-path displacement solver


def _displace_place(
    state: State,
    cid: str,
    depth: int,
    pinned: set[str],
    visited: set[str],
    deadline: float,
    prefer_old: dict[str, tuple[str, str]] | None = None,
) -> bool:
    """Place `cid`, optionally displacing up to `depth` non-pinned courses to free slots."""
    old_pref = prefer_old.get(cid) if prefer_old else None
    opts = state.free_options(cid, prefer_old=old_pref, best_room_per_slot=True)
    if opts:
        _, tid, rid = opts[0]
        state.place(cid, tid, rid)
        return True
    if depth <= 0 or time.monotonic() > deadline:
        return False

    env = state.env
    c = env.courses[cid]
    branch_limit = CONFIG["solver"]["displacement_branch_limit"]

    # Collect statically valid (tid, rid) candidates whose blockers are all movable.
    cands: list[tuple[int, int, float, str, str, tuple[str, ...]]] = []
    for tid in env.valid_slots[cid]:
        tb = env.slot_bit[tid]
        rmask = env.valid_room_mask[cid] & env.room_static_free_mask[tid]
        if not rmask:
            continue
        for rid in env.valid_rooms[cid]:
            if not (rmask & env.room_bit[rid]):
                continue
            blks = state.blockers(cid, tid, rid)
            if not blks or len(blks) > depth:
                continue
            if any(b in pinned or b in visited for b in blks):
                continue
            # Prefer moving fewer courses, preferring old placement if repairing, then higher score.
            pref_rank = 0
            if old_pref is not None:
                pref_rank = (0 if tid == old_pref[0] else 2) + (0 if rid == old_pref[1] else 1)
            cands.append((len(blks), pref_rank, -env.score(c, tid, rid, state), tid, rid, tuple(sorted(blks))))

    cands.sort()
    next_visited = visited | {cid}
    for n_blks, _, _, tid, rid, blks in cands[:branch_limit]:
        if time.monotonic() > deadline:
            break
        saved = [(b, state.unplace(b)) for b in blks]
        state.place(cid, tid, rid)

        # Recursively re-place displaced courses with remaining displacement budget.
        rem_depth = depth - n_blks
        ok = True
        placed_back: list[str] = []
        # Re-place harder blockers first.
        for b in sorted(blks, key=lambda x: state.free_count(x)):
            if _displace_place(state, b, rem_depth, pinned, next_visited | set(blks), deadline, prefer_old):
                placed_back.append(b)
            else:
                ok = False
                break
        if ok:
            return True

        # Roll back on failure (exact state restoration).
        for b in placed_back:
            state.unplace(b)
        state.unplace(cid)
        for b, (ot, orid) in saved:
            state.place(b, ot, orid)
    return False


def _solve_courses(
    state: State,
    todo: list[str],
    pinned: set[str],
    deadline: float,
    prefer_old: dict[str, tuple[str, str]] | None = None,
) -> list[str]:
    """Place `todo` courses using dynamic MRV + iterative-deepening augmenting paths.

    Returns list of unplaceable course IDs (after exhausting displacement up to max depth).
    """
    env = state.env
    remaining = set(todo)
    max_depth = CONFIG["solver"]["max_displacement_depth"]
    hard_stuck: list[str] = []

    while remaining:
        # Pick the course with the minimum remaining feasible placements (MRV).
        best_cid = None
        best_key = None
        for cid in remaining:
            fc = state.free_count(cid)
            key = (fc, env.static_difficulty(env.courses[cid]))
            if best_key is None or key < best_key:
                best_key = key
                best_cid = cid
                if fc == 0:
                    break
        assert best_cid is not None
        remaining.remove(best_cid)

        old_pref = prefer_old.get(best_cid) if prefer_old else None
        opts = state.free_options(best_cid, prefer_old=old_pref, best_room_per_slot=True)
        if opts:
            _, tid, rid = opts[0]
            state.place(best_cid, tid, rid)
            continue

        # Try iterative deepening displacement (1 move -> 2 -> 3) within `pinned` boundary,
        # capping per-course search time so genuinely impossible courses don't starve others.
        placed_ok = False
        course_deadline = min(deadline, time.monotonic() + 0.35)
        for d in range(1, max_depth + 1):
            if time.monotonic() > course_deadline:
                break
            if _displace_place(state, best_cid, d, pinned, set(), course_deadline, prefer_old):
                placed_ok = True
                break
        if not placed_ok:
            hard_stuck.append(best_cid)

    return hard_stuck


def _local_improve(state: State, deadline: float) -> None:
    """Fast soft-preference hill-climbing (1-moves and 2-course swaps), preserving hard feasibility."""
    env = state.env
    cids = list(state.placed.keys())
    # Pass 1: single-course moves to strictly better free (tid, rid).
    for _ in range(2):
        improved = False
        for cid in cids:
            if time.monotonic() > deadline:
                return
            c = env.courses[cid]
            cur_t, cur_r = state.placed[cid]
            cur_s = env.score(c, cur_t, cur_r, state)
            if cur_s >= 0.99:
                continue
            state.unplace(cid)
            opts = state.free_options(cid, best_room_per_slot=True)
            if opts and opts[0][0] > cur_s + 1e-6:
                _, nt, nr = opts[0]
                state.place(cid, nt, nr)
                improved = True
            else:
                state.place(cid, cur_t, cur_r)
        if not improved:
            break

    # Pass 2: 2-course swaps for courses still sitting in avoid_times or off preferred_times.
    suboptimal = [
        cid
        for cid in cids
        if state.placed[cid][0] in env.courses[cid].get("avoid_times", [])
        or (
            env.courses[cid].get("preferred_times")
            and state.placed[cid][0] not in env.courses[cid]["preferred_times"]
        )
    ]
    for cid in suboptimal:
        if time.monotonic() > deadline:
            return
        c = env.courses[cid]
        t1, r1 = state.placed[cid]
        s1 = env.score(c, t1, r1, state)
        best_swap = None
        best_gain = 1e-6
        # Check preferred times first for potential swap partners.
        target_slots = [t for t in c.get("preferred_times", []) if t in env.valid_slots[cid]]
        if not target_slots:
            target_slots = env.valid_slots[cid][:8]
        for tid in target_slots:
            rmask = env.valid_room_mask[cid] & env.room_static_free_mask[tid]
            for rid in env.valid_rooms[cid][:6]:
                if not (rmask & env.room_bit[rid]):
                    continue
                blks = state.blockers(cid, tid, rid)
                if len(blks) != 1:
                    continue
                oid = next(iter(blks))
                if oid == cid:
                    continue
                ot, orid = state.placed[oid]
                oc = env.courses[oid]
                s2 = env.score(oc, ot, orid, state)
                # Try swapping cid into (tid, rid) and oid into best free slot (including (t1, r1)).
                state.unplace(cid)
                state.unplace(oid)
                if state.can_place(cid, tid, rid):
                    state.place(cid, tid, rid)
                    o_opts = state.free_options(oid, best_room_per_slot=True)
                    if o_opts:
                        ns2, nt2, nr2 = o_opts[0]
                        ns1 = env.score(c, tid, rid, state)
                        gain = (ns1 + ns2) - (s1 + s2)
                        if gain > best_gain:
                            best_gain = gain
                            best_swap = (oid, ot, orid, tid, rid, nt2, nr2)
                    state.unplace(cid)
                state.place(oid, ot, orid)
                state.place(cid, t1, r1)
        if best_swap is not None:
            oid, _, _, tid, rid, nt2, nr2 = best_swap
            state.unplace(cid)
            state.unplace(oid)
            state.place(cid, tid, rid)
            state.place(oid, nt2, nr2)


# ---------------------------------------------------------------- LLM reasoning layer (multi-provider, optional)


def _detect_llm_provider() -> tuple[str, str, str] | None:
    """Return (provider, key_or_host, model) if an LLM provider is configured, else None."""
    if os.environ.get("SCHEDULER_DISABLE_LLM", "").lower() in ("1", "true", "yes"):
        return None
    forced = os.environ.get("LLM_PROVIDER", "").strip().lower()

    def _check(name: str) -> tuple[str, str, str] | None:
        if name == "anthropic" and os.environ.get("ANTHROPIC_API_KEY"):
            return ("anthropic", os.environ["ANTHROPIC_API_KEY"], os.environ.get("ANTHROPIC_MODEL", "claude-haiku-4-5"))
        if name == "openai" and os.environ.get("OPENAI_API_KEY"):
            return ("openai", os.environ["OPENAI_API_KEY"], os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
        if name == "gemini" and (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
            key = os.environ.get("GEMINI_API_KEY") or os.environ["GOOGLE_API_KEY"]
            return ("gemini", key, os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"))
        if name == "ollama" and os.environ.get("OLLAMA_HOST"):
            return ("ollama", os.environ["OLLAMA_HOST"].rstrip("/"), os.environ.get("OLLAMA_MODEL", "llama3.2"))
        return None

    if forced:
        return _check(forced)
    for p in ("anthropic", "openai", "gemini", "ollama"):
        found = _check(p)
        if found:
            return found
    return None


def _extract_json(text: str) -> dict[str, Any] | None:
    """Parse strict JSON from an LLM response, stripping optional code fences."""
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        val = json.loads(s)
        return val if isinstance(val, dict) else None
    except ValueError:
        m = re.search(r"\{.*\}", s, re.S)
        if m:
            try:
                val = json.loads(m.group(0))
                return val if isinstance(val, dict) else None
            except ValueError:
                return None
        return None


def _llm_call_json(user_prompt: str, max_tokens: int = 400) -> dict[str, Any] | None:
    """Call configured LLM provider with a hard timeout and return parsed JSON dict or None."""
    prov_info = _detect_llm_provider()
    if not prov_info:
        return None
    provider, cred, model = prov_info
    timeout = CONFIG["llm"]["timeout_seconds"]
    try:
        if provider == "anthropic":
            body = {
                "model": model,
                "max_tokens": max_tokens,
                "system": PROMPT_SYSTEM,
                "messages": [{"role": "user", "content": user_prompt}],
            }
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages",
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "x-api-key": cred,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = json.loads(r.read().decode("utf-8"))
            text = "".join(b.get("text", "") for b in raw.get("content", []) if b.get("type") == "text")
            return _extract_json(text)

        if provider == "openai":
            body = {
                "model": model,
                "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": PROMPT_SYSTEM},
                    {"role": "user", "content": user_prompt},
                ],
            }
            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {cred}",
                    "content-type": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = json.loads(r.read().decode("utf-8"))
            text = raw["choices"][0]["message"]["content"]
            return _extract_json(text)

        if provider == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={cred}"
            body = {
                "system_instruction": {"parts": [{"text": PROMPT_SYSTEM}]},
                "contents": [{"parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "maxOutputTokens": max_tokens,
                },
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"content-type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = json.loads(r.read().decode("utf-8"))
            text = raw["candidates"][0]["content"]["parts"][0]["text"]
            return _extract_json(text)

        if provider == "ollama":
            body = {
                "model": model,
                "stream": False,
                "format": "json",
                "messages": [
                    {"role": "system", "content": PROMPT_SYSTEM},
                    {"role": "user", "content": user_prompt},
                ],
            }
            req = urllib.request.Request(
                f"{cred}/api/chat",
                data=json.dumps(body).encode("utf-8"),
                headers={"content-type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = json.loads(r.read().decode("utf-8"))
            text = raw.get("message", {}).get("content", "")
            return _extract_json(text)
    except Exception:
        return None
    return None


def _llm_review_schedule(
    env: Env, state: State, unresolved: list[dict[str, str]], request: dict[str, Any]
) -> str | None:
    """Allow LLM to resolve close soft-preference trade-offs among verified options and write summary."""
    if not _detect_llm_provider() or not PROMPT_GENERATE_REVIEW:
        return None

    # Gather up to K courses with close top-3 verified options or off preferred times.
    max_review = CONFIG["llm"]["max_review_courses"]
    candidates: dict[str, list[dict[str, Any]]] = {}
    for cid, (cur_t, cur_r) in list(state.placed.items()):
        if len(candidates) >= max_review:
            break
        c = env.courses[cid]
        cur_s = env.score(c, cur_t, cur_r, state)
        state.unplace(cid)
        opts = state.free_options(cid, best_room_per_slot=True)
        state.place(cid, cur_t, cur_r)
        # Include if there is a meaningful close alternative or a preference compromise.
        close = [o for o in opts[:3] if (cur_s - o[0]) <= 0.12]
        if len(close) >= 2 and (cur_t in c.get("avoid_times", []) or cur_t not in c.get("preferred_times", [])):
            candidates[cid] = [
                {
                    "index": idx,
                    "timeslot_id": t,
                    "room_id": r,
                    "score": s,
                    "shared_room": bool(env.rooms[r].get("shared")),
                    "preferred": t in c.get("preferred_times", []),
                    "avoid": t in c.get("avoid_times", []),
                }
                for idx, (s, t, r) in enumerate(close)
            ]

    scores = [env.score(env.courses[cid], t, r, state) for cid, (t, r) in state.placed.items()]
    facts = {
        "total_courses": len(env.courses),
        "scheduled": len(state.placed),
        "unresolved": [u["course_id"] for u in unresolved],
        "avg_preference_score": round(sum(scores) / len(scores), 3) if scores else 0.0,
        "shared_room_placements": sum(1 for _, (_, r) in state.placed.items() if env.rooms[r].get("shared")),
        "preferred_time_hits": sum(
            1 for cid, (t, _) in state.placed.items() if t in env.courses[cid].get("preferred_times", [])
        ),
    }
    prompt = PROMPT_GENERATE_REVIEW.format(
        unit=request.get("unit", ""),
        semester=request.get("semester", ""),
        facts_json=json.dumps(facts),
        candidates_json=json.dumps(candidates),
    )
    resp = _llm_call_json(prompt, max_tokens=350)
    if not resp:
        return None

    # Apply any valid LLM pick ONLY after deterministic re-verification.
    picks = resp.get("picks")
    if isinstance(picks, dict):
        for cid, idx in picks.items():
            if cid not in candidates or not isinstance(idx, int) or isinstance(idx, bool):
                continue
            opts = candidates[cid]
            if 0 <= idx < len(opts):
                chosen = opts[idx]
                nt, nr = chosen["timeslot_id"], chosen["room_id"]
                if cid in state.placed:
                    ot, orid = state.unplace(cid)
                    if state.can_place(cid, nt, nr):
                        state.place(cid, nt, nr)
                    else:
                        state.place(cid, ot, orid)

    summary = resp.get("summary")
    return summary.strip() if isinstance(summary, str) and summary.strip() else None


# ---------------------------------------------------------------- operations


def _unplaced_reason(env: Env, cid: str) -> str:
    c = env.courses[cid]
    if not env.valid_rooms[cid]:
        enrl = c.get("expected_enrollment", 0)
        req_f = c.get("required_features", [])
        if req_f:
            return f"No supplied room seats >= {enrl} with required features {', '.join(req_f)}."
        return f"No supplied room has capacity >= {enrl}."
    if not env.valid_slots[cid]:
        return "No supplied timeslot satisfies instructor availability, blackouts, and forbidden timeslots."
    return "No conflict-free room/time combination remains within the supplied resource envelope."


def generate(env: Env, p: dict[str, Any], request: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, str]], str]:
    state = State(env)
    t_start = time.monotonic()
    solve_deadline = t_start + CONFIG["solver"]["generate_search_seconds"]

    stuck = _solve_courses(state, list(env.courses.keys()), pinned=set(), deadline=solve_deadline)
    _local_improve(state, time.monotonic() + CONFIG["solver"]["local_search_seconds"])

    unresolved = [{"course_id": cid, "reason": _unplaced_reason(env, cid)} for cid in stuck]

    # Substantive LLM soft-preference review + summary (with strict deterministic validation).
    try:
        llm_summary = _llm_review_schedule(env, state, unresolved, request)
    except Exception:
        llm_summary = None

    # Belt-and-suspenders independent verification: drop any impossible bug to unresolved rather than violate.
    if state.verify_all():
        # Should never happen; defensively rebuild clean schedule.
        clean: dict[str, tuple[str, str]] = {}
        for cid, (t, r) in list(state.placed.items()):
            if env.check(env.courses[cid], t, r, clean):
                state.unplace(cid)
                unresolved.append({"course_id": cid, "reason": "Removed after final hard-constraint verification."})
            else:
                clean[cid] = (t, r)

    schedule = [
        {
            "course_id": cid,
            "timeslot_id": t,
            "room_id": r,
            "rationale": env.rationale(env.courses[cid], t, r),
            "preference_score": env.score(env.courses[cid], t, r, state),
        }
        for cid, (t, r) in state.placed.items()
    ]

    if llm_summary:
        summary = llm_summary
    else:
        avg_p = round(sum(e["preference_score"] for e in schedule) / len(schedule), 2) if schedule else 0.0
        summary = (
            f"Scheduled {len(schedule)} of {len(env.courses)} courses with zero hard-constraint violations "
            f"(avg preference score {avg_p})."
        )
        if unresolved:
            summary += f" Unresolved: {', '.join(u['course_id'] for u in unresolved)}."
    return schedule, unresolved, summary


def _current(p: dict[str, Any]) -> dict[str, tuple[str, str]]:
    return {e["course_id"]: (e["timeslot_id"], e["room_id"]) for e in p.get("current_schedule", [])}


def _parse_conflict_reason(reason: str) -> tuple[str | None, str | None, str | None]:
    """Parse provost conflict reason -> (kind, timeslot_id, room_id).

    Handles:
      - 'Resolve shared room AF-206A: CES LEAD-310-02 holds TR-1130/AF-206A.'
      - 'Resolve shared instructor FAC-3AA389: CFMA FP-318-01 holds M-1600/CSW-111.'
      - 'Resolve cross list mismatch FS-444T-01~AMST-444T-01: CFMA FS-444T-01 holds W-1900/DMAC-101.'
    """
    m = re.search(r"shared\s+(room|instructor)\s+\S+.*?holds\s+(\S+)/(\S+?)\.?\s*$", reason, re.I)
    if m:
        kind = m.group(1).lower()
        return kind, m.group(2), (m.group(3) if kind == "room" else None)
    m = re.search(r"cross[\s_-]+list\s+mismatch.*?holds\s+(\S+)/(\S+?)\.?\s*$", reason, re.I)
    if m:
        return "cross_list", m.group(1), m.group(2)
    return None, None, None


def evaluate(env: Env, p: dict[str, Any], request: dict[str, Any]) -> dict[str, Any]:
    pc = p["proposed_change"]
    cid, tid, rid = pc["course_id"], pc["new_timeslot_id"], pc["new_room_id"]
    c = env.courses.get(cid)
    if c is None:
        return {
            "decision": "reject",
            "reason": f"{cid} is not a course belonging to this academic unit.",
            "impact_score": 1.0,
            "alternatives": [],
        }

    placed = _current(p)
    cur = placed.pop(cid, None)
    problem = env.check(c, tid, rid, placed)

    reason_text = p.get("reason", "")
    kind, held_tid, held_rid = _parse_conflict_reason(reason_text)
    is_cross_list = (kind == "cross_list") or ("cross list" in reason_text.lower())

    # Apply external contention block before generating alternatives so we never
    # offer an alternative back onto the contested resource/time.
    if kind == "room" and held_tid and held_rid:
        env.extra_block.append((held_tid, held_rid))
        env.rebuild_static_domains()
    elif kind == "instructor" and held_tid:
        env.extra_block.append((held_tid, None))
        env.rebuild_static_domains()

    # Build fast state of all OTHER currently scheduled courses.
    state = State(env)
    for oid, (ot, orid) in placed.items():
        if oid in env.courses and ot in env.slots and orid in env.rooms:
            state.place(oid, ot, orid)

    exclude: set[tuple[str, str]] = {(tid, rid)}
    if cur is not None:
        exclude.add(cur)

    # Generate verified feasible alternatives.
    # For cross_list_mismatch, partner's timeslot MUST be prioritized first so alignment succeeds!
    raw_alts: list[tuple[float, str, str]] = []
    if is_cross_list and held_tid and held_tid in env.slots:
        aligned = state.free_options(cid, exclude=exclude, required_tid=held_tid)
        # Prefer non-shared rooms strongly for higher global validity.
        aligned.sort(key=lambda o: (bool(env.rooms[o[2]].get("shared")), -o[0], o[1], o[2]))
        raw_alts.extend(aligned)
    other_alts = state.free_options(cid, exclude=exclude)
    # Rank alternatives to maximize both local preference and global validity (non-shared rooms first!).
    other_alts.sort(
        key=lambda o: (
            o[1] in c.get("avoid_times", []),
            bool(env.rooms[o[2]].get("shared")),
            -o[0],
            o[1],
            o[2],
        )
    )
    seen_pairs = {(t, r) for _, t, r in raw_alts}
    for o in other_alts:
        if (o[1], o[2]) not in seen_pairs:
            raw_alts.append(o)
            seen_pairs.add((o[1], o[2]))

    # Re-verify every alternative against full env.check(placed) (belt & suspenders).
    verified_alts: list[tuple[float, str, str]] = []
    for s, at, ar in raw_alts:
        if not env.check(c, at, ar, placed):
            verified_alts.append((s, at, ar))
        if len(verified_alts) >= CONFIG["solver"]["max_alternatives"]:
            break

    def _fmt_alt(s: float, at: str, ar: str) -> dict[str, Any]:
        room_note = "unit-dedicated room" if not env.rooms[ar].get("shared") else "shared room"
        return {
            "timeslot_id": at,
            "room_id": ar,
            "impact_score": round(max(0.0, min(1.0, 1.0 - s)), 2),
            "reason": f"Satisfies all local hard constraints ({room_note}); {env.rationale(c, at, ar)[-1]}",
        }

    alternatives = [_fmt_alt(s, at, ar) for s, at, ar in verified_alts]
    in_avoid = tid in c.get("avoid_times", [])
    has_non_avoid_alt = any(at not in c.get("avoid_times", []) for _, at, _ in verified_alts)

    # Deterministic baseline decision.
    if problem:
        decision = "reject"
        impact = 0.95 if not alternatives else 0.9
        why = f"Hard constraint violated: {problem}."
    elif in_avoid and not is_cross_list and has_non_avoid_alt:
        decision = "reject"
        impact = 0.8
        why = f"{tid} is in {cid}'s avoid_times (strongly dispreferred) and better feasible alternatives exist."
    else:
        decision = "accept"
        prop_score = env.score(c, tid, rid, state) if (tid in env.slots and rid in env.rooms) else 0.5
        impact = round(max(0.0, min(1.0, 1.0 - prop_score)), 2)
        why = f"{tid}/{rid} satisfies all local hard constraints for {cid}."

    # Substantive LLM negotiation evaluation (bounded by deterministic hard-constraint guardrails).
    if _detect_llm_provider() and PROMPT_EVALUATE_CHANGE:
        try:
            facts = {
                "course_id": cid,
                "title": c.get("title", ""),
                "current_placement": {"timeslot_id": cur[0], "room_id": cur[1]} if cur else None,
                "proposed_change": {"timeslot_id": tid, "room_id": rid},
                "coordinator_reason": reason_text,
                "is_cross_list_mismatch": is_cross_list,
                "hard_violation": problem,
                "in_avoid_times": in_avoid,
                "in_preferred_times": tid in c.get("preferred_times", []),
                "deterministic_baseline": {"decision": decision, "impact_score": impact},
            }
            prompt = PROMPT_EVALUATE_CHANGE.format(
                unit=request.get("unit", ""),
                semester=request.get("semester", ""),
                facts_json=json.dumps(facts),
                alternatives_json=json.dumps(
                    [{"index": i, **a} for i, a in enumerate(alternatives)]
                ),
            )
            llm_resp = _llm_call_json(prompt, max_tokens=260)
            if llm_resp:
                llm_dec = llm_resp.get("decision")
                llm_reason = llm_resp.get("reason")
                # Hard-constraint guardrail: LLM can NEVER accept an infeasible proposal.
                if problem is None and llm_dec in ("accept", "reject"):
                    # Only allow LLM to reject a feasible proposal if verified alternatives exist (and not cross-list).
                    if llm_dec == "accept" or (alternatives and not is_cross_list):
                        decision = llm_dec
                        if decision == "reject":
                            impact = max(impact, 0.7)
                if isinstance(llm_reason, str) and llm_reason.strip():
                    why = llm_reason.strip()
                order = llm_resp.get("alternative_order")
                if isinstance(order, list) and alternatives:
                    reordered = []
                    used = set()
                    for idx in order:
                        if isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < len(alternatives) and idx not in used:
                            reordered.append(alternatives[idx])
                            used.add(idx)
                    for idx, a in enumerate(alternatives):
                        if idx not in used:
                            reordered.append(a)
                    alternatives = reordered
        except Exception:
            pass

    return {
        "decision": decision,
        "reason": why,
        "impact_score": impact,
        "alternatives": alternatives if decision == "reject" else [],
    }


def _describe_disruption_reason(env: Env, cid: str, old_placement: tuple[str, str] | None, placed: dict[str, tuple[str, str]]) -> str:
    if old_placement is None:
        return "Course was previously unscheduled."
    ot, orid = old_placement
    bad = env.static_ok(env.courses[cid], ot, orid)
    if bad:
        return f"Original placement invalid: {bad}."
    bad = env.conflict(env.courses[cid], ot, orid, placed)
    if bad:
        return f"Original placement conflicted: {bad}."
    return "Displaced to accommodate a constrained course during minimal-change repair."


def repair(
    env: Env, p: dict[str, Any], request: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]], str]:
    old = _current(p)
    state = State(env)

    # Pass 1: separate static-valid from static-invalid courses so broken placements
    # never falsely evict valid ones due to input ordering.
    static_valid: list[str] = []
    todo: list[str] = []
    initial_reasons: dict[str, str] = {}

    for cid, (tid, rid) in old.items():
        c = env.courses.get(cid)
        if c is None:
            continue
        bad = env.static_ok(c, tid, rid)
        if bad:
            todo.append(cid)
            initial_reasons[cid] = f"Original placement invalid: {bad}."
        else:
            static_valid.append(cid)

    # Pass 2: lock static-valid courses (hardest-first so if two valid courses collide,
    # the more-constrained one stays put and the easier one moves).
    static_valid.sort(key=lambda cid: env.static_difficulty(env.courses[cid]))
    locked: set[str] = set()
    for cid in static_valid:
        tid, rid = old[cid]
        if state.can_place(cid, tid, rid):
            state.place(cid, tid, rid)
            locked.add(cid)
        else:
            todo.append(cid)
            initial_reasons[cid] = _describe_disruption_reason(env, cid, (tid, rid), state.placed)

    # Include any course in env.courses missing from current_schedule.
    for cid in env.courses:
        if cid not in old:
            todo.append(cid)
            initial_reasons[cid] = "Course was not present in current_schedule."

    deadline = time.monotonic() + CONFIG["solver"]["repair_search_seconds"]
    prefer_old = {cid: old[cid] for cid in old if cid in env.courses}

    # Step A: try placing all `todo` courses with ZERO unnecessary displacements (`locked` pinned).
    still_stuck = _solve_courses(state, todo, pinned=locked, deadline=deadline, prefer_old=prefer_old)

    # Step B: if any course is still stuck (e.g., escalation reservation / course_must_move
    # where all valid slots are occupied by currently-valid `locked` courses), run iterative-deepening
    # minimum-displacement search allowing locked courses to move only when strictly required!
    unresolved_cids: list[str] = []
    max_depth = CONFIG["solver"]["max_displacement_depth"]
    for cid in still_stuck:
        rescued = False
        for d in range(1, max_depth + 1):
            if time.monotonic() > deadline:
                break
            if _displace_place(state, cid, d, pinned=set(), visited=set(), deadline=deadline, prefer_old=prefer_old):
                rescued = True
                break
        if not rescued:
            unresolved_cids.append(cid)

    # Belt-and-suspenders independent verification.
    if state.verify_all():
        clean: dict[str, tuple[str, str]] = {}
        for cid, (t, r) in list(state.placed.items()):
            if env.check(env.courses[cid], t, r, clean):
                state.unplace(cid)
                unresolved_cids.append(cid)
            else:
                clean[cid] = (t, r)

    # Build exact `changes` list by diffing final placements against `old`.
    changes: list[dict[str, Any]] = []
    for cid, (nt, nr) in state.placed.items():
        ot, orid = old.get(cid, ("", ""))
        if (nt, nr) != (ot, orid):
            why = initial_reasons.get(
                cid,
                "Moved to free a resource required by a constrained/escalated course.",
            )
            changes.append(
                {
                    "course_id": cid,
                    "old_timeslot_id": ot,
                    "old_room_id": orid,
                    "new_timeslot_id": nt,
                    "new_room_id": nr,
                    "reason": why,
                }
            )

    unresolved = [
        {
            "course_id": cid,
            "reason": initial_reasons.get(cid, _unplaced_reason(env, cid))
            + " "
            + _unplaced_reason(env, cid),
        }
        for cid in unresolved_cids
    ]

    schedule = [
        {
            "course_id": cid,
            "timeslot_id": t,
            "room_id": r,
            "rationale": env.rationale(env.courses[cid], t, r),
            "preference_score": env.score(env.courses[cid], t, r, state),
        }
        for cid, (t, r) in state.placed.items()
    ]

    primary_count = len(todo)
    secondary_count = max(0, len(changes) - (primary_count - len(unresolved)))
    fallback_summary = (
        f"Repaired schedule after {len(p.get('disruptions', []))} disruption(s): "
        f"{len(changes)} course(s) moved ({secondary_count} secondary displacement(s)), "
        f"{len(unresolved)} unresolved."
    )

    summary = fallback_summary
    if _detect_llm_provider() and PROMPT_REPAIR_SUMMARY:
        try:
            facts = {
                "disruptions": p.get("disruptions", []),
                "total_courses": len(env.courses),
                "directly_invalidated": primary_count,
                "total_changes": len(changes),
                "secondary_displacements": secondary_count,
                "unresolved": [u["course_id"] for u in unresolved],
                "sample_changes": changes[:6],
            }
            prompt = PROMPT_REPAIR_SUMMARY.format(
                unit=request.get("unit", ""),
                semester=request.get("semester", ""),
                facts_json=json.dumps(facts),
            )
            llm_resp = _llm_call_json(prompt, max_tokens=200)
            if llm_resp and isinstance(llm_resp.get("summary"), str) and llm_resp["summary"].strip():
                summary = llm_resp["summary"].strip()
        except Exception:
            pass

    return schedule, changes, unresolved, summary


# ---------------------------------------------------------------- entrypoint


def _envelope(
    request: dict[str, Any],
    status: str,
    result: dict[str, Any],
    warnings: list[str] | None = None,
    errors: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "protocol_version": "1.0",
        "request_id": request.get("request_id", ""),
        "unit": request.get("unit", ""),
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
        op = request.get("operation")
        p = request.get("payload")
        if not isinstance(p, dict):
            return _envelope(request, "failed", {}, errors=["request.payload must be an object"])

        env = Env(p, unit_name=str(request.get("unit", "")))
        if op == "generate_schedule":
            sched, unres, summary = generate(env, p, request)
            return _envelope(
                request,
                "partial" if unres else "completed",
                {"schedule": sched, "unresolved": unres, "summary": summary},
            )
        if op == "evaluate_change":
            return _envelope(request, "completed", evaluate(env, p, request))
        if op == "repair_schedule":
            sched, ch, unres, summary = repair(env, p, request)
            return _envelope(
                request,
                "partial" if unres else "completed",
                {
                    "schedule": sched,
                    "changes": ch,
                    "change_count": len(ch),
                    "unresolved": unres,
                    "summary": summary,
                },
            )
        return _envelope(request, "failed", {}, errors=[f"unknown operation {op!r}"])
    except Exception as e:  # never crash the connector
        return _envelope(
            request if isinstance(request, dict) else {},
            "failed",
            {},
            errors=[f"{type(e).__name__}: {e}"],
        )
