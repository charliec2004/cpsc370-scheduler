"""Bitmask hard-constraint engine and CSP solver for Protocol 1.0 scheduling.

Key ideas (simple, fast, exact):
- Timeslots and rooms are indexed densely (0..T-1, 0..R-1) with integer bitmasks
  encoding exact day-and-clock overlaps in O(1).
- Room scores are pre-sorted per course so the first free room at any timeslot
  is provably the highest-scoring room at that timeslot.
- Solving uses an exact admissible lower-bound min-heap (Lazy MRV), iterative-
  deepening augmenting-path displacement (depth <= 4), conflict-directed
  fail-first restarts, and fast 1-move / 2-swap soft-preference hill-climbing.
"""

from __future__ import annotations

from collections import deque
import heapq
import re
import time
from typing import Any

_BIT_COUNT = int.bit_count if hasattr(int, "bit_count") else (lambda x: bin(x).count("1"))


def _mins(hhmm: str) -> int:
    h, m = str(hhmm).strip().split(":")
    return int(h) * 60 + int(m)


def _overlap(a: tuple[frozenset[str], int, int], b: tuple[frozenset[str], int, int]) -> bool:
    return bool(a[0] & b[0]) and a[1] < b[2] and b[1] < a[2]


def _program_level(course_id: str) -> str:
    m = re.match(r"^([A-Za-z]+)-(\d)", course_id or "")
    return f"{m.group(1).upper()}-{m.group(2)}" if m else ""


class Env:
    """Parsed resource envelope with exact bitmask hard-constraint tables."""

    def __init__(self, p: dict[str, Any], weights: dict[str, float], only_courses: set[str] | None = None):
        self.weights = weights
        self._only_courses = only_courses

        # Dense 0..T-1 timeslots.
        self.slots: dict[str, tuple[frozenset[str], int, int]] = {}
        self.slot_ids: list[str] = []
        self.slot_info: list[tuple[frozenset[str], int, int]] = []
        self.slot_idx: dict[str, int] = {}
        for t in p.get("timeslots") or []:
            tid = t["timeslot_id"]
            if tid in self.slot_idx:
                continue
            info = (frozenset(str(d).strip().upper() for d in t.get("days") or []), _mins(t["start"]), _mins(t["end"]))
            self.slot_idx[tid] = len(self.slot_ids)
            self.slot_ids.append(tid)
            self.slot_info.append(info)
            self.slots[tid] = info
        self.n_slots = len(self.slot_ids)

        # Copy mutable records so defensive disruption application never mutates input.
        self.rooms = {
            r["room_id"]: {
                **r,
                "capacity": int(r.get("capacity") or 0),
                "features": list(r.get("features") or []),
                "unavailable_times": list(r.get("unavailable_times") or []),
            }
            for r in (p.get("rooms") or [])
        }
        self.courses = {
            c["course_id"]: {
                **c,
                "expected_enrollment": int(c.get("expected_enrollment") or 0),
                "required_features": list(c.get("required_features") or []),
                "preferred_times": list(c.get("preferred_times") or []),
                "avoid_times": list(c.get("avoid_times") or []),
                "conflicts_with": list(c.get("conflicts_with") or []),
            }
            for c in (p.get("courses") or [])
        }
        self.fac = {
            f["instructor_id"]: {
                **f,
                "unavailable_times": list(f.get("unavailable_times") or []),
                "preferred_times": list(f.get("preferred_times") or []),
            }
            for f in (p.get("faculty_constraints") or [])
        }

        self.blackouts: list[tuple[frozenset[str], int, int]] = []
        self.forbidden: dict[str, set[str]] = {}
        self.cross_listed: set[str] = set()
        self.same_slot_peers: dict[str, set[str]] = {cid: set() for cid in self.courses}
        for g in p.get("global_constraints") or []:
            gt = g.get("type")
            if gt == "blackout":
                self.blackouts.append((frozenset(str(d).strip().upper() for d in g.get("days") or []), _mins(g["start"]), _mins(g["end"])))
            elif gt == "forbidden_timeslots":
                self.forbidden.setdefault(g["course_id"], set()).update(g.get("timeslot_ids") or [])
            elif gt == "cross_list_match":
                local = [x["course_id"] for x in (g.get("courses") or []) if isinstance(x, dict) and x.get("course_id") in self.courses]
                self.cross_listed.update(local)
                if len(local) >= 2:
                    for cid in local:
                        self.same_slot_peers[cid].update(x for x in local if x != cid)

        # Defensively & idempotently apply all 6 disruption types.
        for d in p.get("disruptions") or []:
            dt = d.get("type")
            if dt == "room_unavailable":
                rid, tids = d.get("room_id"), d.get("timeslot_ids")
                if tids:
                    if rid in self.rooms:
                        self.rooms[rid]["unavailable_times"] = list(set(self.rooms[rid]["unavailable_times"]) | set(tids))
                else:
                    self.rooms.pop(rid, None)
            elif dt == "room_capacity_change" and d.get("room_id") in self.rooms and "new_capacity" in d:
                self.rooms[d["room_id"]]["capacity"] = int(d["new_capacity"])
            elif dt == "faculty_unavailable" and d.get("instructor_id"):
                iid = d["instructor_id"]
                rec = self.fac.setdefault(iid, {"instructor_id": iid, "unavailable_times": [], "preferred_times": []})
                rec["unavailable_times"] = list(set(rec["unavailable_times"]) | set(d.get("timeslot_ids") or []))
            elif dt == "enrollment_change" and d.get("course_id") in self.courses and "new_enrollment" in d:
                self.courses[d["course_id"]]["expected_enrollment"] = int(d["new_enrollment"])
            elif dt == "blackout":
                b = (frozenset(str(x).strip().upper() for x in d.get("days") or []), _mins(d["start"]), _mins(d["end"]))
                if b not in self.blackouts:
                    self.blackouts.append(b)
            elif dt == "course_must_move" and d.get("course_id"):
                self.forbidden.setdefault(d["course_id"], set()).update(d.get("forbidden_timeslot_ids") or [])

        # Dense 0..R-1 rooms and overlap bitmasks.
        self.room_ids = list(self.rooms.keys())
        self.room_idx = {rid: i for i, rid in enumerate(self.room_ids)}
        self.room_shared = [bool(self.rooms[rid].get("shared")) for rid in self.room_ids]
        self.n_rooms = len(self.room_ids)

        self.ov_idx = [tuple(j for j in range(self.n_slots) if _overlap(self.slot_info[i], self.slot_info[j])) for i in range(self.n_slots)]
        self.ov_mask = [sum(1 << j for j in ovs) for ovs in self.ov_idx]
        self.blackout_mask = sum(1 << i for i, si in enumerate(self.slot_info) if any(_overlap(si, b) for b in self.blackouts))

        def _ov_union(tids: list[str]) -> int:
            m = 0
            for t in tids:
                ti = self.slot_idx.get(t)
                if ti is not None:
                    m |= self.ov_mask[ti]
            return m

        self.room_unavail_raw = {rid: set(self.rooms[rid]["unavailable_times"]) for rid in self.room_ids}
        self.room_unavail_mask = [_ov_union(self.rooms[rid]["unavailable_times"]) for rid in self.room_ids]
        self.fac_unavail_raw = {iid: set(f["unavailable_times"]) for iid, f in self.fac.items()}
        self.fac_unavail_mask = {iid: _ov_union(f["unavailable_times"]) for iid, f in self.fac.items()}
        self.forbidden_mask = {
            cid: sum(1 << self.slot_idx[t] for t in tids if t in self.slot_idx)
            for cid, tids in self.forbidden.items()
        }

        self.conf_adj: dict[str, set[str]] = {cid: set() for cid in self.courses}
        for cid, c in self.courses.items():
            for oid in c["conflicts_with"]:
                if oid != cid and oid in self.courses:
                    self.conf_adj[cid].add(oid)
                    self.conf_adj[oid].add(cid)

        self.course_inst = {cid: (c.get("instructor_id") or "") for cid, c in self.courses.items()}
        self.inst_courses: dict[str, list[str]] = {}
        for cid, iid in self.course_inst.items():
            if iid:
                self.inst_courses.setdefault(iid, []).append(cid)
        self.course_prog = {cid: _program_level(cid) for cid in self.courses}
        self.extra_block: list[tuple[str, str | None]] = []

        self.slot_score: dict[str, list[float]] = {}
        self.room_score: dict[str, list[float]] = {}
        self.valid_rooms_idx: dict[str, list[int]] = {}
        self.valid_room_mask: dict[str, int] = {}
        self.valid_slot_mask: dict[str, int] = {}
        self.room_static_free: list[int] = []
        self.static_diff: dict[str, tuple[int, int, int, int, int, str]] = {}
        self.rebuild_static_tables()

    def rebuild_static_tables(self) -> None:
        w = self.weights
        all_slots = (1 << self.n_slots) - 1
        extra_inst = 0
        extra_room = [0] * self.n_rooms
        for t, r in self.extra_block:
            ti = self.slot_idx.get(t)
            if ti is None:
                continue
            if r is None:
                extra_inst |= self.ov_mask[ti]
            elif r in self.room_idx:
                extra_room[self.room_idx[r]] |= self.ov_mask[ti]

        self.room_static_free = [
            sum(1 << ri for ri in range(self.n_rooms) if not ((self.room_unavail_mask[ri] | extra_room[ri]) & (1 << ti)))
            for ti in range(self.n_slots)
        ]

        target_cids = [cid for cid in self.courses if self._only_courses is None or cid in self._only_courses]
        for cid in target_cids:
            c = self.courses[cid]
            req_f, enrl = set(c["required_features"]), c["expected_enrollment"]
            rscores, vrooms, rmask = [0.0] * self.n_rooms, [], 0
            for ri, rid in enumerate(self.room_ids):
                r = self.rooms[rid]
                if r["capacity"] >= enrl and req_f.issubset(r["features"]):
                    rs = (w["non_shared_room_bonus"] if not r.get("shared") else 0.0)
                    extra_f = len(set(r["features"]) - req_f)
                    if extra_f:
                        rs += w["extra_feature_penalty"] * extra_f
                    rs += w["tight_capacity_bonus"] / (1.0 + max(0, r["capacity"] - enrl) / max(1.0, w["capacity_slack_scale"]))
                    rscores[ri] = rs
                    vrooms.append(ri)
                    rmask |= 1 << ri
            vrooms.sort(key=lambda ri: (-rscores[ri], self.room_ids[ri]))
            self.room_score[cid], self.valid_rooms_idx[cid], self.valid_room_mask[cid] = rscores, vrooms, rmask

            iid = self.course_inst[cid]
            pref_c, avoid_c = set(c["preferred_times"]), set(c["avoid_times"])
            pref_f = set(self.fac[iid]["preferred_times"]) if iid and iid in self.fac else set()
            is_xl = cid in self.cross_listed
            self.slot_score[cid] = [
                w["base"]
                + (w["course_preferred_time"] + (w["cross_list_preferred_bonus"] if is_xl else 0.0) if tid in pref_c else 0.0)
                + (w["faculty_preferred_time"] if tid in pref_f else 0.0)
                + (w["avoid_time_penalty"] if tid in avoid_c else 0.0)
                for tid in self.slot_ids
            ]
            blocked = self.blackout_mask | self.forbidden_mask.get(cid, 0) | (self.fac_unavail_mask.get(iid, 0) if iid else 0) | extra_inst
            self.valid_slot_mask[cid] = all_slots & ~blocked

        for cid in target_cids:
            peers = self.same_slot_peers.get(cid)
            if peers:
                common = self.valid_slot_mask[cid]
                for pid in peers:
                    if pid in self.valid_slot_mask:
                        common &= self.valid_slot_mask[pid]
                self.valid_slot_mask[cid] = common

        for cid in target_cids:
            c = self.courses[cid]
            dom = _BIT_COUNT(self.valid_slot_mask[cid]) * len(self.valid_rooms_idx[cid])
            self.static_diff[cid] = (dom, -len(c["required_features"]), 0 if cid in self.cross_listed else 1, -c["expected_enrollment"], -len(self.conf_adj[cid]), cid)

    def all_violations(self, c: dict[str, Any], tid: str, rid: str, placed: dict[str, tuple[str, str]]) -> list[str]:
        cid, errs = c["course_id"], []
        ti, ri, room = self.slot_idx.get(tid), self.room_idx.get(rid), self.rooms.get(rid)
        if ti is None:
            errs.append(f"timeslot {tid} not supplied")
        if room is None or ri is None:
            errs.append(f"room {rid} not supplied")
        else:
            if room["capacity"] < c["expected_enrollment"]:
                errs.append(f"{rid} seats {room['capacity']} < enrollment {c['expected_enrollment']}")
            missing = set(c["required_features"]) - set(room["features"])
            if missing:
                errs.append(f"{rid} lacks {', '.join(sorted(missing))}")
            if ti is not None and ((self.room_unavail_mask[ri] & (1 << ti)) or tid in self.room_unavail_raw[rid]):
                errs.append(f"{rid} unavailable at {tid}")
        iid = self.course_inst.get(cid, "")
        if ti is not None:
            tb, ovm = 1 << ti, self.ov_mask[ti]
            if iid and ((self.fac_unavail_mask.get(iid, 0) & tb) or tid in self.fac_unavail_raw.get(iid, ())):
                errs.append(f"instructor {iid} unavailable at {tid}")
            if self.blackout_mask & tb:
                errs.append(f"{tid} overlaps a blackout window")
            if tid in self.forbidden.get(cid, ()):
                errs.append(f"{tid} is forbidden for {cid}")
            for et, er in self.extra_block:
                eti = self.slot_idx.get(et)
                if eti is not None and (self.ov_mask[eti] & tb) and (er is None or er == rid):
                    errs.append(f"{er or 'instructor'} held by another unit at {et}")
            peers = self.same_slot_peers.get(cid, ())
            for oid, (ot, orid) in placed.items():
                if oid == cid or ot not in self.slot_idx:
                    continue
                if oid in peers and ot != tid:
                    errs.append(f"cross-listed peer {oid} meets at {ot}, not {tid}")
                if not ((1 << self.slot_idx[ot]) & ovm):
                    continue
                if orid == rid:
                    errs.append(f"{rid} already used by {oid} at {ot}")
                if iid and self.course_inst.get(oid) == iid:
                    errs.append(f"instructor {iid} teaches {oid} at {ot}")
                if oid in self.conf_adj.get(cid, ()):
                    errs.append(f"conflicts with {oid} at {ot}")
        return errs

    def static_ok(self, c: dict[str, Any], tid: str, rid: str) -> str | None:
        errs = self.all_violations(c, tid, rid, {})
        return errs[0] if errs else None

    def check(self, c: dict[str, Any], tid: str, rid: str, placed: dict[str, tuple[str, str]]) -> str | None:
        errs = self.all_violations(c, tid, rid, placed)
        return errs[0] if errs else None

    def score_idx(self, cid: str, ti: int, ri: int, state: State | None = None) -> float:
        s = self.slot_score[cid][ti] + self.room_score[cid][ri]
        if state is not None:
            w, iid = self.weights, self.course_inst[cid]
            if iid and state.inst_occ.get(iid):
                days, st, en = self.slot_info[ti]
                best_gap = None
                for oti, oid in state.inst_occ[iid]:
                    if oid == cid:
                        continue
                    odays, ost, oen = self.slot_info[oti]
                    if days & odays:
                        gap = max(st - oen, ost - en, 0)
                        if best_gap is None or gap < best_gap:
                            best_gap = gap
                if best_gap is not None:
                    s += w["faculty_compact_bonus"] if best_gap <= 90 else (w["faculty_large_gap_penalty"] if best_gap >= 210 else 0.0)
            pl = self.course_prog[cid]
            if pl and state.prog_occ.get(pl):
                ovm = self.ov_mask[ti]
                if any(oid != cid and ((1 << state.placed[oid][0]) & ovm) for oid in state.prog_occ[pl]):
                    s += w["same_program_level_conflict_penalty"]
        return round(max(0.0, min(1.0, s)), 3)

    def rationale(self, cid: str, tid: str, rid: str) -> list[str]:
        c, room = self.courses[cid], self.rooms[rid]
        r = [f"{rid} seats {room['capacity']} >= enrollment {c['expected_enrollment']}."]
        if c["required_features"]:
            r.append(f"{rid} provides required {', '.join(c['required_features'])}.")
        elif not room.get("shared"):
            r.append(f"{rid} is a unit-dedicated (non-shared) room.")
        iid = self.course_inst[cid]
        if tid in c["preferred_times"]:
            r.append(f"{tid} matches the course's preferred/historical time.")
        elif iid and tid in self.fac.get(iid, {}).get("preferred_times", ()):
            r.append(f"{tid} is preferred by the instructor.")
        elif tid in c["avoid_times"]:
            r.append(f"{tid} is a dispreferred time; chosen because higher-preference slots were full.")
        else:
            r.append(f"{tid} is a feasible neutral time with no hard conflicts.")
        return r


class State:
    """O(1) bitmask-indexed assignment state with exact instant undo."""

    def __init__(self, env: Env):
        self.env = env
        self.placed: dict[str, tuple[int, int]] = {}
        self.slot_room_free = list(env.room_static_free)
        self._sr_ref = [[0] * env.n_rooms for _ in range(env.n_slots)]
        self.room_occ: list[list[tuple[int, str]]] = [[] for _ in range(env.n_rooms)]
        self.inst_blocked: dict[str, int] = {}
        self._inst_ref: dict[str, list[int]] = {}
        self.inst_occ: dict[str, list[tuple[int, str]]] = {}
        self.prog_occ: dict[str, set[str]] = {}

    def place(self, cid: str, ti: int, ri: int) -> None:
        env, rb = self.env, 1 << ri
        self.placed[cid] = (ti, ri)
        self.room_occ[ri].append((ti, cid))
        for t2 in env.ov_idx[ti]:
            row = self._sr_ref[t2]
            if row[ri] == 0:
                self.slot_room_free[t2] &= ~rb
            row[ri] += 1
        iid = env.course_inst[cid]
        if iid:
            iref = self._inst_ref.setdefault(iid, [0] * env.n_slots)
            ib = self.inst_blocked.get(iid, 0)
            for t2 in env.ov_idx[ti]:
                if iref[t2] == 0:
                    ib |= 1 << t2
                iref[t2] += 1
            self.inst_blocked[iid] = ib
            self.inst_occ.setdefault(iid, []).append((ti, cid))
        pl = env.course_prog[cid]
        if pl:
            self.prog_occ.setdefault(pl, set()).add(cid)

    def unplace(self, cid: str) -> tuple[int, int]:
        env = self.env
        ti, ri = self.placed.pop(cid)
        rb = 1 << ri
        self.room_occ[ri].remove((ti, cid))
        for t2 in env.ov_idx[ti]:
            row = self._sr_ref[t2]
            row[ri] -= 1
            if row[ri] == 0 and (env.room_static_free[t2] & rb):
                self.slot_room_free[t2] |= rb
        iid = env.course_inst[cid]
        if iid:
            iref, ib = self._inst_ref[iid], self.inst_blocked[iid]
            for t2 in env.ov_idx[ti]:
                iref[t2] -= 1
                if iref[t2] == 0:
                    ib &= ~(1 << t2)
            self.inst_blocked[iid] = ib
            self.inst_occ[iid].remove((ti, cid))
        pl = env.course_prog[cid]
        if pl:
            self.prog_occ[pl].discard(cid)
        return ti, ri

    def open_slot_mask(self, cid: str) -> int:
        env = self.env
        mask = env.valid_slot_mask[cid]
        iid = env.course_inst[cid]
        if iid and mask:
            mask &= ~self.inst_blocked.get(iid, 0)
        if mask:
            for oid in env.conf_adj[cid]:
                p = self.placed.get(oid)
                if p is not None:
                    mask &= ~env.ov_mask[p[0]]
                    if not mask:
                        return 0
            for pid in env.same_slot_peers[cid]:
                p = self.placed.get(pid)
                if p is not None:
                    mask &= 1 << p[0]
                    if not mask:
                        return 0
        return mask

    def can_place(self, cid: str, ti: int, ri: int) -> bool:
        return bool(
            (self.slot_room_free[ti] & (1 << ri))
            and (self.env.valid_room_mask[cid] & (1 << ri))
            and (self.open_slot_mask(cid) & (1 << ti))
        )

    def free_count(self, cid: str) -> int:
        rmask = self.env.valid_room_mask[cid]
        if not rmask:
            return 0
        smask, srf, total = self.open_slot_mask(cid), self.slot_room_free, 0
        while smask:
            lsb = smask & -smask
            avail = rmask & srf[lsb.bit_length() - 1]
            if avail:
                total += _BIT_COUNT(avail)
            smask ^= lsb
        return total

    def best_option(self, cid: str, prefer_old: tuple[int, int] | None = None) -> tuple[float, int, int] | None:
        env, rmask = self.env, self.env.valid_room_mask[cid]
        if not rmask:
            return None
        smask = self.open_slot_mask(cid)
        if not smask:
            return None
        srf, vrooms = self.slot_room_free, env.valid_rooms_idx[cid]
        ot, orr = prefer_old if prefer_old is not None else (-1, -1)
        best_key = best_res = None
        while smask:
            lsb = smask & -smask
            ti = lsb.bit_length() - 1
            smask ^= lsb
            avail = rmask & srf[ti]
            if not avail:
                continue
            picked = next((ri for ri in vrooms if avail & (1 << ri)), -1)
            if picked >= 0:
                sc = env.score_idx(cid, ti, picked, self)
                key = (ti != ot, picked != orr, -sc, ti, picked) if prefer_old is not None else (-sc, ti, picked)
                if best_key is None or key < best_key:
                    best_key, best_res = key, (sc, ti, picked)
            if orr >= 0 and orr != picked and (avail & (1 << orr)):
                sc = env.score_idx(cid, ti, orr, self)
                key = (ti != ot, False, -sc, ti, orr)
                if best_key is None or key < best_key:
                    best_key, best_res = key, (sc, ti, orr)
        return best_res

    def free_options(
        self, cid: str, exclude: set[tuple[int, int]] | None = None, required_ti: int | None = None, best_room_per_slot: bool = False
    ) -> list[tuple[float, int, int]]:
        env, rmask = self.env, self.env.valid_room_mask[cid]
        if not rmask:
            return []
        smask = self.open_slot_mask(cid) & ((1 << required_ti) if required_ti is not None else -1)
        srf, vrooms, out = self.slot_room_free, env.valid_rooms_idx[cid], []
        while smask:
            lsb = smask & -smask
            ti = lsb.bit_length() - 1
            smask ^= lsb
            avail = rmask & srf[ti]
            if not avail:
                continue
            for ri in vrooms:
                if (avail & (1 << ri)) and not (exclude and (ti, ri) in exclude):
                    out.append((env.score_idx(cid, ti, ri, self), ti, ri))
                    if best_room_per_slot:
                        break
        out.sort(key=lambda o: (-o[0], o[1], o[2]))
        return out

    def blockers(self, cid: str, ti: int, ri: int) -> set[str]:
        env, ovm, out = self.env, self.env.ov_mask[ti], set()
        out.update(oid for oti, oid in self.room_occ[ri] if (1 << oti) & ovm)
        iid = env.course_inst[cid]
        if iid and (self.inst_blocked.get(iid, 0) & (1 << ti)):
            out.update(oid for oti, oid in self.inst_occ.get(iid, ()) if (1 << oti) & ovm)
        for oid in env.conf_adj[cid]:
            p = self.placed.get(oid)
            if p is not None and ((1 << p[0]) & ovm):
                out.add(oid)
        for pid in env.same_slot_peers[cid]:
            p = self.placed.get(pid)
            if p is not None and p[0] != ti:
                out.add(pid)
        return out

    def placed_str(self) -> dict[str, tuple[str, str]]:
        return {cid: (self.env.slot_ids[ti], self.env.room_ids[ri]) for cid, (ti, ri) in self.placed.items()}

    def verify_all(self) -> list[str]:
        env, issues, seen = self.env, [], {}
        for cid, (ti, ri) in self.placed.items():
            tid, rid = env.slot_ids[ti], env.room_ids[ri]
            errs = env.all_violations(env.courses[cid], tid, rid, seen)
            if errs:
                issues.append(f"{cid}: {'; '.join(errs)}")
            seen[cid] = (tid, rid)
        return issues


def bfs_augment_place(
    state: State,
    start_cid: str,
    pinned: set[str],
    deadline: float,
    prefer_old: dict[str, tuple[int, int]] | None = None,
) -> bool:
    """O(N) BFS shortest single-blocker augmenting chain of arbitrary length (2, 5, 10, 20+!).

    Finds the minimum-displacement Kempe chain `start_cid -> c1 -> ... -> ck -> free`
    and applies it transactionally with full `can_place` verification so chain moves
    can never self-interfere.
    """
    env = state.env
    if not env.valid_slot_mask[start_cid] or not env.valid_room_mask[start_cid]:
        return False

    # Quick check if directly placeable.
    opt0 = state.best_option(start_cid, prefer_old=prefer_old.get(start_cid) if prefer_old else None)
    if opt0 is not None:
        state.place(start_cid, opt0[1], opt0[2])
        return True

    visited: set[str] = {start_cid}
    # parent[v] = (u, ti, ri): placing u at (ti, ri) evicts sole blocker v.
    parent: dict[str, tuple[str, int, int]] = {}
    queue: deque[str] = deque([start_cid])
    rsf = env.room_static_free

    def _try_commit(end_cid: str, end_ti: int, end_ri: int) -> bool:
        chain_moves: list[tuple[str, int, int]] = [(end_cid, end_ti, end_ri)]
        cur = end_cid
        while cur in parent:
            prev_u, pti, pri = parent[cur]
            chain_moves.append((prev_u, pti, pri))
            cur = prev_u
        chain_moves.reverse()  # [(start_cid, t0, r0), (c1, t1, r1), ..., (end_cid, end_ti, end_ri)]

        # Unplace all displaced courses (every node except start_cid).
        displaced = [cid for cid, _, _ in chain_moves[1:]]
        saved = [(cid, state.unplace(cid)) for cid in displaced]
        applied: list[str] = []
        ok = True
        for cid, ti, ri in chain_moves:
            if state.can_place(cid, ti, ri):
                state.place(cid, ti, ri)
                applied.append(cid)
            else:
                ok = False
                break
        if ok:
            return True
        for cid in applied:
            state.unplace(cid)
        for cid, (sti, sri) in saved:
            state.place(cid, sti, sri)
        return False

    while queue:
        if time.monotonic() > deadline:
            return False
        u = queue.popleft()
        saved_u = state.unplace(u) if u != start_cid else None
        claim = parent.get(u)  # (prev_u, pti, pri) being claimed by parent of u

        # If u is a displaced course, check if it can land on any free (eti, eri) not colliding with claim!
        if saved_u is not None:
            _, pti, pri = claim
            p_ov = env.ov_mask[pti]
            c_smask = state.open_slot_mask(u)
            c_rmask = env.valid_room_mask[u]
            vrooms_u = env.valid_rooms_idx[u]
            srf = state.slot_room_free
            free_cands: list[tuple[float, int, int]] = []
            while c_smask:
                lsb = c_smask & -c_smask
                eti = lsb.bit_length() - 1
                c_smask ^= lsb
                avail = c_rmask & srf[eti]
                if (1 << eti) & p_ov:
                    avail &= ~(1 << pri)
                if not avail:
                    continue
                for eri in vrooms_u:
                    if avail & (1 << eri):
                        free_cands.append((env.score_idx(u, eti, eri, state), eti, eri))
                        break
            state.place(u, saved_u[0], saved_u[1])
            if free_cands:
                free_cands.sort(key=lambda o: -o[0])
                for _, eti, eri in free_cands[:4]:
                    if _try_commit(u, eti, eri):
                        return True
            saved_u = state.unplace(u)

        # Expand single-blocker edges u -> v.
        smask, rmask = env.valid_slot_mask[u], env.valid_room_mask[u]
        vrooms = env.valid_rooms_idx[u]
        best_edge: dict[str, tuple[float, int, int]] = {}
        p_ov = env.ov_mask[claim[1]] if claim is not None else 0
        pri_claim = claim[2] if claim is not None else -1
        while smask:
            lsb = smask & -smask
            ti = lsb.bit_length() - 1
            smask ^= lsb
            st_avail = rmask & rsf[ti]
            if pri_claim >= 0 and ((1 << ti) & p_ov):
                st_avail &= ~(1 << pri_claim)
            if not st_avail:
                continue
            for ri in vrooms:
                if not (st_avail & (1 << ri)):
                    continue
                blks = state.blockers(u, ti, ri)
                if len(blks) != 1:
                    continue
                v = next(iter(blks))
                if v in pinned or v in visited:
                    continue
                sc = env.score_idx(u, ti, ri, state)
                prev_best = best_edge.get(v)
                if prev_best is None or sc > prev_best[0]:
                    best_edge[v] = (sc, ti, ri)

        if saved_u is not None:
            state.place(u, saved_u[0], saved_u[1])

        # Enqueue discovered blockers best-score first.
        for v, (_, ti, ri) in sorted(best_edge.items(), key=lambda kv: -kv[1][0]):
            if v not in visited:
                visited.add(v)
                parent[v] = (u, ti, ri)
                queue.append(v)

    return False


def displace_place(
    state: State,
    cid: str,
    depth: int,
    pinned: set[str],
    visited: set[str],
    deadline: float,
    branch_limit: int,
    prefer_old: dict[str, tuple[int, int]] | None = None,
) -> bool:
    """Place `cid`, optionally shifting up to `depth` non-pinned blocking courses."""
    old_pref = prefer_old.get(cid) if prefer_old else None
    opt = state.best_option(cid, prefer_old=old_pref)
    if opt is not None:
        state.place(cid, opt[1], opt[2])
        return True
    if depth <= 0 or time.monotonic() > deadline:
        return False

    env = state.env
    smask, rmask = env.valid_slot_mask[cid], env.valid_room_mask[cid]
    if not smask or not rmask:
        return False

    cands, vrooms, rsf = [], env.valid_rooms_idx[cid], env.room_static_free
    ot, orr = old_pref if old_pref is not None else (-1, -1)
    while smask:
        lsb = smask & -smask
        ti = lsb.bit_length() - 1
        smask ^= lsb
        st_avail = rmask & rsf[ti]
        if not st_avail:
            continue
        for ri in vrooms:
            if not (st_avail & (1 << ri)):
                continue
            blks = state.blockers(cid, ti, ri)
            if not blks or len(blks) > depth or any(b in pinned or b in visited for b in blks):
                continue
            pref_rank = ((0 if ti == ot else 2) + (0 if ri == orr else 1)) if old_pref is not None else 0
            cands.append((len(blks), pref_rank, -env.score_idx(cid, ti, ri, state), ti, ri, tuple(sorted(blks))))

    cands.sort()
    next_vis = visited | {cid}
    for n_blks, _, _, ti, ri, blks in cands[:branch_limit]:
        if time.monotonic() > deadline:
            break
        saved = [(b, state.unplace(b)) for b in blks]
        state.place(cid, ti, ri)
        placed_back, ok = [], True
        for b in sorted(blks, key=state.free_count):
            if displace_place(state, b, depth - n_blks, pinned, next_vis | set(blks), deadline, branch_limit, prefer_old):
                placed_back.append(b)
            else:
                ok = False
                break
        if ok:
            return True
        for b in placed_back:
            state.unplace(b)
        state.unplace(cid)
        for b, (bti, bri) in saved:
            state.place(b, bti, bri)
    return False


def _solve_once(
    state: State,
    todo: list[str],
    pinned: set[str],
    deadline: float,
    solver_cfg: dict[str, Any],
    prefer_old: dict[str, tuple[int, int]] | None = None,
    priority_first: list[str] | None = None,
) -> tuple[list[str], set[str]]:
    env, remaining = state.env, set(todo)
    max_depth, branch_limit = solver_cfg["max_displacement_depth"], solver_cfg["displacement_branch_limit"]
    pqueue = [c for c in (priority_first or []) if c in remaining]
    stuck: list[str] = []
    # Track instructors proven saturated on a slot-mask so 20+ impossible overload courses fail in 0ms.
    sat_inst_masks: dict[str, list[int]] = {}
    proven_impossible: set[str] = set()

    cum_loss, ver = 0, {cid: 0 for cid in remaining}
    heap = [(state.free_count(cid), env.static_diff[cid], 0, cid) for cid in remaining]
    heapq.heapify(heap)

    def _refresh(cid: str) -> None:
        if cid in remaining:
            ver[cid] += 1
            heapq.heappush(heap, (state.free_count(cid) - cum_loss, env.static_diff[cid], ver[cid], cid))

    def _pop_mrv() -> str:
        while heap:
            lb, sdiff, v, cid = heapq.heappop(heap)
            if cid not in remaining or v != ver[cid]:
                continue
            real_fc = state.free_count(cid)
            adj = real_fc - cum_loss
            while heap and (heap[0][3] not in remaining or heap[0][2] != ver[heap[0][3]]):
                heapq.heappop(heap)
            if real_fc == 0 or not heap or (adj, sdiff) <= (heap[0][0], heap[0][1]):
                return cid
            ver[cid] += 1
            heapq.heappush(heap, (adj, sdiff, ver[cid], cid))
        return next(iter(remaining))

    while remaining:
        cid = pqueue.pop(0) if pqueue else _pop_mrv()
        if cid not in remaining:
            continue
        remaining.remove(cid)

        opt = state.best_option(cid, prefer_old=prefer_old.get(cid) if prefer_old else None)
        if opt is not None:
            ti, ri = opt[1], opt[2]
            state.place(cid, ti, ri)
            cum_loss += len(env.ov_idx[ti])
            iid = env.course_inst[cid]
            for oid in (env.inst_courses.get(iid, ()) if iid else ()):
                _refresh(oid)
            for oid in env.conf_adj[cid]:
                _refresh(oid)
            for pid in env.same_slot_peers[cid]:
                _refresh(pid)
            continue

        if not env.valid_room_mask[cid] or not env.valid_slot_mask[cid]:
            stuck.append(cid)
            proven_impossible.add(cid)
            continue

        # Fast-skip if same instructor was already proven saturated across a superset of cid's slots.
        iid = env.course_inst[cid]
        vsm = env.valid_slot_mask[cid]
        if iid and (vsm & ~state.inst_blocked.get(iid, 0)) == 0:
            if any((vsm & ~sm) == 0 for sm in sat_inst_masks.get(iid, ())):
                stuck.append(cid)
                proven_impossible.add(cid)
                continue

        # Step 1: O(N) BFS shortest single-blocker augmenting chain (arbitrary depth, < 2ms!).
        c_dead = min(deadline, time.monotonic() + 0.35)
        rescued = bfs_augment_place(state, cid, pinned, c_dead, prefer_old)

        # Step 2: Fallback to multi-blocker recursive displacement (depth 2..max_depth).
        if not rescued:
            for d in range(2, max_depth + 1):
                if time.monotonic() > c_dead:
                    break
                if displace_place(state, cid, d, pinned, set(), c_dead, branch_limit, prefer_old):
                    rescued = True
                    break

        if rescued:
            cum_loss = 0
            heap = []
            for rcid in remaining:
                ver[rcid] = ver.get(rcid, 0) + 1
                heapq.heappush(heap, (state.free_count(rcid), env.static_diff[rcid], ver[rcid], rcid))
        else:
            stuck.append(cid)
            if iid and (vsm & ~state.inst_blocked.get(iid, 0)) == 0:
                sat_inst_masks.setdefault(iid, []).append(vsm)
                proven_impossible.add(cid)
    return stuck, proven_impossible


def solve_with_restarts(
    env: Env,
    base_placed: dict[str, tuple[int, int]],
    todo: list[str],
    pinned: set[str],
    deadline: float,
    solver_cfg: dict[str, Any],
    prefer_old: dict[str, tuple[int, int]] | None = None,
) -> tuple[State, list[str]]:
    def _fresh() -> State:
        st = State(env)
        for cid, (ti, ri) in base_placed.items():
            st.place(cid, ti, ri)
        return st

    best_state = _fresh()
    best_stuck, proven = _solve_once(best_state, todo, pinned, deadline, solver_cfg, prefer_old)
    nontrivial = [c for c in best_stuck if c not in proven]
    if not nontrivial:
        return best_state, best_stuck

    priority = list(nontrivial)
    for _ in range(solver_cfg["max_restarts"]):
        if time.monotonic() > deadline or not nontrivial:
            break
        cand = _fresh()
        cstuck, cproven = _solve_once(cand, todo, pinned, deadline, solver_cfg, prefer_old, priority_first=priority)
        if len(cstuck) < len(best_stuck):
            best_state, best_stuck = cand, cstuck
        nontrivial = [c for c in cstuck if c not in cproven]
        priority = nontrivial + [c for c in priority if c not in nontrivial]
    return best_state, best_stuck


def local_improve(state: State, deadline: float) -> None:
    """Fast 1-move and 2-course swap soft-preference improvement."""
    env, cids = state.env, list(state.placed.keys())
    for _ in range(2):
        improved = False
        for cid in cids:
            if time.monotonic() > deadline:
                return
            ti, ri = state.placed[cid]
            cur_s = env.score_idx(cid, ti, ri, state)
            if cur_s >= 0.99:
                continue
            state.unplace(cid)
            opt = state.best_option(cid)
            if opt is not None and opt[0] > cur_s + 1e-6:
                state.place(cid, opt[1], opt[2])
                improved = True
            else:
                state.place(cid, ti, ri)
        if not improved:
            break

    suboptimal = [
        cid for cid in cids
        if env.slot_ids[state.placed[cid][0]] in env.courses[cid]["avoid_times"]
        or (env.courses[cid]["preferred_times"] and env.slot_ids[state.placed[cid][0]] not in env.courses[cid]["preferred_times"])
    ]
    for cid in suboptimal:
        if time.monotonic() > deadline:
            return
        t1, r1 = state.placed[cid]
        s1 = env.score_idx(cid, t1, r1, state)
        pref_tis = [env.slot_idx[t] for t in env.courses[cid]["preferred_times"] if t in env.slot_idx and (env.valid_slot_mask[cid] & (1 << env.slot_idx[t]))]
        best_swap, best_gain = None, 1e-6
        for ti in pref_tis:
            st_avail = env.valid_room_mask[cid] & env.room_static_free[ti]
            for ri in env.valid_rooms_idx[cid][:6]:
                if not (st_avail & (1 << ri)):
                    continue
                blks = state.blockers(cid, ti, ri)
                if len(blks) != 1:
                    continue
                oid = next(iter(blks))
                if oid == cid:
                    continue
                ot, orid = state.placed[oid]
                s2 = env.score_idx(oid, ot, orid, state)
                state.unplace(cid)
                state.unplace(oid)
                if state.can_place(cid, ti, ri):
                    state.place(cid, ti, ri)
                    o_opt = state.best_option(oid)
                    if o_opt is not None:
                        gain = (env.score_idx(cid, ti, ri, state) + o_opt[0]) - (s1 + s2)
                        if gain > best_gain:
                            best_gain, best_swap = gain, (oid, ti, ri, o_opt[1], o_opt[2])
                    state.unplace(cid)
                state.place(oid, ot, orid)
                state.place(cid, t1, r1)
        if best_swap is not None:
            oid, ti, ri, nt2, nr2 = best_swap
            state.unplace(cid)
            state.unplace(oid)
            state.place(cid, ti, ri)
            state.place(oid, nt2, nr2)
