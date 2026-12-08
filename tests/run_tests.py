"""Comprehensive test & evaluation suite for the CPSC 370 scheduling agent (CES).

Runs 32 cases:
  - 01-12: All 12 official provost sample requests.
  - 13-15: Impossible generate_schedule cases (capacity, missing feature, instructor unavailable).
  - 16-18, 27: Hard evaluate_change cases (room too small, cross-ID time overlap, cross-list aligned alt, multi-violation).
  - 19-20, 31: Tight-packing CSP, escalation repair displacement, and depth-12 Kempe-chain escalation repair.
  - 21-23, 28, 30, 32: CES practice & full-scale (108 courses, 86% shared rooms), COPA full-scale (216 courses), extreme 504-course stress, and all 11 Chapman units (412 courses).
  - 24-26, 29: LLM guardrails, intra-unit cross-list alignment, simultaneous multi-disruption cascade, and empty/malformed edge cases.

Uses an INDEPENDENT hard-constraint verifier (no shared constraint logic with agent.py/solver.py)
plus the provost's own interface checker (`check_response.py`), and writes ../evaluation.json.

    python3 tests/run_tests.py
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import agent  # noqa: E402
from check_response import check_response  # noqa: E402


# ---------------------------------------------------------------- independent verifier


def _mins(hhmm: str) -> int:
    h, m = hhmm.strip().split(":")
    return int(h) * 60 + int(m)


def _slots_overlap(a: dict, b: dict) -> bool:
    da = {str(d).upper() for d in a["days"]}
    db = {str(d).upper() for d in b["days"]}
    return bool(da & db) and _mins(a["start"]) < _mins(b["end"]) and _mins(b["start"]) < _mins(a["end"])


def _slot_overlaps_window(slot: dict, win: dict) -> bool:
    da = {str(d).upper() for d in slot["days"]}
    db = {str(d).upper() for d in win["days"]}
    return bool(da & db) and _mins(slot["start"]) < _mins(win["end"]) and _mins(win["start"]) < _mins(slot["end"])


def independent_check_single(payload: dict, cid: str, tid: str, rid: str, others: dict[str, tuple[str, str]]) -> list[str]:
    """Standalone Protocol 1.0 hard-constraint checker, completely independent of agent.py."""
    errs: list[str] = []
    courses = {c["course_id"]: c for c in payload.get("courses", [])}
    slots = {t["timeslot_id"]: t for t in payload.get("timeslots", [])}
    rooms = {r["room_id"]: r for r in payload.get("rooms", [])}
    fac = {f["instructor_id"]: f for f in payload.get("faculty_constraints", [])}

    c = courses.get(cid)
    if c is None:
        return [f"unknown course {cid}"]
    if tid not in slots:
        return [f"{cid}: unknown timeslot {tid}"]
    if rid not in rooms:
        return [f"{cid}: unknown room {rid}"]

    s = slots[tid]
    rm = rooms[rid]
    if rm.get("capacity", 0) < c.get("expected_enrollment", 0):
        errs.append(f"{cid}: room {rid} cap {rm.get('capacity')} < enrl {c.get('expected_enrollment')}")
    missing = set(c.get("required_features", [])) - set(rm.get("features", []))
    if missing:
        errs.append(f"{cid}: room {rid} missing features {sorted(missing)}")
    for ut in rm.get("unavailable_times", []):
        if (ut in slots and _slots_overlap(s, slots[ut])) or ut == tid:
            errs.append(f"{cid}: room {rid} unavailable at {ut} (overlaps {tid})")
    iid = c.get("instructor_id")
    if iid and iid in fac:
        for ut in fac[iid].get("unavailable_times", []):
            if (ut in slots and _slots_overlap(s, slots[ut])) or ut == tid:
                errs.append(f"{cid}: instructor {iid} unavailable at {ut} (overlaps {tid})")
    for g in payload.get("global_constraints", []):
        if g.get("type") == "blackout" and _slot_overlaps_window(s, g):
            errs.append(f"{cid}: {tid} overlaps blackout {g}")
        elif g.get("type") == "forbidden_timeslots" and g.get("course_id") == cid and tid in g.get("timeslot_ids", []):
            errs.append(f"{cid}: {tid} is forbidden")
    for d in payload.get("disruptions", []):
        if d.get("type") == "blackout" and _slot_overlaps_window(s, d):
            errs.append(f"{cid}: {tid} overlaps disruption blackout {d}")
        elif d.get("type") == "course_must_move" and d.get("course_id") == cid and tid in d.get("forbidden_timeslot_ids", []):
            errs.append(f"{cid}: {tid} forbidden by course_must_move")

    for oid, (ot, orid) in others.items():
        if oid == cid or ot not in slots:
            continue
        if not _slots_overlap(s, slots[ot]):
            continue
        if orid == rid:
            errs.append(f"{cid}: room {rid} double-booked with {oid} ({tid} overlaps {ot})")
        oc = courses.get(oid, {})
        if iid and oc.get("instructor_id") == iid:
            errs.append(f"{cid}: instructor {iid} double-booked with {oid} ({tid} overlaps {ot})")
        if oid in c.get("conflicts_with", []) or cid in oc.get("conflicts_with", []):
            errs.append(f"{cid}: explicit conflict with {oid} ({tid} overlaps {ot})")
    return errs


def independent_schedule_violations(req: dict, schedule: list[dict], unresolved: list) -> list[str]:
    p = req["payload"]
    errs: list[str] = []
    placed: dict[str, tuple[str, str]] = {}
    seen_cids: set[str] = set()
    for e in schedule:
        cid, tid, rid = e["course_id"], e["timeslot_id"], e["room_id"]
        if cid in seen_cids:
            errs.append(f"duplicate course {cid} in schedule")
        seen_cids.add(cid)
        errs.extend(independent_check_single(p, cid, tid, rid, placed))
        placed[cid] = (tid, rid)
    unres_ids = {u["course_id"] if isinstance(u, dict) else u for u in unresolved}
    overlap = seen_cids & unres_ids
    if overlap:
        errs.append(f"courses in both schedule and unresolved: {sorted(overlap)}")
    expected_cids = {c["course_id"] for c in p.get("courses", [])}
    dropped = expected_cids - (seen_cids | unres_ids)
    for cid in sorted(dropped):
        errs.append(f"silently dropped {cid}")
    return errs


# ---------------------------------------------------------------- derived & stress test cases


def _load_sample(name: str) -> dict:
    return json.loads((HERE / "samples" / name).read_text(encoding="utf-8"))


def _load_copa_payload() -> dict:
    env_d = json.loads((HERE.parent / "data" / "practice" / "envelopes" / "COPA.json").read_text(encoding="utf-8"))
    return {k: env_d[k] for k in ("courses", "timeslots", "rooms", "faculty_constraints", "global_constraints", "context") if k in env_d}


def derived_cases() -> list[tuple[str, dict, dict]]:
    g = _load_sample("01_generate_schedule.request.json")
    c0 = g["payload"]["courses"][0]["course_id"]

    def make_gen(name: str, mutate, expect: dict):
        r = copy.deepcopy(g)
        r["request_id"] += "-" + name
        mutate(r["payload"])
        return name, r, expect

    cases: list[tuple[str, dict, dict]] = [
        make_gen("13_generate_impossible_capacity", lambda p: p["courses"][0].update({"expected_enrollment": 999}), {"unresolved": c0, "status": "partial"}),
        make_gen("14_generate_missing_feature", lambda p: p["courses"][0].update({"required_features": ["planetarium"]}), {"unresolved": c0, "status": "partial"}),
        make_gen(
            "15_generate_faculty_always_unavailable",
            lambda p: (
                p["courses"][0].update({"instructor_id": "FAC-TEST"}),
                p["faculty_constraints"].append(
                    {"instructor_id": "FAC-TEST", "preferred_times": [], "unavailable_times": [t["timeslot_id"] for t in p["timeslots"]]}
                ),
            ),
            {"unresolved": c0, "status": "partial"},
        ),
    ]

    # 16: evaluate_change room too small
    e16 = _load_sample("02_evaluate_change_shared_room.request.json")
    small = min(e16["payload"]["rooms"], key=lambda r: r["capacity"])
    cid16 = e16["payload"]["proposed_change"]["course_id"]
    next(c for c in e16["payload"]["courses"] if c["course_id"] == cid16)["expected_enrollment"] = small["capacity"] + 1
    e16["payload"]["proposed_change"]["new_room_id"] = small["room_id"]
    e16["request_id"] += "-16-small-room"
    cases.append(("16_evaluate_room_too_small", e16, {"decision": "reject", "alternatives": True}))

    # 17: evaluate_change cross-ID time overlap (MWF-1000 overlaps MW-1000!)
    e17 = _load_sample("02_evaluate_change_shared_room.request.json")
    cid17 = e17["payload"]["proposed_change"]["course_id"]
    other_entry = next(x for x in e17["payload"]["current_schedule"] if x["course_id"] != cid17)
    other_entry["timeslot_id"] = "MWF-1000"
    other_entry["room_id"] = "BK-205"
    e17["payload"]["proposed_change"]["new_timeslot_id"] = "MW-1000"
    e17["payload"]["proposed_change"]["new_room_id"] = "BK-205"
    e17["request_id"] += "-17-overlap-diff-id"
    cases.append(("17_evaluate_overlap_different_slot_ids", e17, {"decision": "reject", "alternatives": True}))

    # 18: evaluate_change cross-list mismatch with room conflict -> must reject AND offer W-1900 alternative!
    e18 = _load_sample("04_evaluate_change_cross_list_mismatch.request.json")
    cid18 = e18["payload"]["proposed_change"]["course_id"]
    next(r for r in e18["payload"]["rooms"] if r["room_id"] == "LL-B12")["capacity"] = 1
    e18["request_id"] += "-18-crosslist-aligned-alt"
    cases.append(("18_evaluate_cross_list_aligned_alt", e18, {"decision": "reject", "alternatives": True, "first_alt_slot": "W-1900"}))

    # 19: tight-packing CSP requiring MRV / augmenting-path displacement
    # 2 rooms (R1 studio cap 30, R2 regular cap 30), 2 slots (T1, T2), 4 courses:
    # C1 (regular, prefers T1 -> if greedy takes R1@T1 it could block studio C3@T1 unless MRV/displacement works).
    req19 = {
        "protocol_version": "1.0",
        "request_id": "test-19-tight-packing",
        "operation": "generate_schedule",
        "unit": "College of Performing Arts",
        "semester": "Fall 2027",
        "payload": {
            "courses": [
                {"course_id": "MUS-101-01", "title": "Theory", "instructor_id": "FAC-1", "expected_enrollment": 20, "required_features": [], "preferred_times": ["MW-1000"], "avoid_times": [], "conflicts_with": []},
                {"course_id": "MUS-102-01", "title": "History", "instructor_id": "FAC-2", "expected_enrollment": 20, "required_features": [], "preferred_times": ["TR-1000"], "avoid_times": [], "conflicts_with": []},
                {"course_id": "DANC-101-01", "title": "Ballet", "instructor_id": "FAC-3", "expected_enrollment": 20, "required_features": ["studio"], "preferred_times": ["MW-1000"], "avoid_times": [], "conflicts_with": []},
                {"course_id": "DANC-102-01", "title": "Modern", "instructor_id": "FAC-4", "expected_enrollment": 20, "required_features": ["studio"], "preferred_times": ["TR-1000"], "avoid_times": [], "conflicts_with": []},
            ],
            "timeslots": [
                {"timeslot_id": "MW-1000", "days": ["M", "W"], "start": "10:00", "end": "11:15"},
                {"timeslot_id": "TR-1000", "days": ["T", "R"], "start": "10:00", "end": "11:15"},
            ],
            "rooms": [
                {"room_id": "CPH-101", "capacity": 25, "features": ["studio"], "building": "CPH", "shared": False, "unavailable_times": []},
                {"room_id": "OH-201", "capacity": 35, "features": [], "building": "OH", "shared": False, "unavailable_times": []},
            ],
            "faculty_constraints": [],
            "global_constraints": [],
            "context": {"unit_code": "COPA"},
        },
    }
    cases.append(("19_generate_tight_packing_mrv_displace", req19, {"status": "completed", "max_unresolved": 0}))

    # 20: Escalation repair where pinned course MUST displace a currently valid locked course!
    req20 = {
        "protocol_version": "1.0",
        "request_id": "test-20-repair-displacement",
        "operation": "repair_schedule",
        "unit": "College of Performing Arts",
        "semester": "Fall 2027",
        "payload": {
            "courses": [
                {"course_id": "DANC-200-01", "title": "Pinned Studio", "instructor_id": "FAC-A", "expected_enrollment": 20, "required_features": ["studio"], "preferred_times": ["MW-1000"], "avoid_times": [], "conflicts_with": []},
                {"course_id": "DANC-201-01", "title": "Blocker Studio", "instructor_id": "FAC-B", "expected_enrollment": 20, "required_features": ["studio"], "preferred_times": ["TR-1000"], "avoid_times": [], "conflicts_with": []},
                {"course_id": "MUS-200-01", "title": "Unaffected", "instructor_id": "FAC-C", "expected_enrollment": 15, "required_features": [], "preferred_times": ["MW-1000"], "avoid_times": [], "conflicts_with": []},
            ],
            "timeslots": [
                {"timeslot_id": "MW-1000", "days": ["M", "W"], "start": "10:00", "end": "11:15"},
                {"timeslot_id": "TR-1000", "days": ["T", "R"], "start": "10:00", "end": "11:15"},
                {"timeslot_id": "MW-1300", "days": ["M", "W"], "start": "13:00", "end": "14:15"},
            ],
            "rooms": [
                {"room_id": "CPH-101", "capacity": 25, "features": ["studio"], "building": "CPH", "shared": False, "unavailable_times": []},
                {"room_id": "OH-201", "capacity": 30, "features": [], "building": "OH", "shared": False, "unavailable_times": []},
            ],
            "faculty_constraints": [],
            "global_constraints": [
                {"type": "forbidden_timeslots", "course_id": "DANC-200-01", "timeslot_ids": ["MW-1000", "MW-1300"]}
            ],
            "current_schedule": [
                {"course_id": "DANC-200-01", "timeslot_id": "MW-1000", "room_id": "CPH-101"},
                {"course_id": "DANC-201-01", "timeslot_id": "TR-1000", "room_id": "CPH-101"},
                {"course_id": "MUS-200-01", "timeslot_id": "MW-1000", "room_id": "OH-201"},
            ],
            "disruptions": [
                {"type": "course_must_move", "course_id": "DANC-200-01", "forbidden_timeslot_ids": ["MW-1000", "MW-1300"]}
            ],
            "context": {"unit_code": "COPA"},
        },
    }
    cases.append(("20_repair_escalation_displacement", req20, {"status": "completed", "max_unresolved": 0, "exact_changes": 2}))

    # 21: COPA practice envelope
    copa_p = _load_copa_payload()
    req21 = {
        "protocol_version": "1.0",
        "request_id": "test-21-copa-practice",
        "operation": "generate_schedule",
        "unit": "College of Performing Arts",
        "semester": "Fall 2027 (practice)",
        "payload": copa_p,
    }
    cases.append(("21_generate_copa_practice", req21, {"status": "completed", "max_unresolved": 0}))

    # 22: Realistic full-scale integration-day COPA (216 courses in 25 rooms)
    q22 = copy.deepcopy(copa_p)
    cs22, facs22 = [], []
    for i in range(6):
        for c in copa_p["courses"]:
            cc = dict(c)
            cc["course_id"] += f"-s{i}"
            cc["instructor_id"] += f"-s{i}"
            cc["conflicts_with"] = [x + f"-s{i}" for x in c["conflicts_with"]]
            cs22.append(cc)
        for f in copa_p["faculty_constraints"]:
            fc = dict(f)
            fc["instructor_id"] += f"-s{i}"
            facs22.append(fc)
    q22["courses"] = cs22
    q22["faculty_constraints"] = facs22
    req22 = {
        "protocol_version": "1.0",
        "request_id": "test-22-copa-full-scale-216",
        "operation": "generate_schedule",
        "unit": "College of Performing Arts",
        "semester": "Fall 2027",
        "payload": q22,
    }
    cases.append(("22_generate_copa_full_scale_216", req22, {"status": "completed", "max_unresolved": 0, "max_seconds": 5.0}))

    # 23: Full-scale COPA repair after closing busiest room
    base_resp = agent.run_agent(req22)
    base_sched = base_resp["result"]["schedule"]
    busiest_rid, busiest_cnt = Counter(x["room_id"] for x in base_sched).most_common(1)[0]
    q23 = copy.deepcopy(q22)
    q23["rooms"] = [r for r in q23["rooms"] if r["room_id"] != busiest_rid]
    q23["current_schedule"] = base_sched
    q23["disruptions"] = [{"type": "room_unavailable", "room_id": busiest_rid}]
    req23 = {
        "protocol_version": "1.0",
        "request_id": "test-23-copa-full-scale-repair",
        "operation": "repair_schedule",
        "unit": "College of Performing Arts",
        "semester": "Fall 2027",
        "payload": q23,
    }
    cases.append(("23_repair_copa_full_scale_room_closure", req23, {"status": "completed", "max_unresolved": 0, "exact_changes": busiest_cnt, "max_seconds": 2.0}))

    # 25: Intra-unit cross-list alignment (two local courses must share the exact same timeslot)
    req25 = {
        "protocol_version": "1.0",
        "request_id": "test-25-intra-unit-crosslist",
        "operation": "generate_schedule",
        "unit": "College of Performing Arts",
        "semester": "Fall 2027",
        "payload": {
            "courses": [
                {"course_id": "MUS-461-01", "title": "Psych of Music", "instructor_id": "FAC-X1", "expected_enrollment": 15, "required_features": [], "preferred_times": ["MW-1000"], "avoid_times": [], "conflicts_with": []},
                {"course_id": "TH-461-01", "title": "Psych of Perf", "instructor_id": "FAC-X2", "expected_enrollment": 15, "required_features": [], "preferred_times": ["TR-1000"], "avoid_times": [], "conflicts_with": []},
            ],
            "timeslots": [
                {"timeslot_id": "MW-1000", "days": ["M", "W"], "start": "10:00", "end": "11:15"},
                {"timeslot_id": "TR-1000", "days": ["T", "R"], "start": "10:00", "end": "11:15"},
            ],
            "rooms": [
                {"room_id": "OH-201", "capacity": 30, "features": [], "building": "OH", "shared": False, "unavailable_times": []},
                {"room_id": "OH-B01", "capacity": 25, "features": [], "building": "OH", "shared": False, "unavailable_times": []},
            ],
            "faculty_constraints": [
                {"instructor_id": "FAC-X2", "unavailable_times": ["MW-1000"], "preferred_times": ["TR-1000"]}
            ],
            "global_constraints": [
                {
                    "type": "cross_list_match",
                    "rule": "same_timeslot",
                    "owner": "College of Performing Arts",
                    "courses": [
                        {"unit": "College of Performing Arts", "course_id": "MUS-461-01"},
                        {"unit": "College of Performing Arts", "course_id": "TH-461-01"},
                    ],
                }
            ],
            "context": {"unit_code": "COPA"},
        },
    }
    cases.append(("25_generate_intra_unit_cross_list", req25, {"status": "completed", "max_unresolved": 0, "same_slot_pair": ("MUS-461-01", "TH-461-01")}))

    # 26: Simultaneous multi-disruption cascade on COPA practice schedule
    copa_gen = agent.run_agent(req21)["result"]["schedule"]
    q26 = copy.deepcopy(copa_p)
    q26["current_schedule"] = copa_gen
    closed_r = copa_gen[0]["room_id"]
    q26["rooms"] = [r for r in q26["rooms"] if r["room_id"] != closed_r]
    shrunk_r = q26["rooms"][0]["room_id"]
    q26["rooms"][0]["capacity"] = 5
    fac_hit = copa_p["courses"][1]["instructor_id"]
    slot_hit = next(e["timeslot_id"] for e in copa_gen if e["course_id"] == copa_p["courses"][1]["course_id"])
    for f in q26["faculty_constraints"]:
        if f["instructor_id"] == fac_hit:
            f["unavailable_times"].append(slot_hit)
    q26["global_constraints"].append({"type": "blackout", "days": ["W"], "start": "12:00", "end": "13:00"})
    q26["disruptions"] = [
        {"type": "room_unavailable", "room_id": closed_r},
        {"type": "room_capacity_change", "room_id": shrunk_r, "new_capacity": 5},
        {"type": "faculty_unavailable", "instructor_id": fac_hit, "timeslot_ids": [slot_hit]},
        {"type": "blackout", "days": ["W"], "start": "12:00", "end": "13:00"},
    ]
    req26 = {
        "protocol_version": "1.0",
        "request_id": "test-26-multi-disruption",
        "operation": "repair_schedule",
        "unit": "College of Performing Arts",
        "semester": "Fall 2027",
        "payload": q26,
    }
    cases.append(("26_repair_simultaneous_multi_disruption", req26, {"status": "completed", "max_unresolved": 0}))

    # 27: Multi-violation evaluate_change (both room too small AND room occupied)
    e27 = _load_sample("02_evaluate_change_shared_room.request.json")
    cid27 = e27["payload"]["proposed_change"]["course_id"]
    small27 = min(e27["payload"]["rooms"], key=lambda r: r["capacity"])
    next(c for c in e27["payload"]["courses"] if c["course_id"] == cid27)["expected_enrollment"] = small27["capacity"] + 5
    other27 = next(x for x in e27["payload"]["current_schedule"] if x["course_id"] != cid27)
    other27["timeslot_id"] = "TR-1000"
    other27["room_id"] = small27["room_id"]
    e27["payload"]["proposed_change"]["new_timeslot_id"] = "TR-1000"
    e27["payload"]["proposed_change"]["new_room_id"] = small27["room_id"]
    e27["request_id"] += "-27-multi-viol"
    cases.append(("27_evaluate_multi_violation_diagnostics", e27, {"decision": "reject", "alternatives": True, "reason_contains": ";"}))

    # 28: Extreme 504-course / 50-room stress test
    q28 = copy.deepcopy(copa_p)
    cs28, facs28, rs28 = [], [], []
    for i in range(14):
        for c in copa_p["courses"]:
            cc = dict(c); cc["course_id"] += f"-s{i}"; cc["instructor_id"] += f"-s{i}"
            cc["conflicts_with"] = [x + f"-s{i}" for x in c["conflicts_with"]]; cs28.append(cc)
        for f in copa_p["faculty_constraints"]:
            fc = dict(f); fc["instructor_id"] += f"-s{i}"; facs28.append(fc)
    for j in range(2):
        for r in copa_p["rooms"]:
            rc = dict(r); rc["room_id"] += f"-r{j}"; rs28.append(rc)
    q28["courses"], q28["faculty_constraints"], q28["rooms"] = cs28, facs28, rs28
    req28 = {
        "protocol_version": "1.0",
        "request_id": "test-28-extreme-504",
        "operation": "generate_schedule",
        "unit": "College of Performing Arts",
        "semester": "Fall 2027",
        "payload": q28,
    }
    cases.append(("28_generate_extreme_504_courses", req28, {"status": "completed", "max_unresolved": 0, "max_seconds": 3.0}))

    # 31: Deep Kempe-chain escalation repair (depth-12 single-blocker chain solved via O(N) BFS!)
    k_len = 12
    k_slots = [{"timeslot_id": f"T-{i}", "days": ["M" if i % 2 == 0 else "T"], "start": f"{8 + (i // 2) * 2:02d}:00", "end": f"{9 + (i // 2) * 2:02d}:00"} for i in range(k_len + 1)]
    k_all_t = [s["timeslot_id"] for s in k_slots]
    k_courses, k_facs, k_cur = [], [], []
    for i in range(k_len):
        k_courses.append({"course_id": f"K-{i}", "title": f"Chain {i}", "instructor_id": f"FK-{i}", "expected_enrollment": 20, "required_features": [], "preferred_times": [], "avoid_times": [], "conflicts_with": []})
        k_cur.append({"course_id": f"K-{i}", "timeslot_id": f"T-{i}", "room_id": "RH-001"})
        if i >= 1:
            allowed = {f"T-{i}", f"T-{i+1}"}
            k_facs.append({"instructor_id": f"FK-{i}", "unavailable_times": [t for t in k_all_t if t not in allowed], "preferred_times": []})
    k_forb = [t for t in k_all_t if t != "T-1"]
    req31 = {
        "protocol_version": "1.0", "request_id": "test-31-kempe-depth-12", "operation": "repair_schedule",
        "unit": "Attallah College of Educational Studies", "semester": "Fall 2027",
        "payload": {
            "courses": k_courses, "timeslots": k_slots,
            "rooms": [{"room_id": "RH-001", "capacity": 24, "features": [], "building": "RH", "shared": False, "unavailable_times": []}],
            "faculty_constraints": k_facs,
            "global_constraints": [{"type": "forbidden_timeslots", "course_id": "K-0", "timeslot_ids": k_forb}],
            "current_schedule": k_cur,
            "disruptions": [{"type": "course_must_move", "course_id": "K-0", "forbidden_timeslot_ids": k_forb}],
            "context": {"unit_code": "CES"},
        },
    }
    cases.append(("31_repair_kempe_chain_depth_12", req31, {"status": "completed", "max_unresolved": 0, "exact_changes": k_len}))

    # 32: Full-scale CES envelope (108 sections across 21 CES rooms, 86% shared)
    ces_path = HERE.parent / "data" / "practice" / "envelopes" / "CES.json"
    if ces_path.exists():
        ces_d = json.loads(ces_path.read_text(encoding="utf-8"))
        ces_p = {k: ces_d[k] for k in ("courses", "timeslots", "rooms", "faculty_constraints", "global_constraints", "context") if k in ces_d}
        q32 = copy.deepcopy(ces_p)
        cs32, facs32 = [], []
        for i in range(3):
            for c in ces_p["courses"]:
                cc = dict(c); cc["course_id"] += f"-s{i}"; cc["instructor_id"] += f"-s{i}"
                cc["conflicts_with"] = [x + f"-s{i}" for x in c["conflicts_with"]]; cs32.append(cc)
            for f in ces_p["faculty_constraints"]:
                fc = dict(f); fc["instructor_id"] += f"-s{i}"; facs32.append(fc)
        q32["courses"], q32["faculty_constraints"] = cs32, facs32
        req32 = {
            "protocol_version": "1.0", "request_id": "test-32-ces-full-scale-108", "operation": "generate_schedule",
            "unit": "Attallah College of Educational Studies", "semester": "Fall 2027", "payload": q32,
        }
        cases.append(("32_generate_ces_full_scale_108", req32, {"status": "completed", "max_unresolved": 0, "max_seconds": 1.0}))

    return cases


def test_llm_guardrails() -> tuple[bool, list[str]]:
    """Test #24: verify LLM decision integration & deterministic anti-hallucination guardrails."""
    errs: list[str] = []
    fake_prov = ("anthropic", "test-key", "claude-haiku-4-5")

    # A. Hard-violation lock: even if LLM hallucinates "accept" on an infeasible proposal, agent MUST reject!
    e_bad = _load_sample("02_evaluate_change_shared_room.request.json")
    small = min(e_bad["payload"]["rooms"], key=lambda r: r["capacity"])
    cid = e_bad["payload"]["proposed_change"]["course_id"]
    next(c for c in e_bad["payload"]["courses"] if c["course_id"] == cid)["expected_enrollment"] = small["capacity"] + 5
    e_bad["payload"]["proposed_change"]["new_room_id"] = small["room_id"]
    with patch.object(agent, "_detect_llm_provider", return_value=fake_prov), patch.object(
        agent,
        "_llm_call_json",
        return_value={"decision": "accept", "reason": "Looks fine!", "alternative_order": [99, 1, 0]},
    ):
        resp = agent.run_agent(e_bad)
    if resp["result"]["decision"] != "reject":
        errs.append("LLM guardrail failed: accepted a hard-constraint-violating proposal")
    if not resp["result"]["alternatives"]:
        errs.append("LLM guardrail failed: missing verified alternatives after bad indices")
    if check_response(e_bad, resp):
        errs.append(f"LLM guardrail interface issues: {check_response(e_bad, resp)}")

    # B. Valid LLM review pick + custom summary in generate_schedule
    req_g = _load_sample("01_generate_schedule.request.json")
    with patch.object(agent, "_detect_llm_provider", return_value=fake_prov), patch.object(
        agent,
        "_llm_call_json",
        return_value={"picks": {"NONEXISTENT-999": 0}, "summary": "LLM-reviewed schedule: all 38 engineering sections placed."},
    ):
        resp_g = agent.run_agent(req_g)
    if resp_g["result"]["summary"] != "LLM-reviewed schedule: all 38 engineering sections placed.":
        errs.append("LLM summary was not applied in generate_schedule")
    if independent_schedule_violations(req_g, resp_g["result"]["schedule"], resp_g["result"]["unresolved"]):
        errs.append("LLM generate_schedule produced hard-constraint violations")
    if check_response(req_g, resp_g):
        errs.append(f"LLM generate_schedule interface issues: {check_response(req_g, resp_g)}")

    return (not errs), errs


def main() -> None:
    os.environ["SCHEDULER_DISABLE_LLM"] = "1"  # deterministic offline suite (test 24 exercises mocked LLM)
    rows: list[dict] = []
    alts_total = 0
    alts_ok = 0
    repair_changes: list[int] = []

    sample_cases = [
        (f.name.replace(".request.json", ""), json.loads(f.read_text(encoding="utf-8")), {})
        for f in sorted((HERE / "samples").glob("*.request.json"))
    ]
    all_cases = sample_cases + derived_cases()

    for name, req, expect in all_cases:
        t0 = time.time()
        resp = agent.run_agent(req)
        secs = round(time.time() - t0, 3)
        iface = check_response(req, resp)
        res, op = resp.get("result", {}), req["operation"]
        hard: list[str] = []

        if op != "evaluate_change":
            hard = independent_schedule_violations(req, res.get("schedule", []), res.get("unresolved", []))
        else:
            p = req["payload"]
            cid = p["proposed_change"]["course_id"]
            others = {e["course_id"]: (e["timeslot_id"], e["room_id"]) for e in p["current_schedule"] if e["course_id"] != cid}
            cur = next(((e["timeslot_id"], e["room_id"]) for e in p["current_schedule"] if e["course_id"] == cid), None)
            for a in res.get("alternatives", []):
                alts_total += 1
                a_errs = independent_check_single(p, cid, a["timeslot_id"], a["room_id"], others)
                if cur and (a["timeslot_id"], a["room_id"]) == cur:
                    a_errs.append("alternative repeats current placement")
                if not a_errs:
                    alts_ok += 1
                else:
                    hard.extend(f"bad alt: {x}" for x in a_errs)
            if res.get("decision") == "accept":
                pc = p["proposed_change"]
                acc_errs = independent_check_single(p, cid, pc["new_timeslot_id"], pc["new_room_id"], others)
                if acc_errs:
                    hard.extend(f"accepted infeasible: {x}" for x in acc_errs)

        unres_ids = {u["course_id"] if isinstance(u, dict) else u for u in res.get("unresolved", [])}
        if "status" in expect and resp.get("status") != expect["status"]:
            hard.append(f"expected status {expect['status']}, got {resp.get('status')}")
        if "unresolved" in expect and expect["unresolved"] not in unres_ids:
            hard.append(f"expected {expect['unresolved']} unresolved")
        if "max_unresolved" in expect and len(unres_ids) > expect["max_unresolved"]:
            hard.append(f"expected <= {expect['max_unresolved']} unresolved, got {len(unres_ids)}")
        if "decision" in expect and res.get("decision") != expect["decision"]:
            hard.append(f"expected decision {expect['decision']}, got {res.get('decision')}")
        if expect.get("alternatives") and not res.get("alternatives"):
            hard.append("expected non-empty alternatives")
        if "first_alt_slot" in expect:
            alts = res.get("alternatives", [])
            if not alts or alts[0]["timeslot_id"] != expect["first_alt_slot"]:
                hard.append(f"expected first alt slot {expect['first_alt_slot']}, got {alts[:1]}")
        if "exact_changes" in expect and res.get("change_count") != expect["exact_changes"]:
            hard.append(f"expected change_count={expect['exact_changes']}, got {res.get('change_count')}")
        if "max_seconds" in expect and secs > expect["max_seconds"]:
            hard.append(f"exceeded time budget {expect['max_seconds']}s ({secs}s)")
        if "same_slot_pair" in expect:
            a, b = expect["same_slot_pair"]
            smap = {e["course_id"]: e["timeslot_id"] for e in res.get("schedule", [])}
            if smap.get(a) != smap.get(b) or not smap.get(a):
                hard.append(f"expected {a} and {b} in same timeslot, got {smap.get(a)} vs {smap.get(b)}")
        if "reason_contains" in expect and expect["reason_contains"] not in str(res.get("reason", "")):
            hard.append(f"expected reason to contain {expect['reason_contains']!r}, got {res.get('reason')!r}")

        if op == "repair_schedule":
            repair_changes.append(res.get("change_count", 0))

        row = {
            "case": name,
            "operation": op,
            "status": resp["status"],
            "decision": res.get("decision"),
            "change_count": res.get("change_count"),
            "unresolved": len(res.get("unresolved", [])),
            "interface_issues": iface,
            "hard_violations": hard,
            "seconds": secs,
        }
        rows.append(row)
        print(
            f"{name:<48} {resp['status']:<9} iface={len(iface)} hard={len(hard)} {secs:>6.3f}s"
            + (f" decision={res.get('decision')}" if op == "evaluate_change" else "")
            + (f" changes={res.get('change_count')}" if op == "repair_schedule" else "")
            + (f" unres={len(unres_ids)}" if op != "evaluate_change" and unres_ids else "")
        )

    # Case 24: mocked LLM guardrail & integration test
    t0 = time.time()
    llm_ok, llm_errs = test_llm_guardrails()
    llm_secs = round(time.time() - t0, 3)
    rows.append(
        {
            "case": "24_llm_guardrail_and_decision_pipeline",
            "operation": "llm_integration",
            "status": "completed" if llm_ok else "failed",
            "decision": None,
            "change_count": None,
            "unresolved": 0,
            "interface_issues": [],
            "hard_violations": llm_errs,
            "seconds": llm_secs,
        }
    )
    print(f"{'24_llm_guardrail_and_decision_pipeline':<48} {'completed' if llm_ok else 'failed':<9} iface=0 hard={len(llm_errs)} {llm_secs:>6.3f}s")

    # Case 29: Defensive edge cases (empty courses, empty rooms, malformed/unknown requests)
    t0 = time.time()
    edge_errs: list[str] = []
    req_empty = {"protocol_version": "1.0", "request_id": "e1", "operation": "generate_schedule", "unit": "COPA", "semester": "x", "payload": {"courses": [], "timeslots": [], "rooms": []}}
    r_empty = agent.run_agent(req_empty)
    if r_empty["status"] != "completed" or check_response(req_empty, r_empty):
        edge_errs.append(f"empty courses failed: {r_empty}")
    req_unk = {"protocol_version": "1.0", "request_id": "e2", "operation": "bogus_op", "unit": "COPA", "semester": "x", "payload": {}}
    r_unk = agent.run_agent(req_unk)
    if r_unk["status"] != "failed" or check_response(req_unk, r_unk):
        edge_errs.append(f"unknown op failed interface: {r_unk}")
    req_bad_eval = {"protocol_version": "1.0", "request_id": "e3", "operation": "evaluate_change", "unit": "COPA", "semester": "x", "payload": {}}
    r_bad_eval = agent.run_agent(req_bad_eval)
    if r_bad_eval["status"] != "failed" or check_response(req_bad_eval, r_bad_eval):
        edge_errs.append(f"missing proposed_change failed interface: {r_bad_eval}")
    edge_secs = round(time.time() - t0, 3)
    rows.append({
        "case": "29_edge_empty_and_malformed_requests",
        "operation": "edge_cases",
        "status": "completed" if not edge_errs else "failed",
        "decision": None, "change_count": None, "unresolved": 0,
        "interface_issues": [], "hard_violations": edge_errs, "seconds": edge_secs,
    })
    print(f"{'29_edge_empty_and_malformed_requests':<48} {'completed' if not edge_errs else 'failed':<9} iface=0 hard={len(edge_errs)} {edge_secs:>6.3f}s")

    # Case 30: All 11 Chapman academic units (when practice envelopes folder is present)
    env_dir = HERE.parent / "data" / "practice" / "envelopes"
    env_files = sorted(env_dir.glob("*.json")) if env_dir.exists() else []
    if len(env_files) >= 11:
        t0 = time.time()
        all11_errs: list[str] = []
        total_placed = 0
        for ef in env_files:
            ed = json.loads(ef.read_text(encoding="utf-8"))
            ep = {k: ed[k] for k in ("courses", "timeslots", "rooms", "faculty_constraints", "global_constraints", "context") if k in ed}
            ereq = {"protocol_version": "1.0", "request_id": f"all11-{ef.stem}", "operation": "generate_schedule", "unit": ed["unit"], "semester": ed["semester"], "payload": ep}
            eresp = agent.run_agent(ereq)
            if check_response(ereq, eresp):
                all11_errs.append(f"{ef.stem} iface: {check_response(ereq, eresp)}")
            if eresp["status"] != "completed" or eresp["result"]["unresolved"]:
                all11_errs.append(f"{ef.stem} unresolved: {len(eresp['result']['unresolved'])}")
            v = independent_schedule_violations(ereq, eresp["result"]["schedule"], eresp["result"]["unresolved"])
            if v:
                all11_errs.append(f"{ef.stem} viols: {v[:2]}")
            total_placed += len(eresp["result"]["schedule"])
        all11_secs = round(time.time() - t0, 3)
        rows.append({
            "case": "30_all_11_chapman_colleges_practice",
            "operation": "generate_schedule",
            "status": "completed" if not all11_errs else "failed",
            "decision": None, "change_count": None, "unresolved": 0,
            "interface_issues": [], "hard_violations": all11_errs, "seconds": all11_secs,
        })
        print(f"{'30_all_11_chapman_colleges_practice':<48} {'completed' if not all11_errs else 'failed':<9} iface=0 hard={len(all11_errs)} {all11_secs:>6.3f}s ({total_placed} courses)")

    n = len(rows)
    sched_rows = [r for r in rows if r["operation"] in ("generate_schedule", "repair_schedule")]
    failed = [r["case"] for r in rows if r["hard_violations"] or r["interface_issues"]]
    metrics = {
        "total_cases": n,
        "by_operation": dict(Counter(r["operation"] for r in rows)),
        "interface_compliance": sum(not r["interface_issues"] for r in rows) / n,
        "hard_constraint_compliance": sum(not r["hard_violations"] for r in sched_rows) / len(sched_rows),
        "task_completion": sum(r["status"] in ("completed", "partial") for r in rows) / n,
        "alternative_validity": alts_ok / alts_total if alts_total else None,
        "avg_repair_changes_official_7": sum(repair_changes[:7]) / 7,
        "avg_repair_changes_all": sum(repair_changes) / len(repair_changes),
    }
    (HERE.parent / "evaluation.json").write_text(json.dumps({"metrics": metrics, "cases": rows}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    if failed:
        print("FAILED:", failed)
        for r in rows:
            if r["case"] in failed:
                print(" ", r["case"], r["interface_issues"], r["hard_violations"])
    else:
        print(f"all {n} cases passed")
    ok = not failed and metrics["interface_compliance"] == 1.0 and metrics["hard_constraint_compliance"] == 1.0 and metrics["task_completion"] == 1.0
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
