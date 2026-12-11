#!/usr/bin/env python3
"""Rows and tables for the Gazebo scenario scripts (no ROS needed).
  tours      S1/S2: one row per goal of each robot's nav_test tour (from its CSV, else from its log;
             goals it never reached are NOT_RUN), plus the run's traffic totals and closest approach
  emergency  S3: one row per job from s3_emergency.py's summary and the fleet manager's jobs CSV
  failed     one NOT_RUN row for a scenario that could not run (mode skipped, robots not localized)
  switch     switch_demo.sh: one row per leg
  table      print the latest run of every mode and scenario (and the switching demo) as Markdown
Seconds are simulated seconds: travel time per goal (S1/S2), creation (the call, for the emergency) to
delivery per job (S3).
"""
import argparse
import csv
import json
import os
import re
import time

COLUMNS = ["run", "mode", "scenario", "attempt", "robot", "goal_or_job", "result", "seconds", "reason",
           "blocked_count", "min_front_m", "goal_error_m", "driven_m", "robot_gap_min_m", "traffic_waits",
           "traffic_asides", "icp_lost", "wall_s", "notes"]
SWITCH_COLUMNS = ["run", "leg", "mode_set", "controller_used", "from", "to", "result", "seconds", "goal_error_m",
                  "reason"]
RUN = time.strftime("%Y-%m-%dT%H:%M:%S")


def read_csv(path):
    if not path or not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def append(path, rows, columns=COLUMNS):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def base(a, **row):
    note = getattr(a, "note", "")
    row = dict(run=RUN, mode=a.mode, scenario=a.scenario, attempt=a.attempt, icp_lost=getattr(a, "icp_lost", ""),
               wall_s=getattr(a, "wall", ""), **row)
    if note:
        row["notes"] = f"localization broke: {note}"
    return row


def add_note(row, text):
    row["notes"] = f"{row['notes']}; {text}" if row.get("notes") else text


def from_log(path):
    """Goal results nav_test logged (used when it never wrote its CSV, e.g. stopped by the wall-clock cap)."""
    rows, goal = [], None
    try:
        lines = open(path, errors="replace").read().splitlines()
    except OSError:
        return rows
    for line in lines:
        m = re.search(r"\]: goal \d+/\d+: (\S+)", line)
        if m:
            goal = m.group(1)
            continue
        m = re.search(r"\]:\s+(ARRIVED|FAILED|TIMEOUT): (\S+) s, goal error (\S+) m", line)
        if m and goal:
            rows.append({"name": goal, "result": m.group(1), "travel_s": m.group(2), "goal_error_m": m.group(3),
                         "reason": "(from the nav_test log: no CSV report)"})
            goal = None
    return rows


def cmd_tours(a):
    watch = load_json(a.watch)
    out = []
    for robot, tour, nav_csv, nav_log in a.robot:
        goals = [g for g in tour.split(",") if g]
        done = read_csv(nav_csv) or from_log(nav_log)
        traffic = (watch.get("traffic") or {}).get(robot) or {}
        for i, goal in enumerate(goals):
            r = done[i] if i < len(done) else None
            row = base(a, robot=robot, goal_or_job=goal, robot_gap_min_m=watch.get("min_robot_gap_m"),
                       traffic_waits=traffic.get("waits"), traffic_asides=traffic.get("asides"))
            if r is None:
                row.update(result="NOT_RUN", reason="tour stopped before this goal")
            else:
                reason = r.get("reason") or ""
                if r["result"] == "TIMEOUT":
                    reason = "no navigator result within nav_test's goal_timeout (270 s simulated)"
                row.update(result=r["result"], seconds=r.get("travel_s"), reason=reason,
                           **{k: r.get(k) for k in ("blocked_count", "min_front_m", "goal_error_m", "driven_m")})
                if r.get("name") and r["name"] != goal:
                    add_note(row, f"nav_test row was for {r['name']}")
            out.append(row)
    append(a.csv, out)
    for row in out:
        print(f"  {row['robot']} {row['goal_or_job']:11s} {row['result']:8s} {row.get('seconds') or '':>6} "
              f"{row.get('reason') or ''}")


def cmd_emergency(a):
    s, fleet = load_json(a.s3), {r["id"]: r for r in read_csv(a.jobs)}
    watch = load_json(a.watch)
    e = s.get("emergency") or {}
    common = dict(robot_gap_min_m=watch.get("min_robot_gap_m"))
    out = []
    if not s:
        out.append(base(a, result="NO_SUMMARY", reason="s3_emergency.py wrote no summary", **common))
    for jid, j in sorted((s.get("jobs") or {}).items()):
        f = fleet.get(jid, {})
        state = f.get("state") or j.get("state")
        result = state if state in ("DELIVERED", "FAILED") else "NOT_FINISHED"
        robot = f.get("robot") or j.get("robot")
        traffic = (watch.get("traffic") or {}).get(robot) or {}
        what = f"{jid} {j.get('priority') or ''} {j.get('pickup')}->{j.get('dropoff')}"
        row = base(a, robot=robot, goal_or_job=what, result=result, seconds=f.get("total_s"),
                   traffic_waits=traffic.get("waits"), traffic_asides=traffic.get("asides"), **common)
        notes = [f"attempts {f['attempts']}"] if f.get("attempts") not in (None, "", "0") else []
        if jid == e.get("id"):
            took = f"{e.get('robot')} took the emergency"
            if e.get("interrupted_job"):
                took += f", interrupting its {e['interrupted_job']} ({e.get('interrupted_path')})"
            else:
                took += f" (it was {str(e.get('robot_state_before') or 'idle').lower()}: no interruption)"
            reason = f"{took}; call->arrival at {e.get('station')} {e.get('call_to_arrival_s')} s"
            if row["seconds"] in (None, ""):
                row["seconds"] = e.get("call_to_final_s")
            notes.append(f"trigger: {s.get('trigger')}")
        elif j.get("interrupted_by"):
            if e.get("held"):
                reason = (f"interrupted for {j['interrupted_by']} with cargo on board; "
                          + (f"resumed by {e.get('robot')} {e.get('resumed_at')} s into the run"
                             if e.get("resumed_at") is not None else "not resumed"))
            else:
                reason = (f"interrupted for {j['interrupted_by']} before pickup: back in the queue; "
                          f"then done by {', '.join(j.get('robots') or []) or 'nobody'}")
            reason += f"; {result.lower()}"
        else:
            reason = "not interrupted"
        if result == "NOT_FINISHED":
            reason += f"; still {state or 'unknown'} when the run ended ({s.get('ended')})"
        row["reason"] = reason
        for note in notes:
            add_note(row, note)
        out.append(row)
    append(a.csv, out)
    for row in out:
        print(f"  {row.get('robot') or '-':6s} {row.get('goal_or_job') or '':36s} {row['result']:12s} "
              f"{row.get('seconds') or '':>6} {row.get('reason')}")


def cmd_failed(a):
    append(a.csv, [base(a, result="NOT_RUN", reason=a.reason)])


def cmd_switch(a):
    rows = read_csv(a.nav)
    r = rows[-1] if rows else {}
    row = dict(run=a.run or RUN, leg=a.leg, mode_set=a.mode, controller_used=r.get("controller"), to=a.to,
               result=a.result or r.get("result") or ("SKIPPED" if a.skip else "NO_REPORT"), seconds=r.get("travel_s"),
               goal_error_m=r.get("goal_error_m"), reason=a.skip or r.get("reason") or "")
    if a.skip and r.get("reason"):
        row["reason"] = f"{a.skip}; {r['reason']}"
    row["from"] = getattr(a, "from")
    if r.get("result") == "TIMEOUT":
        row["reason"] = "no navigator result within nav_test's goal_timeout (270 s simulated)"
    if r and r.get("controller") and r.get("controller") != a.mode:
        row["reason"] = (row["reason"] + "; " if row["reason"] else "") + "the navigator did not use the mode set"
    append(a.out, [row], SWITCH_COLUMNS)
    print(f"  leg {a.leg}: {a.mode:22s} used {row['controller_used'] or '-':22s} {row['from']}->{a.to} "
          f"{row['result']} {row['seconds'] or ''} {row['reason']}")


def latest(rows, key):
    """Rows of the most recent run for every key (rows are appended in time order)."""
    last = {}
    for r in rows:
        last[key(r)] = r["run"]
    return [r for r in rows if r["run"] == last[key(r)]]


def cell(v):
    return "" if v in (None, "None") else v


def attempts(rows):
    """One summary per run of a mode and scenario, in time order: goals or jobs done and whether localization broke."""
    runs = {}
    for r in rows:
        k = (r["run"], r["mode"], r["scenario"])
        run = runs.setdefault(k, dict(run=r["run"], mode=r["mode"], scenario=r["scenario"], attempt=r["attempt"],
                                      done=0, planned=0, broke=""))
        if r["goal_or_job"]:
            run["planned"] += 1
        run["done"] += r["result"] in ("ARRIVED", "DELIVERED")
        m = re.search(r"localization broke: ([^;]*)", r.get("notes") or "")
        if m and not run["broke"]:
            run["broke"] = m.group(1).strip() or "yes"
    return sorted(runs.values(), key=lambda x: x["run"])


def cmd_table(a):
    every = read_csv(a.csv)
    rows = latest(every, lambda r: (r["mode"], r["scenario"]))
    if rows:
        print("most recent attempt per mode and scenario (a demonstration, n = 1 per cell)\n")
        print("| mode | scenario | try | robot | goal / job | result | s | reason | blocked | waits/asides | "
              "closest robots m | ICP lost |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['mode']} | {r['scenario']} | {r['attempt']} | {r['robot']} | {r['goal_or_job']} | "
                  f"{r['result']} | {cell(r['seconds'])} | {r['reason']} | {cell(r['blocked_count'])} | "
                  f"{cell(r['traffic_waits'])}/{cell(r['traffic_asides'])} | {cell(r['robot_gap_min_m'])} | "
                  f"{cell(r['icp_lost'])} |")
        runs = attempts(every)
        print("\nevery attempt\n\n| mode | scenario | run | try | done | localization broke |")
        print("|---|---|---|---|---|---|")
        for x in runs:
            print(f"| {x['mode']} | {x['scenario']} | {x['run']} | {x['attempt']} | {x['done']}/{x['planned']} | "
                  f"{x['broke'] or '–'} |")
        per = {}
        for x in runs:
            n, b = per.get(x["mode"], (0, 0))
            per[x["mode"]] = (n + 1, b + bool(x["broke"]))
        print("\nlocalization breaks per mode\n\n| mode | attempts | localization broke |\n|---|---|---|")
        for mode, (n, b) in per.items():
            print(f"| {mode} | {n} | {b} |")
    switch = read_csv(a.switch) if a.switch else []
    for run in sorted({r["run"] for r in switch}):              # one table per demo run, oldest first
        print(f"\nswitching demo {run}\n\n| leg | mode set | navigator used | from -> to | result | s | reason |")
        print("|---|---|---|---|---|---|---|")
        for r in switch:
            if r["run"] == run:
                print(f"| {r['leg']} | {r['mode_set']} | {r['controller_used']} | {r['from']} -> {r['to']} | "
                      f"{r['result']} | {r['seconds']} | {r['reason']} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("tours", "emergency", "failed"):
        p = sub.add_parser(name)
        p.add_argument("--csv", required=True)
        p.add_argument("--mode", required=True)
        p.add_argument("--scenario", required=True)
        p.add_argument("--attempt", default="1")
        if name != "failed":
            p.add_argument("--note", default="", help="added to every row's notes")
            p.add_argument("--icp-lost", default="")
            p.add_argument("--wall", default="")
            p.add_argument("--watch", default="")
    sub.choices["tours"].add_argument("--robot", nargs=4, action="append", required=True,
                                      metavar=("ROBOT", "TOUR", "NAV_CSV", "NAV_LOG"))
    sub.choices["emergency"].add_argument("--s3", required=True)
    sub.choices["emergency"].add_argument("--jobs", required=True)
    sub.choices["failed"].add_argument("--reason", required=True)
    p = sub.add_parser("switch")
    for arg in ("--out", "--leg", "--mode", "--from", "--to", "--nav"):
        p.add_argument(arg, required=arg != "--nav", default="")
    p.add_argument("--skip", default="")
    p.add_argument("--run", default="", help="demo run id shared by its legs (default: now)")
    p.add_argument("--result", default="", help="result to record instead of nav_test's")
    p = sub.add_parser("table")
    p.add_argument("--csv", default="")
    p.add_argument("--switch", default="")
    a = ap.parse_args()
    {"tours": cmd_tours, "emergency": cmd_emergency, "failed": cmd_failed, "switch": cmd_switch,
     "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
