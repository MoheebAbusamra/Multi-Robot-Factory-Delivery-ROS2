#!/usr/bin/env python3
"""S3 emergency scenario driver for the running fleet manager (scripts/gazebo/gazebo_scenarios.sh).

1. Waits until /fleet/state shows both robots idle with a pose.
2. Sends the routine jobs with send_job PICKUP DROPOFF --controller MODE, in order.
3. DELAY simulated seconds after the first robot sets off towards a drop-off with its cargo (or FALLBACK s
   after the jobs if none does), raises call_emergency STATION --controller MODE. With no robot free, the
   scheduler interrupts a busy one: cargo on board -> the job is held and finished after the emergency;
   not picked up yet -> the job goes back in the queue.
4. Follows /fleet/state until every job is delivered or failed (or SIM_CAP simulated seconds pass, or
   SIGINT), then saves a JSON summary: who took the emergency, call -> arrival and call -> delivered,
   the job it interrupted and what became of it, how every job ended, and a timeline of events.
Run with env.sh sourced:
  python3 scripts/gazebo/s3_emergency.py --mode ppo_c --jobs TOOL_CRIB:ASSEMBLY_A ASSEMBLY_B:QC_LAB \
      --emergency STORES --out /tmp/s3.json
"""
import argparse
import json
import subprocess
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import String

FINAL = ("DELIVERED", "FAILED")


class S3(Node):
    def __init__(self, a):
        super().__init__("s3_emergency", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.a = a
        self.fleet = None
        self.jobs = {}                    # id -> what we know about the job
        self.robot_view = {}              # robot -> (job, state, suspended) in the previous message
        self.events = []
        self.t_jobs = self.t_trigger = self.t_called = None
        self.trigger_note = ""
        self.emergency = {}
        self.ended = "running"
        self.create_subscription(String, "/fleet/state", self.on_fleet, 10)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def since(self, t):
        return round(t - self.t_jobs, 1) if self.t_jobs is not None else None

    def event(self, text):
        t = self.now()
        self.events.append([self.since(t), text])
        print(f"[{self.since(t)} s] {text}", flush=True)

    def job(self, jid):
        return self.jobs.setdefault(jid, {"id": jid, "priority": "emergency" if jid.startswith("E") else None,
                                          "pickup": None, "dropoff": None, "state": None, "robot": None,
                                          "created": None, "final_at": None, "robots": []})

    # ------------------------------------------------------------------ following the fleet
    def on_fleet(self, msg):
        self.fleet = json.loads(msg.data)
        if self.t_jobs is None:
            return
        t = self.now()
        for q in self.fleet.get("queue", []):
            j = self.job(q["id"])
            j.update(priority=q["priority"], pickup=q["pickup"], dropoff=q["dropoff"])
            if j["state"] != "WAITING":
                if j["state"] is not None:
                    self.event(f"{q['id']} back in the queue")
                j["state"] = "WAITING"
        for c in self.fleet.get("cargo_jobs", []):
            j = self.job(c["id"])
            j.update(pickup=c["pickup"], dropoff=c["dropoff"], created=c["created"])
            if c["robot"]:
                j["robot"] = c["robot"]
                if c["robot"] not in j["robots"]:
                    j["robots"].append(c["robot"])
            if c["state"] != j["state"]:
                j["state"] = c["state"]
                self.event(f"{c['id']} {c['state']}" + (f" ({c['robot']})" if c["robot"] else ""))
                if c["state"] in FINAL and j["final_at"] is None:
                    j["final_at"] = t
        for r, rs in self.fleet["robots"].items():
            view, old = (rs["job"], rs["state"], rs["suspended"]), self.robot_view.get(r)
            if view == old:
                continue
            self.event(f"{r}: {rs['state']}" + (f" {rs['job']} ({rs['priority']})" if rs["job"] else "")
                       + (f", holding {rs['suspended']}" if rs["suspended"] else ""))
            if rs["job"]:
                self.job(rs["job"])["priority"] = rs["priority"]
            self.watch_emergency(r, rs, old, t)
            if (rs["state"] == "TO_DROPOFF" and rs["priority"] != "emergency" and self.t_trigger is None):
                self.t_trigger = t + self.a.delay
                self.trigger_note = (f"{self.a.delay:.0f} s after {r} set off to {self.job(rs['job'])['dropoff']} "
                                     f"with {rs['job']}")
            self.robot_view[r] = view

    def watch_emergency(self, robot, rs, old, t):
        e = self.emergency
        if rs["priority"] == "emergency" and rs["job"] and not e.get("robot"):
            interrupted = old[0] if old and old[0] and old[0] != rs["job"] and old[1] in (
                "TO_PICKUP", "TO_DROPOFF") else None
            e.update(id=rs["job"], robot=robot, assigned_at=t, interrupted_job=interrupted,
                     robot_state_before=old[1] if old else None)
            if interrupted:
                held = rs["suspended"] == interrupted
                e["interrupted_path"] = "held (cargo on board), to finish after the emergency" if held \
                    else "not picked up yet: back in the queue"
                e["held"] = held
                self.job(interrupted)["interrupted_by"] = rs["job"]
        if e.get("robot") == robot:
            if rs["state"] == "UNLOADING" and rs["job"] == e["id"] and "arrived_at" not in e:
                e["arrived_at"] = t
            if e.get("interrupted_job") and rs["job"] == e["interrupted_job"] and "resumed_at" not in e:
                e["resumed_at"] = t

    # ------------------------------------------------------------------ the run
    def ready(self):
        robots = (self.fleet or {}).get("robots", {})
        return len(robots) >= 2 and all(rs["state"] == "IDLE" and rs["pose"] for rs in robots.values())

    def all_final(self):
        known = [j for j in self.jobs.values()]
        return (self.t_called is not None and len(known) >= len(self.a.jobs) + 1
                and all(j["state"] in FINAL for j in known))

    def run_tool(self, args):
        cmd = ["ros2", "run", "factory_bot", *args, "--controller", self.a.mode]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        self.event("$ " + " ".join(cmd) + " -> " + (p.stdout.strip().splitlines() or ["(no output)"])[-1])

    def summary(self):
        e = dict(self.emergency)
        ej = self.jobs.get(e.get("id"), {})
        called = ej.get("created") or self.t_called
        e.update(station=self.a.emergency, called_at=self.since(called) if called else None,
                 state=ej.get("state"))
        for key, name in (("arrived_at", "call_to_arrival_s"), ("final_at", "call_to_final_s")):
            t = e.get(key) if key != "final_at" else ej.get("final_at")
            e[name] = round(t - called, 1) if t is not None and called is not None else None
        for key in ("assigned_at", "arrived_at", "resumed_at"):
            if e.get(key) is not None:
                e[key] = self.since(e[key])
        jobs = {}
        for jid, j in self.jobs.items():
            jobs[jid] = dict(j, created=self.since(j["created"]) if j["created"] is not None else None,
                             final_at=self.since(j["final_at"]) if j["final_at"] is not None else None)
        return {"mode": self.a.mode, "jobs_sent": self.a.jobs, "emergency_station": self.a.emergency,
                "trigger": self.trigger_note, "ended": self.ended,
                "sim_elapsed_s": self.since(self.now()) if self.t_jobs is not None else None,
                "emergency": e, "jobs": jobs, "events": self.events}


def main():
    ap = argparse.ArgumentParser(description="S3 emergency scenario driver")
    ap.add_argument("--mode", required=True, help="navigation mode for the jobs and the emergency")
    ap.add_argument("--jobs", nargs="+", required=True, help="routine jobs PICKUP:DROPOFF, sent in order")
    ap.add_argument("--emergency", required=True, help="station of the emergency call")
    ap.add_argument("--delay", type=float, default=20.0, help="sim s after a robot sets off with cargo")
    ap.add_argument("--fallback", type=float, default=150.0, help="sim s after the jobs: call anyway")
    ap.add_argument("--sim-cap", type=float, default=900.0, help="sim s after the jobs: stop following")
    ap.add_argument("--out", required=True, help="JSON summary")
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    n = S3(a)
    wall0 = time.time()
    try:
        while n.t_jobs is None:                        # 1. the fleet ready
            rclpy.spin_once(n, timeout_sec=0.2)
            if n.ready():
                n.t_jobs = n.now()
                n.event("fleet ready: both robots idle")
                for job in a.jobs:                     # 2. routine jobs
                    pickup, dropoff = job.split(":")
                    n.run_tool(["send_job", pickup, dropoff])
            elif time.time() - wall0 > 180:
                n.ended = "fleet manager not ready after 180 s"
                return
        while True:                                    # 3.-4. emergency, then follow to the end
            rclpy.spin_once(n, timeout_sec=0.2)
            t = n.now()
            if n.t_called is None and ((n.t_trigger is not None and t >= n.t_trigger)
                                       or t - n.t_jobs >= a.fallback):
                if n.t_trigger is None or t < n.t_trigger:
                    n.trigger_note = f"fallback: {a.fallback:.0f} s after the jobs, no robot carrying yet"
                n.t_called = t
                n.event(f"calling the emergency ({n.trigger_note})")
                n.run_tool(["call_emergency", a.emergency])
            if n.all_final():
                n.ended = "all jobs delivered or failed"
                break
            if t - n.t_jobs > a.sim_cap:
                n.ended = f"sim cap {a.sim_cap:.0f} s"
                break
        end = time.time() + 3
        while time.time() < end:                       # let jobs.csv be written
            rclpy.spin_once(n, timeout_sec=0.2)
    except (KeyboardInterrupt, ExternalShutdownException):
        n.ended = "stopped by gazebo_scenarios.sh (wall-clock cap or ICP lost)"
    finally:
        with open(a.out, "w") as f:
            json.dump(n.summary(), f, indent=1)
        print(f"ended: {n.ended}; summary in {a.out}", flush=True)
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
