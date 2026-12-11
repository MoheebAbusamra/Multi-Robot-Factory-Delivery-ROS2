#!/usr/bin/env python3
"""Watch a two-robot Gazebo run and save a JSON summary (every few seconds and on Ctrl+C / SIGINT):
  min_robot_gap_m    closest the two robots came, centre to centre, from Gazebo ground truth
                     (bodies 0.36 x 0.30 m: under about 0.47 m they may touch, under 0.30 m they do)
  traffic            the traffic manager's per-robot totals (waits, asides, wait_s) and closest_m
Run with env.sh sourced:  python3 scripts/phase2/scenario_watch.py --out /tmp/watch.json
"""
import argparse
import json
import math
import os

import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String

ROBOTS = ("robot1", "robot2")


class Watch(Node):
    def __init__(self, out):
        super().__init__("scenario_watch", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.out = out
        self.xy = {}
        self.gap, self.gap_at, self.traffic = math.inf, None, None
        for r in ROBOTS:
            self.create_subscription(Odometry, f"/{r}/ground_truth", lambda m, r=r: self.on_truth(r, m),
                                     qos_profile_sensor_data)
        self.create_subscription(String, "/traffic/state", self.on_traffic, 10)
        self.create_timer(5.0, self.save)

    def on_truth(self, robot, msg):
        p = msg.pose.pose.position
        self.xy[robot] = (p.x, p.y)
        if len(self.xy) == 2:
            gap = math.dist(*self.xy.values())
            if gap < self.gap:
                self.gap, self.gap_at = gap, self.get_clock().now().nanoseconds * 1e-9

    def on_traffic(self, msg):
        self.traffic = json.loads(msg.data)

    def save(self):
        robots = (self.traffic or {}).get("robots", {})
        out = {"min_robot_gap_m": round(self.gap, 3) if math.isfinite(self.gap) else None,
               "min_gap_sim_t": round(self.gap_at, 1) if self.gap_at else None,
               "traffic": {r: {k: robots.get(r, {}).get(k) for k in ("waits", "asides", "wait_s")} for r in ROBOTS},
               "traffic_closest_m": (self.traffic or {}).get("closest_m")}
        tmp = self.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f, indent=1)
        os.replace(tmp, self.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = Watch(a.out)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.save()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
