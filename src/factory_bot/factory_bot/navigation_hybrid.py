"""Lab 9 hybrid: classical gap following by default, a learned policy when the robot is stuck.

A port of the course's starters/lab09/hybrid.py and arc_rl/baselines.make_gap_follow_policy for
the planner-free observation of navigation_env (24 lidar/zone beams, goal distance and bearing,
measured speed and turn rate).

  gap_follow     the course's classical floor: score every forward heading by its clearance and
                 its alignment with the goal, drive towards the best one; when every heading is
                 blocked, back off while turning towards the side with more room
  HybridSwitch   the course's HybridController: gap following is the default; when the robot has
                 moved less than 0.12 m over the last 2 s and the front +-0.6 rad is closer than
                 0.55 m, the learned policy takes over and keeps control for 3 s, at most 12
                 times per episode. The switching rule is hand-written on purpose (Lab 9): a
                 learned switch would fail exactly where the learned policy fails.
                 Our one justified change (Lab 9 student work): the policy also takes over when
                 anything within +-135 degrees is closer than 0.45 m (HybridConfig.risk_clearance;
                 COURSE_RULE switches it off).

Same constants as the course, with three adaptations:
  - the course counts its windows in 0.05 s control steps (40 and 60 steps); our policies decide
    every 0.1 s, so the same 2 s and 3 s are 20 and 30 decisions
  - the course scales clearance by its 12 m lidar range; our observation saturates at 4 m
    (navigation_env.BEAM_SCALE), so clearance is scaled by 4 m, keeping the term's 0-1 range
  - beam directions are the sector centres; the course labels each sector by its left edge
The switch keeps one state per robot (rows), so the arena evaluator can run many episodes at
once; the navigator uses one row and passes its pose (the course passes the odometry position).
"""
from dataclasses import dataclass
import math

import numpy as np

from factory_bot import navigation_env as env

ANGLES = env.BEAM_CENTRES


def gap_follow(obs, goal_weight=1.6, clearance_weight=1.0, safety_distance=0.55, turn_gain=1.5,
               angles=ANGLES, clearance_scale=env.BEAM_SCALE):
    """The course's gap-following baseline: observations (N, 29) -> normalised actions (N, 2).
    `angles` and `clearance_scale` exist so a test can set the course's own conventions."""
    beams, _, goal_angle, _, _ = env.decode(obs)
    forward, ahead = np.abs(angles) < math.pi / 2, np.abs(angles) < 0.4
    left, right = (angles > 0.2) & (angles < 1.6), (angles < -0.2) & (angles > -1.6)
    # clearance along each heading, blurred over neighbours so one noisy beam cannot open a gap
    blurred = np.minimum.reduce([np.roll(beams, k, axis=1) for k in (-1, 0, 1)])
    alignment = np.cos(angles[None, :] - goal_angle[:, None])
    score = clearance_weight * np.clip(blurred / clearance_scale, 0., 1.) + goal_weight * alignment
    score = np.where(forward & (blurred > safety_distance), score, -np.inf)
    heading = angles[np.argmax(score, axis=1)]
    v = np.clip((blurred[:, ahead].min(axis=1) - .3) / 1., .15, 1.) * np.maximum(.25, 1. - np.abs(heading) / (math.pi / 2))
    w = np.clip(turn_gain * heading / env.W_MAX, -1., 1.)
    # boxed in: rotate towards the side with more room and back off
    turn = np.where(beams[:, left].mean(axis=1) > beams[:, right].mean(axis=1), 1., -1.)
    boxed = ~np.isfinite(score).any(axis=1)
    return np.where(boxed[:, None], np.stack((np.full(len(v), -.3), turn), axis=1), np.stack((v, w), axis=1))


class GapFollow:
    """Gap following as a navigation mode of its own (the course's `policy:=gap`)."""

    def act(self, obs):
        return gap_follow(obs)


@dataclass
class HybridConfig:
    stall_window: int = 20              # decisions, 2 s at 0.1 s (course: 40 steps at 20 Hz)
    stall_displacement: float = 0.12    # m
    tight_clearance: float = 0.55       # m ahead before the space counts as tight
    handover_steps: int = 30            # commit to the learned policy for 3 s (course: 60 steps)
    max_handovers: int = 12             # safety cap per episode
    # Our one change to the course's rule (Lab 9 student work: "one justified hybrid/risk change"):
    # also hand over when anything within +-135 degrees is closer than this (m from the laser). Gap
    # following mostly fails by side swipes while driving, which the stall rule cannot see.
    # 0.45 m was chosen on the validation arenas only (0.30-0.50 m tried); 0 = the course's rule only.
    risk_clearance: float = 0.45


COURSE_RULE = HybridConfig(risk_clearance=0.)   # the course's switching rule unchanged


class HybridSwitch:
    """Classical by default, learned when the classical controller is stuck (course
    HybridController). Call it with observations (N, 29) and current positions (N, 2) once per
    decision. The hand-over is committed for a fixed number of decisions rather than re-decided
    every time: re-deciding makes the controller oscillate at the boundary."""
    uses_position = True

    def __init__(self, classical, learned, config=None, angles=ANGLES):
        self.classical, self.learned = classical, learned
        self.cfg = config or HybridConfig()
        self.front = np.abs(angles) < 0.6               # the "front sector" (angles: see gap_follow)
        self.around = np.abs(angles) < 0.75 * math.pi   # front and sides, for the risk rule
        self.reset(0)

    def reset(self, rows=None):
        """Clear every robot's history and counts (a new episode); rows sets how many robots."""
        self.rows = self.rows if rows is None else int(rows)
        n, window = self.rows, self.cfg.stall_window
        self.history = np.zeros((n, window, 2))           # last positions, a ring per robot
        self.slot = np.zeros(n, dtype=int)                # where the next position goes
        self.count = np.zeros(n, dtype=int)               # positions since the last clear
        self.remaining = np.zeros(n, dtype=int)           # committed learned decisions left
        self.handovers = np.zeros(n, dtype=int)
        self.learned_steps = np.zeros(n, dtype=int)
        self.classical_steps = np.zeros(n, dtype=int)
        self.last_learned = np.zeros(n, dtype=bool)
        self.last_handover = np.zeros(n, dtype=bool)

    def new_goal(self, rows):
        """The robots in the boolean mask `rows` got a new goal mid-episode (scenario S3): their
        stall history, committed hand-over and hand-over budget start again, as reset() does for
        one robot in the navigator."""
        rows = np.asarray(rows, dtype=bool)
        self.count[rows] = 0
        self.remaining[rows] = 0
        self.handovers[rows] = 0

    def stalled(self):
        """Moved less than stall_displacement over the last stall_window positions."""
        rows = np.arange(self.rows)
        newest = self.history[rows, (self.slot - 1) % self.cfg.stall_window]
        oldest = self.history[rows, self.slot]            # in a full ring the next slot is the oldest
        moved = np.hypot(newest[:, 0] - oldest[:, 0], newest[:, 1] - oldest[:, 1])
        return (self.count >= self.cfg.stall_window) & (moved < self.cfg.stall_displacement)

    def front_clearance(self, obs):
        return env.decode(obs)[0][:, self.front].min(axis=1)

    def should_hand_over(self, obs):
        stuck = self.stalled() & (self.front_clearance(obs) < self.cfg.tight_clearance)
        if self.cfg.risk_clearance > 0:
            stuck |= env.decode(obs)[0][:, self.around].min(axis=1) < self.cfg.risk_clearance
        return (self.handovers < self.cfg.max_handovers) & stuck

    def __call__(self, obs, positions=None):
        obs = np.asarray(obs, dtype=np.float32).reshape(-1, env.OBS_SIZE)
        if len(obs) != self.rows:
            self.reset(len(obs))
        if positions is not None:
            self.history[np.arange(self.rows), self.slot] = np.asarray(positions, dtype=float).reshape(-1, 2)
            self.slot = (self.slot + 1) % self.cfg.stall_window
            self.count += 1
        committed = self.remaining > 0
        hand = ~committed & self.should_hand_over(obs)
        self.remaining[committed] -= 1
        self.remaining[hand] = self.cfg.handover_steps - 1
        self.handovers[hand] += 1
        self.count[hand] = 0                               # do not re-trigger on the same history
        learned = committed | hand
        self.learned_steps[learned] += 1
        self.classical_steps[~learned] += 1
        self.last_learned, self.last_handover = learned, hand
        actions = np.empty((self.rows, 2))
        if learned.any():
            actions[learned] = np.asarray(self.learned.act(obs[learned]), dtype=float).reshape(-1, 2)
        if (~learned).any():
            actions[~learned] = np.asarray(self.classical.act(obs[~learned]), dtype=float).reshape(-1, 2)
        return actions

    def learned_fraction(self):
        total = self.learned_steps + self.classical_steps
        return np.where(total > 0, self.learned_steps / np.maximum(total, 1), 0.)
