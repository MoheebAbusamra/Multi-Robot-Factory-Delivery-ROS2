"""Lab 9 hybrid and gap following: the course's starters/lab09/tests/test_hybrid.py cases with our
decision period (2 s = 20 decisions, 3 s = 30), plus the gap follower, the navigator-side follower
and the arena evaluator's hooks."""
import math

import numpy as np
import pytest

from factory_bot import navigation_arenas as arenas
from factory_bot import navigation_env as env
from factory_bot import navigation_policies as policies
from factory_bot.navigation_hybrid import COURSE_RULE, GapFollow, HybridConfig, HybridSwitch, gap_follow

CLASSICAL = np.array([0.5, 0.0])
LEARNED = np.array([-0.5, 1.0])


class Constant:
    def __init__(self, action):
        self.action, self.rows = action, []

    def act(self, obs):
        self.rows.append(len(obs))
        return np.tile(self.action, (len(obs), 1))


def obs_with_front(distance_m, rows=1):
    """Every beam at distance_m, goal 5 m straight ahead."""
    return env.observation(np.full((rows, env.N_BEAMS), distance_m), np.full(rows, 5.), np.zeros(rows),
                           np.zeros(rows), np.zeros(rows))


def controller(**kw):
    kw.setdefault('risk_clearance', 0.)                  # the course's rule unless a test sets the risk rule
    return HybridSwitch(Constant(CLASSICAL), Constant(LEARNED), HybridConfig(**kw))


def same(action, expected):
    return np.array_equal(np.asarray(action).reshape(2), expected)


# ------------------------------------------------------------------ the course's cases

def test_defaults_are_the_course_constants_at_our_decision_period():
    cfg = HybridConfig()
    assert cfg.stall_window * env.CONTROL_PERIOD == pytest.approx(2.0)
    assert cfg.handover_steps * env.CONTROL_PERIOD == pytest.approx(3.0)
    assert (cfg.stall_displacement, cfg.tight_clearance, cfg.max_handovers) == (0.12, 0.55, 12)
    assert cfg.risk_clearance == 0.45 and COURSE_RULE.risk_clearance == 0.


# ------------------------------------------------------------------ our change: the risk rule

def side_obs(angle, distance):
    beams = np.full(env.N_BEAMS, 3.0)
    beams[int(np.argmin(np.abs(env.BEAM_CENTRES - angle)))] = distance
    return env.observation(beams[None], [5.], [0.], [0.], [0.])


def test_risk_rule_hands_over_while_driving_when_something_is_close_at_the_side():
    c = controller(risk_clearance=0.45, handover_steps=5)
    assert same(c(side_obs(math.pi / 2, 0.4), [(0., 0.)]), LEARNED)      # moving or not: no stall needed
    assert c.handovers[0] == 1
    course = controller()
    assert same(course(side_obs(math.pi / 2, 0.4), [(0., 0.)]), CLASSICAL)


def test_risk_rule_ignores_things_behind_and_further_away():
    c = controller(risk_clearance=0.45)
    assert same(c(side_obs(math.pi, 0.3), [(0., 0.)]), CLASSICAL)       # behind
    assert same(c(side_obs(math.pi / 2, 0.6), [(0.1, 0.)]), CLASSICAL)  # beside, but not close


def test_classical_is_the_default():
    c = controller()
    assert same(c(obs_with_front(3.0), [(0., 0.)]), CLASSICAL)


def test_no_handover_while_the_robot_is_moving_even_in_tight_space():
    c = controller(stall_window=10, stall_displacement=0.12)
    for i in range(40):
        action = c(obs_with_front(0.3), [(i * 0.1, 0.)])
    assert same(action, CLASSICAL) and c.handovers[0] == 0


def test_no_handover_while_stalled_in_open_space():
    c = controller(stall_window=10)
    for _ in range(40):
        action = c(obs_with_front(3.0), [(0., 0.)])
    assert same(action, CLASSICAL) and c.handovers[0] == 0


def test_handover_fires_exactly_when_the_stall_window_fills():
    c = controller(stall_window=10, handover_steps=5)
    actions = [c(obs_with_front(0.3), [(0., 0.)]) for _ in range(10)]
    assert all(same(a, CLASSICAL) for a in actions[:9])
    assert same(actions[9], LEARNED) and c.handovers[0] == 1


def test_the_commitment_lasts_exactly_handover_steps():
    c = controller(stall_window=10, handover_steps=5)
    for _ in range(10):
        c(obs_with_front(0.3), [(0., 0.)])            # triggers on the 10th
    after = [c(obs_with_front(3.0), [(0., 0.)]) for _ in range(5)]     # space now wide open
    assert sum(same(a, LEARNED) for a in after) == 4
    assert c.learned_steps[0] == 5 and same(after[-1], CLASSICAL)


def test_handovers_are_capped_per_episode():
    c = controller(stall_window=5, handover_steps=1, max_handovers=3)
    for _ in range(400):
        c(obs_with_front(0.3), [(0., 0.)])
    assert c.handovers[0] == 3


def test_stats_track_the_split():
    c = controller(stall_window=5, handover_steps=10)
    for _ in range(60):
        c(obs_with_front(0.3), [(0., 0.)])
    assert 0. < c.learned_fraction()[0] < 1.


def test_reset_clears_history_between_episodes():
    c = controller(stall_window=5, handover_steps=2)
    for _ in range(20):
        c(obs_with_front(0.3), [(0., 0.)])
    c.reset()
    assert c.handovers[0] == 0 and same(c(obs_with_front(0.3), [(0., 0.)]), CLASSICAL)


# ------------------------------------------------------------------ parity with the course's code
# Reference copies of arc_rl/baselines.make_gap_follow_policy and starters/lab09/hybrid.py
# (HybridController) with the course's constants: beams scaled over 0.12-12 m, sectors labelled by
# their left edge. With those conventions switched on, the port must give identical decisions.

COURSE_ANGLES = np.linspace(-math.pi, math.pi, 24, endpoint=False)


def course_obs(beams, bearing):
    norm = (np.clip(beams, 0.12, 12.) - 0.12) / (12. - 0.12)
    return np.concatenate((norm, [0.25, math.sin(bearing), math.cos(bearing), 0., 0.])).astype(np.float32)


def course_gap(obs):
    beams = obs[:24] * (12. - 0.12) + 0.12
    goal_angle = math.atan2(float(obs[25]), float(obs[26]))
    front = np.abs(COURSE_ANGLES) < (math.pi / 2)
    blurred = np.minimum.reduce([np.roll(beams, k) for k in (-1, 0, 1)])
    score = 1.0 * np.clip(blurred / 12., 0., 1.) + 1.6 * np.cos(COURSE_ANGLES - goal_angle)
    score = np.where(front & (blurred > 0.55), score, -np.inf)
    if not np.isfinite(score).any():
        left = float(np.mean(beams[(COURSE_ANGLES > 0.2) & (COURSE_ANGLES < 1.6)]))
        right = float(np.mean(beams[(COURSE_ANGLES < -0.2) & (COURSE_ANGLES > -1.6)]))
        return np.array([-0.3, 1.0 if left > right else -1.0])
    heading = float(COURSE_ANGLES[int(np.argmax(score))])
    ahead = float(np.min(blurred[np.abs(COURSE_ANGLES) < 0.4]))
    v = np.clip((ahead - 0.3) / 1.0, 0.15, 1.0) * max(0.25, 1.0 - abs(heading) / (math.pi / 2))
    return np.array([v, np.clip(1.5 * heading / 1.8, -1.0, 1.0)])


class CourseHybrid:
    def __init__(self, window, displacement, tight, handover, cap):
        self.window, self.displacement, self.tight, self.handover, self.cap = window, displacement, tight, handover, cap
        self.positions, self.remaining, self.handovers = [], 0, 0

    def __call__(self, obs, position):
        self.positions.append(position)
        if self.remaining > 0:
            self.remaining -= 1
            return 'learned'
        beams = obs[:24] * (12. - 0.12) + 0.12
        stalled = (len(self.positions) >= self.window and
                   math.dist(self.positions[-self.window], self.positions[-1]) < self.displacement)
        if self.handovers < self.cap and stalled and float(np.min(beams[np.abs(COURSE_ANGLES) < 0.6])) < self.tight:
            self.remaining, self.handovers = self.handover - 1, self.handovers + 1
            self.positions.clear()
            return 'learned'
        return 'classical'


def test_gap_following_matches_the_course_code_with_its_conventions():
    rng = np.random.default_rng(4)
    for _ in range(400):
        beams = rng.uniform(0.15, 3.9, 24)               # below 4 m, where our observation is exact
        beams[rng.random(24) < 0.4] = rng.uniform(0.15, 0.6)
        bearing = rng.uniform(-math.pi, math.pi)
        ours = gap_follow(env.observation(beams[None], [5.], [bearing], [0.], [0.]),
                          angles=COURSE_ANGLES, clearance_scale=12.)[0]
        assert np.allclose(ours, course_gap(course_obs(beams, bearing)), atol=1e-4)


def test_hybrid_switch_matches_the_course_controller_with_its_conventions():
    rng = np.random.default_rng(5)
    course = CourseHybrid(window=40, displacement=0.12, tight=0.55, handover=60, cap=12)
    ours = HybridSwitch(Constant(CLASSICAL), Constant(LEARNED),
                        HybridConfig(stall_window=40, handover_steps=60, risk_clearance=0.), angles=COURSE_ANGLES)
    position = np.zeros(2)
    for step in range(3000):
        if (step // 150) % 2:                             # alternate driving and standing still
            position = position + rng.normal(0., 0.02, 2)
        beams = rng.uniform(0.3, 3.9, 24) if rng.random() < 0.5 else rng.uniform(0.6, 3.9, 24)
        bearing = rng.uniform(-math.pi, math.pi)
        expected = course(course_obs(beams, bearing), tuple(position))
        got = ours(env.observation(beams[None], [5.], [bearing], [0.], [0.]), [tuple(position)])
        assert same(got, LEARNED if expected == 'learned' else CLASSICAL), step
    assert ours.handovers[0] == course.handovers > 0


# ------------------------------------------------------------------ many robots at once

def test_each_robot_has_its_own_switch_and_only_learned_rows_ask_the_learner():
    c = controller(stall_window=4, handover_steps=3)
    obs = np.vstack((obs_with_front(0.3), obs_with_front(0.3)))
    for i in range(4):
        actions = c(obs, [(0., 0.), (i * 0.2, 0.)])   # robot 0 stuck, robot 1 driving
    assert same(actions[0], LEARNED) and same(actions[1], CLASSICAL)
    assert c.handovers.tolist() == [1, 0] and c.learned.rows == [1]


# ------------------------------------------------------------------ gap following

def gap_obs(beams, bearing=0.):
    return env.observation(np.asarray(beams, dtype=float)[None], [5.], [bearing], [0.], [0.])


def test_gap_following_drives_at_the_goal_in_open_space():
    v, w = gap_follow(gap_obs(np.full(env.N_BEAMS, 4.)))[0]
    assert v > 0.9 and abs(w) < 0.15
    assert gap_follow(gap_obs(np.full(env.N_BEAMS, 4.), bearing=math.pi / 2))[0, 1] > 0.5   # goal on the left


def test_gap_following_steers_round_an_obstacle_ahead():
    beams = np.full(env.N_BEAMS, 4.)
    beams[np.abs(env.BEAM_CENTRES) < 0.5] = 0.4           # something straight ahead
    v, w = gap_follow(gap_obs(beams))[0]
    assert abs(w) > 0.3 and v < 0.6


def test_gap_following_backs_off_towards_the_roomier_side_when_boxed_in():
    beams = np.full(env.N_BEAMS, 0.3)
    beams[(env.BEAM_CENTRES > 0.2) & (env.BEAM_CENTRES < 1.6)] = 0.5    # a little more room on the left
    assert gap_follow(gap_obs(beams))[0].tolist() == [-0.3, 1.0]


def test_gap_and_hybrid_modes_are_registered():
    assert 'gap' in policies.POLICY_MODES
    assert all(f'hybrid_{m}' in policies.POLICY_MODES for m in policies.LEARNED_MODES)
    assert isinstance(policies.POLICIES['gap'](), GapFollow)


# ------------------------------------------------------------------ navigator-side follower

def test_follower_gives_the_hybrid_its_position_and_resets_it_per_goal():
    follower = policies.MaplessFollower('hybrid_double_dqn', {'speed': 0.25, 'max_w': 1.5, 'goal_tolerance': 0.1})
    switch = follower.policy.switch
    switch.classical, switch.learned, switch.cfg = Constant(CLASSICAL), Constant(LEARNED), COURSE_RULE
    follower.set_goal((0., 0., 0.), (3., 0.))
    tight = np.full(env.N_BEAMS, 0.3)
    for k in range(40):                                   # 2 s of 20 Hz cycles = 20 decisions, stuck
        follower.step((0., 0., 0.), tight, (0., 0.), k * 0.05)
    assert follower.stats() == {'handovers': 1, 'learned_fraction': pytest.approx(0.05), 'learned_now': True}
    follower.set_goal((0., 0., 0.), (3., 0.))
    assert follower.stats()['handovers'] == 0
    assert policies.MaplessFollower('gap', {}).stats() is None


# ------------------------------------------------------------------ arena evaluator hooks

class Recorder:
    """Records what it is given, always does `action`, and reports every decision as learned (the
    first one as a hand-over)."""
    uses_position = True

    def __init__(self, action=(0., 0.)):
        self.action, self.seen, self.positions = np.asarray(action, dtype=float), [], []

    def __call__(self, obs, positions):
        self.seen.append(obs.copy())
        self.positions.append(positions.copy())
        self.last_learned = np.ones(len(obs), dtype=bool)
        self.last_handover = np.full(len(obs), len(self.seen) == 1)
        return np.tile(self.action, (len(obs), 1))


def test_evaluator_gives_positions_and_counts_hybrid_decisions():
    policy = Recorder()
    result = env.evaluate(policy, arenas.VALIDATION_SEEDS[:1], per_arena=3)
    assert policy.positions[0].shape == (3, 2)
    assert result['handovers'] == 3 and result['learned_fraction'] == 1.0


def test_evaluator_disturbance_delays_and_perturbs_observations():
    delayed, prompt = Recorder((1., 0.)), Recorder((1., 0.))     # driving, so the view changes
    env.evaluate(delayed, arenas.VALIDATION_SEEDS[:1], per_arena=2, delay=2)
    env.evaluate(prompt, arenas.VALIDATION_SEEDS[:1], per_arena=2)
    assert np.array_equal(delayed.seen[0], delayed.seen[2]) and not np.array_equal(prompt.seen[0], prompt.seen[1])
    assert np.array_equal(delayed.seen[3], prompt.seen[1])
    noisy, clean = Recorder(), Recorder()
    env.evaluate(noisy, arenas.VALIDATION_SEEDS[:1], per_arena=2, noise=0.04, seed=1)
    env.evaluate(clean, arenas.VALIDATION_SEEDS[:1], per_arena=2)
    assert 0.02 < np.std(noisy.seen[0] - clean.seen[0]) < 0.06


def test_kinematic_factory_trip_with_gap_following():
    import os

    import yaml

    from factory_bot.planning_grid import PlanningGrid
    from factory_bot.show_grid import share_dir
    from factory_bot.track_benchmark import run_mapless

    share = share_dir()
    grid = PlanningGrid.from_files(os.path.join(share, 'maps', 'factory_map.yaml'),
                                   os.path.join(share, 'config', 'planning.yaml'),
                                   os.path.join(share, 'config', 'zones.yaml'))
    with open(os.path.join(share, 'config', 'planning.yaml')) as f:
        settings = yaml.safe_load(f)['controller']
    result = run_mapless(grid, [], 'gap', settings, (0., 0., 1.57), (0.6, 4.5), False)
    assert result['outcome'] in ('reached', 'collision', 'timeout') and result['driven_m'] > 0.5
