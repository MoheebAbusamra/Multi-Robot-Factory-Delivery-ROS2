"""Scenarios S1-S3 of docs/phase2/rl-scenarios.md: the arenas, the emergency schedule and the goal switch."""
import hashlib
import math

import numpy as np
import pytest

from factory_bot import navigation_arenas as arenas
from factory_bot import navigation_env as env

SPLITS = (arenas.VALIDATION_SEEDS, arenas.TEST_SEEDS)
HALL_KEYS = ('segments', 'kinds', 'segment_count', 'circles', 'circle_count', 'size')


def fingerprint(packed):
    h = hashlib.md5()
    for key in sorted(packed):
        h.update(np.ascontiguousarray(packed[key]).tobytes())
    return h.hexdigest()


def seek(obs):
    """Turn towards the goal and drive when facing it."""
    obs = np.asarray(obs).reshape(-1, env.OBS_SIZE)
    bearing = np.arctan2(obs[:, env.N_BEAMS + 1], obs[:, env.N_BEAMS + 2])
    return np.stack((np.where(np.abs(bearing) < .5, 1., 0.), np.clip(1.5 * bearing, -1., 1.)), axis=1)


def test_training_grammar_arenas_unchanged():
    # recorded before the scenarios were added: every earlier result used exactly these arenas
    assert fingerprint(arenas.packed(arenas.VALIDATION_SEEDS)) == 'ae444b7159a23f020403cdbd22c85183'
    assert fingerprint(arenas.packed(arenas.TEST_SEEDS)) == '1115edea0c4edf0e9ec52805f1b79699'
    assert fingerprint(arenas.packed(arenas.TEST_SEEDS, 'mixed')) == '1115edea0c4edf0e9ec52805f1b79699'


@pytest.mark.parametrize('seeds', SPLITS)
def test_scenario_halls_are_the_training_halls(seeds):
    mixed, dynamic = arenas.packed(seeds), arenas.packed(seeds, 'dynamic')
    for key in HALL_KEYS:
        assert np.array_equal(mixed[key], dynamic[key]), key


@pytest.mark.parametrize('seeds', SPLITS)
def test_static_is_dynamic_without_walkers(seeds):
    static, dynamic = arenas.packed(seeds, 'static'), arenas.packed(seeds, 'dynamic')
    for key in HALL_KEYS + ('pairs', 'seeds'):
        assert np.array_equal(static[key], dynamic[key]), key
    assert (static['mover_count'] == 0).all() and not static['movers'].any()
    assert (dynamic['mover_count'] >= 1).all()
    assert (dynamic['mover_count'] == 2).sum() >= len(seeds) - 1
    assert arenas.packed(seeds, 'emergency') is arenas.packed(seeds, 'dynamic')


def test_unknown_scenario_is_refused():
    with pytest.raises(ValueError):
        arenas.packed(arenas.TEST_SEEDS, 'night_shift')


@pytest.mark.parametrize('seeds', SPLITS)
def test_emergency_schedule_follows_the_protocol(seeds):
    episodes = env.evaluation_episodes(seeds, arenas.PAIRS)
    schedule = env.emergency_schedule(seeds, episodes)
    assert schedule == env.emergency_schedule(seeds, episodes)          # fixed: the same for every policy
    pairs = arenas.packed(seeds, 'emergency')['pairs']
    for (a, k, _, _), (switch_step, (ex, ey)) in zip(episodes, schedule):
        sx, sy, gx, gy = pairs[a, k]
        seconds = switch_step * env.CONTROL_PERIOD
        assert .1 <= seconds <= 6. + 1e-9
        # the routine goal cannot be reached before the switch, even at full cruise speed
        assert seconds * env.FLEET_SPEED <= .4 * math.hypot(gx - sx, gy - sy) + 1e-9
        assert math.hypot(ex - gx, ey - gy) >= 3. and math.hypot(ex - sx, ey - sy) >= 2.
        assert any(np.allclose((ex, ey), goal) for goal in pairs[a, :, 2:4])


def test_switch_reaches_emergency_then_resumes_routine():
    sim = env.ArenaEpisodes(1, 0, arenas.VALIDATION_SEEDS, 'static')
    sim.place(0, 0, 1, 0., [0., 0.])
    sx, sy = sim.pose[0, :2]
    routine = sim.goal[0].copy()
    sim.set_emergency(0, 0, (sx + .05, sy))
    assert sim.max_steps[0] == env.EMERGENCY_MAX_STEPS
    _, reward, terminated, _, info = sim.step(np.zeros((1, 2)))
    assert info['switched'][0] and info['emergency_reached'][0]
    assert not info['reached'][0] and not terminated[0]
    assert reward[0] > 50.                                   # +60 for the emergency, the episode goes on
    assert np.allclose(sim.goal[0], routine) and sim.leg[0] == 2
    sim.pose[0] = routine[0] - .05, routine[1], 0.
    _, _, terminated, _, info = sim.step(np.zeros((1, 2)))
    assert info['reached'][0] and terminated[0]
    sim.place(0, 0, 1, 0., [0., 0.])
    assert sim.max_steps[0] == env.MAX_STEPS and sim.switch_step[0] == -1


def test_switch_gives_no_progress_jump():
    sim = env.ArenaEpisodes(1, 0, arenas.VALIDATION_SEEDS, 'static')
    sim.place(0, 0, 1, 0., [0., 0.])
    gx, gy = sim.goal[0]
    sim.set_emergency(0, 0, (gx + 3., gy))                    # far away; progress is measured to it
    _, reward, _, _, info = sim.step(np.zeros((1, 2)))
    assert info['switched'][0]
    assert -.1 < reward[0] <= -.01


def test_walker_contact_is_a_walker_collision():
    sim = env.ArenaEpisodes(1, 0, arenas.VALIDATION_SEEDS, 'dynamic')
    sim.place(0, 0, 0, 0., [.5, .5])
    movers = sim.arenas['movers'][0]
    mx, my = env.mover_positions(movers, sim.phase[0])
    sim.pose[0] = mx[0], my[0], 0.
    _, _, terminated, _, info = sim.step(np.zeros((1, 2)))
    assert terminated[0] and info['collision'][0] and info['walker'][0] and not info['zone'][0]


class GoalAware:
    """seek() as a policy object that counts the goal changes it is told about."""

    def __init__(self):
        self.changes = 0

    def __call__(self, obs):
        return seek(obs)

    def new_goal(self, rows):
        self.changes += int(np.count_nonzero(rows))


def test_evaluate_emergency_counts():
    policy = GoalAware()
    r = env.evaluate(policy, arenas.VALIDATION_SEEDS[:3], 6, record=True, scenario='emergency')
    assert r['episodes'] == 18
    assert r['reached'] <= r['emergency_reached'] <= r['switched'] <= r['episodes']
    assert r['reached'] + r['collisions'] + r['zone'] + r['timeouts'] == r['episodes']
    assert policy.changes == r['switched'] + r['emergency_reached']
    # per-episode outcomes for paired tests: a mission success always passed the emergency goal
    assert len(r['outcomes']) == len(r['emergency_reached_list']) == 18
    assert sum(r['emergency_reached_list']) == r['emergency_reached']
    assert all(e for o, e in zip(r['outcomes'], r['emergency_reached_list']) if o == 'reached')
    if r['emergency_reached']:
        assert r['mean_response_s'] > 0.


def test_hybrid_runs_the_emergency_scenario():
    from factory_bot.navigation_hybrid import GapFollow, HybridSwitch

    switch = HybridSwitch(GapFollow(), GapFollow())
    r = env.evaluate(switch, arenas.VALIDATION_SEEDS[:2], 4, scenario='emergency')
    assert r['episodes'] == 8 and 'handovers' in r
    switch.handovers[:] = 3
    switch.new_goal(np.array([True] + [False] * 7))
    assert switch.handovers[0] == 0 and (switch.handovers[1:] == 3).all()


def test_static_scenario_has_no_walkers():
    r = env.evaluate(seek, arenas.VALIDATION_SEEDS[:3], 6, scenario='static')
    assert r['walker_collisions'] == 0 and r['walker_near'] == 0
    assert 'emergency_reached' not in r


def test_gym_env_accepts_a_scenario():
    environment = env.make_env_class()(scenario='emergency')
    obs, _ = environment.reset(seed=3)
    assert obs.shape == (env.OBS_SIZE,)
    for _ in range(5):
        obs, reward, terminated, truncated, info = environment.step(np.array([.5, 0.], dtype=np.float32))
        assert set(info) >= {'reached', 'collision', 'zone', 'walker', 'switched', 'emergency_reached'}
        if terminated or truncated:
            break


def test_native_training_refuses_goal_switches():
    from factory_bot import native_navigation as native

    with pytest.raises(ValueError):
        native.train('ppo', 10_000, 1, 'c', scenario='emergency')
