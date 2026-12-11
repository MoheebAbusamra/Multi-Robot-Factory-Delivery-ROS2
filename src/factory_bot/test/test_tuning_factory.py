"""PSO tuning of Double DQN and PPO (tune_navigation, native_navigation.train(settings=...)), the
tuned learners in every language, and the factory scenarios (factory_scenarios)."""
import math

import numpy as np
import pytest

from factory_bot import factory_scenarios as fs
from factory_bot import tune_navigation as tune


@pytest.mark.parametrize('algorithm', ['ppo', 'double_dqn'])
def test_search_space_round_trip(algorithm):
    from factory_bot.native_navigation import DEFAULTS

    defaults = DEFAULTS[algorithm]
    p = tune.position(algorithm, defaults)
    back = tune.settings(algorithm, p)
    assert all(math.isclose(back[k], defaults[k]) for k in defaults)
    low, high = tune.bounds(algorithm)
    assert np.all(low <= p) and np.all(p <= high)          # the default settings lie inside the space
    assert tune.key(algorithm, defaults) == {'ppo': 'lr0.0003_clip0.2_ent0.005',
                                             'double_dqn': 'lr0.0003_expl0.7_target1000'}[algorithm]
    assert all(isinstance(tune.settings('double_dqn', x)['target_update_interval'], int) for x in (low, high))


# Double DQN learns only after 5000 transitions, so it needs a longer run to show a difference.
@pytest.mark.parametrize('algorithm, steps, rows, change', [
    ('ppo', 4096, 2, dict(learning_rate=1e-3)),
    ('double_dqn', 12000, 6, dict(exploration_fraction=.3, target_update_interval=500))])
@pytest.mark.parametrize('backend', ['c', 'rust'])
def test_tuned_entry_point_defaults_are_bit_identical(algorithm, steps, rows, change, backend):
    from factory_bot.native_navigation import train

    a, _ = train(algorithm, steps, 3, backend)
    b, _ = train(algorithm, steps, 3, backend, settings={})
    c, _ = train(algorithm, steps, 3, backend, settings=change)
    assert a.curve is None and b.curve.shape == (rows, 2) and np.all(b.curve[:, 0] <= 1)
    assert all(np.array_equal(a.arrays[k], b.arrays[k]) for k in a.arrays)
    assert not all(np.array_equal(a.arrays[k], c.arrays[k]) for k in a.arrays)


@pytest.mark.parametrize('algorithm', ['ppo', 'double_dqn'])
def test_tuned_c_and_rust_learners_agree(algorithm):
    from factory_bot.native_navigation import train

    change = {'ppo': dict(learning_rate=1e-3, clip_range=.3, ent_coef=.01),
              'double_dqn': dict(learning_rate=5e-4, exploration_fraction=.3, target_update_interval=500)}[algorithm]
    c, _ = train(algorithm, 12000, 5, 'c', settings=change)
    rust, _ = train(algorithm, 12000, 5, 'rust', settings=change)
    assert all(np.array_equal(c.arrays[k], rust.arrays[k]) for k in c.arrays)
    assert np.array_equal(c.curve, rust.curve, equal_nan=True)


@pytest.mark.parametrize('algorithm, settings', [('ppo', dict(gamma=.9)), ('double_dqn', dict(clip_range=.2)),
                                                 ('pso', {})])
def test_unknown_settings_rejected(algorithm, settings):
    from factory_bot.native_navigation import train
    from factory_bot.train_navigation import build

    with pytest.raises(ValueError):
        train(algorithm, 1000, 1, 'c', settings=settings)
    with pytest.raises(ValueError):
        build(algorithm, None, 1, settings)


def test_sb3_learners_take_the_tuned_settings():
    from stable_baselines3.common.env_util import make_vec_env

    from factory_bot.navigation_env import make_env_class
    from factory_bot.train_navigation import build

    # one environment: SB3 divides target_update_interval by the number of environments, as C does
    dqn_env = make_vec_env(make_env_class(), n_envs=1, seed=1, env_kwargs=dict(discrete=True))
    dqn = build('double_dqn', dqn_env, 1, dict(learning_rate=5e-4, exploration_fraction=.3,
                                               target_update_interval=500))
    assert (dqn.learning_rate, dqn.exploration_fraction, dqn.target_update_interval) == (5e-4, .3, 500)
    ppo_env = make_vec_env(make_env_class(), n_envs=2, seed=1, env_kwargs=dict(discrete=False))
    ppo = build('ppo', ppo_env, 1, dict(ent_coef=.02))
    assert (ppo.learning_rate, ppo.ent_coef) == (3e-4, .02) and ppo.clip_range(1.) == .2


def test_seed_study_names_for_tuned_backends():
    from factory_bot import seed_study as ss

    assert ss.parse_job('double_dqn:rust_tuned:33') == ('double_dqn', 'rust_tuned', 33)
    assert ss.model_path('/o', 'ppo', 'sb3_tuned', 31).name == 'ppo_sb3_tuned_s31.zip'
    assert ss.model_path('/o', 'ppo', 'c_tuned', 31).name == 'ppo_c_tuned_s31.npz'
    names = {b: ss.shipped_name('double_dqn', b) for b in ss.BACKENDS}
    assert names == {'sb3': 'double_dqn.zip', 'c': 'double_dqn_c.npz', 'rust': 'double_dqn_rust.npz',
                     'sb3_tuned': 'double_dqn_tuned.zip', 'c_tuned': 'double_dqn_c_tuned.npz',
                     'rust_tuned': 'double_dqn_rust_tuned.npz'}
    from factory_bot.navigation_policies import POLICIES

    for b in ss.BACKENDS:        # each shipped seed-31 model is the checkpoint of a navigator mode
        mode = 'double_dqn' + ('' if b.startswith('sb3') else '_' + b.removesuffix('_tuned')) \
            + ('_tuned' if b.endswith('_tuned') else '')
        assert POLICIES[mode].checkpoint == names[b]


@pytest.fixture(scope='module')
def world():
    return fs.World()


def test_scan_without_movers_matches_track_benchmark(world):
    from factory_bot.track_benchmark import grid_beams

    for name, (x, y, yaw) in world.stations.items():
        assert np.array_equal(fs.scan(world.grid, (x, y, yaw), np.zeros((0, 3))), grid_beams(world.grid, (x, y, yaw)))


def test_scan_sees_a_mover_in_front(world):
    x, y, yaw = 7.0, 6.0, 0.0
    free = fs.scan(world.grid, (x, y, yaw), np.zeros((0, 3)))
    seen = fs.scan(world.grid, (x, y, yaw), np.array([[x + 1.0, y, 0.36]]))
    front = 12                                              # beam sector straight ahead
    assert seen[front] < free[front] and abs(seen[front] - (1.0 - 0.36 - 0.10)) < 0.05


def test_movers_give_way_and_start_clear(world):
    movers = fs.Movers(world.movers, 0, (0.0, 0.0))
    first = movers.circles().copy()
    movers.step((50.0, 50.0), 1.0)                          # no robot near: all move
    assert not np.allclose(first, movers.circles())
    for item in movers.items:                               # a robot right where one is going: it waits
        before = item['progress']
        x, y, _ = item['route'].at(before + 1.0)
        movers.step((x, y), 1.0)
        assert item['progress'] == before


def test_emergency_schedule(world):
    for k, (a, b) in enumerate(world.trips):
        switch, e = fs.emergency_for(world.stations, world.names, k, a, b)
        assert e not in (a, b) and 0 < switch <= 6.0
        assert math.dist(world.stations[e][:2], world.stations[b][:2]) >= 3.0
        assert math.dist(world.stations[e][:2], world.stations[a][:2]) >= 2.0


def test_classical_trip_with_movers_and_emergency(world):
    row = fs.run_trip(world, 'classical', 'pure_pursuit', 0, 'dynamic')
    assert row['outcome'] in ('reached', 'walker', 'collision', 'timeout') and row['time_s'] > 0
    emergency = fs.run_trip(world, 'classical', 'pure_pursuit', 0, 'emergency')
    assert emergency['emergency'] not in (row['start'], row['goal']) and emergency['replans'] >= 1
