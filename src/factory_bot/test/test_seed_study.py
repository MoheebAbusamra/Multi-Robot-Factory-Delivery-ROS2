"""The training-seed study's bookkeeping and statistics (factory_bot.seed_study)."""
import math

import numpy as np
import pytest

from factory_bot import seed_study as study


def fake_run(algorithm, backend, seed, reached):
    scenarios = {}
    for scenario, k in zip(study.SCENARIOS, reached):
        r = dict(episodes=100, reached=k, collisions=10, zone=0, timeouts=90 - k)
        if scenario == 'emergency':
            r['emergency_reached'] = k + 5
        scenarios[scenario] = r
    return dict(algorithm=algorithm, backend=backend, seed=seed, scenarios=scenarios)


def test_parse_job():
    assert study.parse_job('ppo:c:32') == ('ppo', 'c', 32)
    with pytest.raises(ValueError):
        study.parse_job('pso:c:32')


def test_paths_and_shipped_names(tmp_path):
    assert study.model_path(tmp_path, 'ppo', 'sb3', 33).name == 'ppo_sb3_s33.zip'
    assert study.model_path(tmp_path, 'double_dqn', 'rust', 32).name == 'double_dqn_rust_s32.npz'
    assert study.shipped_name('ppo', 'sb3') == 'ppo.zip'
    assert study.shipped_name('double_dqn', 'c') == 'double_dqn_c.npz'


def test_spread_matches_the_t_interval():
    mean, sd, half = study.spread([.5, .6, .7, .6, .6])
    assert mean == pytest.approx(.6)
    assert sd == pytest.approx(math.sqrt(.005))
    assert half == pytest.approx(2.776 * math.sqrt(.005) / math.sqrt(5))
    assert study.spread([.4])[1:] == (None, None)


def test_difference_of_independent_groups():
    diff, half = study.difference([.6, .62, .58], [.5, .52, .48])
    assert diff == pytest.approx(.1)
    assert half == pytest.approx(2.776 * math.sqrt(.0004 * (2 / 3)))


def test_summary_groups_seeds_and_compares_algorithms():
    runs = [fake_run('double_dqn', 'c', s, (60 + i, 50, 20)) for i, s in enumerate((31, 32, 33))]
    runs += [fake_run('ppo', 'c', s, (55 + i, 52, 25)) for i, s in enumerate((31, 32, 33))]
    runs += [fake_run('ppo', 'rust', 32, (56, 52, 25))]
    summary = study.summarise(runs)
    cell = summary['rates']['double_dqn']['c']
    assert cell['seeds'] == [31, 32, 33]
    assert cell['static']['success']['values'] == [.6, .61, .62]
    assert 'emergency_reached' in cell['emergency'] and 'emergency_reached' not in cell['static']
    d = summary['dqn_minus_ppo']['c']
    assert d['static']['dqn_minus_ppo'] == pytest.approx(.05)
    assert d['emergency']['dqn_minus_ppo'] == pytest.approx(-.05)
    assert 'rust' not in summary['dqn_minus_ppo']            # no Double DQN Rust run to compare with


def test_parity_compares_every_array(tmp_path):
    (tmp_path / 'models').mkdir()
    weights = dict(w1=np.arange(6.).reshape(2, 3), kind=np.array('ppo'))
    np.savez(study.model_path(tmp_path, 'ppo', 'c', 32), **weights)
    np.savez(study.model_path(tmp_path, 'ppo', 'rust', 32), **weights)
    assert study.parity(tmp_path, 'ppo', 32)
    np.savez(study.model_path(tmp_path, 'ppo', 'rust', 32), w1=weights['w1'] + 1e-9, kind=weights['kind'])
    assert not study.parity(tmp_path, 'ppo', 32)
