"""benchmark_navigation: the planner-free Double DQN, PPO and PSO in Python (Stable-Baselines3,
pyswarms), C (factory_navigation_c) and Rust (factory_navigation_rust).

  ros2 run factory_bot benchmark_navigation            # checks, decision timing, held-out scores
  ros2 run factory_bot benchmark_navigation --train    # also time every learner (training throughput)
  ros2 run factory_bot benchmark_navigation --hybrid   # only the Lab 9 experiment -> <out>/hybrid.json

It checks that the native simulators, networks and swarm cost reproduce the Python ones, times one
decision of every mode, and scores every policy on the held-out arenas: validation layouts
500-509 (used while choosing settings) and test layouts 1000-1009 (never used for choices).
Results are written to <out>/backends.json.
"""
import argparse
import json
import os
import statistics
import time

import numpy as np

from factory_bot import native_navigation as native
from factory_bot import navigation_arenas as arenas
from factory_bot import navigation_env as env
from factory_bot.navigation_hybrid import COURSE_RULE, GapFollow, HybridSwitch
from factory_bot.navigation_policies import (LEARNED_MODES, POLICIES, act, load_model, load_native, outputs,
                                             share_config, swarm_cost)

NATIVE = ('c', 'rust')
FAMILIES = (('double_dqn', 'double_dqn_c', 'double_dqn_rust'), ('ppo', 'ppo_c', 'ppo_rust'),
            ('pso', 'pso_c', 'pso_rust'))
LEARNED = ('double_dqn', 'ppo')


def sample_states(count, seed=0):
    """Simulator states reached by random driving in the validation arenas."""
    rng = np.random.default_rng(seed)
    sim = env.ArenaEpisodes(1, seed, arenas.VALIDATION_SEEDS)
    for _ in range(count):
        a, k = int(rng.integers(len(arenas.VALIDATION_SEEDS))), int(rng.integers(arenas.PAIRS))
        sim.place(0, a, k, rng.uniform(-np.pi, np.pi), list(rng.uniform(0, 2, 2)))
        for _ in range(int(rng.integers(0, 60))):
            sim.step(rng.uniform(-1, 1, (1, 2)))
        yield sim, a


def environment_check(backend, steps=3000, seed=0):
    """The same state and action through the Python and a native simulator."""
    rng = np.random.default_rng(seed + 1)
    worst, flags = 0., True
    for sim, a in sample_states(steps, seed):
        action = rng.uniform(-1.2, 1.2, 2)
        state = (a, tuple(sim.pose[0]), tuple(sim.goal[0]), tuple(sim.velocity[0]), tuple(sim.phase[0]),
                 int(sim.steps[0]))
        before = sim.observation()[0]
        after, reward, terminated, truncated, info = sim.step(action[None])
        n_before, n_after, n_reward, n_flags, _ = native.episode_step(arenas.VALIDATION_SEEDS, *state, action, backend)
        flags &= (n_flags['terminated'], n_flags['truncated'], n_flags['collision'], n_flags['zone']) == \
            (bool(terminated[0]), bool(truncated[0]), bool(info['collision'][0]), bool(info['zone'][0]))
        worst = max(worst, float(np.abs(n_before - before).max()), float(np.abs(n_after - after[0]).max()),
                    abs(n_reward - float(reward[0])))
    return {'steps': steps, 'worst_difference': worst, 'flags_identical': bool(flags)}


def network_check(states):
    """The SB3 models' own weights evaluated natively against SB3."""
    rows = {}
    for name in LEARNED:
        model = load_model(str(share_config(f'{name}.zip')), name)
        reference, reference_act = outputs(model, states), act(model, states)
        for backend in NATIVE:
            net = native.NativeNetwork.from_sb3(model, backend)
            rows[f'{name}_{backend}'] = {'max_difference': float(np.abs(net.outputs(states) - reference).max()),
                                         'max_action_difference': float(np.abs(net.act(states) - reference_act).max())}
    return rows


def swarm_check(states, count=40):
    actions = np.random.default_rng(3).uniform(-1.1, 1.1, (count, 2))
    rows = {}
    for backend in NATIVE:
        swarm = native.NativeSwarm(1, backend)
        rows[backend] = max(float(np.abs(swarm.cost(s, actions) - swarm_cost(actions, s[None])).max()) for s in states)
    rows['rust_search_equals_c'] = bool(np.array_equal(native.NativeSwarm(13, 'c').act(states),
                                                       native.NativeSwarm(13, 'rust').act(states)))
    return rows


def decision_times(states, cycles=1000):
    """Microseconds for one act() on one observation, as the navigator calls it every 0.1 s."""
    rows = {}
    for family in FAMILIES:
        for mode in family:
            policy = POLICIES[mode]()
            for k in range(20):                                      # warm up
                policy.act(states[k % len(states)])
            times = []
            for k in range(cycles):
                obs = states[k % len(states)]
                start = time.perf_counter_ns()
                policy.act(obs)
                times.append((time.perf_counter_ns() - start) / 1000.)
            times.sort()
            rows[mode] = {'median_us': statistics.median(times), 'p95_us': times[int(.95 * len(times))]}
    return rows


def held_out(policy):
    return {'validation': env.evaluate(policy, arenas.VALIDATION_SEEDS),
            'test': env.evaluate(policy, arenas.TEST_SEEDS)}


def scores():
    rows = {}
    for name in LEARNED:
        models = {'python': load_model(str(share_config(f'{name}.zip')), name)}
        for backend in NATIVE:
            models[backend] = load_native(str(share_config(f'{name}_{backend}.npz')), backend)
        rows[name] = {key: held_out(lambda obs, m=model: act(m, obs)) for key, model in models.items()}
        rows[name]['rust_weights_equal_c'] = all(np.array_equal(models['c'].arrays[k], models['rust'].arrays[k])
                                                 for k in native.NAMES)
    rows['pso'] = {key: held_out(POLICIES[mode]().act) for key, mode in
                   (('python', 'pso'), ('c', 'pso_c'), ('rust', 'pso_rust'))}
    return rows


def training_times(steps, seed=31):
    from factory_bot.train_navigation import train

    rows = {}
    for name in LEARNED:
        start = time.perf_counter()
        train(name, steps, seed)
        rows[name] = {'steps': steps, 'python_s': time.perf_counter() - start}
        for backend in NATIVE:
            rows[name][f'{backend}_s'] = native.train(name, steps, seed, backend)[1]
    return rows


def hybrid_experiment(noise=.04, delay=2):
    """Lab 9: gap following alone, each of the nine policies alone, and the hybrid of the two (gap
    following, the policy when stuck) on the held-out arenas; then Lab 9's disturbed run on the
    validation arenas: Gaussian noise on every observation number and the observation `delay`
    decisions late (the course: 0.04 and 3 steps of 0.05 s; 2 decisions of 0.1 s is the nearest
    delay at least as long). Every policy sees the same noise (seed 1)."""
    disturbed = lambda policy: env.evaluate(policy, arenas.VALIDATION_SEEDS, noise=noise, delay=delay, seed=1)  # noqa: E731
    gap = GapFollow()
    rows = {'gap': {**held_out(gap.act), 'disturbed': disturbed(gap.act)}}
    print(f"{'mode':16s} {'':5s} {'alone':>12s} {'course rule':>12s} {'with risk':>12s} {'hand-overs':>11s} "
          f"{'learned':>8s}   (reached/collisions/timeouts of 200; hand-overs, learned: with risk)")
    print(f"{'gap':16s} {'valid':5s} {fmt(rows['gap']['validation']):>12s}")
    print(f"{'':16s} {'test':5s} {fmt(rows['gap']['test']):>12s}")
    print(f"{'':16s} {'noisy':5s} {fmt(rows['gap']['disturbed']):>12s}", flush=True)
    for mode in LEARNED_MODES:
        policy = POLICIES[mode]()
        alone = {**held_out(policy.act), 'disturbed': disturbed(policy.act)}
        hybrids = {}
        for key, config in (('hybrid_course', COURSE_RULE), ('hybrid', None)):   # None: with the risk rule
            hybrids[key] = {'validation': env.evaluate(HybridSwitch(gap, policy, config), arenas.VALIDATION_SEEDS),
                            'test': env.evaluate(HybridSwitch(gap, policy, config), arenas.TEST_SEEDS),
                            'disturbed': disturbed(HybridSwitch(gap, policy, config))}
        rows[mode] = {'alone': alone, **hybrids}
        for split, label in (('validation', 'valid'), ('test', 'test'), ('disturbed', 'noisy')):
            c, h = hybrids['hybrid_course'][split], hybrids['hybrid'][split]
            print(f"{mode if split == 'validation' else '':16s} {label:5s} {fmt(alone[split]):>12s} "
                  f"{fmt(c):>12s} {fmt(h):>12s} {h['handovers']:11d} {h['learned_fraction']:8.1%}", flush=True)
    return rows


def fmt(r):
    return f"{r['reached']}/{r['collisions'] + r['zone']}/{r['timeouts']}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train', action='store_true', help='also time every learner')
    ap.add_argument('--train-steps', type=int, default=200_000, help='transitions per timed training run')
    ap.add_argument('--hybrid', action='store_true', help='only the Lab 9 hybrid experiment (hybrid.json)')
    ap.add_argument('--out', default=os.path.expanduser('~/factory_ws/results/navigation_comparison'))
    args = ap.parse_args()
    if args.hybrid:
        rows = hybrid_experiment()
        os.makedirs(args.out, exist_ok=True)
        path = os.path.join(args.out, 'hybrid.json')
        with open(path, 'w') as f:
            json.dump(rows, f, indent=2)
        print(f'\nresults: {path}')
        return
    states = np.concatenate([sim.observation() for sim, _ in sample_states(300, seed=9)])

    environments = {backend: environment_check(backend) for backend in NATIVE}
    for backend, row in environments.items():
        print(f"{backend:4s} simulator: {row['steps']} random steps, flags identical {row['flags_identical']}, "
              f"worst difference {row['worst_difference']:.1e}")
    networks = network_check(states)
    for key, row in networks.items():
        print(f"{key:16s} SB3 weights: max |native - SB3| {row['max_difference']:.1e}, "
              f"actions within {row['max_action_difference']:.1e}")
    swarm = swarm_check(states[:60])
    print(f"swarm cost: max |native - Python| C {swarm['c']:.1e}, Rust {swarm['rust']:.1e}; "
          f"Rust search = C: {swarm['rust_search_equals_c']}")

    timing = decision_times(states)
    print(f"\n{'mode':12s} {'Python us':>12s} {'C us':>11s} {'Rust us':>11s}   (median per decision, p95)")
    for python, c, rust in FAMILIES:
        cell = lambda mode: f"{timing[mode]['median_us']:6.1f} ({timing[mode]['p95_us']:.0f})"   # noqa: E731
        print(f"{python:12s} {cell(python):>12s} {cell(c):>11s} {cell(rust):>11s}")

    results = scores()
    print(f"\n{'policy':11s} {'':6s} {'Python':>12s} {'C':>12s} {'Rust':>12s}   (reached/collisions/timeouts of 200)")
    for name, row in results.items():
        for split in ('validation', 'test'):
            print(f"{name if split == 'validation' else '':11s} {split[:5]:6s} "
                  + ' '.join(f"{fmt(row[key][split]):>12s}" for key in ('python', 'c', 'rust')))
        if 'rust_weights_equal_c' in row:
            print(f"{'':11s} Rust weights = C: {row['rust_weights_equal_c']}")

    training = training_times(args.train_steps) if args.train else None
    if training:
        for name, row in training.items():
            print(f"{name:11s} training {row['steps']} steps: Python {row['python_s']:.1f} s, "
                  f"C {row['c_s']:.1f} s, Rust {row['rust_s']:.1f} s")

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, 'backends.json')
    with open(path, 'w') as f:
        json.dump({'environment': environments, 'networks': networks, 'swarm': swarm, 'decision_times': timing,
                   'scores': results, 'training': training}, f, indent=2)
    print(f'\nresults: {path}')


if __name__ == '__main__':
    main()
