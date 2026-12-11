"""Particle swarm tuning of three settings of Double DQN or PPO (docs/phase2/rl-scenarios.md, Tuning).

The swarm searches, for PPO, the Adam learning rate, the clip range and the entropy coefficient; for
Double DQN, the Adam learning rate, the exploration fraction (the share of training over which
epsilon falls from 1 to 0.05) and the target-network update interval. Settings that span decades
are searched on a log10 scale. Every candidate is trained by the C learner with the full budget
(3 M transitions) and two training seeds kept for tuning only (41, 42; the final comparison uses
31-35), then scored on the validation arenas 500-509 only: the mean success over S1, S2 and S3 and
over both seeds, 640 episodes per scenario. The test arenas are not used, so tuned and untuned
models can be compared fairly on test afterwards (seed_study, backends *_tuned).

The settings have Stable-Baselines3's names and meanings, so the tuned settings also train the
Python (SB3) and Rust learners. Particle 0 starts at the default settings, so the first iteration
also scores the untuned learner on the same validation episodes and seeds. All evaluations of an
iteration run in parallel. Every finished evaluation is stored, so an interrupted run resumes
where it stopped.

  python3 -m factory_bot.tune_navigation --algorithm ppo          # -> ~/factory_ws/results/phase2/tuning/
  python3 -m factory_bot.tune_navigation --algorithm double_dqn   # -> ~/factory_ws/results/phase2/tuning_double_dqn/
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

RESULTS = Path(os.path.expanduser('~/factory_ws/results/phase2'))
OUT = {'ppo': RESULTS / 'tuning', 'double_dqn': RESULTS / 'tuning_double_dqn'}
# (name, low, high, searched in log10)
SPACES = {
    'ppo': (('learning_rate', -4.0, -3.0, True), ('clip_range', 0.1, 0.35, False), ('ent_coef', -4.0, -1.5, True)),
    'double_dqn': (('learning_rate', -4.0, -3.0, True), ('exploration_fraction', 0.1, 0.9, False),
                   ('target_update_interval', math.log10(250), math.log10(8000), True)),
}
INTEGER = {'target_update_interval'}               # transitions; rounded to a whole number
SHORT = {'learning_rate': 'lr', 'clip_range': 'clip', 'ent_coef': 'ent', 'exploration_fraction': 'expl',
         'target_update_interval': 'target'}
TUNING_SEEDS = (41, 42)
SCENARIOS = ('static', 'dynamic', 'emergency')
STEPS = 3_000_000
INERTIA, COGNITIVE, SOCIAL = 0.7, 1.5, 1.5       # standard global-best PSO coefficients
MAX_SPEED = 0.25                                  # share of each range a particle may move per iteration


def bounds(algorithm):
    space = SPACES[algorithm]
    return np.array([s[1] for s in space]), np.array([s[2] for s in space])


def settings(algorithm, position):
    """Search-space position -> settings for native_navigation.train(settings=...)."""
    out = {}
    for (name, _, _, log), x in zip(SPACES[algorithm], position):
        value = float(10 ** x if log else x)
        out[name] = int(round(value)) if name in INTEGER else value
    return out


def position(algorithm, values):
    return np.array([math.log10(values[name]) if log else values[name] for name, _, _, log in SPACES[algorithm]])


def key(algorithm, values):
    """File name of an evaluation, e.g. lr0.0003_clip0.2_ent0.005."""
    return '_'.join(f'{SHORT[name]}{values[name]:.4g}' for name, *_ in SPACES[algorithm])


def evaluate_one(job):
    """Train one candidate with one seed and score it on validation; cached on disk."""
    out, algorithm, values, seed, steps = job
    path = Path(out) / 'evals' / f'{key(algorithm, values)}_s{seed}.json'
    if path.exists():
        return json.loads(path.read_text())
    from factory_bot import navigation_arenas as arenas
    from factory_bot import navigation_env as env
    from factory_bot.native_navigation import train
    from factory_bot.navigation_policies import act

    start = time.perf_counter()
    network, train_seconds = train(algorithm, steps, seed, 'c', settings=values)
    record = dict(algorithm=algorithm, settings=values, seed=seed, steps=steps, train_seconds=train_seconds,
                  success={}, curve=network.curve.tolist())
    for scenario in SCENARIOS:
        r = env.evaluate(lambda obs: act(network, obs), arenas.VALIDATION_SEEDS, arenas.PAIRS, scenario=scenario)
        record['success'][scenario] = r['reached'] / r['episodes']
    record['score'] = float(np.mean(list(record['success'].values())))
    record['seconds'] = time.perf_counter() - start
    path.parent.mkdir(parents=True, exist_ok=True)
    network.save(str(path.with_suffix('.npz')))
    partial = path.with_suffix('.partial')
    partial.write_text(json.dumps(record))
    os.replace(partial, path)
    return record


def score_swarm(pool, out, algorithm, positions, steps):
    """Mean validation success of each particle over the tuning seeds, all runs in parallel."""
    candidates = [settings(algorithm, p) for p in positions]
    jobs = [(str(out), algorithm, values, seed, steps) for values in candidates for seed in TUNING_SEEDS]
    records = list(pool.map(evaluate_one, jobs))
    per = len(TUNING_SEEDS)
    return np.array([np.mean([r['score'] for r in records[i * per:(i + 1) * per]]) for i in range(len(candidates))])


def run(algorithm, out, particles, iterations, workers, steps, seed=7):
    from factory_bot.native_navigation import DEFAULTS

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    low, high = bounds(algorithm)
    x = rng.uniform(low, high, (particles, len(low)))
    x[0] = position(algorithm, DEFAULTS[algorithm])     # the untuned learner is particle 0
    v = rng.uniform(-1, 1, x.shape) * MAX_SPEED * (high - low) / 2
    best_x, best_f = x.copy(), np.full(particles, -np.inf)
    history = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for iteration in range(iterations):
            f = score_swarm(pool, out, algorithm, x, steps)
            better = f > best_f
            best_x[better], best_f[better] = x[better], f[better]
            g = best_x[best_f.argmax()]
            history.append(dict(iteration=iteration, settings=[settings(algorithm, p) for p in x], scores=f.tolist(),
                                best=settings(algorithm, g), best_score=float(best_f.max())))
            print(f'iteration {iteration}: best {best_f.max():.4f} {key(algorithm, settings(algorithm, g))}  '
                  f'swarm mean {f.mean():.4f}', flush=True)
            r1, r2 = rng.random(x.shape), rng.random(x.shape)
            v = INERTIA * v + COGNITIVE * r1 * (best_x - x) + SOCIAL * r2 * (g - x)
            v = np.clip(v, -MAX_SPEED * (high - low), MAX_SPEED * (high - low))
            x = np.clip(x + v, low, high)
    default = history[0]['scores'][0]
    summary = dict(algorithm=algorithm, space=[list(s) for s in SPACES[algorithm]], tuning_seeds=TUNING_SEEDS,
                   steps=steps, particles=particles, iterations=iterations, default=DEFAULTS[algorithm],
                   default_score=default, best=settings(algorithm, g), best_score=float(best_f.max()),
                   history=history)
    (out / 'tuning.json').write_text(json.dumps(summary, indent=1))
    print(f'untuned validation success {default:.4f}; tuned {best_f.max():.4f} with {settings(algorithm, g)}')
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--algorithm', choices=tuple(SPACES), default='ppo')
    ap.add_argument('--particles', type=int, default=8)
    ap.add_argument('--iterations', type=int, default=6)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--steps', type=int, default=STEPS)
    ap.add_argument('--out', type=Path, help='default: ~/factory_ws/results/phase2/tuning (PPO) or tuning_double_dqn')
    a = ap.parse_args()
    run(a.algorithm, a.out or OUT[a.algorithm], a.particles, a.iterations, a.workers, a.steps)


if __name__ == '__main__':
    main()
