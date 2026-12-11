"""Training-seed study for the scenario comparison (docs/phase2/rl-scenarios.md).

One training run per configuration cannot separate the algorithm from training luck, so Double DQN
and PPO are trained with several seeds per backend, every model is tested once in S1-S3 (all 640
test episodes, per-episode outcomes kept), and the success rates are summarised across seeds.
Seed 31 is the set of policies shipped in config/; work already done is skipped, so a queue can be
restarted after an interruption.

  python3 -m factory_bot.seed_study --jobs double_dqn:sb3:32 ppo:c:33   # train if missing, then test
  python3 -m factory_bot.seed_study --parity 32      # are the C and Rust weights for seed 32 identical?
  python3 -m factory_bot.seed_study --summary        # -> <out>/seed_study.json and a printed table
"""
import argparse
import json
import math
import os
import shutil
import statistics
import time
from pathlib import Path

import numpy as np

from factory_bot import navigation_arenas as arenas
from factory_bot import navigation_env as env

SEEDS = (31, 32, 33, 34, 35)            # 31: the policies shipped in config/
SHIPPED_SEED = 31
ALGORITHMS = ('double_dqn', 'ppo')
BASES = ('sb3', 'c', 'rust')
BACKENDS = BASES + tuple(f'{b}_tuned' for b in BASES)   # *_tuned: trained with the PSO-tuned settings
SCENARIOS = ('static', 'dynamic', 'emergency')
OUT = Path(os.path.expanduser('~/factory_ws/results/phase2/seed_study'))
# two-sided 95 % Student t quantiles by degrees of freedom
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
       10: 2.228, 12: 2.179, 14: 2.145, 16: 2.120, 18: 2.101}


def name(algorithm, backend, seed):
    return f'{algorithm}_{backend}_s{seed}'


def model_path(out, algorithm, backend, seed):
    return Path(out) / 'models' / (name(algorithm, backend, seed) + ('.zip' if base(backend) == 'sb3' else '.npz'))


def base(backend):
    """The learner of a backend: sb3, c or rust."""
    return backend.removesuffix('_tuned')


def shipped_name(algorithm, backend):
    suffix = '_tuned' if backend.endswith('_tuned') else ''
    return f'{algorithm}{suffix}.zip' if base(backend) == 'sb3' else f'{algorithm}_{base(backend)}{suffix}.npz'


def parse_job(text):
    algorithm, backend, seed = text.split(':')
    if algorithm not in ALGORITHMS or backend not in BACKENDS:
        raise ValueError(f'bad job {text!r}: want algorithm:backend:seed, e.g. ppo:c:32 or double_dqn:rust_tuned:33')
    return algorithm, backend, int(seed)


def tuned_settings(algorithm, path=None):
    """The best settings tune_navigation found for this algorithm."""
    from factory_bot.tune_navigation import OUT as TUNING

    tuning = json.loads(Path(path or TUNING[algorithm] / 'tuning.json').read_text())
    if tuning.get('algorithm', 'ppo') != algorithm:
        raise ValueError(f'{path} tunes {tuning.get("algorithm", "ppo")}, not {algorithm}')
    return tuning['best']


def curve_path(out, algorithm, backend, seed):
    return model_path(out, algorithm, backend, seed).with_suffix('.curve.npy')


def untuned_curve(out, algorithm, seed, steps):
    """Training curve of the untuned C learner for a seed: trained again through the tuned entry
    point with the default settings, which must give the stored model's exact weights."""
    from factory_bot.native_navigation import train

    path = curve_path(out, algorithm, 'c', seed)
    if path.exists():
        return path
    network, _ = train(algorithm, steps, seed, 'c', settings={})
    stored = np.load(model_path(out, algorithm, 'c', seed))
    partial = path.with_name(path.stem + '.partial.npz')
    network.save(str(partial))
    again = np.load(partial)
    if not all(np.array_equal(stored[k], again[k]) for k in stored.files):
        raise RuntimeError(f'untuned {algorithm} seed {seed} retrained with different weights')
    os.remove(partial)
    np.save(path, network.curve)
    return path


def train_model(out, algorithm, backend, seed, steps):
    """The model file for this configuration, trained (or copied from config/ for the shipped
    seed) if it is not there yet. Training seconds go to a JSON file next to it."""
    path = model_path(out, algorithm, backend, seed)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(algorithm=algorithm, backend=backend, seed=seed, steps=steps, train_seconds=None)
    if backend.endswith('_tuned'):
        meta['settings'] = tuned_settings(algorithm)
        start = time.perf_counter()
        if base(backend) == 'sb3':
            from factory_bot.train_navigation import train

            model = train(algorithm, steps, seed, settings=meta['settings'])
        else:
            from factory_bot.native_navigation import train

            model, _ = train(algorithm, steps, seed, base(backend), settings=meta['settings'])
            np.save(curve_path(out, algorithm, backend, seed), model.curve)
        meta['train_seconds'] = time.perf_counter() - start
        partial = path.with_name(path.stem + '.partial' + path.suffix)
        model.save(str(partial))
        os.replace(partial, path)
    elif seed == SHIPPED_SEED:
        from factory_bot.navigation_policies import share_config

        shutil.copyfile(share_config(shipped_name(algorithm, backend)), path)
        meta['source'] = 'config/' + shipped_name(algorithm, backend)
    else:
        start = time.perf_counter()
        if backend == 'sb3':
            from factory_bot.train_navigation import train

            model = train(algorithm, steps, seed)
        else:
            from factory_bot.native_navigation import train

            model, _ = train(algorithm, steps, seed, backend)
        meta['train_seconds'] = time.perf_counter() - start
        partial = path.with_name(path.stem + '.partial' + path.suffix)
        model.save(str(partial))
        os.replace(partial, path)             # never leave a half-written model under the final name
    path.with_suffix('.json').write_text(json.dumps(meta, indent=1))
    return path


def load_policy(algorithm, backend, path):
    from factory_bot.navigation_policies import act, load_model, load_native

    model = load_model(str(path), algorithm) if base(backend) == 'sb3' else load_native(str(path), base(backend))
    return lambda obs: act(model, obs)


def test_model(out, algorithm, backend, seed, seeds=arenas.TEST_SEEDS, per_arena=arenas.PAIRS):
    """Every scenario once on the test arenas; the result file is the record that it is done."""
    run = Path(out) / 'runs' / (name(algorithm, backend, seed) + '.json')
    if run.exists():
        return json.loads(run.read_text())
    path = model_path(out, algorithm, backend, seed)
    policy = load_policy(algorithm, backend, path)
    record = json.loads(path.with_suffix('.json').read_text())
    record['scenarios'] = {}
    for scenario in SCENARIOS:
        start = time.perf_counter()
        r = env.evaluate(policy, seeds, per_arena, record=True, scenario=scenario)
        del r['tracks'], r['episodes_list']
        r['seconds'] = time.perf_counter() - start
        record['scenarios'][scenario] = r
    run.parent.mkdir(parents=True, exist_ok=True)
    partial = run.with_suffix('.partial')
    partial.write_text(json.dumps(record))
    os.replace(partial, run)
    return record


def parity(out, algorithm, seed, tuned=False):
    """True when the C and Rust learners produced identical weights for this seed."""
    c, rust = (np.load(model_path(out, algorithm, b + ('_tuned' if tuned else ''), seed)) for b in ('c', 'rust'))
    return sorted(c.files) == sorted(rust.files) and all(np.array_equal(c[k], rust[k]) for k in c.files)


def spread(values):
    """Mean, sample standard deviation and the half-width of the 95 % t interval of the mean."""
    n = len(values)
    mean = statistics.fmean(values)
    if n < 2:
        return mean, None, None
    sd = statistics.stdev(values)
    return mean, sd, T95.get(n - 1, 1.96) * sd / math.sqrt(n)


def difference(a, b):
    """Mean of a minus mean of b with the half-width of its 95 % pooled two-sample t interval
    (training runs with different seeds are independent)."""
    if len(a) < 2 or len(b) < 2:
        return statistics.fmean(a) - statistics.fmean(b), None
    df = len(a) + len(b) - 2
    pooled = ((len(a) - 1) * statistics.variance(a) + (len(b) - 1) * statistics.variance(b)) / df
    half = T95.get(df, 1.96) * math.sqrt(pooled * (1 / len(a) + 1 / len(b)))
    return statistics.fmean(a) - statistics.fmean(b), half


RATES = {
    'success': lambda r: r['reached'] / r['episodes'],
    'collision': lambda r: (r['collisions'] + r['zone']) / r['episodes'],
    'timeout': lambda r: r['timeouts'] / r['episodes'],
    'emergency_reached': lambda r: r['emergency_reached'] / r['episodes'] if 'emergency_reached' in r else None,
}


def summarise(runs):
    """runs: the test_model records. Per algorithm, backend and scenario: every rate's per-seed
    values, mean, sd and 95 % interval; per backend and scenario: Double DQN minus PPO."""
    groups = {}
    for run in runs:
        groups.setdefault((run['algorithm'], run['backend']), []).append(run)
    table = {}
    for (algorithm, backend), members in sorted(groups.items()):
        members.sort(key=lambda r: r['seed'])
        cell = table.setdefault(algorithm, {}).setdefault(backend, {'seeds': [r['seed'] for r in members]})
        for scenario in SCENARIOS:
            rates = {}
            for rate, get in RATES.items():
                values = [get(r['scenarios'][scenario]) for r in members]
                if values[0] is None:
                    continue
                mean, sd, half = spread(values)
                rates[rate] = dict(values=values, mean=mean, sd=sd, ci95=half)
            cell[scenario] = rates
    comparison = {}
    for backend in BACKENDS:
        if not all(backend in table.get(a, {}) for a in ALGORITHMS):
            continue
        for scenario in SCENARIOS:
            dqn = table['double_dqn'][backend][scenario]['success']['values']
            ppo = table['ppo'][backend][scenario]['success']['values']
            diff, half = difference(dqn, ppo)
            comparison.setdefault(backend, {})[scenario] = dict(dqn_minus_ppo=diff, ci95=half,
                                                                 n=[len(dqn), len(ppo)])
    tuning = {}
    for algorithm in ALGORITHMS:
        for b in BASES:
            if not all(k in table.get(algorithm, {}) for k in (b, f'{b}_tuned')):
                continue
            for scenario in SCENARIOS:
                for rate in ('success', 'collision', 'timeout'):
                    tuned = table[algorithm][f'{b}_tuned'][scenario][rate]['values']
                    untuned = table[algorithm][b][scenario][rate]['values']
                    diff, half = difference(tuned, untuned)
                    tuning.setdefault(algorithm, {}).setdefault(b, {}).setdefault(scenario, {})[rate] = dict(
                        tuned_minus_untuned=diff, ci95=half, n=[len(tuned), len(untuned)])
    return dict(rates=table, dqn_minus_ppo=comparison, tuned_minus_untuned=tuning)


def print_summary(summary):
    print('success % on the test arenas, mean over training seeds [95 % t interval] (n seeds)')
    for algorithm, backends in summary['rates'].items():
        for backend, cell in backends.items():
            text = []
            for scenario in SCENARIOS:
                s = cell[scenario]['success']
                half = f"±{100 * s['ci95']:.1f}" if s['ci95'] is not None else ''
                text.append(f"{scenario} {100 * s['mean']:5.1f}{half:>6s}")
            print(f"  {algorithm:10s} {backend:10s} (n={len(cell['seeds'])})  " + '  '.join(text))
    print('Double DQN minus PPO, success points [95 % interval]')
    for backend, scenarios in summary['dqn_minus_ppo'].items():
        text = []
        for scenario, d in scenarios.items():
            half = f"±{100 * d['ci95']:.1f}" if d['ci95'] is not None else ''
            text.append(f"{scenario} {100 * d['dqn_minus_ppo']:+5.1f}{half:>6s}")
        print(f'  {backend:10s} ' + '  '.join(text))
    for algorithm, bases in summary.get('tuned_minus_untuned', {}).items():
        for b, scenarios in bases.items():
            print(f'{algorithm} {b}, tuned minus untuned, points [95 % interval]')
            for rate in ('success', 'collision', 'timeout'):
                text = []
                for scenario, d in scenarios.items():
                    d = d[rate]
                    half = f"±{100 * d['ci95']:.1f}" if d['ci95'] is not None else ''
                    text.append(f"{scenario} {100 * d['tuned_minus_untuned']:+5.1f}{half:>6s}")
                print(f'  {rate:9s} ' + '  '.join(text))


def main():
    from factory_bot.train_navigation import STEPS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--jobs', nargs='*', default=[], help='algorithm:backend:seed, run in order')
    ap.add_argument('--parity', type=int, nargs='*', default=[],
                    help='seeds to compare C and Rust weights for (untuned and tuned)')
    ap.add_argument('--curves', nargs='*', default=[], metavar='ALGORITHM:SEED',
                    help='untuned C models retrained for their training curve (weights checked), e.g. ppo:31')
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--steps', type=int, default=STEPS)
    ap.add_argument('--out', type=Path, default=OUT)
    args = ap.parse_args()
    import torch

    torch.set_num_threads(1)      # the VM freezes when runs use every core
    for job in args.jobs:
        algorithm, backend, seed = parse_job(job)
        start = time.perf_counter()
        train_model(args.out, algorithm, backend, seed, args.steps)
        record = test_model(args.out, algorithm, backend, seed)
        line = '  '.join(f"{s} {r['reached']}/{r['episodes']}" for s, r in record['scenarios'].items())
        print(f'{job}: {line}  ({time.perf_counter() - start:.0f} s)', flush=True)
    for text in args.curves:
        algorithm, seed = text.split(':')
        if algorithm not in ALGORITHMS:
            ap.error(f'bad --curves {text!r}: want algorithm:seed, e.g. ppo:31')
        path = untuned_curve(args.out, algorithm, int(seed), args.steps)
        print(f'untuned {algorithm} seed {seed} curve: {path} (weights identical)', flush=True)
    for seed in args.parity:
        same = {a + suffix: parity(args.out, a, seed, bool(suffix)) for a in ALGORITHMS for suffix in ('', '_tuned')
                if all(model_path(args.out, a, b + suffix, seed).exists() for b in ('c', 'rust'))}
        (args.out / f'parity_s{seed}.json').write_text(json.dumps(same))
        print(f'seed {seed}: C and Rust weights identical: {same}')
    if args.summary:
        runs = [json.loads(p.read_text()) for p in sorted((args.out / 'runs').glob('*.json'))]
        summary = summarise(runs)
        (args.out / 'seed_study.json').write_text(json.dumps(summary, indent=1))
        print_summary(summary)
        print(f"\nresults: {args.out / 'seed_study.json'}")


if __name__ == '__main__':
    main()
