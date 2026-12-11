"""factory_scenarios: the three scenarios of docs/phase2/rl-scenarios.md on the real factory map.

Every station-to-station trip (21) is driven with the kinematic robot of track_benchmark: the same
start, pose noise, speed and acceleration limits, lidar beams ray-cast on the map, the navigator's
front proximity stop and slow-down, and a 240 s limit per trip. No policy was trained on this map.

  S1 static     the factory as it is (planner-free trips match track_benchmark's exactly)
  S2 dynamic    the forklift and the two workers of Gazebo's obstacle_mover (config/obstacles.yaml)
                walk back and forth on their routes. As in Gazebo they stop while a robot is close
                to where they are going (give_way). They are seen by the lidar; touching one is a
                walker collision. The forklift is three 0.47 m circles along its 2.1 m length,
                a worker one 0.36 m circle (the Gazebo models' sizes).
  S3 emergency  S2, plus an emergency 2-6 s into the trip (as in the arenas): the robot is sent to
                another station first, then resumes its trip. Success = both, in order, within
                480 s. The emergency station is the first in a rotating order that is at least 3 m
                from the trip's goal and 2 m from its start.

Drivers:
  learned models  Double DQN / PPO from the seed study (results/phase2/seed_study/models), driven like the
                  navigator's planner-free modes (MaplessFollower), no route
  pure_pursuit,   A* route followed by the controller, with the navigator's dynamic replanning:
  pid             blocked 2 s by something in front -> plan again around the movers within 3 m
                  of the robot (inflated like walls), retry every 2 s if there is no way round

  python3 -m factory_bot.factory_scenarios --workers 4                # all seed models + classical
  python3 -m factory_bot.factory_scenarios --models ppo_c_s31 pure_pursuit --scenarios dynamic
  python3 -m factory_bot.factory_scenarios --summary                  # -> factory_scenarios.json
"""
import argparse
import itertools
import json
import math
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from factory_bot import navigation_env as env

OUT = Path(os.path.expanduser('~/factory_ws/results/phase2/factory_scenarios'))
MODELS = Path(os.path.expanduser('~/factory_ws/results/phase2/seed_study/models'))
SCENARIOS = ('static', 'dynamic', 'emergency')
CLASSICAL = ('pure_pursuit', 'pid')
# Rust is left out: its weights are identical to C's (seed_study --parity)
SEED_CONFIGS = tuple((a, b) for a in ('double_dqn', 'ppo') for b in ('sb3', 'c', 'sb3_tuned', 'c_tuned'))
SEEDS = (31, 32, 33, 34, 35)
SHAPES = {'forklift': ((-0.63, 0.47), (0.0, 0.47), (0.63, 0.47)), 'worker': ((0.0, 0.36),)}
WORLD_OFFSET = 1.0                     # map frame = Gazebo world minus (1, 1)
WAIT_BEFORE_REPLAN, RETRY_PERIOD, LIVE_RANGE = 2.0, 2.0, 3.0      # navigator defaults
DT = 0.05
GOLDEN, PLASTIC = 0.6180339887, 0.7548776662
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306}


class Movers:
    """The obstacle_mover's routes in the map frame, each started at its own phase for trip k."""

    def __init__(self, config, k, start_xy):
        from factory_bot.routes import Route
        from factory_bot.track_benchmark import BODY_RADIUS

        self.items = []
        for j, (name, m) in enumerate(sorted(config['movers'].items())):
            route = Route([(x - WORLD_OFFSET, y - WORLD_OFFSET) for x, y in m['route']], m['speed'])
            period = 2 * route.total / route.speed
            item = dict(route=route, progress=((k + 1) * GOLDEN + (j + 1) * PLASTIC) % 1 * period,
                        give_way=float(m.get('give_way', 1.0)),
                        shape=SHAPES['forklift' if name.startswith('forklift') else 'worker'])
            for _ in range(int(period)):              # never start on top of the robot
                if all(math.dist(c[:2], start_xy) > BODY_RADIUS + c[2] + 0.5 for c in self._circles(item)):
                    break
                item['progress'] += 1.0
            self.items.append(item)

    @staticmethod
    def _circles(item):
        x, y, yaw = item['route'].at(item['progress'])
        return [(x + o * math.cos(yaw), y + o * math.sin(yaw), r) for o, r in item['shape']]

    def circles(self):
        return np.array([c for item in self.items for c in self._circles(item)])

    def step(self, robot_xy, dt):
        for item in self.items:
            x, y, _ = item['route'].at(item['progress'] + dt)
            if math.dist((x, y), robot_xy) >= item['give_way']:      # else hold still, as in Gazebo
                item['progress'] += dt


def scan(grid, pose, circles):
    """track_benchmark.grid_beams plus the movers: the 24 beams from the map walls and the circles."""
    from factory_bot.track_benchmark import RAY_STEPS

    x, y, th = pose
    ox, oy = x + env.LASER_X * math.cos(th), y + env.LASER_X * math.sin(th)
    angles = th + env.RAY_ANGLES
    xs = ox + RAY_STEPS[:, None] * np.cos(angles)
    ys = oy + RAY_STEPS[:, None] * np.sin(angles)
    cols = np.floor((xs - grid.origin[0]) / grid.res).astype(int)
    rows = np.floor((ys - grid.origin[1]) / grid.res).astype(int)
    inside = (rows >= 0) & (rows < grid.height) & (cols >= 0) & (cols < grid.width)
    hit = ~inside
    hit[inside] = grid.occupied[rows[inside], cols[inside]]
    ranges = np.where(hit.any(axis=0), RAY_STEPS[hit.argmax(axis=0)], np.inf)
    if len(circles):
        cx, cy, r = circles[:, 0] - ox, circles[:, 1] - oy, circles[:, 2]
        b = np.cos(angles)[:, None] * cx + np.sin(angles)[:, None] * cy
        c = cx ** 2 + cy ** 2 - r ** 2
        disc = b ** 2 - c
        t = np.where(c < 0, 0.0, b - np.sqrt(np.maximum(disc, 0.0)))
        valid = (c < 0) | ((disc >= 0) & (t >= 0))
        ranges = np.minimum(ranges, np.where(valid, t, np.inf).min(axis=1))
    return env.beams_from_rays(ranges[None])[0]


def live_mask(grid, circles, xy):
    """Cells covered by the movers within LIVE_RANGE of the robot (what the live layer would hold)."""
    mask = np.zeros(grid.occupied.shape, dtype=bool)
    for cx, cy, r in circles:
        if math.dist((cx, cy), xy) > LIVE_RANGE:
            continue
        row, col = grid.world_to_cell(cx, cy)
        n = int(math.ceil(r / grid.res)) + 1
        r0, r1, c0, c1 = max(0, row - n), min(grid.height, row + n + 1), max(0, col - n), min(grid.width, col + n + 1)
        rr, cc = np.mgrid[r0:r1, c0:c1]
        wx, wy = grid.origin[0] + (cc + .5) * grid.res, grid.origin[1] + (rr + .5) * grid.res
        mask[r0:r1, c0:c1] |= np.hypot(wx - cx, wy - cy) <= r
    return mask


def emergency_for(stations, names, k, a, b):
    """(switch time s, emergency station) for trip k from a to b."""
    order = names[k % len(names):] + names[:k % len(names)]
    e = next(n for n in order if n not in (a, b) and math.dist(stations[n][:2], stations[b][:2]) >= 3.0
             and math.dist(stations[n][:2], stations[a][:2]) >= 2.0)
    switch = 2.0 + 4.0 * (((k + 1) * GOLDEN) % 1)
    return min(switch, 0.4 * math.dist(stations[a][:2], stations[b][:2]) / 0.25), e


class ModelPolicy:
    def __init__(self, model):
        self.model = model

    def act(self, obs):
        from factory_bot.navigation_policies import act
        return act(self.model, obs)


def load_driver(label, model_dir):
    """('policy', model) for a seed-study model label such as ppo_c_s32 or double_dqn_sb3_tuned_s31,
    ('classical', name) else."""
    if label in CLASSICAL:
        return 'classical', label
    from factory_bot.navigation_policies import load_model, load_native

    algorithm = 'double_dqn' if label.startswith('double_dqn') else 'ppo'
    backend = label[len(algorithm) + 1:].rsplit('_s', 1)[0]
    learner = backend.removesuffix('_tuned')
    path = Path(model_dir) / (label + ('.zip' if learner == 'sb3' else '.npz'))
    if not path.exists():
        raise FileNotFoundError(path)
    model = load_model(str(path), algorithm) if learner == 'sb3' else load_native(str(path), learner)
    return 'policy', model


class World:
    """The factory map, zones, stations, controller settings and mover routes."""

    def __init__(self):
        from factory_bot.planning_grid import PlanningGrid
        from factory_bot.show_grid import share_dir

        share = share_dir()
        planning = os.path.join(share, 'config', 'planning.yaml')
        zones_yaml = os.path.join(share, 'config', 'zones.yaml')
        self.grid = PlanningGrid.from_files(os.path.join(share, 'maps', 'factory_map.yaml'), planning, zones_yaml)
        with open(planning) as f:
            self.settings = (yaml.safe_load(f) or {}).get('controller', {})
        with open(os.path.join(share, 'config', 'stations.yaml')) as f:
            self.stations = {n: (s['x'], s['y'], s['yaw']) for n, s in yaml.safe_load(f)['stations'].items()}
        with open(zones_yaml) as f:
            self.zones = [((z['x_min'], z['x_max'], z['y_min'], z['y_max']), z['rule'])
                          for z in yaml.safe_load(f)['zones'].values() if z['rule'] in ('forbidden', 'authorized_only')]
        with open(os.path.join(share, 'config', 'obstacles.yaml')) as f:
            self.movers = yaml.safe_load(f)
        self.names = list(self.stations)
        self.trips = list(itertools.combinations(self.names, 2))

    def route(self, start_xy, goal_xy, allow, grid=None):
        from factory_bot.planners import path_to_world, plan

        result = plan(grid or self.grid, start_xy, goal_xy, 'astar', allow_restricted=allow)
        return path_to_world(self.grid, result.path) if result.success else None


def run_trip(world, kind, driver, k, scenario, noise=0.02):
    """One trip in one scenario -> a result row."""
    from factory_bot.controllers import make_follower
    from factory_bot.navigation_policies import MaplessFollower
    from factory_bot.track_benchmark import (BODY_RADIUS, FRONT, SLOW_DISTANCE, SLOW_SPEED, STOP_DISTANCE,
                                             TIMEOUT, body_gap, zone_cells)
    from factory_bot.track_sim import A_MAX, ALPHA_MAX, V_MAX, W_MAX, min_clearance

    grid, stations = world.grid, world.stations
    a, b = world.trips[k]
    emergency = scenario == 'emergency'
    switch_at, e = emergency_for(stations, world.names, k, a, b) if emergency else (None, None)
    allow = 'QC_LAB' in (a, b, e)
    path = world.route(stations[a][:2], stations[b][:2], allow)
    start, goal = (path[0][0], path[0][1], stations[a][2]), path[-1]
    goal_e = world.route(stations[a][:2], stations[e][:2], allow)[-1] if emergency else None
    rects = [rect for rect, rule in world.zones if rule == 'forbidden' or not allow]
    banned = zone_cells(grid, world.zones, allow)
    movers = Movers(world.movers, k, start[:2]) if scenario != 'static' else None

    if kind == 'policy':
        follower = MaplessFollower('gap', world.settings)
        follower.mode, follower.policy = 'model', ModelPolicy(driver)
        follower.set_goal(start, goal)
    else:
        follower = make_follower(driver, world.settings)
        follower.set_path(path)
    rng = np.random.default_rng(1)
    x, y, yaw = start
    v = w = 0.0
    traj, outcome, zone_s, target = [(x, y, yaw)], 'timeout', 0.0, goal
    switched = reached_e = False
    response_s = None
    need_plan, blocked_since, retry_at, replans = False, None, 0.0, 0
    lidar = beams = None
    limit_s = 2 * TIMEOUT if emergency else TIMEOUT

    def new_goal(now, xy_goal):
        nonlocal target, need_plan, blocked_since, retry_at
        target = xy_goal
        if kind == 'policy':
            follower.set_goal((x, y, yaw), xy_goal)
        else:
            need_plan, blocked_since, retry_at = True, None, now

    for step in range(int(limit_s / DT)):
        now = step * DT
        circles = movers.circles() if movers else np.zeros((0, 3))
        if emergency and not switched and now >= switch_at:
            switched = True
            new_goal(now, goal_e)
        seen = ((x + rng.normal(0, noise), y + rng.normal(0, noise), yaw + rng.normal(0, noise))
                if noise else (x, y, yaw))
        if step % 2 == 0:
            lidar = scan(grid, seen, circles)
            beams = np.minimum(lidar, env.zone_beams(seen, rects))
        front = float(lidar[FRONT].min())
        limit = None
        if front < SLOW_DISTANCE:
            limit = 0.08 + max(0., (front - STOP_DISTANCE) / (SLOW_DISTANCE - STOP_DISTANCE)) * (follower.speed - 0.08)
        row, col = grid.world_to_cell(x, y)
        if grid.in_bounds(row, col) and grid.slow[row, col]:
            limit = SLOW_SPEED if limit is None else min(limit, SLOW_SPEED)
        if kind == 'classical' and need_plan:
            v_cmd = w_cmd = 0.0
            done = False
            if now >= retry_at:
                new_path = world.route((x, y), target, allow, grid.with_blocked(live_mask(grid, circles, (x, y))))
                if new_path:
                    follower.set_path(new_path)
                    need_plan, replans = False, replans + 1
                else:
                    retry_at = now + RETRY_PERIOD
        elif kind == 'policy':
            v_cmd, w_cmd, done = follower.step(seen, beams, (v, w), now, limit)
        else:
            v_cmd, w_cmd, done = follower.step(seen, DT, limit)
        if done:
            if emergency and switched and not reached_e:
                reached_e, response_s = True, round(now - switch_at, 2)
                new_goal(now, goal)
                v_cmd = w_cmd = 0.0
            else:
                outcome = 'reached'
                break
        if v_cmd > 0. and front < STOP_DISTANCE:              # the navigator's proximity stop
            v_cmd = 0.
            if kind == 'classical' and not need_plan:
                blocked_since = now if blocked_since is None else blocked_since
                if now - blocked_since >= WAIT_BEFORE_REPLAN:
                    need_plan, retry_at, blocked_since = True, now, None
        else:
            blocked_since = None
        v += max(-A_MAX * DT, min(A_MAX * DT, v_cmd - v))
        w += max(-ALPHA_MAX * DT, min(ALPHA_MAX * DT, w_cmd - w))
        v, w = max(-V_MAX, min(V_MAX, v)), max(-W_MAX, min(W_MAX, w))
        x += v * math.cos(yaw) * DT
        y += v * math.sin(yaw) * DT
        yaw = math.atan2(math.sin(yaw + w * DT), math.cos(yaw + w * DT))
        traj.append((x, y, yaw))
        if movers:
            movers.step((x, y), DT)
        row, col = grid.world_to_cell(x, y)
        if grid.in_bounds(row, col) and banned[row, col]:
            zone_s += DT
        if body_gap(grid, x, y) < 0.:
            outcome = 'collision'
            break
        if movers and any(math.dist((x, y), c[:2]) < BODY_RADIUS + c[2] for c in movers.circles()):
            outcome = 'walker'
            break
    traj = np.array(traj)
    row = dict(trip=k, start=a, goal=b, scenario=scenario, outcome=outcome, reached=outcome == 'reached',
               time_s=round((len(traj) - 1) * DT, 2), zone_s=round(zone_s, 2),
               min_clearance_m=round(min_clearance(grid, traj), 3), replans=replans,
               driven_m=round(float(np.sum(np.hypot(*np.diff(traj[:, :2], axis=0).T))), 2))
    if emergency:
        row.update(emergency=e, switch_s=round(switch_at, 2), emergency_reached=reached_e, response_s=response_s)
    return row


def run_job(job):
    """All trips for one driver in one scenario; the result file marks it done."""
    out, model_dir, label, scenario = job
    path = Path(out) / 'runs' / f'{label}_{scenario}.json'
    if path.exists():
        return json.loads(path.read_text())
    start = time.perf_counter()
    world = World()
    kind, driver = load_driver(label, model_dir)
    rows = [run_trip(world, kind, driver, k, scenario) for k in range(len(world.trips))]
    record = dict(label=label, scenario=scenario, rows=rows, seconds=time.perf_counter() - start)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix('.partial')
    partial.write_text(json.dumps(record))
    os.replace(partial, path)
    reached = sum(r['reached'] for r in rows)
    print(f'{label} {scenario}: {reached}/{len(rows)} reached '
          f'({sum(r["outcome"] in ("collision", "walker") for r in rows)} collisions, {record["seconds"]:.0f} s)',
          flush=True)
    return record


def default_labels():
    return [f'{a}_{b}_s{s}' for a, b in SEED_CONFIGS for s in SEEDS] + list(CLASSICAL)


def summarise(out, configs=SEED_CONFIGS, seeds=SEEDS, extra=()):
    """Success % per configuration and scenario: mean over the seeds with a 95 % t interval."""
    runs = {}
    for f in (Path(out) / 'runs').glob('*.json'):
        r = json.loads(f.read_text())
        runs[(r['label'], r['scenario'])] = r['rows']
    groups = {f'{a}_{b}': [f'{a}_{b}_s{s}' for s in seeds] for a, b in configs}
    groups.update({name: [name] for name in CLASSICAL + tuple(extra)})
    summary = {}
    for group, labels in groups.items():
        summary[group] = {}
        for scenario in SCENARIOS:
            rows = [runs.get((label, scenario)) for label in labels]
            rows = [r for r in rows if r]
            if not rows:
                continue
            cell = {}
            for metric, test in (('success', lambda r: r['reached']),
                                 ('collision', lambda r: r['outcome'] in ('collision', 'walker')),
                                 ('walker', lambda r: r['outcome'] == 'walker'),
                                 ('timeout', lambda r: r['outcome'] == 'timeout'),
                                 ('emergency_reached', lambda r: r.get('emergency_reached', False))):
                values = [sum(map(test, rs)) / len(rs) for rs in rows]
                n = len(values)
                cell[metric] = dict(values=values, mean=statistics.mean(values),
                                    ci95=T95[n - 1] * statistics.stdev(values) / math.sqrt(n) if n > 1 else None)
            summary[group][scenario] = cell
        if not summary[group]:
            del summary[group]
    (Path(out) / 'factory_scenarios.json').write_text(json.dumps(summary, indent=1))
    print('success % on the 21 factory trips, mean over training seeds [95 % t interval]')
    for group, cells in summary.items():
        parts = []
        for scenario in SCENARIOS:
            if scenario in cells:
                m = cells[scenario]['success']
                ci = f'±{100 * m["ci95"]:4.1f}' if m['ci95'] is not None else '     '
                parts.append(f'{scenario} {100 * m["mean"]:5.1f} {ci}')
        print(f'  {group:22s} ' + '  '.join(parts))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', nargs='+', help='labels such as ppo_c_s32 or pure_pursuit (default: all)')
    ap.add_argument('--scenarios', nargs='+', choices=SCENARIOS, default=list(SCENARIOS))
    ap.add_argument('--model-dir', type=Path, default=MODELS)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', type=Path, default=OUT)
    ap.add_argument('--summary', action='store_true', help='only summarise the finished runs')
    a = ap.parse_args()
    if not a.summary:
        labels = a.models or default_labels()
        jobs = [(str(a.out), str(a.model_dir), label, s) for s in a.scenarios for label in labels]
        jobs.sort(key=lambda j: SCENARIOS.index(j[3]), reverse=True)    # longest (emergency) first
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            list(pool.map(run_job, jobs))
    summarise(a.out)


if __name__ == '__main__':
    main()
