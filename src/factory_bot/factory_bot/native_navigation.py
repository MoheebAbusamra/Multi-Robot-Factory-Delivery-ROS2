"""NumPy buffers for the native planner-free navigation libraries: the arena simulator, policy
networks, the particle swarm and the learners.

Two libraries export the same C ABI: factory_navigation_c (C) and factory_navigation_rust (Rust).
Every class and function takes backend='c' or backend='rust'. Arenas come from
navigation_arenas.packed(), so all three backends simulate exactly the same worlds."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import time

import numpy as np

from factory_bot import navigation_arenas as arenas
from factory_bot.navigation_env import DQN_ACTIONS, OBS_SIZE

NAMES = ('w1', 'b1', 'w2', 'b2', 'w3', 'b3')
RELU, TANH = 0, 1
HIDDEN = 64
FLOATS = ct.POINTER(ct.c_float)
DOUBLES = ct.POINTER(ct.c_double)
INTS = ct.POINTER(ct.c_int32)


class Network(ct.Structure):
    _fields_ = [('outputs', ct.c_int), ('activation', ct.c_int)] + [(name, FLOATS) for name in NAMES]


class Random(ct.Structure):
    _fields_ = [('s', ct.c_uint64 * 2)]


class Arenas(ct.Structure):
    _fields_ = [('count', ct.c_int), ('segments', DOUBLES), ('kinds', INTS), ('segment_count', INTS),
                ('circles', DOUBLES), ('circle_count', INTS), ('movers', DOUBLES), ('mover_count', INTS),
                ('pairs', DOUBLES)]


class Episode(ct.Structure):
    _fields_ = [('arena', ct.c_int), ('steps', ct.c_int)] + \
        [(name, ct.c_double) for name in ('x', 'y', 'theta', 'v', 'w', 'gx', 'gy')] + \
        [('phase', ct.c_double * arenas.MAX_MOVERS)]


class Outcome(ct.Structure):
    _fields_ = [(name, ct.c_int) for name in ('reached', 'collision', 'zone', 'terminated', 'truncated')]


BACKENDS = {'c': 'factory_navigation_c', 'rust': 'factory_navigation_rust'}


@lru_cache(maxsize=2)
def library(backend='c'):
    from ament_index_python.packages import get_package_prefix

    package = BACKENDS[backend]
    lib = ct.CDLL(str(Path(get_package_prefix(package)) / 'lib' / f'lib{package}.so'))
    arena_p, episode_p = ct.POINTER(Arenas), ct.POINTER(Episode)
    signatures = {
        'nav_parameter_count': (ct.c_int, [ct.c_int]),
        'nav_forward': (None, [ct.POINTER(Network), FLOATS, ct.c_int, FLOATS]),
        'nav_random_seed': (None, [ct.POINTER(Random), ct.c_uint64]),
        'nav_random_uniform': (ct.c_double, [ct.POINTER(Random)]),
        'nav_beam_scale': (ct.c_double, []),
        'nav_scale_action': (None, [ct.c_double] * 5 + [DOUBLES, DOUBLES]),
        'nav_episode_reset': (None, [arena_p, episode_p, ct.POINTER(Random)]),
        'nav_episode_place': (None, [arena_p, episode_p, ct.c_int, ct.c_int, ct.c_double, DOUBLES]),
        'nav_observation': (None, [arena_p, episode_p, FLOATS]),
        'nav_step': (ct.c_double, [arena_p, episode_p, ct.c_double, ct.c_double, ct.POINTER(Outcome)]),
        'nav_pso_cost': (ct.c_double, [FLOATS, ct.c_double, ct.c_double]),
        'nav_pso': (None, [ct.POINTER(Random), FLOATS, DOUBLES]),
        'nav_train_double_dqn': (ct.c_int, [arena_p, ct.c_long, ct.c_uint64, FLOATS]),
        'nav_train_ppo': (ct.c_int, [arena_p, ct.c_long, ct.c_uint64, FLOATS, FLOATS, FLOATS]),
    }
    tuned = {'nav_train_ppo_tuned': (ct.c_int, [arena_p, ct.c_long, ct.c_uint64] + [ct.c_double] * 3
                                     + [FLOATS] * 3 + [DOUBLES]),
             'nav_train_double_dqn_tuned': (ct.c_int, [arena_p, ct.c_long, ct.c_uint64, ct.c_double, ct.c_double,
                                                       ct.c_int, FLOATS, DOUBLES])}
    signatures.update({name: sig for name, sig in tuned.items() if hasattr(lib, name)})
    for name, (result, args) in signatures.items():
        fn = getattr(lib, name)
        fn.restype = result
        fn.argtypes = args
    return lib


# The settings PSO tunes (tune_navigation), with the course defaults; the names are Stable-Baselines3's, so
# the same dict trains the Python, C and Rust learners.
PPO_DEFAULTS = dict(learning_rate=3e-4, clip_range=0.2, ent_coef=0.005)
DQN_DEFAULTS = dict(learning_rate=3e-4, exploration_fraction=0.7, target_update_interval=1000)
DEFAULTS = {'ppo': PPO_DEFAULTS, 'double_dqn': DQN_DEFAULTS}


class ArenaData:
    """Packed arenas as a C struct; keeps the NumPy arrays alive."""

    def __init__(self, seeds, scenario='mixed'):
        packed = arenas.packed(tuple(seeds), scenario)
        self.arrays = {k: np.ascontiguousarray(v, dtype=np.int32 if v.dtype.kind == 'i' else np.float64)
                       for k, v in packed.items() if k not in ('seeds', 'size')}
        a = self.arrays
        self.struct = Arenas(len(seeds), a['segments'].ctypes.data_as(DOUBLES), a['kinds'].ctypes.data_as(INTS),
                             a['segment_count'].ctypes.data_as(INTS), a['circles'].ctypes.data_as(DOUBLES),
                             a['circle_count'].ctypes.data_as(INTS), a['movers'].ctypes.data_as(DOUBLES),
                             a['mover_count'].ctypes.data_as(INTS), a['pairs'].ctypes.data_as(DOUBLES))


@lru_cache(maxsize=8)
def arena_data(seeds, scenario='mixed'):
    return ArenaData(seeds, scenario)


def shapes(outputs):
    return (OBS_SIZE, HIDDEN), (HIDDEN,), (HIDDEN, HIDDEN), (HIDDEN,), (HIDDEN, outputs), (outputs,)


def unpack(packed, outputs):
    """Split a packed parameter buffer into NumPy arrays w1..b3 (w[in][out])."""
    out, start = {}, 0
    for name, shape in zip(NAMES, shapes(outputs)):
        size = int(np.prod(shape))
        out[name] = packed[start:start + size].reshape(shape).copy()
        start += size
    return out


class NativeNetwork:
    """A 29-64-64-n policy network evaluated in C or Rust. kind 'double_dqn': six Q-values, act()
    takes the best course action; kind 'ppo': two action means, act() clips them to [-1, 1]
    (PPO's deterministic action). log_std and the critic are kept for completeness."""

    def __init__(self, arrays, activation, kind, log_std=None, critic=None, backend='c'):
        self.backend, self.kind = backend, kind
        outputs = len(DQN_ACTIONS) if kind == 'double_dqn' else 2
        self.arrays = {name: np.ascontiguousarray(arrays[name], dtype=np.float32) for name in NAMES}
        if any(self.arrays[n].shape != s or not np.isfinite(self.arrays[n]).all()
               for n, s in zip(NAMES, shapes(outputs))):
            raise ValueError('Invalid native navigation network')
        self.outputs_count, self.activation = outputs, int(activation)
        self.log_std = None if log_std is None else np.asarray(log_std, dtype=np.float32)
        self.critic = critic
        self.struct = Network(outputs, self.activation, *(self.arrays[name].ctypes.data_as(FLOATS) for name in NAMES))

    def outputs(self, obs):
        x = np.ascontiguousarray(np.asarray(obs, dtype=np.float32).reshape(-1, OBS_SIZE))
        out = np.empty((len(x), self.outputs_count), dtype=np.float32)
        library(self.backend).nav_forward(ct.byref(self.struct), x.ctypes.data_as(FLOATS), len(x),
                                          out.ctypes.data_as(FLOATS))
        return out

    def act(self, obs):
        out = self.outputs(obs)
        if self.kind == 'double_dqn':
            return DQN_ACTIONS[out.argmax(axis=1)]
        return np.clip(out.astype(float), -1., 1.)

    def save(self, path):
        extra = {'c_' + name: array for name, array in (self.critic or {}).items()}
        if self.log_std is not None:
            extra['log_std'] = self.log_std
        np.savez(path, **self.arrays, **extra, activation=self.activation, kind=self.kind)

    @classmethod
    def load(cls, path, backend='c'):
        with np.load(path, allow_pickle=False) as data:
            critic = {name: data['c_' + name] for name in NAMES if 'c_' + name in data}
            return cls({name: data[name] for name in NAMES}, int(data['activation']), str(data['kind']),
                       data['log_std'] if 'log_std' in data else None, critic or None, backend)

    @classmethod
    def from_sb3(cls, model, backend='c'):
        """The same weights as a Stable-Baselines3 DQN or PPO model, for checking a backend's
        network evaluation against SB3."""
        import torch
        from stable_baselines3 import DQN

        if isinstance(model, DQN):
            layers = [m for m in model.policy.q_net.q_net if isinstance(m, torch.nn.Linear)]
            activation, kind, log_std = RELU, 'double_dqn', None
        else:
            layers = [m for m in model.policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)]
            layers.append(model.policy.action_net)
            activation = TANH if model.policy.activation_fn is torch.nn.Tanh else RELU
            kind, log_std = 'ppo', model.policy.log_std.detach().cpu().numpy()
        arrays = {}
        for k, layer in enumerate(layers, start=1):
            arrays[f'w{k}'] = layer.weight.detach().cpu().numpy().T
            arrays[f'b{k}'] = layer.bias.detach().cpu().numpy()
        return cls(arrays, activation, kind, log_std, backend=backend)


class NativeSwarm:
    """The per-cycle particle swarm in C or Rust, with its own repeatable random stream."""

    def __init__(self, seed=13, backend='c'):
        self.backend = backend
        self.random = Random()
        library(backend).nav_random_seed(ct.byref(self.random), seed)

    def act(self, obs):
        rows = np.ascontiguousarray(np.asarray(obs, dtype=np.float32).reshape(-1, OBS_SIZE))
        out = np.empty((len(rows), 2))
        lib = library(self.backend)
        for i in range(len(rows)):
            action = np.empty(2)
            lib.nav_pso(ct.byref(self.random), rows[i].ctypes.data_as(FLOATS), action.ctypes.data_as(DOUBLES))
            out[i] = action
        return out

    def cost(self, obs, actions):
        row = np.ascontiguousarray(np.asarray(obs, dtype=np.float32).reshape(OBS_SIZE))
        lib = library(self.backend)
        return np.array([lib.nav_pso_cost(row.ctypes.data_as(FLOATS), float(a), float(b))
                         for a, b in np.asarray(actions, dtype=float).reshape(-1, 2)])


def episode_step(seeds, arena, pose, goal, velocity, phases, steps, action, backend='c'):
    """One step of the native simulator from a given state, for checking it against Python:
    (observation before, observation after, reward, outcome dict, state after)."""
    lib, data = library(backend), arena_data(tuple(seeds))
    e = Episode(int(arena), int(steps), *pose, *velocity, *goal, (ct.c_double * arenas.MAX_MOVERS)(*phases))
    before, after = np.empty(OBS_SIZE, dtype=np.float32), np.empty(OBS_SIZE, dtype=np.float32)
    lib.nav_observation(ct.byref(data.struct), ct.byref(e), before.ctypes.data_as(FLOATS))
    outcome = Outcome()
    reward = lib.nav_step(ct.byref(data.struct), ct.byref(e), float(action[0]), float(action[1]), ct.byref(outcome))
    lib.nav_observation(ct.byref(data.struct), ct.byref(e), after.ctypes.data_as(FLOATS))
    flags = {name: bool(getattr(outcome, name)) for name, _ in Outcome._fields_}
    state = dict(pose=(e.x, e.y, e.theta), velocity=(e.v, e.w), phases=tuple(e.phase), steps=e.steps)
    return before, after, reward, flags, state


def train(algorithm, steps, seed, backend='c', scenario='mixed', settings=None):
    """Train 'double_dqn' or 'ppo' in C or Rust on the training arenas ('mixed' grammar, or the
    'static' / 'dynamic' scenario arenas). Returns (NativeNetwork, seconds). The native simulators
    have no goal switches, so 'emergency' training is Python-only. settings: optional dict overriding
    DEFAULTS[algorithm] (PPO: learning_rate, clip_range, ent_coef; Double DQN: learning_rate,
    exploration_fraction, target_update_interval); None trains with the defaults. With settings
    given (even {}), the network also gets .curve: one row per 2048 transitions with the success
    share and mean return of the episodes that ended in them."""
    if scenario == 'emergency':
        raise ValueError('the native simulators have no S3 goal switches; train emergency in Python')
    if algorithm not in DEFAULTS:
        raise ValueError(f'unknown algorithm {algorithm!r}')
    if settings is not None and set(settings) - set(DEFAULTS[algorithm]):
        raise ValueError(f'unknown {algorithm} settings {sorted(set(settings) - set(DEFAULTS[algorithm]))}')
    lib, data = library(backend), arena_data(arenas.TRAIN_SEEDS, scenario)
    if settings is not None and not hasattr(lib, f'nav_train_{algorithm}_tuned'):
        raise ValueError(f'the {backend} library has no tuned {algorithm} learner')
    s = {**DEFAULTS[algorithm], **(settings or {})}
    start = time.perf_counter()
    curve = None
    if algorithm == 'double_dqn':
        q = np.empty(lib.nav_parameter_count(len(DQN_ACTIONS)), dtype=np.float32)
        if settings is None:
            status = lib.nav_train_double_dqn(ct.byref(data.struct), steps, seed, q.ctypes.data_as(FLOATS))
        else:
            curve = np.full((-(-(-(-steps // 16)) // 128), 2), np.nan)
            status = lib.nav_train_double_dqn_tuned(ct.byref(data.struct), steps, seed, float(s['learning_rate']),
                                                    float(s['exploration_fraction']),
                                                    int(s['target_update_interval']), q.ctypes.data_as(FLOATS),
                                                    curve.ctypes.data_as(DOUBLES))
        network = NativeNetwork(unpack(q, len(DQN_ACTIONS)), RELU, 'double_dqn', backend=backend)
    else:
        actor = np.empty(lib.nav_parameter_count(2), dtype=np.float32)
        log_std = np.empty(2, dtype=np.float32)
        critic = np.empty(lib.nav_parameter_count(1), dtype=np.float32)
        buffers = (actor.ctypes.data_as(FLOATS), log_std.ctypes.data_as(FLOATS), critic.ctypes.data_as(FLOATS))
        if settings is None:
            status = lib.nav_train_ppo(ct.byref(data.struct), steps, seed, *buffers)
        else:
            curve = np.full((-(-steps // 2048), 2), np.nan)
            status = lib.nav_train_ppo_tuned(ct.byref(data.struct), steps, seed, float(s['learning_rate']),
                                             float(s['clip_range']), float(s['ent_coef']), *buffers,
                                             curve.ctypes.data_as(DOUBLES))
        network = NativeNetwork(unpack(actor, 2), TANH, 'ppo', log_std, unpack(critic, 1), backend)
    network.curve = curve
    if status != 0:
        raise MemoryError('The native navigation learner ran out of memory')
    return network, time.perf_counter() - start
