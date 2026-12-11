"""Train and evaluate the planner-free navigation policies.

Double DQN is Stable-Baselines3's DQN with the Double DQN target and the course's six discrete
actions; PPO is SB3's PPO with continuous (forward, turn) actions. Both learn in the random
factory-like training arenas (layouts 0-99) with the course's observation and dense progress
reward, using the course's Lab 7 / Lab 8 settings, and are scored on held-out layouts:
validation 500-509 while choosing settings, test 1000-1009 once they are frozen.

  ros2 run factory_bot train_navigation --algorithm ppo --output /tmp/ppo.zip
  ros2 run factory_bot train_navigation --algorithm double_dqn --backend c --output /tmp/dqn_c.npz
  ros2 run factory_bot train_navigation --algorithm ppo --backend rust --output /tmp/ppo_rust_tuned.npz \
      --tuned ~/factory_ws/results/tuning/tuning.json        # the PSO-tuned settings (tune_navigation)
"""
import argparse
from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.env_util import make_vec_env
from torch.nn import functional as F

from factory_bot import navigation_arenas as arenas
from factory_bot.navigation_env import evaluate, make_env_class
from factory_bot.navigation_policies import act

ENVS = 16             # parallel episodes (the course's PPO rollout: 4 x 512 = 16 x 128 transitions)
STEPS = 3_000_000     # default training budget in transitions (1M left PPO at 105, 3M reached 153 of 200)


class DoubleDQN(DQN):
    """SB3's DQN with the Double DQN target (van Hasselt et al., 2016; course Lab 7 td_targets):
    the online network picks the next action and the target network scores it. Apart from those
    two lines this is SB3's DQN.train(); replay, exploration, target updates and optimisation all
    come from SB3."""

    def train(self, gradient_steps, batch_size=100):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        losses = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma
            with th.no_grad():
                next_actions = self.q_net(replay_data.next_observations).argmax(dim=1, keepdim=True)
                next_q_values = th.gather(self.q_net_target(replay_data.next_observations), 1, next_actions)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values
            current_q_values = th.gather(self.q_net(replay_data.observations), 1, replay_data.actions.long())
            loss = F.smooth_l1_loss(current_q_values, target_q_values)
            losses.append(loss.item())
            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))


def build(algorithm, env, seed, settings=None):
    """The SB3 model for 'double_dqn' or 'ppo': two hidden layers of 64 units, course settings.
    settings: optional overrides of the settings tuned by PSO (native_navigation.DEFAULTS; for
    Double DQN learning_rate, exploration_fraction, target_update_interval; for PPO learning_rate,
    clip_range, ent_coef), the same names and meanings as in the C and Rust learners."""
    from factory_bot.native_navigation import DEFAULTS

    if algorithm not in DEFAULTS:
        raise ValueError(f'unknown algorithm {algorithm!r}')
    if set(settings or {}) - set(DEFAULTS[algorithm]):
        raise ValueError(f'unknown {algorithm} settings {sorted(set(settings) - set(DEFAULTS[algorithm]))}')
    tuned = {**DEFAULTS[algorithm], **(settings or {})}
    common = dict(gamma=.99, seed=seed, device='cpu', verbose=0)
    if algorithm == 'double_dqn':
        # Course Lab 7: Adam 3e-4, batch 64, Huber loss, epsilon 1 -> 0.05 over 70 % of training,
        # 16 sampled transitions per collected one (64 every 4 steps), target copied every 1000 steps.
        return DoubleDQN('MlpPolicy', env, learning_rate=tuned['learning_rate'], buffer_size=200_000,
                         learning_starts=5_000, batch_size=64, train_freq=1, gradient_steps=ENVS // 4,
                         target_update_interval=int(tuned['target_update_interval']),
                         exploration_fraction=tuned['exploration_fraction'], exploration_initial_eps=1.,
                         exploration_final_eps=.05, policy_kwargs=dict(net_arch=[64, 64]), **common)
    # Course Lab 8 (teaching/train_policy.py): 2048-transition rollouts, minibatch 256, GAE 0.95,
    # clip 0.2, entropy 0.005, Adam 3e-4, 10 epochs (SB3's default).
    return PPO('MlpPolicy', env, learning_rate=tuned['learning_rate'], n_steps=2048 // ENVS, batch_size=256,
               n_epochs=10, gae_lambda=.95, clip_range=tuned['clip_range'], ent_coef=tuned['ent_coef'],
               policy_kwargs=dict(net_arch=[64, 64]), **common)


def train(algorithm, steps, seed, scenario='mixed', settings=None):
    """Train on ENVS parallel training-arena episodes for `steps` transitions, in the training
    grammar ('mixed') or one of the scenarios of docs/rl-scenarios.md; settings as for build()."""
    th.set_num_threads(1)
    env = make_vec_env(make_env_class(), n_envs=ENVS, seed=seed + 1,
                       env_kwargs=dict(discrete=algorithm == 'double_dqn', scenario=scenario))
    model = build(algorithm, env, seed, settings)
    model.learn(total_timesteps=steps)
    return model


def score(model, seeds=arenas.VALIDATION_SEEDS, record=False):
    """Held-out episodes (20 per layout) with the deterministic policy."""
    return evaluate(lambda obs: act(model, obs), seeds, record=record)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--algorithm', choices=('double_dqn', 'ppo'), default='ppo')
    parser.add_argument('--backend', choices=('sb3', 'c', 'rust'), default='sb3',
                        help='sb3: Stable-Baselines3 (.zip); c or rust: the native learners (.npz)')
    parser.add_argument('--output', type=Path, required=True, help='model file')
    parser.add_argument('--steps', type=int, default=STEPS, help='training transitions')
    parser.add_argument('--seed', type=int, default=31)
    parser.add_argument('--test', action='store_true', help='also score the final test layouts 1000-1009')
    parser.add_argument('--tuned', type=Path, metavar='TUNING_JSON',
                        help="train with the best settings of a tune_navigation run (its tuning.json)")
    parser.add_argument('--scenario', choices=arenas.SCENARIOS, default='mixed',
                        help='training arenas: the mixed grammar (default) or one scenario of docs/rl-scenarios.md; '
                             'emergency (goal switches) is Python-only')
    args = parser.parse_args()
    if args.steps < 10_000:
        parser.error('at least 10000 steps are required')
    settings = None
    if args.tuned:
        import json

        tuning = json.loads(args.tuned.read_text())
        if tuning.get('algorithm', 'ppo') != args.algorithm:
            parser.error(f"{args.tuned} tunes {tuning.get('algorithm', 'ppo')}, not {args.algorithm}")
        settings = tuning['best']
        print('tuned settings', settings)
    if args.backend in ('c', 'rust'):
        if args.scenario == 'emergency':
            parser.error('the C and Rust simulators have no goal switches; use --backend sb3 for emergency')
        from factory_bot.native_navigation import train as train_native

        model, seconds = train_native(args.algorithm, args.steps, args.seed, args.backend, args.scenario, settings)
        print(f'trained in {args.backend} in {seconds:.1f} s')
    else:
        model = train(args.algorithm, args.steps, args.seed, args.scenario, settings)
    model.save(args.output)
    print('validation', {k: v for k, v in score(model).items()})
    if args.test:
        print('test', score(model, arenas.TEST_SEEDS))


if __name__ == '__main__':
    main()
