//! Double DQN and PPO (continuous actions) on 16 parallel training-arena episodes. A port of
//! factory_navigation_c/src/train.c: same settings, update rules and random-number use.

use std::f64::consts::PI;

use crate::environment::{observation, reset, step, Episode, NavArenas, DQN_ACTIONS};
use crate::network::{
    backward_one, forward_one, init_orthogonal, init_uniform, parameter_count, scale, square_norm, Adam,
    Cache, Net, Random, INPUTS, RELU, TANH,
};

const N: usize = 16;
const A: usize = 6;

fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for k in 1..values.len() {
        if values[k] > values[best] {
            best = k;
        }
    }
    best
}

fn reset_all(arenas: &NavArenas, episodes: &mut [Episode], states: &mut [f32], random: &mut Random) {
    for i in 0..N {
        reset(arenas, &mut episodes[i], random);
        observation(arenas, &episodes[i], &mut states[i * INPUTS..(i + 1) * INPUTS]);
    }
}

/// Transitions per PPO rollout, and per row of the training curves of both learners.
const CURVE_CHUNK: usize = 2048;

/// Rows of the PPO training curve (one per rollout); the curve buffer holds two f64 per row.
pub fn ppo_curve_rows(steps: usize) -> usize {
    (steps + CURVE_CHUNK - 1) / CURVE_CHUNK
}

/// Rows of the Double DQN training curve (one per 2048 / N iterations, plus a final partial row).
pub fn double_dqn_curve_rows(steps: usize) -> usize {
    let chunk = CURVE_CHUNK / N;
    ((steps + N - 1) / N + chunk - 1) / chunk
}

pub fn double_dqn(arenas: &NavArenas, steps: usize, seed: u64) -> Vec<f32> {
    double_dqn_tuned(arenas, steps, seed, 3e-4, 0.7, 1000, None)
}

/// Double DQN with the three settings tuned by PSO given: Adam learning rate, the share of training
/// over which epsilon falls from 1 to 0.05, and the target-network update interval in transitions.
/// double_dqn passes the course defaults (3e-4, 0.7, 1000). If `curve` is given it receives two
/// numbers per 2048 transitions (double_dqn_curve_rows rows): the share of the episodes that ended in
/// them that reached the goal, and their mean undiscounted return (NaN when none ended).
pub fn double_dqn_tuned(arenas: &NavArenas, steps: usize, seed: u64, rate: f64, exploration_fraction: f64,
                        target_interval: i32, mut curve: Option<&mut [f64]>) -> Vec<f32> {
    const CAPACITY: usize = 200000;
    const BATCH: usize = 64;
    let gradient_steps = N / 4;
    let learning_starts = 5000usize;
    let target_calls = target_interval / N as i32;
    let target_calls = if target_calls > 0 { target_calls as usize } else { 1 };
    let (gamma, adam_eps, max_norm) = (0.99, 1e-8, 10.0);
    let iterations = (steps + N - 1) / N;
    let chunk = CURVE_CHUNK / N; // iterations per curve row
    let mut episode_return = [0f64; N];
    let mut return_sum = 0.0;
    let mut ended = 0usize;
    let mut reached = 0usize;
    let count = parameter_count(A);
    let mut random = Random::seeded(seed);
    let mut env_random = Random::seeded(seed.wrapping_add(1));

    let mut online = vec![0f32; count];
    init_uniform(&mut online, A, &mut random);
    let mut target = online.clone();
    let mut grad = vec![0f32; count];
    let mut adam = Adam::new(count);
    let mut obs = vec![0f32; CAPACITY * INPUTS];
    let mut next = vec![0f32; CAPACITY * INPUTS];
    let mut rewards = vec![0f32; CAPACITY];
    let mut actions = vec![0usize; CAPACITY];
    let mut terminal = vec![false; CAPACITY];

    let mut episodes = [Episode::default(); N];
    let mut states = vec![0f32; N * INPUTS];
    reset_all(arenas, &mut episodes, &mut states, &mut env_random);
    let mut stored = 0usize;
    let mut timesteps = 0usize;
    for iteration in 0..iterations {
        let progress = timesteps as f64 / steps as f64;
        let epsilon = if progress < exploration_fraction {
            1.0 + (0.05 - 1.0) * progress / exploration_fraction
        } else {
            0.05
        };
        for i in 0..N {
            let state = i * INPUTS..(i + 1) * INPUTS;
            let action = if timesteps < learning_starts || random.uniform() < epsilon {
                (random.uniform() * A as f64) as usize
            } else {
                let mut q = [0f32; A];
                forward_one(&Net::packed(&online, A, RELU), &states[state.clone()], &mut q, None);
                argmax(&q)
            };
            let (reward, outcome) = step(arenas, &mut episodes[i], DQN_ACTIONS[action][0], DQN_ACTIONS[action][1]);
            let slot = stored % CAPACITY;
            obs[slot * INPUTS..(slot + 1) * INPUTS].copy_from_slice(&states[state.clone()]);
            observation(arenas, &episodes[i], &mut next[slot * INPUTS..(slot + 1) * INPUTS]);
            actions[slot] = action;
            rewards[slot] = reward as f32;
            terminal[slot] = outcome.terminated != 0; // timeouts bootstrap
            stored += 1;
            episode_return[i] += reward;
            if outcome.terminated != 0 || outcome.truncated != 0 {
                ended += 1;
                reached += (outcome.reached != 0) as usize;
                return_sum += episode_return[i];
                episode_return[i] = 0.0;
                reset(arenas, &mut episodes[i], &mut env_random);
            }
            observation(arenas, &episodes[i], &mut states[state]);
        }
        timesteps += N;
        if (iteration + 1) % chunk == 0 || iteration + 1 == iterations {
            if let Some(curve) = curve.as_deref_mut() {
                let row = iteration / chunk;
                write_curve_row(curve, row, ended, reached, return_sum);
            }
            ended = 0;
            reached = 0;
            return_sum = 0.0;
        }
        if timesteps > learning_starts {
            let available = if stored < CAPACITY { stored } else { CAPACITY };
            for _ in 0..gradient_steps {
                for g in grad.iter_mut() {
                    *g = 0.0;
                }
                for _ in 0..BATCH {
                    let k = (random.uniform() * available as f64) as usize;
                    let s = &obs[k * INPUTS..(k + 1) * INPUTS];
                    let s2 = &next[k * INPUTS..(k + 1) * INPUTS];
                    let mut q = [0f32; A];
                    let mut q_next = [0f32; A];
                    let mut q_target = [0f32; A];
                    let mut d_out = [0f32; A];
                    let mut cache = Cache::new();
                    let online_view = Net::packed(&online, A, RELU);
                    forward_one(&online_view, s, &mut q, Some(&mut cache));
                    forward_one(&online_view, s2, &mut q_next, None);
                    forward_one(&Net::packed(&target, A, RELU), s2, &mut q_target, None);
                    // Double DQN: the online network picks the next action, the target scores it.
                    let y = rewards[k] as f64 + if terminal[k] { 0.0 } else { gamma * q_target[argmax(&q_next)] as f64 };
                    let mut error = q[actions[k]] as f64 - y;
                    error = if error > 1.0 { 1.0 } else if error < -1.0 { -1.0 } else { error }; // Huber loss
                    d_out[actions[k]] = (error / BATCH as f64) as f32;
                    backward_one(&online_view, s, &cache, &d_out, &mut grad);
                }
                let norm = square_norm(&grad).sqrt();
                if norm > max_norm {
                    scale(&mut grad, max_norm / (norm + 1e-6));
                }
                adam.step(&mut online, &grad, rate, adam_eps);
            }
        }
        if (iteration + 1) % target_calls == 0 {
            target.copy_from_slice(&online);
        }
    }
    online
}

/// Curve row `row`: the success share and mean return of the `ended` episodes (NaN when none ended).
fn write_curve_row(curve: &mut [f64], row: usize, ended: usize, reached: usize, return_sum: f64) {
    curve[2 * row] = if ended > 0 { reached as f64 / ended as f64 } else { f64::NAN };
    curve[2 * row + 1] = if ended > 0 { return_sum / ended as f64 } else { f64::NAN };
}

/// log N(a; mean, exp(log_std)) summed over the two action dimensions.
fn gaussian_log_prob(a: &[f64; 2], mean: &[f32; 2], log_std: &[f32; 2]) -> f64 {
    let mut total = 0.0;
    for k in 0..2 {
        let z = (a[k] - mean[k] as f64) / (log_std[k] as f64).exp();
        total += -0.5 * z * z - log_std[k] as f64 - 0.5 * (2.0 * PI).ln();
    }
    total
}

pub fn ppo(arenas: &NavArenas, steps: usize, seed: u64) -> (Vec<f32>, [f32; 2], Vec<f32>) {
    ppo_tuned(arenas, steps, seed, 3e-4, 0.2, 0.005, None)
}

/// PPO with the three settings tuned by PSO given: Adam learning rate, clip range and entropy
/// coefficient. ppo passes the course defaults (3e-4, 0.2, 0.005). If `curve` is given it receives
/// two numbers per rollout of 2048 transitions (ppo_curve_rows rows): the share of the episodes that
/// ended in that rollout that reached the goal, and their mean undiscounted return (NaN when none ended).
pub fn ppo_tuned(arenas: &NavArenas, steps: usize, seed: u64, rate: f64, clip: f64, entropy_coef: f64,
                 mut curve: Option<&mut [f64]>) -> (Vec<f32>, [f32; 2], Vec<f32>) {
    let horizon = CURVE_CHUNK / N;
    let epochs = 10;
    let minibatch = 256;
    let (gamma, lam, value_coef) = (0.99, 0.95, 0.5);
    let (max_norm, adam_eps) = (0.5, 1e-5);
    let size = horizon * N;
    let rollouts = (steps + size - 1) / size;
    let actor_count = parameter_count(2);
    let critic_count = parameter_count(1);
    let mut random = Random::seeded(seed);
    let mut env_random = Random::seeded(seed.wrapping_add(1));

    let mut actor = vec![0f32; actor_count];
    let mut critic = vec![0f32; critic_count];
    init_orthogonal(&mut actor, 2, &mut random, 2f64.sqrt(), 0.01); // Stable-Baselines3 PPO gains
    init_orthogonal(&mut critic, 1, &mut random, 2f64.sqrt(), 1.0);
    let mut log_std = [0f32; 2];
    let mut actor_grad = vec![0f32; actor_count];
    let mut critic_grad = vec![0f32; critic_count];
    let mut actor_adam = Adam::new(actor_count);
    let mut critic_adam = Adam::new(critic_count);
    let mut std_adam = Adam::new(2);
    let mut obs = vec![0f32; size * INPUTS];
    let mut taken = vec![[0f64; 2]; size];
    let mut order = vec![0usize; size];
    let mut log_prob = vec![0f64; size];
    let mut values = vec![0f64; size];
    let mut rewards = vec![0f64; size];
    let mut advantages = vec![0f64; size];
    let mut returns = vec![0f64; size];
    let mut dones = vec![false; size];

    let mut episodes = [Episode::default(); N];
    let mut states = vec![0f32; N * INPUTS];
    let mut episode_return = [0f64; N];
    reset_all(arenas, &mut episodes, &mut states, &mut env_random);
    for rollout in 0..rollouts {
        let mut ended = 0usize;
        let mut reached = 0usize;
        let mut return_sum = 0.0;
        for t in 0..horizon {
            for i in 0..N {
                let n = t * N + i;
                let state = i * INPUTS..(i + 1) * INPUTS;
                let mut mean = [0f32; 2];
                let mut value = [0f32; 1];
                forward_one(&Net::packed(&actor, 2, TANH), &states[state.clone()], &mut mean, None);
                forward_one(&Net::packed(&critic, 1, TANH), &states[state.clone()], &mut value, None);
                let mut a = [0f64; 2];
                for k in 0..2 {
                    a[k] = mean[k] as f64 + (log_std[k] as f64).exp() * random.normal();
                }
                let (mut reward, outcome) = step(arenas, &mut episodes[i], a[0], a[1]); // clipped inside
                episode_return[i] += reward;
                if outcome.terminated != 0 || outcome.truncated != 0 {
                    ended += 1;
                    reached += (outcome.reached != 0) as usize;
                    return_sum += episode_return[i];
                    episode_return[i] = 0.0;
                }
                obs[n * INPUTS..(n + 1) * INPUTS].copy_from_slice(&states[state.clone()]);
                observation(arenas, &episodes[i], &mut states[state.clone()]);
                if outcome.truncated != 0 {
                    // timeout: bootstrap its value
                    let mut last = [0f32; 1];
                    forward_one(&Net::packed(&critic, 1, TANH), &states[state.clone()], &mut last, None);
                    reward += gamma * last[0] as f64;
                }
                taken[n] = a;
                log_prob[n] = gaussian_log_prob(&a, &mean, &log_std);
                values[n] = value[0] as f64;
                rewards[n] = reward;
                dones[n] = outcome.terminated != 0 || outcome.truncated != 0;
                if dones[n] {
                    reset(arenas, &mut episodes[i], &mut env_random);
                    observation(arenas, &episodes[i], &mut states[state]);
                }
            }
        }
        if let Some(curve) = curve.as_deref_mut() {
            write_curve_row(curve, rollout, ended, reached, return_sum);
        }
        for i in 0..N {
            // generalized advantage estimation
            let mut last = [0f32; 1];
            forward_one(&Net::packed(&critic, 1, TANH), &states[i * INPUTS..(i + 1) * INPUTS], &mut last, None);
            let mut running = 0.0;
            let mut next_value = last[0] as f64;
            for t in (0..horizon).rev() {
                let n = t * N + i;
                let alive = if dones[n] { 0.0 } else { 1.0 };
                let delta = rewards[n] + gamma * next_value * alive - values[n];
                running = delta + gamma * lam * alive * running;
                advantages[n] = running;
                returns[n] = running + values[n];
                next_value = values[n];
            }
        }
        for _ in 0..epochs {
            for (n, slot) in order.iter_mut().enumerate() {
                *slot = n;
            }
            for n in (1..size).rev() {
                // Fisher-Yates shuffle
                let k = (random.uniform() * (n + 1) as f64) as usize;
                order.swap(n, k);
            }
            let mut start = 0;
            while start < size {
                let m = if size - start < minibatch { size - start } else { minibatch };
                let chosen = &order[start..start + m];
                let mut mean_adv = 0.0;
                for &n in chosen {
                    mean_adv += advantages[n];
                }
                mean_adv /= m as f64;
                let mut spread = 0.0;
                for &n in chosen {
                    let d = advantages[n] - mean_adv;
                    spread += d * d;
                }
                spread = (spread / (if m > 1 { m - 1 } else { 1 }) as f64).sqrt() + 1e-8;
                for g in actor_grad.iter_mut() {
                    *g = 0.0;
                }
                for g in critic_grad.iter_mut() {
                    *g = 0.0;
                }
                let mut std_grad = [-entropy_coef, -entropy_coef]; // entropy bonus: d/dlog_std = 1
                let sigma2 = [(2.0 * log_std[0] as f64).exp(), (2.0 * log_std[1] as f64).exp()];
                let actor_view = Net::packed(&actor, 2, TANH);
                let critic_view = Net::packed(&critic, 1, TANH);
                for &n in chosen {
                    let x = &obs[n * INPUTS..(n + 1) * INPUTS];
                    let a = &taken[n];
                    let adv = (advantages[n] - mean_adv) / spread;
                    let mut mean = [0f32; 2];
                    let mut d_mean = [0f32; 2];
                    let mut actor_cache = Cache::new();
                    forward_one(&actor_view, x, &mut mean, Some(&mut actor_cache));
                    let ratio = (gaussian_log_prob(a, &mean, &log_std) - log_prob[n]).exp();
                    let clipped = if ratio < 1.0 - clip { 1.0 - clip } else if ratio > 1.0 + clip { 1.0 + clip } else { ratio };
                    let active = ratio * adv <= clipped * adv; // unclipped term is the minimum
                    let d_logp = if active { -adv * ratio / m as f64 } else { 0.0 };
                    for k in 0..2 {
                        let diff = a[k] - mean[k] as f64;
                        d_mean[k] = (d_logp * diff / sigma2[k]) as f32;
                        std_grad[k] += d_logp * (diff * diff / sigma2[k] - 1.0);
                    }
                    backward_one(&actor_view, x, &actor_cache, &d_mean, &mut actor_grad);
                    let mut value = [0f32; 1];
                    let mut critic_cache = Cache::new();
                    forward_one(&critic_view, x, &mut value, Some(&mut critic_cache));
                    let d_value = [(value_coef * 2.0 * (value[0] as f64 - returns[n]) / m as f64) as f32];
                    backward_one(&critic_view, x, &critic_cache, &d_value, &mut critic_grad);
                }
                let mut log_std_grad = [std_grad[0] as f32, std_grad[1] as f32];
                let norm = (square_norm(&actor_grad) + square_norm(&critic_grad) + square_norm(&log_std_grad)).sqrt();
                if norm > max_norm {
                    scale(&mut actor_grad, max_norm / (norm + 1e-6));
                    scale(&mut critic_grad, max_norm / (norm + 1e-6));
                    scale(&mut log_std_grad, max_norm / (norm + 1e-6));
                }
                actor_adam.step(&mut actor, &actor_grad, rate, adam_eps);
                std_adam.step(&mut log_std, &log_std_grad, rate, adam_eps);
                critic_adam.step(&mut critic, &critic_grad, rate, adam_eps);
                start += minibatch;
            }
        }
    }
    (actor, log_std, critic)
}
